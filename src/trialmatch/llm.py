"""Client OpenRouter minimal : sortie JSON validée, retries, mesure latence/tokens/coût."""
from __future__ import annotations

import json
import os
import random
import threading
import time
from dataclasses import asdict, dataclass, field

import requests
from pydantic import ValidationError

from .schema import Judgment, RoutedJudgment, json_schema

API = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-5.6-luna"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}

_models_cache: dict[str, dict] | None = None
_models_lock = threading.Lock()


def list_models(session: requests.Session | None = None) -> dict[str, dict]:
    """GET /models (mis en cache pour le processus) -> {id: info}."""
    global _models_cache
    with _models_lock:
        if _models_cache is None:
            r = (session or requests).get(f"{API}/models", timeout=30)
            r.raise_for_status()
            _models_cache = {m["id"]: m for m in r.json()["data"]}
        return _models_cache


class RetryableError(Exception):
    pass


@dataclass
class LLMResult:
    judgment: Judgment | None = None
    raw: str | None = None
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost: float = 0.0
    attempts: int = 0  # appels HTTP réussis (dont nouvel essai pour JSON invalide)
    error: str | None = None
    model: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["judgment"] = self.judgment.model_dump() if self.judgment else None
        return d


@dataclass
class OpenRouterClient:
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    session: requests.Session | None = None
    max_retries: int = 6
    timeout: float = 180.0
    max_tokens: int = 8000
    supported: set[str] | None = None  # paramètres supportés ; None -> lu via /models
    backoff_base: float = 1.0
    sleep: callable = field(default=time.sleep, repr=False)

    def __post_init__(self):
        self.api_key = self.api_key or os.environ.get("OPENROUTER_API_KEY")
        self.session = self.session or requests.Session()
        if self.supported is None:
            models = list_models(self.session)
            if self.model not in models:
                raise ValueError(f"modèle {self.model!r} absent de OpenRouter /models")
            self.supported = set(models[self.model].get("supported_parameters") or [])

    # --- HTTP ---------------------------------------------------------------
    def _post(self, payload: dict) -> dict:
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY manquante")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                r = self.session.post(f"{API}/chat/completions", headers=headers,
                                      json=payload, timeout=self.timeout)
                if r.status_code in RETRY_STATUS:
                    raise RetryableError(f"HTTP {r.status_code}: {r.text[:200]}")
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                body = r.json()
                err = body.get("error")
                if err:  # erreur amont renvoyée avec un 200
                    code = err.get("code") if isinstance(err, dict) else None
                    if code in RETRY_STATUS or code is None:
                        raise RetryableError(f"erreur amont: {str(err)[:200]}")
                    raise RuntimeError(f"erreur amont: {str(err)[:500]}")
                if not body.get("choices"):
                    raise RetryableError("réponse sans choices")
                return body
            except (RetryableError, requests.ConnectionError, requests.Timeout) as e:
                last = e
                if attempt == self.max_retries:
                    break
                self.sleep(self.backoff_base * 2 ** attempt + random.uniform(0, self.backoff_base))
        raise RuntimeError(f"échec après {self.max_retries + 1} essais: {last}")

    def _payload(self, messages: list[dict], with_route: bool) -> dict:
        p: dict = {"model": self.model, "messages": messages, "usage": {"include": True}}
        if "structured_outputs" in self.supported:
            p["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "judgment", "strict": True, "schema": json_schema(with_route)},
            }
        else:
            p["response_format"] = {"type": "json_object"}
        if "temperature" in self.supported:
            p["temperature"] = 0
        if "max_tokens" in self.supported or "max_completion_tokens" in self.supported:
            p["max_tokens"] = self.max_tokens
        return p

    # --- API publique -------------------------------------------------------
    def judge(self, prompt: str, with_route: bool = False) -> LLMResult:
        """Un appel ; si la sortie n'est pas un Judgment valide, un nouvel essai."""
        res = LLMResult(model=self.model)
        payload = self._payload([{"role": "user", "content": prompt}], with_route)
        t0 = time.perf_counter()
        try:
            for _ in range(2):
                body = self._post(payload)
                res.attempts += 1
                u = body.get("usage") or {}
                res.prompt_tokens += int(u.get("prompt_tokens") or 0)
                res.completion_tokens += int(u.get("completion_tokens") or 0)
                res.reasoning_tokens += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                res.cost += float(u.get("cost") or 0.0)
                res.model = body.get("model", res.model)
                res.raw = (body["choices"][0].get("message") or {}).get("content")
                try:
                    res.judgment = parse_judgment(res.raw, with_route)
                    res.error = None
                    break
                except (ValueError, ValidationError) as e:
                    res.error = f"sortie invalide: {str(e)[:300]}"
        except Exception as e:  # noqa: BLE001 — on consigne l'erreur dans le résultat
            res.error = f"{type(e).__name__}: {str(e)[:500]}"
        res.latency_s = time.perf_counter() - t0
        return res


def parse_judgment(raw: str | None, with_route: bool = False) -> Judgment:
    """with_route=True : valide aussi la règle « route obligatoire si unknown, null sinon »."""
    if not raw:
        raise ValueError("contenu vide")
    s = raw.strip()
    if s.startswith("```"):  # tolère un bloc de code markdown
        s = s.strip("`")
        s = s[s.find("{"):]
    data = json.loads(s)
    if not isinstance(data, dict):
        raise ValueError("JSON non objet")
    return (RoutedJudgment if with_route else Judgment).model_validate(data)
