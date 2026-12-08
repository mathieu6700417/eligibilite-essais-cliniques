"""Schéma de sortie du juge d'éligibilité."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Label = Literal["met", "unmet", "unknown", "not_applicable"]
Route = Literal["ask_site", "human_review"]
LABELS: tuple[str, ...] = ("met", "unmet", "unknown", "not_applicable")
ROUTES: tuple[str, ...] = ("ask_site", "human_review")


class Judgment(BaseModel):
    """met = le critère est vrai pour le patient (quel que soit son type)."""

    model_config = ConfigDict(extra="forbid")

    label: Label
    rationale: str = Field(max_length=2000)
    evidence_sentences: list[int] = Field(default_factory=list)
    route: Route | None = None  # V1 le laisse null ; contraint par RoutedJudgment


class RoutedJudgment(Judgment):
    """Variante avec politique (V3) : route obligatoire si label=unknown, null sinon."""

    @model_validator(mode="after")
    def _route_iff_unknown(self):
        if self.label == "unknown" and self.route is None:
            raise ValueError("route obligatoire quand label=unknown")
        if self.label != "unknown" and self.route is not None:
            raise ValueError(f"route doit être null quand label={self.label}")
        return self


def json_schema(with_route: bool = False) -> dict:
    """JSON Schema strict (compatible response_format json_schema / strict=true)."""
    props: dict = {
        "label": {"type": "string", "enum": list(LABELS)},
        "rationale": {"type": "string", "description": "One or two short sentences."},
        "evidence_sentences": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Indices of the note sentences supporting the label.",
        },
    }
    if with_route:
        props["route"] = {
            "type": ["string", "null"],
            "enum": [*ROUTES, None],
            "description": "Required (ask_site or human_review) when label is unknown; null otherwise.",
        }
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }
