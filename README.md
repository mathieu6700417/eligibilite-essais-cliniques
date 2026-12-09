# Éligibilité aux essais cliniques : que faire quand le dossier ne dit rien ?

Un modèle de langage lit une courte note patient et un critère d'éligibilité d'un essai clinique.
Il doit dire si le critère est rempli (`met`), non rempli (`unmet`), inconnu (`unknown`) ou sans
objet (`not_applicable`). La question de cette petite étude : quand la note ne dit rien du critère,
que doit répondre le modèle ? J'ai écrit une politique de lecture explicite. Sur les annotations
de TrialGPT, elle fait passer l'accord avec les médecins de 50,9 % à 78,5 %. Sur deux tests
externes (TREC 2021 et 2022), le gain est nul ou faible, et dépend de la façon d'agréger les
critères en un verdict par essai.

## Données

Les données ne sont pas dans ce dépôt. Le code les télécharge (voir « Reproduire »).

- [TrialGPT-Criterion-Annotations](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations) :
  1 015 paires patient-critère annotées par 3 médecins, avec pour chaque paire le label produit
  par GPT-4 dans TrialGPT. Les patients sont les 53 cas fictifs de la cohorte SIGIR 2016 (notes de
  quelques phrases). Domaine public (NIH/NLM, United States Government Work). Référence :
  Jin Q. et al., « Matching Patients to Clinical Trials with Large Language Models »,
  *Nature Communications*, 2024.
- TREC Clinical Trials [2021](https://trec.nist.gov/data/trials2021.html) et
  [2022](https://trec.nist.gov/data/trials2022.html) : patients fictifs et jugements patient-essai
  faits par des médecins (eligible, excluded, not relevant), sans label par critère. Les textes des
  essais viennent du corpus préparé par TrialGPT (fichiers `trec_2021_corpus.jsonl` et
  `trec_2022_corpus.jsonl` sur le FTP du NCBI).

Les labels sont normalisés : `met` veut dire « le critère est vrai pour le patient », pour les
inclusions comme pour les exclusions (`excluded` devient `met`, `not excluded` devient `unmet`).

## Ce que j'ai fait

### 1. Prompt seul contre prompt + politique (TrialGPT)

J'ai découpé les paires par patient : dev (406 paires, 18 patients) et heldout (609 paires,
35 patients). V1 ne donne au modèle que la définition des labels. Les 192 erreurs de V1 sur
dev ont été lues et classées avec l'aide de Claude. La cause principale : les critères d'exclusion sur lesquels la note est
muette. Les médecins lisent la note comme un résumé clinique et répondent « non exclu » ; le
modèle répond « inconnu ». Une politique écrite en a été tirée (`policies/policy.md`, rédigée avec Claude), injectée dans
le prompt V3. Sa règle centrale : avant de répondre `unknown`, se demander « est-ce que ce serait
écrit dans la note si c'était vrai ? ». V3 donne aussi une route pour chaque `unknown` :
`ask_site` (un examen ou une question au centre peut trancher) ou `human_review` (il faut qu'une
personne aille chercher l'information dans le dossier).

La politique a été figée par un tag git dans mon dépôt de travail (`policy-v1` ; le sha256 du
fichier commence par `342299aa`) avant une passe unique sur heldout. Vote majoritaire sur
3 répétitions, intervalles de confiance à 95 % par bootstrap sur les patients.

| heldout (609 paires) | V1 | V3 | labels GPT-4 du papier |
|---|---|---|---|
| Accord avec les médecins | 50,9 % | 78,5 % | 87,4 % |
| IC 95 % | 46,4-55,8 | 73,9-82,8 | 82,3-91,4 |
| Kappa de Cohen | 0,315 | 0,659 | 0,809 |
| Accord, critères d'exclusion | 32,5 % | 79,0 % | 85,3 % |
| Accord, critères d'inclusion | 81,6 % | 77,6 % | 90,8 % |

Sur dev, V3 obtient 79,6 % (chiffre en échantillon, la politique a été écrite sur dev) ; la
politique se transpose donc sans perte notable. Le gain vient presque entièrement des exclusions :
204 des 213 paires corrigées sont des exclusions muettes que V1 classait `unknown`. Sur les
inclusions, V3 perd 4 points sur heldout. L'écart avec GPT-4 est à lire avec prudence : les
médecins ont très probablement annoté en voyant le label GPT-4 (GPT-4 est d'accord avec eux sur
31 des 32 paires `not_applicable` de heldout, y compris des cas difficiles à justifier). Sur les
199 `unknown` de V3, 170 sont routés `ask_site` et 29 `human_review` (les routes ne sont pas
évaluées, faute de référence).

### 2. TREC 2021 : verdict par essai avec une règle stricte

Pour sortir de labels probablement ancrés sur GPT-4, j'ai pré-enregistré un test sur TREC 2021 :
75 patients, 150 paires (un essai eligible et un essai excluded par patient), 1 841 critères,
une répétition. Le modèle étiquette chaque critère, puis une règle fixe donne le verdict : exclu
si une exclusion est `met` ou une inclusion `unmet`, sinon indéterminé si un critère est
`unknown`, sinon éligible.

| TREC 2021 (150 paires) | V1 | V3 |
|---|---|---|
| Accord strict avec les jugements | 42,7 % | 42,7 % |
| Paires indéterminées | 38,0 % | 42,0 % |
| Éligibles exclus à tort | 37,3 % | 29,3 % (p = 0,07) |
| Critères `unknown` par paire, en moyenne | 8,4 | 4,6 |

Pas de gain d'accord. La politique divise par deux les questions laissées au centre, mais un seul
`unknown` suffit à rendre une paire indéterminée. Seuls 5 à 8 % des paires éligibles finissent
déclarées éligibles.

J'ai ensuite fait un diagnostic post hoc des 29 paires éligibles exclues à tort par V1 ou V3
(attribution des causes par Claude, sans second relecteur, donc indicatif) : environ 13 jugements
discutables (la note contredit vraiment un critère), 7 problèmes de structure des critères
(listes d'alternatives aplaties, cohortes coupées en critères conjoints), 7 erreurs du modèle,
2 cas mixtes. Aucune n'est causée par la règle du silence. En revanche, une règle de la politique
reposait sur un artefact : toutes les notes TrialGPT se terminent par une phrase sur le
consentement (53/53), aucune note TREC n'en a (0/75). Des `unknown` liés au consentement
apparaissent dans 25 des 47 paires éligibles que V3 laisse indéterminées.

### 3. TREC 2022 : score par essai et AUROC

TrialGPT ne rend pas un verdict strict : il note chaque paire patient-essai, notamment par un
second appel au modèle qui relit les labels des critères, et mesure la séparation eligible /
excluded par l'AUROC. J'ai pré-enregistré la même approche sur TREC 2022 : 50 nouveaux patients,
200 paires (2 essais eligible et 2 excluded par patient), 2 328 critères, une répétition. La
politique, les prompts V1/V3 et le découpage des critères sont inchangés ; seul le prompt
d'agrégation (`prompts/agg_llm.md`) est nouveau.

| AUROC eligible contre excluded (IC 95 %) | V1 | V3 |
|---|---|---|
| Combinaison linéaire des labels | 0,722 (0,645-0,797) | 0,740 (0,665-0,811) |
| Agrégation LLM (score d'éligibilité) | 0,830 (0,763-0,886) | 0,855 (0,797-0,905) |

L'agrégation LLM bat nettement l'agrégation linéaire (V3 : +0,115, IC +0,071 à +0,160). Avec
l'agrégation LLM, V3 fait mieux que V1, de justesse (+0,025, IC +0,004 à +0,047) ; avec
l'agrégation linéaire, la différence n'est pas significative. L'ordre de grandeur est comparable
à TrialGPT (0,79 à 0,80 avec GPT-4), mais mon test est plus facile : uniquement des essais jugés,
échantillon équilibré, une seule cohorte. La comparaison n'est qu'indicative.

### 4. Un second modèle : Qwen 3.7 plus

Pour voir si la politique ne marche qu'avec un modèle, j'ai repassé V1 et V3 sur heldout avec
`qwen/qwen3.7-plus`, sans rien changer d'autre (mêmes prompts, même politique, 3 répétitions,
protocole écrit avant la passe).

| heldout (609 paires) | luna V1 | luna V3 | Qwen V1 | Qwen V3 |
|---|---|---|---|---|
| Accord avec les médecins | 50,9 % | 78,5 % | 52,4 % | 80,5 % |
| Coût des 3 répétitions | 0,40 $ | 0,62 $ | 1,07 $ | 1,82 $ |
| Temps médian par critère | 1,9 s | 2,4 s | 8,8 s | 13,1 s |

La politique apporte le même gain aux deux modèles (+28 points). Entre Qwen et luna, l'écart
n'est pas significatif (+2 points, p = 0,16). Qwen coûte environ trois fois plus et répond quatre
à cinq fois plus lentement, parce qu'il raisonne longuement avant de répondre. Les erreurs ne
sont pas les mêmes : Qwen applique « le silence vaut non » y compris là où les médecins ont
gardé `unknown`. Je n'ai pas passé TREC 2022 avec Qwen : le coût prévu dépassait le plafond que
je m'étais fixé.

### 5. Deux analyses après coup

Ces deux analyses ont été décidées après avoir vu les résultats. Elles décrivent ces données,
elles ne valent pas test.

**Les phrases citées.** Chaque réponse cite les phrases de la note qui la justifient. Les
médecins de TrialGPT ont eux aussi marqué les phrases utiles. Quand ils en ont marqué, V3 en
cite au moins une dans 95 % des cas (V1 : 91 %). Mais quand ils n'en ont marqué aucune, V3 cite
quand même une phrase une fois sur deux (V1 : 28 %, GPT-4 : jamais). La politique pousse le
modèle à conclure, et il trouve alors une phrase à citer, même peu pertinente.

**Quels critères faire relire.** J'ai lancé deux répétitions de plus de V3 sur heldout (5 au
total, 0,47 $). Quand les 5 répétitions donnent le même label (88 % des critères), le vote est
juste dans 83 % des cas. Quand elles divergent, il n'est juste qu'environ 4 fois sur 10. Une règle
simple : faire relire par une personne les critères dont les répétitions divergent, et tous ceux
dont le label écarterait le patient. Il reste 85 % des critères décidés automatiquement, avec
84 % d'accord, et plus aucune exclusion à tort sans relecture. Cela fait 1,3 critère à relire
par paire patient-essai.

### 6. Travaux proches

TrialGPT (Jin et al., 2024) étiquette les critères un par un puis agrège en score par essai ;
l'étape 3 reprend cette idée. Callies et al. ([arXiv 2503.15374](https://arxiv.org/abs/2503.15374))
évaluent aussi critère par critère, sur de vrais dossiers, et laissent la décision finale à une
revue humaine. Ici, les verdicts et scores par essai servent seulement à se comparer aux
jugements TREC.

## Limites

Les patients sont fictifs et les notes très courtes ; « le silence vaut non » est une convention
sur ce type de résumé, pas sur un vrai dossier. Deux modèles seulement ont été testés
(`openai/gpt-5.6-luna`, et `qwen/qwen3.7-plus` sur heldout uniquement). La lecture des désaccords et la politique ont été rédigées
avec Claude, pas par un clinicien. Les labels TrialGPT sont probablement influencés par GPT-4. Le
découpage des critères TREC est heuristique et produit à lui seul des exclusions à tort. Les
tests TREC n'ont qu'une répétition par variante, alors que 10,2 % des labels V3 changent d'une
répétition à l'autre sur heldout.

## Organisation du code

| Module (`src/trialmatch/`) | Rôle |
|---|---|
| `data` | téléchargement des annotations TrialGPT, normalisation des labels, découpage dev/heldout par patient |
| `schema` | schéma de sortie du modèle (label, justification, route) |
| `llm` | client OpenRouter, sortie JSON stricte, validation, reprises |
| `run` | passe du modèle sur un split, avec garde-fou sur les splits de test |
| `evaluate` | vote majoritaire, accord, kappa, bootstrap par patient, McNemar |
| `report` | régénère `results/REPORT.md` à partir des résultats, sans appel API |
| `stats` | statistiques descriptives des données |
| `trec2021` | préparation de l'échantillon TREC 2021 et découpage des critères |
| `trec2022` | préparation de l'échantillon TREC 2022 (même découpage) |
| `trial_level` | verdict par essai avec la règle stricte, comparaison aux jugements TREC 2021 |
| `llm_aggregate` | second appel au modèle : score d'éligibilité par paire patient-essai |
| `trial_scores` | scores par essai, AUROC, NDCG@10, différences appariées |
| `evidence` | phrases citées par le modèle comparées aux phrases marquées par les médecins |
| `uncertainty` | accord entre répétitions et règles de relecture humaine |
| `compare_models` | comparaison luna / Qwen sur heldout |

`prompts/` contient `v1.md`, `v3.md` (avec un emplacement `{{policy}}`) et `agg_llm.md`.
`policies/policy.md` est la politique de lecture figée (sha256 `342299aa...`).
`tests/` contient des tests sans réseau (client simulé, métriques, garde-fou, rapport, phrases citées, incertitude).

## Reproduire

```bash
uv sync
uv run python -m trialmatch.data       # télécharge les annotations, écrit data/{dev,heldout}.jsonl
uv run python -m trialmatch.stats      # statistiques descriptives
uv run python -m trialmatch.trec2021   # télécharge TREC 2021, écrit data/trec2021.jsonl
uv run python -m trialmatch.trec2022   # télécharge TREC 2022, écrit data/trec2022.jsonl
export OPENROUTER_API_KEY=...

# TrialGPT
uv run python -m trialmatch.run --split dev --prompt v1 --reps 3
uv run python -m trialmatch.run --split dev --prompt v3 --reps 3
uv run python -m trialmatch.run --split heldout --prompt v1 --reps 3 --i-froze-the-policy
uv run python -m trialmatch.run --split heldout --prompt v3 --reps 3 --i-froze-the-policy
uv run python -m trialmatch.evaluate results/v1-openai-gpt-5.6-luna-heldout-rep*.jsonl \
    results/v3-p342299aa-openai-gpt-5.6-luna-heldout-rep*.jsonl --gpt4
uv run python -m trialmatch.report     # results/REPORT.md, sans appel API

# TREC 2021
uv run python -m trialmatch.run --split trec2021 --prompt v1 --reps 1 --i-froze-the-policy
uv run python -m trialmatch.run --split trec2021 --prompt v3 --reps 1 --i-froze-the-policy
uv run python -m trialmatch.trial_level \
    --v1 results/v1-openai-gpt-5.6-luna-trec2021-rep1.jsonl \
    --v3 results/v3-p342299aa-openai-gpt-5.6-luna-trec2021-rep1.jsonl \
    --out results/trec2021-trial-level.md

# TREC 2022
uv run python -m trialmatch.run --split trec2022 --prompt v1 --reps 1 --i-froze-the-policy
uv run python -m trialmatch.run --split trec2022 --prompt v3 --reps 1 --i-froze-the-policy
uv run python -m trialmatch.llm_aggregate --split trec2022 \
    --criteria results/v1-openai-gpt-5.6-luna-trec2022-rep1.jsonl --i-froze-the-policy
uv run python -m trialmatch.llm_aggregate --split trec2022 \
    --criteria results/v3-p342299aa-openai-gpt-5.6-luna-trec2022-rep1.jsonl --i-froze-the-policy
uv run python -m trialmatch.trial_scores --split trec2022 \
    --v1 results/v1-openai-gpt-5.6-luna-trec2022-rep1.jsonl \
    --v3 results/v3-p342299aa-openai-gpt-5.6-luna-trec2022-rep1.jsonl \
    --agg-v1 results/agg-v1-openai-gpt-5.6-luna-trec2022.jsonl \
    --agg-v3 results/agg-v3-p342299aa-openai-gpt-5.6-luna-trec2022.jsonl \
    --out results/trec2022-trial-scores.md

# Qwen, analyses après coup
uv run python -m trialmatch.run --split heldout --prompt v1 --reps 3 --model qwen/qwen3.7-plus --i-froze-the-policy
uv run python -m trialmatch.run --split heldout --prompt v3 --reps 3 --model qwen/qwen3.7-plus --i-froze-the-policy
uv run python -m trialmatch.compare_models   # tableaux sur la sortie standard
uv run python -m trialmatch.evidence         # écrit results/evidence-report.md
# répétitions 4 et 5 de V3 heldout (luna) : les 3 premières sont sautées, seules 4 et 5 sont lancées
uv run python -m trialmatch.run --split heldout --prompt v3 --reps 5 --i-froze-the-policy
mkdir -p results/uncertainty-reps
mv results/v3-p342299aa-openai-gpt-5.6-luna-heldout-rep{4,5}.jsonl results/uncertainty-reps/
uv run python -m trialmatch.uncertainty      # écrit results/uncertainty-report.md et uncertainty-curve.csv

uv run pytest                          # tests sans réseau
```

`run` refuse les splits `heldout`, `trec2021` et `trec2022` sans le drapeau
`--i-froze-the-policy` (de même pour `llm_aggregate`). C'est un garde-fou déclaratif : il oblige
à affirmer que la politique est figée avant de toucher un jeu de test, pour ne pas lancer une
passe de test par erreur pendant qu'on ajuste encore la politique sur dev. Les fichiers de
résultats V3 portent dans leur nom le début du sha256 de la politique : une révision de la
politique produit de nouveaux fichiers au lieu de reprendre les anciens.

Les passes reprennent là où elles s'étaient arrêtées : les lignes réussies sont sautées, celles en
erreur sont retentées. Les sorties du modèle ne sont pas déterministes ; une nouvelle passe ne
redonnera pas exactement les mêmes labels.

Coût indicatif : environ 10,4 $ pour toute l'étude, dont 1,55 $ pour TREC 2021, 2,07 $ pour
TREC 2022 et 2,89 $ pour Qwen.

## Licence et citation

Je ne fournis pas de licence pour le code. Les annotations TrialGPT sont dans le domaine public
(NIH/NLM). Si vous utilisez ces données, citez : Jin Q. et al., « Matching Patients to Clinical
Trials with Large Language Models », *Nature Communications*, 2024. Pour les données TREC Clinical
Trials, voir les pages du NIST citées plus haut.
