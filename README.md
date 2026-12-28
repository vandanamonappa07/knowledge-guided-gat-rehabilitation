# Knowledge-guided graph attention network for rehabilitation therapy prediction

Code for the study *Knowledge-guided graph attention network on the Human Phenotype Ontology
for multi-label rehabilitation therapy prediction in genetic neurological disorders*.

The task is multi-label prediction of nine rehabilitation therapy categories from
genetic disease records (ClinVar variants linked to OMIM diseases and HPO phenotypes).
This is a **methodological proof-of-concept**: therapy labels are derived from
phenotype-to-therapy rules, and the memory, balance and reaction scores are simulated
from phenotype annotations. The models are **not** clinically validated and must not be
used for patient care.

## Proposed model (HPO-GAT)

Each record is linked to the Human Phenotype Ontology (HPO) terms in its leakage-masked
phenotype text, and each HPO term is linked to its parents through the HPO `is_a`
hierarchy. A disease never seen in training is thereby connected to training records
through shared phenotype concepts. A two-layer graph attention network with a skip
branch predicts the nine therapies. A concept-removal test shows which phenotype concepts each
prediction depends on (attention weights were found to be only weakly related to these effects).

## Leakage control

* The phenotype terms that triggered each therapy label are removed from the model input.
* The same trigger terms are removed as nodes from the HPO graph (children are linked to their parents).
* Data are split by disease group (OMIM identifier): every test disease is unseen in training.
* Validation and test records only *receive* messages in the graph.
* Thresholds, epochs and all model configurations are selected on validation data; the test set is used once.
* Residual leakage through disease names is quantified (strict masking, identifier-only baseline).

## Results (test set: 865 records, 539 unseen diseases)

| Model | Micro-F1 (%) | 95% CI |
|---|---|---|
| Logistic regression (word features) | 71.45 | 68.79–73.90 |
| MLP (word + HPO-ancestor features) | 71.37 ± 0.74 | 69.08–73.97 |
| **HPO-GAT (proposed)** | **70.54 ± 0.73** | **67.96–72.85** |
| MLP (BioBERT features) | 69.24 | 67.05–71.28 |
| Improved similarity-graph GAT | 69.21 ± 0.92 | 67.10–71.94 |
| GraphSAGE (BioBERT similarity graph) | 67.75 ± 0.78 | 65.15–69.64 |
| Logistic regression (BioBERT features) | 67.62 | 65.49–69.75 |
| Baseline BioBERT-GAT | 67.14 ± 0.93 | 64.43–69.04 |
| k-NN (BioBERT features) | 66.01 | 63.62–68.12 |
| Gene + condition names only | 62.78 | 60.28–65.16 |
| Predict all therapies | 42.98 | 41.11–44.79 |

Mean ± SD over five seeds for neural graph models; 95% CI from a disease-level cluster
bootstrap. In paired bootstrap tests, the HPO-GAT was better than the baseline BioBERT-GAT
(P = 0.002), GraphSAGE (P = 0.012), logistic regression and k-NN on BioBERT features
(P ≤ 0.002), and not significantly different from the best word-based models, the BioBERT
MLP or the improved similarity-graph GAT (P ≥ 0.13). Full tables are in `results/` and `RESULTS.md`.

## Pipeline

Run from the project folder (`biocode/`). Paths default to the original Windows path;
set the environment variable `BIOCODE_DIR` to use another location.

| Step | Script | Output |
|---|---|---|
| 1 | `01b_build_leakage_safe_text.py` | leakage-masked input text |
| 2 | `02_generate_biobert_embeddings.py` | frozen BioBERT [CLS] embeddings |
| 3 | `03_generate_functional_scores.py` | simulated memory / balance / reaction scores |
| 4 | `04_build_features_and_graph.py` | 771-D features and similarity graph |
| 5 | `09_improved_hybrid_gat.py` | baseline BioBERT-GAT (single run, as first reported) |
| 6 | `16_reviewer_experiments.py` | seeds, baselines, bootstrap, ablation, dataset statistics |
| 7 | `19_improved_gat_search.py` | improved similarity-graph GAT (validation-selected) |
| 8 | `20_hpo_graph_gat.py` | **proposed HPO-GAT** (validation-selected) |
| 9 | `21_final_comparison.py` | all models, same protocol; tables and explanation example |
| 10 | `22_leakage_check_tfidf.py` | leakage analysis |
| 11 | `23_hpo_thresholds.py` | thresholds and prediction counts of the HPO-GAT |
| 12 | `24_explanations.py` | concept-removal explanations for the explanation viewer |
| 13 | `26_genereviews_validation.py` | agreement of rule labels and HPO-GAT predictions with GeneReviews recommendations |
| 14 | `27_calibration.py` | calibration (Brier score, ECE, reliability diagram, cross-fitted Platt scaling) |
| 28 | 28_clinician_agreement.py | Agreement of HPO-GAT and rule labels with three clinicians (results/clinician_validation/) |
| opt. | `17_…`, `18_…`, `25_…` | clinician rating sheets, Google Form response conversion, agreement analysis |

Scripts `05`–`15` are earlier experiments kept for transparency. Script `21` reads results
saved by `16` and `19`.

Scripts `20`, `21` and `23` need the HPO ontology file `hp.obo` in the project folder
(release 2026-12-09 was used):
<https://github.com/obophenotype/human-phenotype-ontology/releases>

## Explanation viewer

`viewer/hpo_gat_explanation_viewer.html` is a self-contained page (open it in any browser) showing, for held-out test
cases, the HPO-GAT's predicted therapies and the phenotype concepts each prediction depends on. Dependence is measured
with a concept-removal test: the concept is removed from the record's text and the knowledge graph and the model is
re-run. Some dependencies are clinically plausible and others are dataset correlations; the viewer is meant for
auditing model behaviour, not for clinical use.

## Independent validation with GeneReviews

`26_genereviews_validation.py` compares the rule-derived labels and the HPO-GAT predictions with the
therapies recommended in the *Treatment of Manifestations* section of GeneReviews chapters
(146 test diseases, 320 records). Recommendations are identified with regular expressions fixed before
any comparison. Over seven therapies, Cohen's kappa was 0.35 for HPO-GAT and 0.34 for the rule labels.
GeneReviews text is not redistributed here (download it from the NCBI Bookshelf FTP); only the derived
per-chapter labels are included in `results/genereviews_validation/`.

## Data

The input data are **not** included in this repository. They were built from
[ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/), the
[Human Phenotype Ontology](https://hpo.jax.org/) and [OMIM](https://www.omim.org/);
OMIM data are subject to OMIM's licence terms. The label-construction rules are given
in the paper; the exact trigger terms are listed in `results/label_rules_trigger_terms.csv`.

## Requirements

See `requirements.txt`. A GPU is recommended but not required (CPU runs take about
1–3 minutes per graph model).

## Intended use

This repository is intended for academic research and computational experimentation only.
It is not a clinically validated rehabilitation recommendation system.
