# ============================================================
# 18_analyse_clinician_ratings.py
#
# Reads the completed clinician sheets and reports:
#   - agreement between clinicians (Fleiss' kappa, % agreement)
#   - agreement of the HPO-GAT predictions with the clinician majority
#   - agreement of the rule-derived labels with the clinician majority
# and writes a draft paragraph and table for Section 4.5.
#
# Before running:
#   1. run 24_explanations.py with PREDICTIONS_ONLY=1 (saves hpo_gat_test_predictions.npy)
#   2. run 17_make_clinician_rating_sheet.py and collect the sheets
#   3. put the completed sheets in results/clinician_validation/returned/
# ============================================================

from pathlib import Path
import ast
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

BASE_DIR = Path(os.environ.get(
    "BIOCODE_DIR",
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
))
VAL_DIR = BASE_DIR / "results" / "clinician_validation"
RET_DIR = VAL_DIR / "returned"
PRED_FILE = Path(os.environ.get("PRED_FILE",
    BASE_DIR / "results" / "hpo_graph" / "hpo_gat_test_predictions.npy"))   # proposed HPO-GAT (24_explanations.py)
SCORE_DIR = BASE_DIR / "processed_data" / "functional_scores"

THERAPY_CLASSES = [
    "Auditory Rehabilitation", "Behavioral Therapy",
    "Cognitive Stimulation Therapy", "Daily Living Skills Training",
    "Neurological Rehabilitation", "Physiotherapy",
    "Sensory Integration Therapy", "Speech Therapy", "Visual Rehabilitation",
]


def parse_labels(value):
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    text = str(value).strip()
    try:
        out = json.loads(text)
    except Exception:
        out = ast.literal_eval(text)
    return [out] if isinstance(out, str) else list(out)


key = pd.read_csv(VAL_DIR / "case_key_PRIVATE.csv")
test_df = pd.read_csv(SCORE_DIR / "test_functional_scores.csv")
gat_pred_all = np.load(PRED_FILE)

rows = key["test_row"].to_numpy()
rule = np.array([[int(t in parse_labels(test_df.loc[r, "therapy_plan"]))
                  for t in THERAPY_CLASSES] for r in rows])
model = gat_pred_all[rows].astype(int)


# ------------------------------------------------------------
# READ RETURNED SHEETS
# ------------------------------------------------------------

files = sorted(RET_DIR.glob("*.xlsx"))
if len(files) < 2:
    raise SystemExit(f"Need at least 2 completed sheets in {RET_DIR}")

ratings, names = [], []
for f in files:
    df = pd.read_excel(f, sheet_name="Cases").set_index("Case_ID")
    df = df.reindex(key["Case_ID"])
    m = np.full((len(key), len(THERAPY_CLASSES)), np.nan)
    for j, t in enumerate(THERAPY_CLASSES):
        col = df[t].astype(str).str.strip().str.lower()
        m[:, j] = np.where(col.eq("yes"), 1, np.where(col.eq("no"), 0, np.nan))
    ratings.append(m)
    names.append(f.stem)
R = np.stack(ratings)                     # raters x cases x therapies
n_raters = R.shape[0]
missing = np.isnan(R).mean() * 100
print(f"{n_raters} raters, {len(key)} cases, {missing:.1f}% cells missing")


def fleiss_kappa(mat):
    """mat: raters x items (binary, NaN allowed). Items rated by <2 raters skipped."""
    ok = (~np.isnan(mat)).sum(0) >= 2
    mat = mat[:, ok]
    if mat.shape[1] == 0:
        return np.nan
    n = (~np.isnan(mat)).sum(0)
    yes = np.nansum(mat, 0)
    no = n - yes
    P_i = (yes * (yes - 1) + no * (no - 1)) / (n * (n - 1))
    p_yes = yes.sum() / n.sum()
    P_e = p_yes ** 2 + (1 - p_yes) ** 2
    return np.nan if P_e == 1 else (P_i.mean() - P_e) / (1 - P_e)


def pct_agree(mat):
    ok = (~np.isnan(mat)).all(0)
    return np.nan if ok.sum() == 0 else \
        100 * np.mean(np.all(mat[:, ok] == mat[0, ok], axis=0))


# majority of clinicians (ties counted as "Yes"; NaN ignored)
votes = np.nanmean(R, axis=0)
majority = (votes >= 0.5).astype(int)
majority[np.isnan(votes)] = 0


def k(a, b):
    if len(np.unique(np.concatenate([a, b]))) < 2:
        return np.nan
    return cohen_kappa_score(a, b)


rows_out = []
for j, t in enumerate(THERAPY_CLASSES):
    rows_out.append({
        "Therapy": t,
        "Clinician_yes_cases": int(majority[:, j].sum()),
        "Inter_rater_Fleiss_kappa": fleiss_kappa(R[:, :, j]),
        "Inter_rater_full_agreement_pct": pct_agree(R[:, :, j]),
        "Model_vs_clinicians_kappa": k(model[:, j], majority[:, j]),
        "Model_vs_clinicians_agreement_pct": 100 * np.mean(model[:, j] == majority[:, j]),
        "Rules_vs_clinicians_kappa": k(rule[:, j], majority[:, j]),
        "Rules_vs_clinicians_agreement_pct": 100 * np.mean(rule[:, j] == majority[:, j]),
    })
res = pd.DataFrame(rows_out)

overall_fk = fleiss_kappa(R.reshape(n_raters, -1))
m_f1 = f1_score(majority, model, average="micro", zero_division=0) * 100
m_p = precision_score(majority, model, average="micro", zero_division=0) * 100
m_r = recall_score(majority, model, average="micro", zero_division=0) * 100
r_f1 = f1_score(majority, rule, average="micro", zero_division=0) * 100
k_model = k(model.ravel(), majority.ravel())
k_rules = k(rule.ravel(), majority.ravel())

# each clinician vs the model (shows whether the model is within clinician spread)
per_rater = []
for i, nme in enumerate(names):
    ok = ~np.isnan(R[i])
    others = np.delete(R, i, axis=0)
    loo = (np.nanmean(others, 0) >= 0.5).astype(int)
    per_rater.append({
        "Rater": nme,
        "Kappa_vs_model": k(R[i][ok].astype(int), model[ok]),
        "Kappa_vs_other_clinicians": k(R[i][ok].astype(int), loo[ok]) if n_raters > 2 else np.nan,
    })
per_rater = pd.DataFrame(per_rater)

res.to_csv(VAL_DIR / "clinician_agreement_by_therapy.csv", index=False)
per_rater.to_csv(VAL_DIR / "clinician_agreement_by_rater.csv", index=False)

txt = f"""DRAFT TEXT FOR SECTION 4.5 (check before use)

To evaluate the model's recommendations, {n_raters} rehabilitation clinicians
independently assigned therapies to {len(key)} held-out test cases (one case per
disease group), using only the gene, condition and phenotype information and
without access to the rule-derived labels or model outputs. Inter-rater agreement
across all therapy decisions was Fleiss' kappa = {overall_fk:.2f}. Against the
clinician majority, the HPO-GAT predictions achieved a micro-F1 of {m_f1:.1f}%
(precision {m_p:.1f}%, recall {m_r:.1f}%; Cohen's kappa = {k_model:.2f}), compared
with a micro-F1 of {r_f1:.1f}% (kappa = {k_rules:.2f}) for the rule-derived labels.
Therapy-specific agreement is reported in Table [X].

Interpretation guide (Landis & Koch): <0.20 slight, 0.21-0.40 fair,
0.41-0.60 moderate, 0.61-0.80 substantial, >0.80 almost perfect.
"""
(VAL_DIR / "SECTION_4_5_DRAFT.txt").write_text(txt, encoding="utf-8")
print(res.round(2).to_string(index=False))
print(per_rater.round(2).to_string(index=False))
print(txt)
