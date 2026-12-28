# ============================================================
# 28_clinician_agreement.py
# Agreement of HPO-GAT predictions and rule-derived labels with
# independent clinician ratings (Google Form responses).
#
# Inputs (results/clinician_validation/):
#   form_responses_PRIVATE.csv   - responses CSV downloaded from the form
#   case_key_PRIVATE.csv         - Case_ID -> test_row
# Raters to include are listed in INCLUDE (row order of the CSV, 0-based);
# a response is included only if it was confirmed as an independent rating.
# Outputs: Table_clinician_overall.csv, Table_clinician_per_therapy.csv,
#          Table_clinician_per_rater.csv, SUMMARY.txt (no rater names)
# ============================================================
import ast, json, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

BASE = Path(os.environ.get("BIOCODE_DIR", r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"))
VAL = BASE / "results" / "clinician_validation"
PRED = BASE / "results" / "hpo_graph" / "hpo_gat_test_predictions.npy"
INCLUDE = [int(x) for x in os.environ.get("INCLUDE", "0,1,2").split(",")]
B = 2000; rng = np.random.default_rng(2026)
T = ["Auditory Rehabilitation", "Behavioral Therapy", "Cognitive Stimulation Therapy",
     "Daily Living Skills Training", "Neurological Rehabilitation", "Physiotherapy",
     "Sensory Integration Therapy", "Speech Therapy", "Visual Rehabilitation"]

def labels(v):
    try: o = json.loads(v)
    except Exception: o = ast.literal_eval(v)
    return [o] if isinstance(o, str) else list(o)

key = pd.read_csv(VAL / "case_key_PRIVATE.csv")
test = pd.read_csv(BASE / "processed_data" / "functional_scores" / "test_functional_scores.csv")
rows = key["test_row"].to_numpy()
rule = np.array([[int(t in labels(test.loc[r, "therapy_plan"])) for t in T] for r in rows])
model = np.load(PRED)[rows].astype(int)

resp = pd.read_csv(VAL / "form_responses_PRIVATE.csv").iloc[INCLUDE]
spec_col = [c for c in resp.columns if c.startswith("Specialty")][0]
exp_col = [c for c in resp.columns if c.startswith("Years")][0]
R = np.stack([np.array([[int(str(r[f"Case {c}: recommended therapies [{t}]"]).strip() == "Yes")
               for t in T] for c in key["Case_ID"]]) for _, r in resp.iterrows()])
n = R.shape[0]
maj = (R.sum(0) * 2 > n).astype(int)

def fleiss(X):  # raters x items, binary
    p = X.mean(0); Pi = (p**2 + (1 - p)**2 - 1 / n) * n / (n - 1); pb = X.mean(); Pe = pb**2 + (1 - pb)**2
    return (Pi.mean() - Pe) / (1 - Pe) if Pe < 1 else np.nan
def kap(a, b): return cohen_kappa_score(a, b) if len(np.unique(np.r_[a, b])) > 1 else np.nan
def m(G, X):
    g, x = G.ravel(), X.ravel()
    return dict(F1=100*f1_score(g, x), Precision=100*precision_score(g, x, zero_division=0),
                Recall=100*recall_score(g, x), Kappa=kap(g, x))

boot = {"HPO-GAT": [], "Rules": [], "diff": []}
for _ in range(B):
    i = rng.integers(0, len(rows), len(rows))
    a, b = m(maj[i], model[i]), m(maj[i], rule[i])
    boot["HPO-GAT"].append(a); boot["Rules"].append(b); boot["diff"].append(a["Kappa"] - b["Kappa"])
out = []
for name, X in [("HPO-GAT", model), ("Rules", rule), ("Recommend all", np.ones_like(maj))]:
    row = {"Method": name, **m(maj, X)}
    if name in boot:
        bd = pd.DataFrame(boot[name])
        for k in ("F1", "Kappa"):
            row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(bd[k], [2.5, 97.5])
    out.append(row)
overall = pd.DataFrame(out)
d = np.array(boot["diff"]); p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
per_t = pd.DataFrame([{"Therapy": t, "Majority_yes_rate": maj[:, j].mean(), "Fleiss_kappa": fleiss(R[:, :, j]),
                       "HPO_GAT_kappa": kap(maj[:, j], model[:, j]), "Rules_kappa": kap(maj[:, j], rule[:, j])}
                      for j, t in enumerate(T)])
per_r = pd.DataFrame([{"Rater": f"Clinician {i+1}", "Specialty": str(s).strip(), "Years": e,
                       "Yes_rate": R[i].mean(), "HPO_GAT_kappa": kap(R[i].ravel(), model.ravel()),
                       "HPO_GAT_precision": 100*precision_score(R[i].ravel(), model.ravel()),
                       "Rules_kappa": kap(R[i].ravel(), rule.ravel())}
                      for i, (s, e) in enumerate(zip(resp[spec_col], resp[exp_col]))])
for df, f in [(overall, "Table_clinician_overall.csv"), (per_t, "Table_clinician_per_therapy.csv"), (per_r, "Table_clinician_per_rater.csv")]:
    df.round(3).to_csv(VAL / f, index=False)
s = (f"{n} clinicians, {len(rows)} cases. Fleiss kappa overall {fleiss(R.reshape(n, -1)):.2f}. "
     f"Majority yes rate {maj.mean():.2f}; HPO-GAT {model.mean():.2f}; rules {rule.mean():.2f}.\n"
     f"{overall.round(2).to_string(index=False)}\nKappa difference HPO-GAT - rules: "
     f"{overall.Kappa[0]-overall.Kappa[1]:.2f}, two-sided bootstrap P = {p:.2f}\n\n"
     f"{per_t.round(2).to_string(index=False)}\n\n{per_r.round(2).to_string(index=False)}\n")
(VAL / "SUMMARY.txt").write_text(s); print(s)
