# ============================================================
# 27_calibration.py
#
# Calibration of the HPO-GAT probabilities on the test set:
# does a predicted probability of 0.8 mean that the therapy is
# assigned in about 80% of such records?
#
# - Brier score and expected calibration error (ECE, 10 equal-width bins),
#   per therapy and pooled over the seven evaluated therapies
# - reliability diagram (Supplementary Figure S7)
# - Platt scaling per therapy, cross-fitted over two halves of the
#   test DISEASE GROUPS (fit on one half, evaluate on the other, swap),
#   so no record is calibrated with a model fitted on itself
#
# Inputs: results/hpo_graph/hpo_gat_test_probabilities.npy (24_explanations.py)
# ============================================================

from pathlib import Path
import os, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(os.environ.get("BIOCODE_DIR", r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"))
OUT = BASE_DIR / "results" / "calibration"; OUT.mkdir(parents=True, exist_ok=True)
T = ["Auditory Rehabilitation", "Behavioral Therapy", "Cognitive Stimulation Therapy", "Daily Living Skills Training",
     "Neurological Rehabilitation", "Physiotherapy", "Sensory Integration Therapy", "Speech Therapy", "Visual Rehabilitation"]
EVAL = [k for k, t in enumerate(T) if t not in ("Daily Living Skills Training", "Sensory Integration Therapy")]

test = pd.read_csv(BASE_DIR / "processed_data" / "functional_scores" / "test_functional_scores.csv", dtype={"group_id": str})
Y = np.array([[int(t in set(json.loads(p))) for t in T] for p in test["therapy_plan"]])
P = np.load(BASE_DIR / "results" / "hpo_graph" / "hpo_gat_test_probabilities.npy").astype(float)
G = test["group_id"].astype(str).to_numpy()
assert P.shape == Y.shape


def ece(y, p, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def brier(y, p):
    return float(np.mean((p - y) ** 2))


# Platt scaling, cross-fitted over two halves of the disease groups
rng = np.random.default_rng(2026)
ug = np.unique(G); rng.shuffle(ug)
half = set(ug[: len(ug) // 2]); fold = np.array([0 if g in half else 1 for g in G])
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
Pc = P.copy()
for k in EVAL:
    for f in (0, 1):
        fit, app = fold != f, fold == f
        lr = LogisticRegression(C=1e6).fit(logit(P[fit, k]).reshape(-1, 1), Y[fit, k])
        Pc[app, k] = lr.predict_proba(logit(P[app, k]).reshape(-1, 1))[:, 1]

rows = []
for k in EVAL:
    y, p, pc = Y[:, k], P[:, k], Pc[:, k]
    rows.append({"therapy": T[k], "observed_rate": y.mean(), "mean_predicted": p.mean(),
                 "brier": brier(y, p), "ece": ece(y, p), "auc": roc_auc_score(y, p),
                 "mean_predicted_platt": pc.mean(), "brier_platt": brier(y, pc), "ece_platt": ece(y, pc), "auc_platt": roc_auc_score(y, pc)})
yy, pp, ppc = Y[:, EVAL].ravel(), P[:, EVAL].ravel(), Pc[:, EVAL].ravel()
rows.append({"therapy": "All seven (pooled)", "observed_rate": yy.mean(), "mean_predicted": pp.mean(),
             "brier": brier(yy, pp), "ece": ece(yy, pp), "auc": roc_auc_score(yy, pp),
             "mean_predicted_platt": ppc.mean(), "brier_platt": brier(yy, ppc), "ece_platt": ece(yy, ppc), "auc_platt": roc_auc_score(yy, ppc)})
R = pd.DataFrame(rows)
R.round(4).to_csv(OUT / "Table_calibration.csv", index=False)

# reliability diagram (pooled over the seven therapies)
edges = np.linspace(0, 1, 11)
fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=200)
ax.plot([0, 1], [0, 1], ls="--", c="#888888", lw=1, label="Perfect calibration")
for prob, lab, col, mk in ((pp, "HPO-GAT", "#1f5f99", "o"), (ppc, "After Platt scaling", "#c25b19", "s")):
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & ((prob < hi) if hi < 1 else (prob <= hi))
        if m.sum() >= 10:
            xs.append(prob[m].mean()); ys.append(yy[m].mean()); ns.append(m.sum())
    ax.plot(xs, ys, marker=mk, c=col, lw=1.5, ms=4, label=f"{lab} (ECE {ece(yy, prob):.3f})")
ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency of the therapy label")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=7, loc="upper left", frameon=False)
ax.set_title("Calibration on the test set (seven therapies)", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "Figure_S7_reliability.png"); plt.close(fig)

(OUT / "SUMMARY.txt").write_text(R.round(3).to_string(index=False))
print(R.round(3).to_string(index=False))
