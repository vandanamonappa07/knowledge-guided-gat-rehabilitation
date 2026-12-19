# ============================================================
# 16_reviewer_experiments.py
#
# Runs the experiments the reviewers asked for, using the SAME
# leakage-controlled features, hybrid graph and ImprovedGAT as
# 09_improved_hybrid_gat.py (the model reported in the paper).
#
#   A. GAT repeated over several seeds (mean +/- SD)            [R2.5]
#   B. Baselines per therapy: all-positive, logistic regression,
#      k-NN, MLP on the same 771-D features                     [R2.4]
#   C. Identifier-only baseline (gene + condition names only)   [R4.2]
#   D. Fixed-graph feature ablation over seeds                  [R4.5, R2.6]
#   E. Disease-level cluster bootstrap 95% CIs and paired
#      comparisons GAT vs every baseline                        [R2.5]
#   F. Dataset statistics (unique conditions, genes, groups)    [R2.7]
#   G. Validation thresholds + test prediction counts           [R4.4]
#
# The test set is used ONLY for final evaluation.
# All results go to results/reviewer_experiments/
# A file PAPER_NUMBERS.txt lists the values for the paper's
# [VALUE] / [N] / [MEAN +/- SD] placeholders.
# ============================================================

from pathlib import Path
import os
import ast
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize

from torch_geometric.nn import GATConv


# ============================================================
# 1. SETTINGS  (edit here)
# ============================================================

BASE_DIR = Path(os.environ.get(
    "BIOCODE_DIR",
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
))

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]   # 10 runs; reduce if slow
ABLATION_SEEDS = SEEDS[:5]                 # 5 runs per ablation variant
N_BOOTSTRAP = 2000
KNN_K = 10

# H. Strict-masking leakage test (needs `transformers`, re-embeds text with
#    BioBERT; ~10-20 min on a GPU). Set False to skip.
RUN_STRICT_MASKING = True
STRICT_SEEDS = SEEDS[:5]
BIOBERT_MODEL = "dmis-lab/biobert-base-cased-v1.2"

# Words that the label rules (Table 2) use. In the strict test they are
# removed from the CONDITION NAME and the phenotype text, so the model cannot
# read the label off the disease name. Edit to match your label script exactly.
LABEL_KEYWORDS = [
    "deafness", "deaf", "hearing", "auditory", "cochlear",
    "autism", "autistic", "behavioral", "behavioural", "behavior", "behaviour",
    "intellectual", "cognitive", "learning", "developmental", "mental retardation",
    "delay", "disability", "executive",
    "sensory",
    "speech", "language", "verbal",
    "visual", "vision", "blindness", "blind",
    "daily living", "independence",
    "epileptic", "epilepsy", "encephalopathy", "seizures", "seizure",
    "neurodevelopmental", "neurological",
    "hypotonia", "motor", "gait", "mobility",
]

# Column that defines the disease groups used for the split.
# None = try the usual names automatically (see find_group_column).
GROUP_COL = os.environ.get("GROUP_COL") or None   # None = detect automatically

# Same settings as 09_improved_hybrid_gat.py
SEMANTIC_K = 10
MAX_GENE_NEIGHBORS = 5
MAX_CONDITION_NEIGHBORS = 5
BIO_WEIGHT = 0.85
FUNCTION_WEIGHT = 0.15
DROPOUT = 0.25
LEARNING_RATE = 0.0007
WEIGHT_DECAY = 5e-4
POS_WEIGHT_CAP = 10.0
MAX_EPOCHS = 250
PATIENCE = 35
VALIDATE_EVERY = 5
THRESHOLD_GRID = np.arange(0.05, 0.96, 0.02)

FEATURE_DIR = BASE_DIR / "processed_data" / "features"
SCORE_DIR = BASE_DIR / "processed_data" / "functional_scores"
OUT_DIR = BASE_DIR / "results" / "reviewer_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THERAPY_CLASSES = [
    "Auditory Rehabilitation",
    "Behavioral Therapy",
    "Cognitive Stimulation Therapy",
    "Daily Living Skills Training",
    "Neurological Rehabilitation",
    "Physiotherapy",
    "Sensory Integration Therapy",
    "Speech Therapy",
    "Visual Rehabilitation",
]
NUM_CLASSES = len(THERAPY_CLASSES)
CLASS_INDEX = {t: i for i, t in enumerate(THERAPY_CLASSES)}

# Seven categories with enough test cases (as in the paper)
EVAL_CLASSES = [
    "Cognitive Stimulation Therapy", "Physiotherapy",
    "Neurological Rehabilitation", "Behavioral Therapy",
    "Auditory Rehabilitation", "Speech Therapy",
    "Visual Rehabilitation",
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. DATA
# ============================================================

X_train = np.load(FEATURE_DIR / "train_features_771.npy").astype(np.float32)
X_val = np.load(FEATURE_DIR / "validation_features_771.npy").astype(np.float32)
X_test = np.load(FEATURE_DIR / "test_features_771.npy").astype(np.float32)

train_df = pd.read_csv(SCORE_DIR / "train_functional_scores.csv")
val_df = pd.read_csv(SCORE_DIR / "validation_functional_scores.csv")
test_df = pd.read_csv(SCORE_DIR / "test_functional_scores.csv")

assert len(train_df) == len(X_train)
assert len(val_df) == len(X_val)
assert len(test_df) == len(X_test)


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


def create_y(df):
    y = np.zeros((len(df), NUM_CLASSES), dtype=np.float32)
    for r, value in enumerate(df["therapy_plan"]):
        for label in parse_labels(value):
            label = str(label).strip()
            if label in CLASS_INDEX:
                y[r, CLASS_INDEX[label]] = 1.0
    return y


y_train, y_val, y_test = create_y(train_df), create_y(val_df), create_y(test_df)


def norm_text(v):
    return "" if pd.isna(v) else str(v).strip().lower()


def gene_set(v):
    return {g.strip() for g in norm_text(v).split(";") if g.strip()}


genes = {s: [gene_set(x) for x in d["gene"]]
         for s, d in [("train", train_df), ("val", val_df), ("test", test_df)]}
conds = {s: [norm_text(x) for x in d["condition"]]
         for s, d in [("train", train_df), ("val", val_df), ("test", test_df)]}


def find_group_column(df):
    if GROUP_COL:
        return GROUP_COL
    for c in ["disease_group", "group", "group_id", "disease_group_id",
              "omim_id", "OMIM", "omim", "condition"]:
        if c in df.columns:
            return c
    return "condition"


group_col = find_group_column(test_df)
test_groups = test_df[group_col].fillna("NA").astype(str).to_numpy()
print("Cluster column for bootstrap:", group_col)

# Each disease group counts once: weight every test record by 1 / group size
_gsize = pd.Series(test_groups).map(pd.Series(test_groups).value_counts()).to_numpy()
W_TEST = 1.0 / _gsize


# ============================================================
# 3. METRICS
# ============================================================

def tune_thresholds(y_true, prob):
    th = np.full(NUM_CLASSES, 0.5)
    for i in range(NUM_CLASSES):
        best = -1.0
        for t in THRESHOLD_GRID:
            s = f1_score(y_true[:, i], (prob[:, i] >= t).astype(int),
                         zero_division=0)
            if s > best:
                best, th[i] = s, t
    return th


def summarise(y_true, pred):
    row = {
        "Micro_P": precision_score(y_true, pred, average="micro", zero_division=0) * 100,
        "Micro_R": recall_score(y_true, pred, average="micro", zero_division=0) * 100,
        "Micro_F1": f1_score(y_true, pred, average="micro", zero_division=0) * 100,
        "Macro_F1_7": f1_score(
            y_true[:, [CLASS_INDEX[c] for c in EVAL_CLASSES]],
            pred[:, [CLASS_INDEX[c] for c in EVAL_CLASSES]],
            average="macro", zero_division=0) * 100,
    }
    if len(y_true) == len(W_TEST):          # R2.7: disease-weighted Micro-F1
        row["Micro_F1_disease_weighted"] = f1_score(
            y_true, pred, average="micro", sample_weight=W_TEST,
            zero_division=0) * 100
    for c in EVAL_CLASSES:
        i = CLASS_INDEX[c]
        row["F1_" + c] = f1_score(y_true[:, i], pred[:, i], zero_division=0) * 100
    return row


# ============================================================
# 4. HYBRID GRAPH  (identical to 09_improved_hybrid_gat.py)
# ============================================================

def graph_representation(X):
    bio = normalize(X[:, :768], norm="l2")
    if X.shape[1] == 768:
        return bio.astype(np.float32)
    func = normalize(X[:, 768:], norm="l2")
    return np.concatenate([bio * BIO_WEIGHT, func * FUNCTION_WEIGHT],
                          axis=1).astype(np.float32)


def lookup(lists, is_gene):
    table = {}
    for idx, item in enumerate(lists):
        keys = item if is_gene else ([item] if item else [])
        for k in keys:
            table.setdefault(k, []).append(idx)
    return table


gene_lookup = lookup(genes["train"], True)
cond_lookup = lookup(conds["train"], False)


def subset(cands, m):
    return sorted(set(cands))[:m]


def build_graphs(G_train, G_eval_list):
    """Train graph (bidirectional) + one evaluation graph per split
    (training -> evaluation edges only)."""
    n_train = len(G_train)
    knn = NearestNeighbors(n_neighbors=SEMANTIC_K + 1, metric="cosine",
                           algorithm="brute").fit(G_train)
    _, nb = knn.kneighbors(G_train)
    edges = set()
    for i in range(n_train):
        edges.add((i, i))
        cand = [int(j) for j in nb[i] if int(j) != i]
        g = [j for gg in genes["train"][i] for j in gene_lookup.get(gg, []) if j != i]
        c = [j for j in cond_lookup.get(conds["train"][i], []) if j != i] \
            if conds["train"][i] else []
        for j in cand + subset(g, MAX_GENE_NEIGHBORS) + subset(c, MAX_CONDITION_NEIGHBORS):
            edges.add((i, j))
            edges.add((j, i))
    train_edges = np.asarray(sorted(edges), dtype=np.int64).T

    eval_edges = []
    knn_eval = NearestNeighbors(n_neighbors=SEMANTIC_K, metric="cosine",
                                algorithm="brute").fit(G_train)
    for split, G_eval in G_eval_list:
        _, nb_e = knn_eval.kneighbors(G_eval)
        e = set(map(tuple, train_edges.T))
        for li in range(len(G_eval)):
            gi = n_train + li
            e.add((gi, gi))
            g = [j for gg in genes[split][li] for j in gene_lookup.get(gg, [])]
            c = cond_lookup.get(conds[split][li], []) if conds[split][li] else []
            for j in [int(j) for j in nb_e[li]] + subset(g, MAX_GENE_NEIGHBORS) \
                    + subset(c, MAX_CONDITION_NEIGHBORS):
                e.add((j, gi))
        eval_edges.append(np.asarray(sorted(e), dtype=np.int64).T)
    return train_edges, eval_edges


# ============================================================
# 5. IMPROVED GAT  (identical to 09_improved_hybrid_gat.py)
# ============================================================

class ImprovedGAT(nn.Module):
    def __init__(self, input_dim=771, num_classes=9):
        super().__init__()
        self.gat1 = GATConv(input_dim, 32, heads=4, concat=True,
                            dropout=DROPOUT, add_self_loops=False)
        self.norm1 = nn.LayerNorm(128)
        self.gat2 = GATConv(128, 32, heads=2, concat=True,
                            dropout=DROPOUT, add_self_loops=False)
        self.norm2 = nn.LayerNorm(64)
        self.residual2 = nn.Linear(128, 64)
        self.gat3 = GATConv(64, 64, heads=1, concat=False,
                            dropout=DROPOUT, add_self_loops=False)
        self.norm3 = nn.LayerNorm(64)
        self.classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(32, num_classes))

    def forward(self, x, edge_index):
        x1 = torch.nn.functional.elu(self.norm1(self.gat1(x, edge_index)))
        x2 = self.gat2(x1, edge_index) + self.residual2(x1)
        x2 = torch.nn.functional.elu(self.norm2(x2))
        x3 = self.gat3(x2, edge_index) + x2
        x3 = torch.nn.functional.elu(self.norm3(x3))
        return self.classifier(x3)


def t(a, dtype=torch.float32):
    return torch.tensor(a, dtype=dtype, device=device)


def run_gat(cols, train_edges, val_edges, test_edges, seed):
    """Train on train graph, select epoch + thresholds on validation,
    evaluate once on test. Returns test probabilities, thresholds, epoch."""
    set_seed(seed)
    xtr, xva, xte = X_train[:, cols], X_val[:, cols], X_test[:, cols]
    n_train = len(xtr)

    pos = y_train.sum(0)
    pw = np.clip((len(y_train) - pos) / np.maximum(pos, 1), 1.0, POS_WEIGHT_CAP)

    model = ImprovedGAT(input_dim=len(cols), num_classes=NUM_CLASSES).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=t(pw))
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)

    x_tr, y_tr = t(xtr), t(y_train)
    e_tr = t(train_edges, torch.long)
    x_va = t(np.concatenate([xtr, xva]))
    e_va = t(val_edges, torch.long)

    best, best_state, best_th, best_epoch, wait = -1.0, None, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        loss = crit(model(x_tr, e_tr), y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if epoch % VALIDATE_EVERY:
            continue
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(x_va, e_va)[n_train:]).cpu().numpy()
        th = tune_thresholds(y_val, p)
        f = f1_score(y_val, (p >= th).astype(int), average="micro", zero_division=0)
        if f > best:
            best, best_th, best_epoch, wait = f, th.copy(), epoch, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            wait += VALIDATE_EVERY
        if wait >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_te = torch.sigmoid(model(t(np.concatenate([xtr, xte])),
                                   t(test_edges, torch.long))[n_train:]).cpu().numpy()
    return p_te, best_th, best_epoch


# ============================================================
# 6. EXPERIMENT A: GAT OVER SEEDS
# ============================================================

ALL = list(range(771))
G = {s: graph_representation(X) for s, X in
     [("train", X_train), ("val", X_val), ("test", X_test)]}
train_edges, (val_edges, test_edges) = build_graphs(
    G["train"], [("val", G["val"]), ("test", G["test"])])
print("Edges train/val/test:", train_edges.shape[1], val_edges.shape[1],
      test_edges.shape[1])

seed_rows, gat_preds = [], {}
for seed in SEEDS:
    t0 = time.time()
    p, th, ep = run_gat(ALL, train_edges, val_edges, test_edges, seed)
    pred = (p >= th).astype(int)
    gat_preds[seed] = (p, th, pred)
    r = {"Seed": seed, "Best_epoch": ep, **summarise(y_test, pred)}
    seed_rows.append(r)
    print(f"GAT seed {seed}: Micro-F1 {r['Micro_F1']:.2f}  ({time.time()-t0:.0f}s)")

seed_df = pd.DataFrame(seed_rows)
seed_df.to_csv(OUT_DIR / "A_gat_seeds.csv", index=False)

# Representative run for bootstrap / thresholds: the median Micro-F1 seed
median_seed = seed_df.iloc[
    (seed_df["Micro_F1"] - seed_df["Micro_F1"].median()).abs().argsort()
].iloc[0]["Seed"]
gat_prob, gat_th, gat_pred = gat_preds[int(median_seed)]
np.save(OUT_DIR / "gat_test_probabilities.npy", gat_prob)
np.save(OUT_DIR / "gat_test_predictions.npy", gat_pred)
np.save(OUT_DIR / "gat_thresholds.npy", gat_th)


# ============================================================
# 7. EXPERIMENT B + C: BASELINES
# ============================================================

def fit_eval(name, make, Xtr, Xva, Xte):
    """One binary model per therapy. A therapy with a single class in the
    training data gets a constant probability equal to its training rate."""
    models = []
    for i in range(NUM_CLASSES):
        yi = y_train[:, i].astype(int)
        models.append(make().fit(Xtr, yi) if len(np.unique(yi)) == 2
                      else float(yi.mean()))

    def probs(X):
        n = X.shape[0]
        return np.column_stack([
            np.full(n, m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
            for m in models])

    th = tune_thresholds(y_val, probs(Xva))
    pred = (probs(Xte) >= th).astype(int)
    print(f"{name}: Micro-F1 "
          f"{f1_score(y_test, pred, average='micro', zero_division=0)*100:.2f}")
    return pred


baseline_preds = {}

# All-positive (prevalence) baseline: predict every therapy for every record
baseline_preds["All-positive"] = np.ones_like(y_test, dtype=int)

Xtr_n, Xva_n, Xte_n = X_train, X_val, X_test
baseline_preds["Logistic regression"] = fit_eval(
    "LR", lambda: LogisticRegression(max_iter=2000, class_weight="balanced",
                                     solver="liblinear", random_state=42),
    Xtr_n, Xva_n, Xte_n)
baseline_preds["k-NN"] = fit_eval(
    "kNN", lambda: KNeighborsClassifier(n_neighbors=KNN_K, metric="cosine",
                                        weights="distance"),
    Xtr_n, Xva_n, Xte_n)
baseline_preds["MLP"] = fit_eval(
    "MLP", lambda: MLPClassifier(hidden_layer_sizes=(128, 64), alpha=5e-4,
                                 max_iter=300, early_stopping=True,
                                 random_state=42),
    Xtr_n, Xva_n, Xte_n)


# C. Identifier-only: words of the gene and condition names, nothing else.
def id_text(df):
    return (df["gene"].fillna("").astype(str) + " " +
            df["condition"].fillna("").astype(str)).str.lower()


tfidf = TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2),
                        min_df=2, sublinear_tf=True)
I_tr = tfidf.fit_transform(id_text(train_df))
I_va, I_te = tfidf.transform(id_text(val_df)), tfidf.transform(id_text(test_df))
baseline_preds["Identifiers only"] = fit_eval(
    "ID-only", lambda: LogisticRegression(max_iter=2000, class_weight="balanced",
                                          solver="liblinear", random_state=42),
    I_tr, I_va, I_te)

model_rows = [{"Model": "GAT (median seed)", **summarise(y_test, gat_pred)}]
model_rows += [{"Model": k, **summarise(y_test, v)} for k, v in baseline_preds.items()]
models_df = pd.DataFrame(model_rows)
models_df.to_csv(OUT_DIR / "B_C_baselines_vs_gat.csv", index=False)


# ============================================================
# 8. EXPERIMENT E: DISEASE-LEVEL CLUSTER BOOTSTRAP
# ============================================================

rng = np.random.default_rng(2026)
unique_groups = np.unique(test_groups)
group_rows = {g: np.where(test_groups == g)[0] for g in unique_groups}


def micro_f1(y, p):
    tp = (y * p).sum()
    fp = ((1 - y) * p).sum()
    fn = (y * (1 - p)).sum()
    return 0.0 if tp == 0 else 200 * tp / (2 * tp + fp + fn)


boot_idx = []
for _ in range(N_BOOTSTRAP):
    chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
    boot_idx.append(np.concatenate([group_rows[g] for g in chosen]))

gat_boot = np.array([micro_f1(y_test[i], gat_pred[i]) for i in boot_idx])
boot_rows = [{"Model": "GAT", "Micro_F1": micro_f1(y_test, gat_pred),
              "CI_low": np.percentile(gat_boot, 2.5),
              "CI_high": np.percentile(gat_boot, 97.5)}]
for name, pred in baseline_preds.items():
    b = np.array([micro_f1(y_test[i], pred[i]) for i in boot_idx])
    diff = gat_boot - b
    boot_rows.append({
        "Model": name, "Micro_F1": micro_f1(y_test, pred),
        "CI_low": np.percentile(b, 2.5), "CI_high": np.percentile(b, 97.5),
        "GAT_minus_model": micro_f1(y_test, gat_pred) - micro_f1(y_test, pred),
        "Diff_CI_low": np.percentile(diff, 2.5),
        "Diff_CI_high": np.percentile(diff, 97.5),
        # two-sided bootstrap p-value for "no difference"
        "p_value": min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())),
    })
boot_df = pd.DataFrame(boot_rows)
boot_df.to_csv(OUT_DIR / "E_cluster_bootstrap.csv", index=False)


# ============================================================
# 9. EXPERIMENT D: FIXED-GRAPH FEATURE ABLATION
#
# The graph is built ONCE (from BioBERT only) and kept fixed.
# Only the node features change between variants.
# ============================================================

GB = {s: graph_representation(X[:, :768]) for s, X in
      [("train", X_train), ("val", X_val), ("test", X_test)]}
fixed_train, (fixed_val, fixed_test) = build_graphs(
    GB["train"], [("val", GB["val"]), ("test", GB["test"])])

VARIANTS = {
    "BioBERT only": list(range(768)),
    "BioBERT + Memory": list(range(769)),
    "BioBERT + Memory + Balance": list(range(770)),
    "BioBERT + Memory + Balance + Reaction": list(range(771)),
}
abl_rows = []
for vname, cols in VARIANTS.items():
    for seed in ABLATION_SEEDS:
        p, th, ep = run_gat(cols, fixed_train, fixed_val, fixed_test, seed)
        pred = (p >= th).astype(int)
        abl_rows.append({"Variant": vname, "Seed": seed,
                         "Hamming_loss": float((pred != y_test).mean()),
                         **summarise(y_test, pred)})
        print(f"Ablation {vname} seed {seed}: "
              f"Micro-F1 {abl_rows[-1]['Micro_F1']:.2f}")
abl_df = pd.DataFrame(abl_rows)
abl_df.to_csv(OUT_DIR / "D_fixed_graph_ablation_runs.csv", index=False)
abl_summary = abl_df.groupby("Variant", sort=False).agg(
    Micro_F1_mean=("Micro_F1", "mean"), Micro_F1_sd=("Micro_F1", "std"),
    Hamming_mean=("Hamming_loss", "mean"), Hamming_sd=("Hamming_loss", "std"))
abl_summary.to_csv(OUT_DIR / "D_fixed_graph_ablation_summary.csv")

# Paired comparison (same seeds): full model vs BioBERT only
a = abl_df[abl_df.Variant == "BioBERT only"].set_index("Seed")["Micro_F1"]
b = abl_df[abl_df.Variant == "BioBERT + Memory + Balance + Reaction"] \
    .set_index("Seed")["Micro_F1"]
paired_diff = (b - a).dropna()
try:
    from scipy.stats import wilcoxon
    paired_p = wilcoxon(paired_diff).pvalue if len(paired_diff) >= 5 else np.nan
except Exception:
    paired_p = np.nan


# ============================================================
# 10. EXPERIMENT F: DATASET STATISTICS
# ============================================================

all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
stats = {
    "records": len(all_df),
    "unique_conditions": all_df["condition"].map(norm_text).nunique(),
    "unique_genes": len(set().union(*[gene_set(x) for x in all_df["gene"]])),
    "unique_phenotype_profiles": all_df["masked_phenotype_text"].fillna("").nunique()
    if "masked_phenotype_text" in all_df else np.nan,
    "unique_label_sets": all_df["therapy_plan"].astype(str).nunique(),
    "group_column": group_col,
    "disease_groups": all_df[group_col].nunique(),
}
for c in ["omim_id", "OMIM", "omim", "mim_number"]:
    if c in all_df.columns:
        stats["unique_omim_ids"] = all_df[c].nunique()
per_group = all_df.groupby(group_col).size()
stats.update({"records_per_group_median": float(per_group.median()),
              "records_per_group_iqr": f"{per_group.quantile(.25):.0f}-{per_group.quantile(.75):.0f}",
              "records_per_group_max": int(per_group.max())})
# overlap of genes between train and test (relevant for shared-gene edges)
test_gene_set = set().union(*genes["test"])
train_gene_set = set().union(*genes["train"])
stats["test_genes_also_in_train_pct"] = round(
    100 * len(test_gene_set & train_gene_set) / max(len(test_gene_set), 1), 1)
stats["test_conditions_also_in_train_pct"] = round(
    100 * len(set(conds["test"]) & set(conds["train"])) /
    max(len(set(conds["test"])), 1), 1)
pd.Series(stats).to_csv(OUT_DIR / "F_dataset_statistics.csv", header=["value"])
per_group.sort_values(ascending=False).to_csv(OUT_DIR / "F_records_per_group.csv",
                                              header=["records"])


# ============================================================
# 11. EXPERIMENT G: THRESHOLDS AND PREDICTION COUNTS
# ============================================================

g_rows = []
for c in THERAPY_CLASSES:
    i = CLASS_INDEX[c]
    g_rows.append({"Therapy": c, "Threshold": round(float(gat_th[i]), 2),
                   "Test_positives": int(y_test[:, i].sum()),
                   "Positive_predictions": int(gat_pred[:, i].sum()),
                   "True_positives": int((gat_pred[:, i] * y_test[:, i]).sum())})
pd.DataFrame(g_rows).to_csv(OUT_DIR / "G_thresholds_prediction_counts.csv",
                            index=False)



# ============================================================
# 11a. EXPERIMENT I (R2.3): "NOT DOCUMENTED" INSTEAD OF SCORE 100
#
# Eq. (1) gives 100 when no impairment term is found, which treats
# "not documented" as "normal". Here each domain is represented by
# (i) a flag: impairment documented yes/no, and (ii) the score only when
# documented (0 otherwise, standardized on documented training cases).
# ============================================================

COUNT_COLS = ["memory_impairment_count", "balance_impairment_count",
              "reaction_impairment_count"]
missing_rows = []
if all(c in train_df.columns for c in COUNT_COLS):
    def alt_block(df, ref):
        flags = (df[COUNT_COLS].to_numpy(float) > 0).astype(np.float32)
        vals = np.zeros_like(flags)
        for k, c in enumerate(COUNT_COLS):
            mu, sd = ref[k]
            v = df[c].to_numpy(float)
            vals[:, k] = np.where(v > 0, (v - mu) / sd, 0.0)
        return np.hstack([flags, vals]).astype(np.float32)

    ref = []
    for c in COUNT_COLS:
        pos = train_df.loc[train_df[c] > 0, c].to_numpy(float)
        ref.append((pos.mean() if len(pos) else 0.0,
                    pos.std() if len(pos) > 1 and pos.std() > 0 else 1.0))
    XM = {"train": np.hstack([X_train[:, :768], alt_block(train_df, ref)]),
          "val": np.hstack([X_val[:, :768], alt_block(val_df, ref)]),
          "test": np.hstack([X_test[:, :768], alt_block(test_df, ref)])}
    GM = {k: graph_representation(v) for k, v in XM.items()}
    m_tr, (m_va, m_te) = build_graphs(GM["train"], [("val", GM["val"]),
                                                    ("test", GM["test"])])
    saved = (X_train, X_val, X_test)
    X_train, X_val, X_test = XM["train"], XM["val"], XM["test"]
    cols_m = list(range(XM["train"].shape[1]))
    for seed in ABLATION_SEEDS:
        p, th, ep = run_gat(cols_m, m_tr, m_va, m_te, seed)
        missing_rows.append({"Seed": seed,
                             **summarise(y_test, (p >= th).astype(int))})
        print(f"Not-documented features seed {seed}: "
              f"Micro-F1 {missing_rows[-1]['Micro_F1']:.2f}")
    X_train, X_val, X_test = saved
    pd.DataFrame(missing_rows).to_csv(OUT_DIR / "I_not_documented_features.csv",
                                      index=False)
    documented_pct = {c: round(100 * float((all_df[c] > 0).mean()), 1)
                      for c in COUNT_COLS if c in all_df}
else:
    documented_pct = {}
    print("Count columns missing; experiment I skipped.")

# Per-disease performance of the GAT (R2.7)
per_dis = []
for g, idx in group_rows.items():
    yt, yp = y_test[idx], gat_pred[idx]
    per_dis.append({"Disease_group": g, "Records": len(idx),
                    "Micro_F1": micro_f1(yt, yp)})
per_dis = pd.DataFrame(per_dis)
per_dis.to_csv(OUT_DIR / "F_per_disease_gat.csv", index=False)

# ============================================================
# 11b. EXPERIMENT H: STRICT MASKING (condition names masked too)
#
# Current masking removes only the exact phenotype terms that created
# the labels; gene and condition names stay in the text. Condition names
# can contain the same words the label rules use (e.g. "autism",
# "deafness"). Here those words are removed from the condition name and
# the remaining phenotype text, BioBERT is re-run, and the GAT is retrained.
# A small drop vs. the current masking = little leakage through names.
# ============================================================

import re as _re

_kw = sorted(LABEL_KEYWORDS, key=len, reverse=True)
_kw_re = _re.compile(r"\b(" + "|".join(_re.escape(k) for k in _kw) + r")\b",
                     flags=_re.IGNORECASE)


def strict_mask(text):
    text = "" if pd.isna(text) else str(text)
    return _re.sub(r"\s+", " ", _kw_re.sub(" ", text)).strip(" ;,-")


def strict_text(df):
    phen_col = "masked_phenotype_text" if "masked_phenotype_text" in df else None
    parts = []
    for _, r in df.iterrows():
        p = [str(r["gene"]).strip() if pd.notna(r["gene"]) else "",
             strict_mask(r["condition"]),
             strict_mask(r[phen_col]) if phen_col else ""]
        parts.append(" ".join(x for x in p if x))
    return parts


def biobert_embed(texts, cache_file):
    if cache_file.exists():
        return np.load(cache_file)
    if os.environ.get("STRICT_EMBED_TEST"):          # offline test only
        from sklearn.feature_extraction.text import HashingVectorizer
        e = HashingVectorizer(n_features=768, alternate_sign=False).transform(texts)
        e = e.toarray().astype(np.float32)
    else:
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained(BIOBERT_MODEL)
        bert = AutoModel.from_pretrained(BIOBERT_MODEL).to(device).eval()
        out = []
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                out.append(bert(**enc).last_hidden_state[:, 0, :]
                           .float().cpu().numpy())
        e = np.vstack(out).astype(np.float32)
    np.save(cache_file, e)
    return e


strict_rows, strict_info = [], {}
if RUN_STRICT_MASKING:
    try:
        changed = np.mean([strict_mask(c) != str(c).strip()
                           for c in all_df["condition"].fillna("")]) * 100
        strict_info["conditions_changed_pct"] = round(float(changed), 1)
        E = {s: biobert_embed(strict_text(d), OUT_DIR / f"H_strict_{s}_embeddings.npy")
             for s, d in [("train", train_df), ("val", val_df), ("test", test_df)]}
        # same three scaled functional scores as the main features
        XS = {"train": np.hstack([E["train"], X_train[:, 768:]]),
              "val": np.hstack([E["val"], X_val[:, 768:]]),
              "test": np.hstack([E["test"], X_test[:, 768:]])}
        GS = {k: graph_representation(v) for k, v in XS.items()}
        s_tr, (s_va, s_te) = build_graphs(GS["train"], [("val", GS["val"]),
                                                        ("test", GS["test"])])
        saved = (X_train, X_val, X_test)
        X_train, X_val, X_test = XS["train"], XS["val"], XS["test"]
        for seed in STRICT_SEEDS:
            p, th, ep = run_gat(ALL, s_tr, s_va, s_te, seed)
            strict_rows.append({"Seed": seed,
                                **summarise(y_test, (p >= th).astype(int))})
            print(f"Strict masking seed {seed}: "
                  f"Micro-F1 {strict_rows[-1]['Micro_F1']:.2f}")
        X_train, X_val, X_test = saved
        pd.DataFrame(strict_rows).to_csv(OUT_DIR / "H_strict_masking.csv",
                                         index=False)
    except Exception as exc:                       # never lose the other results
        print("Strict-masking experiment skipped:", exc)
        strict_info["skipped"] = str(exc)

# ============================================================
# 12. NUMBERS FOR THE PAPER
# ============================================================

def ms(s):
    return f"{s.mean():.2f} ± {s.std(ddof=1):.2f}"


gb = boot_df.iloc[0]
gd = {r["Therapy"]: r for r in g_rows}
lines = [
    "NUMBERS FOR THE PAPER PLACEHOLDERS",
    "=" * 60,
    "",
    "Section 3.3",
    f"  K = {SEMANTIC_K}",
    "",
    "Section 4.1 (dataset)",
    *[f"  {k}: {v}" for k, v in stats.items()],
    "",
    "Section 4.1 (seeds and CI)",
    f"  Seeds: {len(SEEDS)}",
    f"  GAT Micro-F1 mean ± SD: {ms(seed_df['Micro_F1'])}%",
    f"  95% CI (cluster bootstrap, median seed {int(median_seed)}): "
    f"{gb.CI_low:.2f}–{gb.CI_high:.2f}%",
    "",
    "Section 4.2 (rare therapies)",
    *[f"  {c}: threshold {gd[c]['Threshold']}, "
      f"{gd[c]['Positive_predictions']} positive predictions, "
      f"{gd[c]['True_positives']}/{gd[c]['Test_positives']} correct"
      for c in ["Sensory Integration Therapy", "Daily Living Skills Training",
                "Visual Rehabilitation"]],
    "",
    "Section 4.3 / Table 4 (F1 per therapy)",
    models_df[["Model", "Micro_F1"] + ["F1_" + c for c in EVAL_CLASSES]]
    .round(2).to_string(index=False),
    "",
    "  Paired cluster-bootstrap comparison (GAT minus model, Micro-F1):",
    boot_df.iloc[1:][["Model", "GAT_minus_model", "Diff_CI_low",
                      "Diff_CI_high", "p_value"]].round(3).to_string(index=False),
    "",
    "Section 4.4 (fixed-graph ablation)",
    f"  Seeds: {len(ABLATION_SEEDS)}",
    abl_summary.round(3).to_string(),
    f"  Full minus BioBERT-only Micro-F1: {paired_diff.mean():.2f} "
    f"(Wilcoxon p = {paired_p:.3f})",
    "",
    "Disease-level results (R2.7)",
    f"  GAT disease-weighted Micro-F1 (each disease counts once): "
    f"{summarise(y_test, gat_pred)['Micro_F1_disease_weighted']:.2f}%",
    f"  Per-disease Micro-F1: median {per_dis.Micro_F1.median():.1f}%, "
    f"IQR {per_dis.Micro_F1.quantile(.25):.1f}–{per_dis.Micro_F1.quantile(.75):.1f}% "
    f"over {len(per_dis)} test disease groups",
    "",
    "'Not documented' instead of score 100 (R2.3)",
    f"  Records with any documented impairment: {documented_pct}",
    (f"  GAT Micro-F1 mean ± SD: {ms(pd.DataFrame(missing_rows)['Micro_F1'])}% "
     f"vs original scores {ms(seed_df['Micro_F1'])}%") if missing_rows else "  not run",
    "",
    "Strict masking (condition names masked too)",
    *([f"  Condition names changed by masking: {strict_info.get('conditions_changed_pct')}%",
       f"  GAT Micro-F1 mean ± SD: {ms(pd.DataFrame(strict_rows)['Micro_F1'])}% "
       f"vs current masking {ms(seed_df['Micro_F1'])}%"]
      if strict_rows else [f"  not run: {strict_info.get('skipped', 'disabled')}"]),
    "",
    "NOTE: GAT results differ slightly from the single-seed 67.61% reported",
    "in the paper because they are now averaged over seeds. Report the mean ± SD.",
]
(OUT_DIR / "PAPER_NUMBERS.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print("\nAll results saved in:", OUT_DIR)
