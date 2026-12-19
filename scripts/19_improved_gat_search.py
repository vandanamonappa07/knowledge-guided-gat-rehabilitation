# ============================================================
# 19_improved_gat_search.py
#
# Validation-selected improvement of the GAT.
#   Step 1: every configuration is trained with one seed and scored on
#           VALIDATION only. The test set is not touched.
#   Step 2: the configuration with the best validation Micro-F1 is trained
#           with 5 seeds and evaluated once on the test set.
#   Fair baseline: an MLP on the same new features.
# All configurations are reported (no hidden selection).
# ============================================================

from pathlib import Path
import ast, json, os, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize
from torch_geometric.nn import GATConv

BASE_DIR = Path(os.environ.get("BIOCODE_DIR",
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"))
FEATURE_DIR = BASE_DIR / "processed_data" / "features"
SCORE_DIR = BASE_DIR / "processed_data" / "functional_scores"
OUT = BASE_DIR / "results" / "improved_gat_search"; OUT.mkdir(parents=True, exist_ok=True)
FINAL_SEEDS = [42, 1, 2, 3, 4]
SVD_DIM = 256
SEMANTIC_K, MAXG, MAXC = 10, 5, 5
DROPOUT, LR, WD, CAP, EPOCHS, PATIENCE, EVERY = 0.25, 7e-4, 5e-4, 10.0, 250, 35, 5
GRID = np.arange(0.05, 0.96, 0.02)
T = ["Auditory Rehabilitation", "Behavioral Therapy", "Cognitive Stimulation Therapy",
     "Daily Living Skills Training", "Neurological Rehabilitation", "Physiotherapy",
     "Sensory Integration Therapy", "Speech Therapy", "Visual Rehabilitation"]
EVAL = ["Cognitive Stimulation Therapy", "Physiotherapy", "Neurological Rehabilitation",
        "Behavioral Therapy", "Auditory Rehabilitation", "Speech Therapy", "Visual Rehabilitation"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def P(v):
    if pd.isna(v): return []
    try: o = json.loads(v)
    except Exception: o = ast.literal_eval(v)
    return [o] if isinstance(o, str) else list(o)


D = {s: pd.read_csv(SCORE_DIR / f"{s}_functional_scores.csv") for s in ["train", "validation", "test"]}
XB = {s: np.load(FEATURE_DIR / f"{s}_features_771.npy").astype(np.float32) for s in D}
Y = {s: np.array([[int(t in P(v)) for t in T] for v in d.therapy_plan], dtype=np.float32) for s, d in D.items()}

# ---------- word features (same input text the model already uses)
def text(d):
    return (d.gene.fillna("") + " " + d.condition.fillna("") + " " +
            d.masked_phenotype_text.fillna("")).str.lower()
vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
TF = {"train": vec.fit_transform(text(D["train"]))}
TF["validation"] = vec.transform(text(D["validation"])); TF["test"] = vec.transform(text(D["test"]))
svd = TruncatedSVD(SVD_DIM, random_state=0).fit(TF["train"])
SV = {s: normalize(svd.transform(m)).astype(np.float32) * np.sqrt(SVD_DIM) for s, m in TF.items()}
SC = {s: XB[s][:, 768:] for s in D}                    # scaled functional scores

FEATS = {
    "BioBERT+scores (original)": {s: XB[s] for s in D},
    "TFIDF-SVD+scores": {s: np.hstack([SV[s], SC[s]]) for s in D},
    "TFIDF-SVD+BioBERT+scores": {s: np.hstack([SV[s], XB[s][:, :768], SC[s]]) for s in D},
}

# ---------- graphs
def nt(v): return "" if pd.isna(v) else str(v).strip().lower()
genes = {s: [{g.strip() for g in nt(v).split(";") if g.strip()} for v in d.gene] for s, d in D.items()}
conds = {s: [nt(v) for v in d.condition] for s, d in D.items()}
glk, clk = {}, {}
for i, gs in enumerate(genes["train"]):
    for g in gs: glk.setdefault(g, []).append(i)
for i, c in enumerate(conds["train"]):
    if c: clk.setdefault(c, []).append(i)
sub = lambda c, m: sorted(set(c))[:m]


def build(G):
    n = G["train"].shape[0]
    nb = NearestNeighbors(n_neighbors=SEMANTIC_K + 1, metric="cosine", algorithm="brute").fit(G["train"])
    _, tr = nb.kneighbors(G["train"])
    E = set()
    for i in range(n):
        E.add((i, i))
        g = [j for x in genes["train"][i] for j in glk.get(x, []) if j != i]
        c = [j for j in clk.get(conds["train"][i], []) if j != i] if conds["train"][i] else []
        for j in [int(j) for j in tr[i] if int(j) != i] + sub(g, MAXG) + sub(c, MAXC):
            E.add((i, j)); E.add((j, i))
    te = np.asarray(sorted(E)).T
    nb2 = NearestNeighbors(n_neighbors=SEMANTIC_K, metric="cosine", algorithm="brute").fit(G["train"])
    out = {"train": te}
    for s in ["validation", "test"]:
        _, ev = nb2.kneighbors(G[s]); e = set(map(tuple, te.T))
        for li in range(G[s].shape[0]):
            gi = n + li; e.add((gi, gi))
            g = [j for x in genes[s][li] for j in glk.get(x, [])]
            c = clk.get(conds[s][li], []) if conds[s][li] else []
            for j in [int(j) for j in ev[li]] + sub(g, MAXG) + sub(c, MAXC): e.add((j, gi))
        out[s] = np.asarray(sorted(e)).T
    return out


def bio_graph():
    def rep(X):
        return np.hstack([normalize(X[:, :768]) * 0.85, normalize(X[:, 768:]) * 0.15])
    return build({s: rep(XB[s]) for s in D})


GRAPHS = {"BioBERT graph (original)": bio_graph(), "TF-IDF graph": build(TF)}

# ---------- models
class GAT(nn.Module):
    def __init__(s, d, skip):
        super().__init__(); s.skip = skip
        s.g1 = GATConv(d, 32, heads=4, dropout=DROPOUT, add_self_loops=False); s.n1 = nn.LayerNorm(128)
        s.g2 = GATConv(128, 32, heads=2, dropout=DROPOUT, add_self_loops=False); s.n2 = nn.LayerNorm(64)
        s.r2 = nn.Linear(128, 64)
        s.g3 = GATConv(64, 64, heads=1, concat=False, dropout=DROPOUT, add_self_loops=False); s.n3 = nn.LayerNorm(64)
        if skip:   # the node's own features, so neighbours can only add information
            s.sk = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                                 nn.Linear(128, 64), nn.LayerNorm(64))
        s.cl = nn.Sequential(nn.Linear(128 if skip else 64, 32), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(32, 9))

    def forward(s, x, e):
        a = nn.functional.elu
        h1 = a(s.n1(s.g1(x, e))); h2 = a(s.n2(s.g2(h1, e) + s.r2(h1))); h3 = a(s.n3(s.g3(h2, e) + h2))
        if s.skip: h3 = torch.cat([h3, a(s.sk(x))], 1)
        return s.cl(h3)


def tune(y, p):
    return np.array([GRID[np.argmax([f1_score(y[:, j], (p[:, j] >= g).astype(int), zero_division=0)
                                     for g in GRID])] for j in range(9)])


def run(feat, graph, skip, seed, split):
    seed_all(seed); X = FEATS[feat]; G = GRAPHS[graph]; n = len(X["train"])
    t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=dev)
    pos = Y["train"].sum(0); pw = np.clip((n - pos) / np.maximum(pos, 1), 1, CAP)
    m = GAT(X["train"].shape[1], skip).to(dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=t(pw)); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    xtr, ytr, etr = t(X["train"]), t(Y["train"]), t(G["train"], torch.long)
    xva, eva = t(np.vstack([X["train"], X["validation"]])), t(G["validation"], torch.long)
    best, st, th, wait = -1, None, None, 0
    for ep in range(1, EPOCHS + 1):
        m.train(); opt.zero_grad(); l = crit(m(xtr, etr), ytr); l.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if ep % EVERY: continue
        m.eval()
        with torch.no_grad(): p = torch.sigmoid(m(xva, eva)[n:]).cpu().numpy()
        tt = tune(Y["validation"], p); f = f1_score(Y["validation"], (p >= tt).astype(int), average="micro", zero_division=0)
        if f > best: best, th, wait = f, tt, 0; st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else: wait += EVERY
        if wait >= PATIENCE: break
    if split == "validation": return best * 100, None
    m.load_state_dict(st); m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(t(np.vstack([X["train"], X["test"]])), t(G["test"], torch.long))[n:]).cpu().numpy()
    return best * 100, (p >= th).astype(int)


def per(pred):
    r = {"Micro_F1": f1_score(Y["test"], pred, average="micro", zero_division=0) * 100}
    for c in EVAL:
        j = T.index(c); r["F1_" + c] = f1_score(Y["test"][:, j], pred[:, j], zero_division=0) * 100
    return r


# ---------- step 1: validation-only search
CONFIGS = [
    ("BioBERT+scores (original)", "BioBERT graph (original)", False),   # current paper model
    ("BioBERT+scores (original)", "BioBERT graph (original)", True),
    ("TFIDF-SVD+scores", "TF-IDF graph", False),
    ("TFIDF-SVD+scores", "TF-IDF graph", True),
    ("TFIDF-SVD+BioBERT+scores", "TF-IDF graph", True),
    ("TFIDF-SVD+scores", "BioBERT graph (original)", True),
]
rows = []
for f, g, s in CONFIGS:
    t0 = time.time(); v, _ = run(f, g, s, 42, "validation")
    rows.append({"Features": f, "Graph": g, "Skip": s, "Validation_Micro_F1": round(v, 2)})
    print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
search = pd.DataFrame(rows); search.to_csv(OUT / "step1_validation_search.csv", index=False)
bf, bg, bs = search.sort_values("Validation_Micro_F1", ascending=False).iloc[0][["Features", "Graph", "Skip"]]
print("\nSelected on validation:", bf, "|", bg, "| skip =", bs, flush=True)

# ---------- step 2: selected configuration, 5 seeds, test once
final = []
for sd in FINAL_SEEDS:
    v, pred = run(bf, bg, bool(bs), sd, "test")
    final.append({"Seed": sd, "Validation_Micro_F1": v, **per(pred)}); print(final[-1]["Micro_F1"], flush=True)
    np.save(OUT / f"selected_test_pred_seed{sd}.npy", pred)
final = pd.DataFrame(final); final.to_csv(OUT / "step2_selected_test_seeds.csv", index=False)

# ---------- fair baseline: MLP on the same features (5 seeds)
mlp = []
for sd in FINAL_SEEDS:
    pv, pt = np.zeros(Y["validation"].shape), np.zeros(Y["test"].shape)
    Xf = FEATS[bf]
    for j in range(9):
        y = Y["train"][:, j].astype(int)
        if y.min() == y.max(): pv[:, j] = pt[:, j] = y.mean(); continue
        c = MLPClassifier((128, 64), alpha=5e-4, max_iter=300, early_stopping=True, random_state=sd).fit(Xf["train"], y)
        pv[:, j] = c.predict_proba(Xf["validation"])[:, 1]; pt[:, j] = c.predict_proba(Xf["test"])[:, 1]
    mlp.append({"Seed": sd, **per((pt >= tune(Y["validation"], pv)).astype(int))})
mlp = pd.DataFrame(mlp); mlp.to_csv(OUT / "step2_mlp_same_features.csv", index=False)

ms = lambda s: f"{s.mean():.2f} ± {s.std(ddof=1):.2f}"
txt = [ "VALIDATION SEARCH (seed 42)", search.to_string(index=False), "",
        f"SELECTED: {bf} | {bg} | skip={bs}",
        f"Selected GAT test Micro-F1 over {len(FINAL_SEEDS)} seeds: {ms(final.Micro_F1)}%",
        f"MLP on the same features:            {ms(mlp.Micro_F1)}%", "",
        "Per-therapy F1 (mean over seeds)",
        pd.DataFrame({"GAT_selected": final.filter(like="F1_").mean(), "MLP_same_features": mlp.filter(like="F1_").mean()}).round(2).to_string()]
(OUT / "SUMMARY.txt").write_text("\n".join(txt), encoding="utf-8"); print("\n".join(txt))
