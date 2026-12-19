# ============================================================
# 20_hpo_graph_gat.py
#
# Knowledge graph built from the Human Phenotype Ontology (HPO):
#   record --- HPO term      (the record's leakage-masked phenotype terms)
#   HPO term --- parent term (HPO is_a hierarchy)
# A new disease is linked to training records through shared phenotype
# concepts and their ancestors, not through record-to-record similarity.
#
# Leakage control
#   * only masked phenotype terms are used (trigger terms already removed)
#   * the label-trigger terms are also removed as graph NODES; their
#     children are linked directly to their parents
#   * evaluation records only RECEIVE messages (term -> eval record), so
#     validation/test records cannot influence each other or training
#
# Selection: configurations are compared on VALIDATION only (seed 42);
# the selected one is trained with 5 seeds and evaluated once on test.
# Fair no-graph baseline: MLP on the same record features plus an
# HPO-ancestor bag-of-terms (same ontology knowledge, no graph).
# ============================================================

from pathlib import Path
import ast, json, os, random, re, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize
from torch_geometric.nn import GATConv

BASE_DIR = Path(os.environ.get("BIOCODE_DIR",
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"))
HPO_OBO = Path(os.environ.get("HPO_OBO", BASE_DIR / "hp.obo"))   # from github.com/obophenotype/human-phenotype-ontology/releases
SCORE_DIR = BASE_DIR / "processed_data" / "functional_scores"
FEATURE_DIR = BASE_DIR / "processed_data" / "features"
OUT = BASE_DIR / "results" / "final_comparison"; OUT.mkdir(parents=True, exist_ok=True)
FINAL_SEEDS = [42, 1, 2, 3, 4]
SVD_DIM, HID = 256, 128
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
    if pd.isna(v): return {}
    try: return json.loads(v)
    except Exception: return ast.literal_eval(v)


# ---------------- ontology
def load_obo(path):
    terms, cur = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line == "[Term]": cur = {"is_a": [], "syn": []}; continue
        if line.startswith("["): cur = None; continue
        if cur is None or ": " not in line: continue
        k, v = line.split(": ", 1)
        if k == "id": cur["id"] = v; terms[v] = cur
        elif k == "name": cur["name"] = v
        elif k == "is_a": cur["is_a"].append(v.split(" ")[0])
        elif k == "synonym":
            m = re.match(r'"(.*)"', v)
            if m: cur["syn"].append(m.group(1))
        elif k == "is_obsolete" and v == "true": cur["obs"] = True
    return {k: v for k, v in terms.items() if not v.get("obs")}


H = load_obo(HPO_OBO)
name2id = {}
for i, t in H.items():
    for n in [t.get("name", "")] + t["syn"]:
        name2id.setdefault(n.lower(), i)
parents = {i: [p for p in t["is_a"] if p in H] for i, t in H.items()}

D = {s: pd.read_csv(SCORE_DIR / f"{s}_functional_scores.csv") for s in ["train", "validation", "test"]}
Y = {s: np.array([[int(t in list(P(v)) if isinstance(P(v), list) else t in P(v)) for t in T]
                  for v in d.therapy_plan], dtype=np.float32) for s, d in D.items()}

# trigger-term nodes to remove (all terms used by the label rules)
trig_names = set()
for d in D.values():
    for v in d.therapy_trigger_terms.dropna():
        for terms in P(v).values(): trig_names |= {str(x).strip().lower() for x in terms}
TRIG = {name2id[n] for n in trig_names if n in name2id}
ROOT = "HP:0000001"


def bypass_parents(i, seen=None):
    """Parents of i, skipping over trigger nodes (and the root)."""
    out = set()
    for p in parents.get(i, []):
        if p == ROOT: continue
        if p in TRIG: out |= bypass_parents(p)
        else: out.add(p)
    return out


def record_terms(d):
    return [[name2id[x.strip().lower()] for x in str(s).split(";")
             if x.strip() and x.strip().lower() in name2id and name2id[x.strip().lower()] not in TRIG]
            for s in d.masked_phenotype_text.fillna("")]


RT = {s: record_terms(d) for s, d in D.items()}
# all terms used + ancestors (without trigger nodes)
nodes, stack = set(), [t for s in RT.values() for r in s for t in r]
while stack:
    t = stack.pop()
    if t in nodes: continue
    nodes.add(t); stack.extend(bypass_parents(t))
TERM = sorted(nodes); TIDX = {t: k for k, t in enumerate(TERM)}; NT = len(TERM)
H_EDGES = [(TIDX[c], TIDX[p]) for c in TERM for p in bypass_parents(c) if p in TIDX]
print(f"HPO graph: {NT} term nodes, {len(H_EDGES)} hierarchy edges, "
      f"{len(TRIG)} trigger nodes removed", flush=True)

# ---------------- record features: same text features as script 19
def text(d): return (d.gene.fillna("") + " " + d.condition.fillna("") + " " + d.masked_phenotype_text.fillna("")).str.lower()
vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
TF = {"train": vec.fit_transform(text(D["train"]))}
TF["validation"] = vec.transform(text(D["validation"])); TF["test"] = vec.transform(text(D["test"]))
svd = TruncatedSVD(SVD_DIM, random_state=0).fit(TF["train"])
SC = {s: np.load(FEATURE_DIR / f"{s}_features_771.npy").astype(np.float32)[:, 768:] for s in D}
XR = {s: np.hstack([normalize(svd.transform(TF[s])) * np.sqrt(SVD_DIM), SC[s]]).astype(np.float32) for s in D}


# ---------------- graph assembly (records first, then terms)
def graph(eval_split=None):
    ntr = len(RT["train"]); nev = len(RT[eval_split]) if eval_split else 0
    off = ntr + nev; src, dst = [], []
    def add(a, b): src.append(a); dst.append(b)
    for i, ts in enumerate(RT["train"]):
        add(i, i)
        for t in ts: add(i, off + TIDX[t]); add(off + TIDX[t], i)
    if eval_split:
        for li, ts in enumerate(RT[eval_split]):
            gi = ntr + li; add(gi, gi)
            for t in ts: add(off + TIDX[t], gi)          # receive only
    for k in range(NT): add(off + k, off + k)
    for c, p in H_EDGES: add(off + c, off + p); add(off + p, off + c)
    return torch.tensor([src, dst], dtype=torch.long, device=dev), ntr + nev


class HPOGAT(nn.Module):
    def __init__(s, d, layers, skip):
        super().__init__(); s.skip = skip
        s.rec = nn.Sequential(nn.Linear(d, HID), nn.LayerNorm(HID))
        s.term = nn.Embedding(NT, HID); nn.init.normal_(s.term.weight, std=0.02)
        s.convs = nn.ModuleList([GATConv(HID, HID // 4, heads=4, dropout=DROPOUT, add_self_loops=False) for _ in range(layers)])
        s.norms = nn.ModuleList([nn.LayerNorm(HID) for _ in range(layers)])
        s.drop = nn.Dropout(DROPOUT)
        if skip:
            s.sk = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(128, HID), nn.LayerNorm(HID))
        s.cl = nn.Sequential(nn.Linear(2 * HID if skip else HID, 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, 9))

    def forward(s, xr, e, nrec):
        h = torch.cat([s.rec(xr), s.term.weight], 0)
        for c, n in zip(s.convs, s.norms):
            h = n(nn.functional.elu(c(s.drop(h), e)) + h)
        h = h[:nrec]
        if s.skip: h = torch.cat([h, nn.functional.elu(s.sk(xr))], 1)
        return s.cl(h)


def tune(y, p):
    return np.array([GRID[np.argmax([f1_score(y[:, j], (p[:, j] >= g).astype(int), zero_division=0) for g in GRID])] for j in range(9)])


E_TR, N_TR = graph(); E_VA, N_VA = graph("validation"); E_TE, N_TE = graph("test")
t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)


def run(layers, skip, seed, final):
    seed_all(seed); ntr = len(XR["train"])
    pos = Y["train"].sum(0); pw = np.clip((ntr - pos) / np.maximum(pos, 1), 1, CAP)
    m = HPOGAT(XR["train"].shape[1], layers, skip).to(dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=t(pw)); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    xtr, ytr = t(XR["train"]), t(Y["train"])
    xva = t(np.vstack([XR["train"], XR["validation"]]))
    best, st, th, wait = -1, None, None, 0
    for ep in range(1, EPOCHS + 1):
        m.train(); opt.zero_grad(); l = crit(m(xtr, E_TR, N_TR), ytr); l.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if ep % EVERY: continue
        m.eval()
        with torch.no_grad(): p = torch.sigmoid(m(xva, E_VA, N_VA)[ntr:]).cpu().numpy()
        tt = tune(Y["validation"], p); f = f1_score(Y["validation"], (p >= tt).astype(int), average="micro", zero_division=0)
        if f > best: best, th, wait = f, tt, 0; st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else: wait += EVERY
        if wait >= PATIENCE: break
    if not final: return best * 100, None
    m.load_state_dict(st); m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(t(np.vstack([XR["train"], XR["test"]])), E_TE, N_TE)[ntr:]).cpu().numpy()
    return best * 100, (p >= th).astype(int), p, m


def per(pred):
    r = {"Micro_F1": f1_score(Y["test"], pred, average="micro", zero_division=0) * 100}
    for c in EVAL:
        j = T.index(c); r["F1_" + c] = f1_score(Y["test"][:, j], pred[:, j], zero_division=0) * 100
    return r



#__TAIL__
# ============================================================
# 21: FINAL COMPARISON (all models, same test set, same protocol)
# ============================================================
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import precision_score, recall_score, roc_auc_score, average_precision_score
from torch_geometric.nn import SAGEConv
XB = {s: np.load(FEATURE_DIR / f"{s}_features_771.npy").astype(np.float32) for s in D}
groups = D["test"]["group_id"].astype(str).to_numpy()
PRED, PROB = {}, {}

def save(name, preds):
    PRED[name] = preds
    np.save(OUT / f"pred_{re.sub('[^A-Za-z0-9]+','_',name)}.npy", np.stack(preds))

# ---- 1. HPO-GAT (proposed; configuration selected on validation in script 20)
hp, hprob, hmodel = [], [], None
for sd in FINAL_SEEDS:
    _, pr, pb, m = run(2, True, sd, True); hp.append(pr); hprob.append(pb)
    if sd == 42: hmodel = m
    print("HPO-GAT", sd, round(f1_score(Y["test"], pr, average="micro") * 100, 2), flush=True)
save("HPO-GAT (proposed)", hp); PROB["HPO-GAT (proposed)"] = hprob

# ---- 2. GraphSAGE on the original BioBERT hybrid graph (as in script 11), 5 seeds
def nt(v): return "" if pd.isna(v) else str(v).strip().lower()
genes = {s: [{g.strip() for g in nt(v).split(";") if g.strip()} for v in d.gene] for s, d in D.items()}
conds = {s: [nt(v) for v in d.condition] for s, d in D.items()}
glk, clk = {}, {}
for i, gs in enumerate(genes["train"]):
    for g in gs: glk.setdefault(g, []).append(i)
for i, c in enumerate(conds["train"]):
    if c: clk.setdefault(c, []).append(i)
sub = lambda c, m: sorted(set(c))[:m]
def rep(X): return np.hstack([normalize(X[:, :768]) * 0.85, normalize(X[:, 768:]) * 0.15])
G = {s: rep(XB[s]) for s in D}; n = len(G["train"])
_, tr = NearestNeighbors(n_neighbors=11, metric="cosine", algorithm="brute").fit(G["train"]).kneighbors(G["train"])
Ed = set()
for i in range(n):
    Ed.add((i, i)); g = [j for x in genes["train"][i] for j in glk.get(x, []) if j != i]
    c = [j for j in clk.get(conds["train"][i], []) if j != i] if conds["train"][i] else []
    for j in [int(j) for j in tr[i] if int(j) != i] + sub(g, 5) + sub(c, 5): Ed.add((i, j)); Ed.add((j, i))
TE = np.asarray(sorted(Ed)).T; nb2 = NearestNeighbors(n_neighbors=10, metric="cosine", algorithm="brute").fit(G["train"])
GE = {}
for s in ["validation", "test"]:
    _, ev = nb2.kneighbors(G[s]); e = set(map(tuple, TE.T))
    for li in range(len(G[s])):
        gi = n + li; e.add((gi, gi)); g = [j for x in genes[s][li] for j in glk.get(x, [])]
        c = clk.get(conds[s][li], []) if conds[s][li] else []
        for j in [int(j) for j in ev[li]] + sub(g, 5) + sub(c, 5): e.add((j, gi))
    GE[s] = torch.tensor(np.asarray(sorted(e)).T, dtype=torch.long, device=dev)
GE["train"] = torch.tensor(TE, dtype=torch.long, device=dev)

class SAGE(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1, s.n1 = SAGEConv(771, 128), nn.LayerNorm(128); s.c2, s.n2 = SAGEConv(128, 64), nn.LayerNorm(64)
        s.r2 = nn.Linear(128, 64); s.c3, s.n3 = SAGEConv(64, 64), nn.LayerNorm(64)
        s.cl = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(32, 9))
    def forward(s, x, e):
        r, dr = nn.functional.relu, lambda z: nn.functional.dropout(z, DROPOUT, s.training)
        h1 = dr(r(s.n1(s.c1(x, e)))); h2 = dr(r(s.n2(s.c2(h1, e) + s.r2(h1)))); h3 = r(s.n3(s.c3(h2, e) + h2))
        return s.cl(h3)

def run_sage(sd):
    seed_all(sd); pos = Y["train"].sum(0); pw = np.clip((n - pos) / np.maximum(pos, 1), 1, CAP)
    m = SAGE().to(dev); crit = nn.BCEWithLogitsLoss(pos_weight=t(pw)); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    xtr, ytr = t(XB["train"]), t(Y["train"]); xva = t(np.vstack([XB["train"], XB["validation"]]))
    best, st, th, wait = -1, None, None, 0
    for ep in range(1, EPOCHS + 1):
        m.train(); opt.zero_grad(); l = crit(m(xtr, GE["train"]), ytr); l.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if ep % EVERY: continue
        m.eval()
        with torch.no_grad(): p = torch.sigmoid(m(xva, GE["validation"])[n:]).cpu().numpy()
        tt = tune(Y["validation"], p); f = f1_score(Y["validation"], (p >= tt).astype(int), average="micro", zero_division=0)
        if f > best: best, th, wait = f, tt, 0; st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else: wait += EVERY
        if wait >= PATIENCE: break
    m.load_state_dict(st); m.eval()
    with torch.no_grad(): p = torch.sigmoid(m(t(np.vstack([XB["train"], XB["test"]])), GE["test"])[n:]).cpu().numpy()
    return (p >= th).astype(int)
sp = []
for sd in FINAL_SEEDS:
    sp.append(run_sage(sd)); print("GraphSAGE", sd, round(f1_score(Y["test"], sp[-1], average="micro") * 100, 2), flush=True)
save("GraphSAGE (BioBERT similarity graph)", sp)

# ---- 3. earlier GAT runs (scripts 16 and 19)
R16 = BASE_DIR / "results" / "reviewer_experiments"; R19 = BASE_DIR / "results" / "improved_gat_search"
save("Improved GAT (word features, skip)", [np.load(R19 / f"selected_test_pred_seed{sd}.npy") for sd in FINAL_SEEDS])
orig_seed_f1 = pd.read_csv(R16 / "A_gat_seeds.csv")["Micro_F1"].to_numpy()
PRED["Original GAT (BioBERT similarity graph)"] = [np.load(R16 / "gat_test_predictions.npy")]

# ---- 4. non-graph baselines
def fit_eval(make, Xtr, Xva, Xte):
    pv, pt = np.zeros(Y["validation"].shape), np.zeros(Y["test"].shape)
    for j in range(9):
        y = Y["train"][:, j].astype(int)
        if y.min() == y.max(): pv[:, j] = pt[:, j] = y.mean(); continue
        c = make().fit(Xtr, y); pv[:, j] = c.predict_proba(Xva)[:, 1]; pt[:, j] = c.predict_proba(Xte)[:, 1]
    return (pt >= tune(Y["validation"], pv)).astype(int)
LRm = lambda: LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", random_state=42)
save("Logistic regression (BioBERT features)", [fit_eval(LRm, XB["train"], XB["validation"], XB["test"])]); print("LR bio", flush=True)
save("k-NN (BioBERT features)", [fit_eval(lambda: KNeighborsClassifier(10, metric="cosine", weights="distance"), XB["train"], XB["validation"], XB["test"])])
save("MLP (BioBERT features)", [fit_eval(lambda: MLPClassifier((128, 64), alpha=5e-4, max_iter=300, early_stopping=True, random_state=42), XB["train"], XB["validation"], XB["test"])]); print("MLP bio", flush=True)
save("Logistic regression (word features)", [fit_eval(LRm, TF["train"], TF["validation"], TF["test"])]); print("LR tfidf", flush=True)
idv = TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
idt = lambda d: (d.gene.fillna("") + " " + d.condition.fillna("")).str.lower()
I = {"train": idv.fit_transform(idt(D["train"]))}; I["validation"] = idv.transform(idt(D["validation"])); I["test"] = idv.transform(idt(D["test"]))
save("Gene + condition names only", [fit_eval(LRm, I["train"], I["validation"], I["test"])])
save("Predict all therapies (prevalence)", [np.ones_like(Y["test"], dtype=int)])
# MLP with the same HPO-ancestor knowledge (no graph), 5 seeds
def ancestor_bag(split):
    rr, cc = [], []
    for i, ts in enumerate(RT[split]):
        anc, st = set(), list(ts)
        while st:
            x = st.pop()
            if x in anc or x not in TIDX: continue
            anc.add(x); st.extend(bypass_parents(x))
        rr += [i] * len(anc); cc += [TIDX[a] for a in anc]
    return sparse.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(RT[split]), NT))
AB = {s: ancestor_bag(s) for s in D}; svd2 = TruncatedSVD(SVD_DIM, random_state=0).fit(AB["train"])
XA = {s: np.hstack([XR[s], normalize(svd2.transform(AB[s])) * np.sqrt(SVD_DIM)]).astype(np.float32) for s in D}
mp = []
for sd in FINAL_SEEDS:
    mp.append(fit_eval(lambda: MLPClassifier((128, 64), alpha=5e-4, max_iter=300, early_stopping=True, random_state=sd), XA["train"], XA["validation"], XA["test"]))
    print("MLP hpo", sd, flush=True)
save("MLP (word + HPO-ancestor features)", mp)

# ---- 5. tables
def mf1(y, p, w=None): return f1_score(y, p, average="micro", sample_weight=w, zero_division=0) * 100
rng = np.random.default_rng(2026); ug = np.unique(groups); gi = {g: np.where(groups == g)[0] for g in ug}
BOOT = [np.concatenate([gi[g] for g in rng.choice(ug, len(ug))]) for _ in range(2000)]
def median_run(preds):
    f = [mf1(Y["test"], p) for p in preds]; return preds[int(np.argsort(f)[len(f) // 2])]
ref = median_run(PRED["HPO-GAT (proposed)"]); ref_b = np.array([mf1(Y["test"][b], ref[b]) for b in BOOT])
rows = []
for name, preds in PRED.items():
    f = np.array([mf1(Y["test"], p) for p in preds])
    if name.startswith("Original GAT"): f = orig_seed_f1
    rep_ = median_run(preds); b = np.array([mf1(Y["test"][k], rep_[k]) for k in BOOT])
    d = ref_b - b
    row = {"Model": name, "Runs": len(f), "Micro_F1_mean": f.mean(), "Micro_F1_sd": f.std(ddof=1) if len(f) > 1 else np.nan,
           "CI_low": np.percentile(b, 2.5), "CI_high": np.percentile(b, 97.5)}
    if not name.startswith("HPO-GAT"):
        row.update({"HPO_GAT_minus_model": mf1(Y["test"], ref) - mf1(Y["test"], rep_),
                    "Diff_CI_low": np.percentile(d, 2.5), "Diff_CI_high": np.percentile(d, 97.5),
                    "p_value": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
    for c in EVAL:
        j = T.index(c); row["F1_" + c] = np.mean([f1_score(Y["test"][:, j], p[:, j], zero_division=0) * 100 for p in preds])
    rows.append(row)
comp = pd.DataFrame(rows).sort_values("Micro_F1_mean", ascending=False); comp.to_csv(OUT / "Table_model_comparison.csv", index=False)

# per-therapy detail for the proposed model (median seed)
mi = int(np.argsort([mf1(Y["test"], p) for p in hp])[2]); pb = hprob[mi]; pr = hp[mi]
det = []
for j, c in enumerate(T):
    yt = Y["test"][:, j]
    det.append({"Therapy": c, "Support": int(yt.sum()), "Precision": precision_score(yt, pr[:, j], zero_division=0) * 100,
                "Recall": recall_score(yt, pr[:, j], zero_division=0) * 100, "F1": f1_score(yt, pr[:, j], zero_division=0) * 100,
                "PR_AUC": average_precision_score(yt, pb[:, j]) * 100 if 0 < yt.sum() < len(yt) else np.nan,
                "ROC_AUC": roc_auc_score(yt, pb[:, j]) * 100 if 0 < yt.sum() < len(yt) else np.nan,
                "Positive_predictions": int(pr[:, j].sum())})
det = pd.DataFrame(det); det.to_csv(OUT / "Table_HPO_GAT_therapy_detail.csv", index=False)
overall = {"Micro_P": precision_score(Y["test"], pr, average="micro") * 100, "Micro_R": recall_score(Y["test"], pr, average="micro") * 100,
           "Micro_F1": mf1(Y["test"], pr), "Disease_weighted_Micro_F1": mf1(Y["test"], pr, 1 / pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy())}

# ---- 6. explanation example: which HPO concepts the model attends to
hmodel.eval(); xr = t(np.vstack([XR["train"], XR["test"]]))
with torch.no_grad():
    h = torch.cat([hmodel.rec(xr), hmodel.term.weight], 0)
    for k, (c, nn_) in enumerate(zip(hmodel.convs, hmodel.norms)):
        out, (ei, att) = c(h, E_TE, return_attention_weights=True)
        if k == len(hmodel.convs) - 1: last_ei, last_att = ei.cpu().numpy(), att.mean(1).cpu().numpy()
        h = nn_(nn.functional.elu(out) + h)
ntr = len(XR["train"]); off = N_TE
p42 = hp[0]; pb42 = hprob[0]
cands = [i for i in range(len(Y["test"])) if Y["test"][i, T.index("Neurological Rehabilitation")] == 1
         and p42[i, T.index("Neurological Rehabilitation")] == 1 and Y["test"][i].sum() >= 2 and (p42[i] == Y["test"][i]).all()]
exp_lines = []
for i in cands[:3]:
    gi_ = ntr + i; msk = (last_ei[1] == gi_) & (last_ei[0] >= off)
    srcs, ws = last_ei[0][msk] - off, last_att[msk]; order = np.argsort(-ws)[:6]
    r = D["test"].iloc[i]
    exp_lines.append(f"Test case {i}: {r.condition} (gene {r.gene})")
    exp_lines.append(f"  True = predicted therapies: {[T[j] for j in range(9) if Y['test'][i, j]]}")
    exp_lines.append("  Most-attended HPO concepts: " + "; ".join(f"{H[TERM[s]]['name']} ({w:.2f})" for s, w in zip(srcs[order], ws[order])))
(OUT / "explanation_examples.txt").write_text("\n".join(exp_lines), encoding="utf-8")

pd.set_option("display.width", 250)
txt = ["MODEL COMPARISON (test set; mean over runs; 95% CI from disease-level cluster bootstrap)",
       comp.round(2).to_string(index=False), "", "HPO-GAT overall (median seed): " + json.dumps({k: round(v, 2) for k, v in overall.items()}),
       "", "HPO-GAT per therapy (median seed)", det.round(2).to_string(index=False), "", "EXPLANATIONS", *exp_lines]
(OUT / "SUMMARY.txt").write_text("\n".join(txt), encoding="utf-8"); print("\n".join(txt))
