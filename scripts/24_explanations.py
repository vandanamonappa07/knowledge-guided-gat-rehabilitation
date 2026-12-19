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
OUT = BASE_DIR / "results" / "explanations"; OUT.mkdir(parents=True, exist_ok=True)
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
    return best * 100, (p >= th).astype(int), p, th, m


def per(pred):
    r = {"Micro_F1": f1_score(Y["test"], pred, average="micro", zero_division=0) * 100}
    for c in EVAL:
        j = T.index(c); r["F1_" + c] = f1_score(Y["test"][:, j], pred[:, j], zero_division=0) * 100
    return r



# ============================================================
# 24: explanations for the explanation viewer
#   (1) attention of the last GAT layer on concept -> record edges
#   (2) concept removal: drop one concept edge, re-run the model,
#       record the change in each therapy probability
# ============================================================
_, pred, prob, th, m = run(2, True, 42, True)
m.eval(); ntr = len(XR["train"]); off = N_TE
xr = t(np.vstack([XR["train"], XR["test"]]))
with torch.no_grad():
    h = torch.cat([m.rec(xr), m.term.weight], 0)
    for k, (c, nrm) in enumerate(zip(m.convs, m.norms)):
        o, (ei, att) = c(h, E_TE, return_attention_weights=True)
        if k == len(m.convs) - 1: A_ei, A_w = ei.cpu().numpy(), att.mean(1).cpu().numpy()
        h = nrm(nn.functional.elu(o) + h)
print("seed 42 test Micro-F1", round(f1_score(Y["test"], pred, average="micro") * 100, 2), flush=True)
PRED_DIR = BASE_DIR / "results" / "hpo_graph"; PRED_DIR.mkdir(parents=True, exist_ok=True)
np.save(PRED_DIR / "hpo_gat_test_predictions.npy", pred.astype(np.int8))
np.save(PRED_DIR / "hpo_gat_test_probabilities.npy", prob.astype(np.float32))
np.save(PRED_DIR / "hpo_gat_thresholds.npy", np.asarray(th, dtype=np.float32))
if os.environ.get("PREDICTIONS_ONLY"):
    raise SystemExit("saved HPO-GAT test predictions; skipping explanations")

trd = D["test"]; tr_cond = set(D["train"].condition.str.lower()); tr_genes = set(g.strip() for s in D["train"].gene.fillna("") for g in s.split(";"))
cands = [i for i in range(len(trd)) if i != 743 and (pred[i] == Y["test"][i]).all() and Y["test"][i].sum() >= 2 and len(RT["test"][i]) >= 4]
# greedy: cover different therapies; always include case 6 if eligible
chosen = [6] if 6 in cands else []
cover = set(np.where(Y["test"][6] == 1)[0]) if chosen else set()
for i in sorted(cands, key=lambda i: -len(RT["test"][i])):
    if len(chosen) >= 10: break
    labs = set(np.where(Y["test"][i] == 1)[0])
    if labs - cover or len(chosen) < 6:
        if i not in chosen: chosen.append(i); cover |= labs

E_np = E_TE.cpu().numpy()
def forward_without(i, term_idx):
    """remove the concept from BOTH the graph (edge) and the record's own text features"""
    gi = ntr + i; keep = ~((E_np[1] == gi) & (E_np[0] == off + term_idx))
    name = H[TERM[term_idx]]["name"].lower(); r = D["test"].iloc[i]
    kept = [x for x in str(r.masked_phenotype_text).split(";") if x.strip() and x.strip().lower() != name and name2id.get(x.strip().lower()) != TERM[term_idx]]
    txt = (str(r.gene) + " " + str(r.condition) + " " + "; ".join(kept)).lower()
    row = np.hstack([normalize(svd.transform(vec.transform([txt]))) * np.sqrt(SVD_DIM), SC["test"][i:i + 1]]).astype(np.float32)
    x2 = xr.clone(); x2[gi] = torch.tensor(row[0], device=dev)
    with torch.no_grad():
        return torch.sigmoid(m(x2, torch.tensor(E_np[:, keep], device=dev), N_TE)[gi]).cpu().numpy()

def ancestors_path(tid, depth=3):
    path, cur = [], tid
    for _ in range(depth):
        ps = sorted(bypass_parents(cur))
        if not ps: break
        cur = ps[0]; path.append(H[cur]["name"])
    return path

cases = []
for i in chosen:
    gi = ntr + i; r = trd.iloc[i]
    msk = (A_ei[1] == gi) & (A_ei[0] >= off)
    srcs = A_ei[0][msk] - off; w = A_ei[1][msk] * 0 + A_w[msk]
    w = w / w.sum() if w.sum() > 0 else w
    concepts = []
    predk = [k for k in range(9) if pred[i, k]]
    for j in range(len(srcs)):
        tid = TERM[srcs[j]]
        q = forward_without(i, srcs[j])
        dl = {T[k]: round(float(prob[i, k] - q[k]), 3) for k in range(9)}
        concepts.append({"id": tid, "name": H[tid]["name"], "attention": round(float(w[j]), 3),
                         "path": ancestors_path(tid), "delta": dl,
                         "effect": round(max(dl[T[k]] for k in predk), 3)})
    concepts.sort(key=lambda c: -c["effect"]); concepts = concepts[:8]
    trig = P(r.therapy_trigger_terms) if pd.notna(r.therapy_trigger_terms) else {}
    cases.append({
        "index": int(i), "gene": str(r.gene), "condition": str(r.condition),
        "condition_in_training": r.condition.lower() in tr_cond,
        "gene_in_training": any(g.strip() in tr_genes for g in str(r.gene).split(";")),
        "terms": [H[x]["name"] for x in RT["test"][i]],
        "hidden_rule_terms": sorted({x for v in trig.values() for x in v}),
        "rule_labels": [T[k] for k in range(9) if Y["test"][i, k]],
        "prob": {T[k]: round(float(prob[i, k]), 3) for k in range(9)},
        "threshold": {T[k]: round(float(th[k]), 2) for k in range(9)},
        "predicted": [T[k] for k in range(9) if pred[i, k]],
        "concepts": concepts})
    print(i, r.condition[:60], [c["name"] for c in concepts[:3]], flush=True)
json.dump({"model": "HPO-GAT (seed 42)", "test_micro_f1": round(f1_score(Y["test"], pred, average="micro") * 100, 2),
           "hpo_release": "2026-12-09", "cases": cases}, open(OUT / "explanations.json", "w"), indent=1)
print("saved", len(cases), "cases")
