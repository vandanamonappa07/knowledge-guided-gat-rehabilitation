# ============================================================
# 26_genereviews_validation.py
#
# Independent validation of the therapy predictions against GeneReviews,
# an expert-written, peer-reviewed clinical resource.
#
# For every test disease (OMIM group) that has a GeneReviews chapter, the
# therapies recommended in the chapter's "Treatment of Manifestations"
# section are extracted with pre-specified keyword rules (THERAPY_PATTERNS,
# fixed before any comparison was run). These labels do not depend on the
# phenotype-to-therapy rules used to build the training labels.
#
# We then compare, against the GeneReviews labels:
#   - the rule-derived labels (how valid are the training labels?)
#   - the HPO-GAT predictions (does the model agree with experts?)
#   - "recommend every therapy" (reference)
#
# Inputs
#   GR_DIR/NBKid_shortname_OMIM.txt   https://ftp.ncbi.nlm.nih.gov/pub/GeneReviews/
#   GR_DIR/gene_NBK1116/*.nxml        full text of GeneReviews, from
#                                     https://ftp.ncbi.nlm.nih.gov/pub/litarch/ca/84/gene_NBK1116.tar.gz
#   (or GR_DIR/chapter_labels.json, labels already extracted with the same patterns)
#   processed_data/functional_scores/test_functional_scores.csv
#   results/hpo_graph/hpo_gat_test_predictions.npy (24_explanations.py)
# ============================================================

from pathlib import Path
import os, re, json, html
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, cohen_kappa_score

BASE_DIR = Path(os.environ.get("BIOCODE_DIR", r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"))
GR_DIR = Path(os.environ.get("GR_DIR", BASE_DIR / "external" / "genereviews"))
OUT = BASE_DIR / "results" / "genereviews_validation"; OUT.mkdir(parents=True, exist_ok=True)

THERAPIES = ["Auditory Rehabilitation", "Behavioral Therapy", "Cognitive Stimulation Therapy",
             "Daily Living Skills Training", "Neurological Rehabilitation", "Physiotherapy",
             "Sensory Integration Therapy", "Speech Therapy", "Visual Rehabilitation"]

# Fixed before any comparison with model output was run. The patterns were adapted to
# GeneReviews' writing style (abbreviations such as ASM, PT/OT, IEP and AAC, and lists such as
# "occupational, physical, speech, and feeding therapy") after reading chapter text only.
THERAPY_PATTERNS = {
    "Auditory Rehabilitation": r"hearing aids?|cochlear implant|aural rehabilitation|auditory rehabilitation|auditory[- ]verbal|amplification",
    "Behavioral Therapy": r"behavio(u)?r(al)? (therap|management|intervention|support|specialist|consult)|applied behavio(u)?r(al)? analysis|\bABA\b|positive behavio|parent training",
    "Cognitive Stimulation Therapy": r"early intervention|special educat|individuali[sz]ed education|\bIEP\b|developmental preschool|cognitive (rehabilitation|stimulation|training|therapy)|educational (support|services|intervention|plan)",
    "Daily Living Skills Training": r"occupational therap|occupational(,| and| &| or)[a-z ,&/-]{0,50}therap|\bOT\b|activities of daily living|daily living skills|adaptive (living|skills)",
    "Neurological Rehabilitation": r"\bASMs?\b|anti-?seizure|antiepileptic|anticonvulsant|(mgmt|management|treatment) of (seizures|epilepsy)|seizure (management|control)|epilepsy (management|treatment)|neurorehabilitation|neurologic(al)? rehabilitation",
    "Physiotherapy": r"physical therap|physiotherap|physical(,| and| &| or)[a-z ,&/-]{0,50}therap|\bPT\b",
    "Sensory Integration Therapy": r"sensory integration|sensory processing|sensory diet",
    "Speech Therapy": r"speech(-| and | )language|speech therap|speech(,| and| &| or)[a-z ,&/-]{0,50}therap|augmentative (and|&) alternative communication|\bAAC\b",
    "Visual Rehabilitation": r"low[- ]vision|vision (services|rehabilitation|specialist)|visual rehabilitation|orientation and mobility|visual aids|braille",
}
PAT = {t: re.compile(p, re.I) for t, p in THERAPY_PATTERNS.items()}


def section_text(nxml):
    """Text of the 'Treatment of Manifestations' section of a GeneReviews chapter (NXML),
    falling back to the 'Management' section when that subsection is absent."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(nxml)
    except ET.ParseError:
        return "", "none"
    secs = [(" ".join((sec.findtext("title") or "").split()).lower(), sec) for sec in root.iter("sec")]
    for want, where in (("treatment of manifestations", "treatment_of_manifestations"), ("management", "management")):
        for title, sec in secs:
            if title == want:
                return " ".join(" ".join(sec.itertext()).split()), where
    return "", "none"


def chapter_labels(text):
    return ({t: int(bool(PAT[t].search(text))) for t in THERAPIES},
            {t: (PAT[t].search(text).group(0) if PAT[t].search(text) else "") for t in THERAPIES})


def main():
    idx = pd.read_csv(GR_DIR / "NBKid_shortname_OMIM.txt", sep="\t", dtype=str)
    idx.columns = [c.strip().lstrip("#").strip() for c in idx.columns]
    nbk_col = [c for c in idx.columns if "NBK" in c.upper()][0]
    omim_col = [c for c in idx.columns if "OMIM" in c.upper()][0]
    om2nbk = {}
    for nbk, om in zip(idx[nbk_col], idx[omim_col]):
        om2nbk.setdefault(str(om).strip(), set()).add(str(nbk).strip())

    test = pd.read_csv(BASE_DIR / "processed_data" / "functional_scores" / "test_functional_scores.csv", dtype={"group_id": str})
    Y = np.array([[int(t in set(json.loads(p))) for t in THERAPIES] for p in test["therapy_plan"]])
    pred = np.load(BASE_DIR / "results" / "hpo_graph" / "hpo_gat_test_predictions.npy")
    assert pred.shape == Y.shape, (pred.shape, Y.shape)

    # GeneReviews labels per chapter (keyed by NBK id)
    nbk_of = dict(zip(idx[[c for c in idx.columns if "short" in c.lower()][0]].str.strip(), idx[nbk_col].str.strip()))
    chap = {}
    pre = GR_DIR / "chapter_labels.json"
    if pre.exists():
        for short, v in json.load(open(pre)).items():
            chap[nbk_of.get(short, short)] = v
    else:
        for f in sorted((GR_DIR / "gene_NBK1116").glob("*.nxml")):
            if f.stem not in nbk_of:
                continue
            txt, where = section_text(f.read_text(encoding="utf-8", errors="ignore"))
            lab, ev = chapter_labels(txt)
            chap[nbk_of[f.stem]] = {"short": f.stem, "section": where, "chars": len(txt), "labels": lab, "evidence": ev}
    json.dump(chap, open(OUT / "genereviews_chapter_labels.json", "w"), indent=1)

    # disease-level GR labels (union over chapters linked to the OMIM group)
    rows = []
    for i, g in enumerate(test["group_id"].astype(str)):
        nbks = [n for n in om2nbk.get(g, set()) if n in chap and chap[n]["section"] != "none"]
        if not nbks:
            continue
        lab = [max(chap[n]["labels"][t] for n in nbks) for t in THERAPIES]
        rows.append((i, g, ";".join(sorted(nbks)), *lab))
    R = pd.DataFrame(rows, columns=["test_row", "group_id", "NBK"] + THERAPIES)
    R.to_csv(OUT / "test_records_with_genereviews_labels.csv", index=False)
    if R.empty:
        raise SystemExit("No test diseases matched GeneReviews chapters.")
    ii = R["test_row"].to_numpy(); G = R[THERAPIES].to_numpy()

    def scores(P, name, mask_cols=None):
        cols = range(len(THERAPIES)) if mask_cols is None else mask_cols
        P2, G2 = P[:, cols], G[:, cols]
        return {"comparison": name,
                "micro_precision": 100 * precision_score(G2, P2, average="micro", zero_division=0),
                "micro_recall": 100 * recall_score(G2, P2, average="micro", zero_division=0),
                "micro_F1": 100 * f1_score(G2, P2, average="micro", zero_division=0),
                "kappa_pooled": cohen_kappa_score(G2.ravel(), P2.ravel())}

    allpos = np.ones_like(G)
    res = [scores(Y[ii], "Rule-derived labels vs GeneReviews"),
           scores(pred[ii], "HPO-GAT predictions vs GeneReviews"),
           scores(allpos, "Recommend all therapies vs GeneReviews")]

    # disease-level (one row per disease group; majority vote over its records)
    dg = R.groupby("group_id").first()[THERAPIES].to_numpy()
    Pd = pd.DataFrame(pred[ii], columns=THERAPIES).assign(g=R["group_id"].values).groupby("g").mean().reindex(R.groupby("group_id").first().index).to_numpy() >= 0.5
    Yd = pd.DataFrame(Y[ii], columns=THERAPIES).assign(g=R["group_id"].values).groupby("g").mean().reindex(R.groupby("group_id").first().index).to_numpy() >= 0.5
    Gsave = G
    G = dg
    res += [dict(scores(Yd.astype(int), "Rule labels vs GeneReviews (disease level)")),
            dict(scores(Pd.astype(int), "HPO-GAT vs GeneReviews (disease level)")),
            dict(scores(np.ones_like(dg), "Recommend all vs GeneReviews (disease level)"))]
    G = Gsave
    pd.DataFrame(res).round(3).to_csv(OUT / "Table_genereviews_agreement.csv", index=False)

    per = []
    for k, t in enumerate(THERAPIES):
        g = G[:, k]
        per.append({"therapy": t, "genereviews_positive": int(g.sum()), "n": len(g),
                    "rule_F1": 100 * f1_score(g, Y[ii][:, k], zero_division=0),
                    "hpo_gat_F1": 100 * f1_score(g, pred[ii][:, k], zero_division=0),
                    "rule_kappa": cohen_kappa_score(g, Y[ii][:, k]) if len(set(g)) > 1 else np.nan,
                    "hpo_gat_kappa": cohen_kappa_score(g, pred[ii][:, k]) if len(set(g)) > 1 else np.nan})
    pd.DataFrame(per).round(3).to_csv(OUT / "Table_genereviews_per_therapy.csv", index=False)

    # ---- primary analysis: the seven therapies evaluated in the main paper
    #      (daily living skills training and sensory integration therapy excluded, as in the main analysis)
    EVAL = [k for k, t in enumerate(THERAPIES) if t not in ("Daily Living Skills Training", "Sensory Integration Therapy")]
    Yr, Pr, Gr = Y[ii][:, EVAL], pred[ii][:, EVAL], G[:, EVAL]
    groups = R["group_id"].to_numpy(); ug = np.unique(groups)
    rows_of = {g: np.where(groups == g)[0] for g in ug}
    def met(Pm, idx):
        g, p = Gr[idx].ravel(), Pm[idx].ravel()
        return (100 * f1_score(Gr[idx], Pm[idx], average="micro", zero_division=0), cohen_kappa_score(g, p) if len(set(g)) > 1 and len(set(p)) > 1 else 0.0)
    full = np.arange(len(R)); rng = np.random.default_rng(2026); B = 2000
    boot = {"rule": [], "hpo": [], "diff_f1": [], "diff_k": []}
    for _ in range(B):
        idx = np.concatenate([rows_of[g] for g in rng.choice(ug, len(ug), replace=True)])
        fr, kr = met(Yr, idx); fh, kh = met(Pr, idx)
        boot["rule"].append((fr, kr)); boot["hpo"].append((fh, kh)); boot["diff_f1"].append(fh - fr); boot["diff_k"].append(kh - kr)
    br, bh = np.array(boot["rule"]), np.array(boot["hpo"]); dk = np.array(boot["diff_k"]); df = np.array(boot["diff_f1"])
    p_k = min(1.0, 2 * min((dk <= 0).mean(), (dk >= 0).mean())); p_f = min(1.0, 2 * min((df <= 0).mean(), (df >= 0).mean()))
    fr, kr = met(Yr, full); fh, kh = met(Pr, full); fa, ka = met(np.ones_like(Gr), full)
    prim = pd.DataFrame([
        {"comparison": "Rule-derived labels", "micro_F1": fr, "F1_CI": f"{np.percentile(br[:,0],2.5):.2f}-{np.percentile(br[:,0],97.5):.2f}",
         "kappa": kr, "kappa_CI": f"{np.percentile(br[:,1],2.5):.3f}-{np.percentile(br[:,1],97.5):.3f}"},
        {"comparison": "HPO-GAT predictions", "micro_F1": fh, "F1_CI": f"{np.percentile(bh[:,0],2.5):.2f}-{np.percentile(bh[:,0],97.5):.2f}",
         "kappa": kh, "kappa_CI": f"{np.percentile(bh[:,1],2.5):.3f}-{np.percentile(bh[:,1],97.5):.3f}"},
        {"comparison": "Recommend all seven therapies", "micro_F1": fa, "F1_CI": "", "kappa": ka, "kappa_CI": ""},
        {"comparison": "HPO-GAT minus rule labels", "micro_F1": fh - fr, "F1_CI": f"P = {p_f:.3f}", "kappa": kh - kr, "kappa_CI": f"P = {p_k:.3f}"}])
    prim.round(3).to_csv(OUT / "Table_genereviews_primary_7_therapies.csv", index=False)
    prev = pd.DataFrame({"therapy": [THERAPIES[k] for k in EVAL], "GeneReviews_positive_%": 100 * Gr.mean(0),
                         "rule_positive_%": 100 * Yr.mean(0), "hpo_gat_positive_%": 100 * Pr.mean(0)}).round(1)
    prev.to_csv(OUT / "Table_genereviews_positive_rates.csv", index=False)

    s = ["PRIMARY (seven therapies, disease-level bootstrap 2,000 resamples):", prim.round(3).to_string(index=False), "",
         prev.to_string(index=False), "",
         f"Test records with a GeneReviews chapter: {len(R)} of {len(test)} ({100*len(R)/len(test):.1f}%)",
         f"Test disease groups with a GeneReviews chapter: {R.group_id.nunique()} of {test.group_id.nunique()}",
         f"GeneReviews chapters used: {len(set(';'.join(R.NBK).split(';')))}",
         f"Sections: {pd.Series([chap[n]['section'] for n in set(';'.join(R.NBK).split(';'))]).value_counts().to_dict()}", ""]
    s += [pd.DataFrame(res).round(2).to_string(index=False), "", pd.DataFrame(per).round(2).to_string(index=False)]
    (OUT / "SUMMARY.txt").write_text("\n".join(s))
    print("\n".join(s))


if __name__ == "__main__":
    main()
