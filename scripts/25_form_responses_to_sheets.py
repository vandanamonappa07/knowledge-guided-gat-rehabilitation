# ============================================================
# 25_form_responses_to_sheets.py
#
# Converts the Google Form responses (made with create_rating_form.gs)
# into one rating sheet per clinician, in the format read by
# 18_analyse_clinician_ratings.py.
#
# 1. In the "Rehabilitation therapy ratings - responses" Google Sheet:
#    File -> Download -> Comma-separated values (.csv)
# 2. Put the file in results/clinician_validation/ as form_responses.csv
#    (or set FORM_CSV to its path).
# 3. Run this script, then 18_analyse_clinician_ratings.py.
# ============================================================

from pathlib import Path
import os
import re

import pandas as pd

BASE_DIR = Path(os.environ.get(
    "BIOCODE_DIR",
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
))
VAL_DIR = BASE_DIR / "results" / "clinician_validation"
FORM_CSV = Path(os.environ.get("FORM_CSV", VAL_DIR / "form_responses.csv"))
RET_DIR = VAL_DIR / "returned"
RET_DIR.mkdir(parents=True, exist_ok=True)

THERAPY_CLASSES = [
    "Auditory Rehabilitation", "Behavioral Therapy",
    "Cognitive Stimulation Therapy", "Daily Living Skills Training",
    "Neurological Rehabilitation", "Physiotherapy",
    "Sensory Integration Therapy", "Speech Therapy", "Visual Rehabilitation",
]

resp = pd.read_csv(FORM_CSV)
key = pd.read_csv(VAL_DIR / "case_key_PRIVATE.csv")

# grid columns look like: "Case C01: recommended therapies [Auditory Rehabilitation]"
grid = re.compile(r"Case (C\d+): recommended therapies \[(.+)\]$")
cols = {}
for c in resp.columns:
    m = grid.match(c.strip())
    if m:
        cols[(m.group(1), m.group(2))] = c
if not cols:
    raise SystemExit("No case columns found - is this the responses CSV of the rating form?")

# keep the latest response of each rater (edited responses appear once, but
# a rater who submitted twice would otherwise be counted twice)
name_col = next(c for c in resp.columns if c.strip().lower() == "your name")
resp["_name"] = resp[name_col].astype(str).str.strip()
resp = resp.drop_duplicates("_name", keep="last")

used = set()
for _, r in resp.iterrows():
    rows = []
    for cid in key["Case_ID"]:
        row = {"Case_ID": cid}
        for t in THERAPY_CLASSES:
            col = cols.get((cid, t))
            row[t] = r[col] if col is not None and pd.notna(r[col]) else ""
        com = f"Case {cid}: comments (optional)"
        row["Comments"] = r[com] if com in resp.columns and pd.notna(r[com]) else ""
        rows.append(row)
    stem = re.sub(r"[^A-Za-z0-9]+", "_", r["_name"]).strip("_") or "Rater"
    while stem in used:
        stem += "_2"
    used.add(stem)
    out = RET_DIR / f"rating_sheet_{stem}.xlsx"
    with pd.ExcelWriter(out) as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="Cases", index=False)
    print("wrote", out.name)

print(f"{len(used)} raters converted. Now run 18_analyse_clinician_ratings.py")
