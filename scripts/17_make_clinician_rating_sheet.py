# ============================================================
# 17_make_clinician_rating_sheet.py
#
# Reviewer 4, comment 1: rehabilitation clinicians independently assign
# therapies to held-out cases; their judgments are then compared with the
# model outputs (18_analyse_clinician_ratings.py).
#
# Picks N_CASES test records (one per disease group, so no disease is
# rated twice, with every therapy represented where possible) and writes
# one Excel rating sheet per clinician. Raters see gene, condition and
# phenotypes only: no labels and no model predictions.
#
# Output folder: results/clinician_validation/
#   rating_sheet_<rater>.xlsx   -> send one to each clinician
#   case_key_PRIVATE.csv        -> keep; links Case_ID to the test record
# ============================================================

from pathlib import Path
import ast
import json
import os
import re

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

BASE_DIR = Path(os.environ.get(
    "BIOCODE_DIR",
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
))

N_CASES = 30
MIN_PER_THERAPY = 3          # try to include each therapy at least this often
SEED = 2026

# One sheet per clinician (rehabilitation specialists, e.g. physiotherapist,
# occupational therapist, speech-language pathologist, rehab physician)
RATERS = ["Rater_1", "Rater_2", "Rater_3"]

GROUP_COL = os.environ.get("GROUP_COL") or None   # None = detect automatically

SCORE_DIR = BASE_DIR / "processed_data" / "functional_scores"
OUT_DIR = BASE_DIR / "results" / "clinician_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


test_df = pd.read_csv(SCORE_DIR / "test_functional_scores.csv")
test_df["_row"] = np.arange(len(test_df))

group_col = GROUP_COL
if group_col is None:
    for c in ["disease_group", "group", "group_id", "disease_group_id",
              "omim_id", "OMIM", "omim", "condition"]:
        if c in test_df.columns:
            group_col = c
            break

phen_col = next((c for c in ["phenotype_text", "masked_phenotype_text"]
                 if c in test_df.columns), None)
if phen_col is None:
    raise ValueError("No phenotype column found in the test file.")

labels = test_df["therapy_plan"].apply(parse_labels)


# ------------------------------------------------------------
# CASE SELECTION: one record per disease group, cover all therapies
# ------------------------------------------------------------

rng = np.random.default_rng(SEED)
groups = test_df[group_col].fillna("NA").astype(str)
one_per_group = (test_df.assign(_g=groups)
                 .sample(frac=1.0, random_state=SEED)
                 .drop_duplicates("_g"))

chosen = []
for therapy in THERAPY_CLASSES:
    have = sum(therapy in labels[r] for r in chosen)
    pool = [r for r in one_per_group["_row"]
            if r not in chosen and therapy in labels[r]]
    for r in pool[:max(0, MIN_PER_THERAPY - have)]:
        if len(chosen) < N_CASES:
            chosen.append(r)
rest = [r for r in one_per_group["_row"] if r not in chosen]
chosen += rest[:N_CASES - len(chosen)]
chosen = list(rng.permutation(chosen))          # random order for raters

cases = test_df.set_index("_row").loc[chosen]
case_ids = [f"C{i + 1:02d}" for i in range(len(chosen))]

key = pd.DataFrame({"Case_ID": case_ids, "test_row": chosen,
                    "disease_group": cases[group_col].astype(str).to_numpy()})
key.to_csv(OUT_DIR / "case_key_PRIVATE.csv", index=False)


# ------------------------------------------------------------
# EXCEL SHEETS
# ------------------------------------------------------------

def clean_phen(text):
    if pd.isna(text):
        return ""
    return "; ".join(t.strip() for t in re.split(r";", str(text)) if t.strip())


INSTRUCTIONS = [
    "Rehabilitation therapy assignment - independent rating",
    "",
    "For each case, read the gene, condition and phenotypes, and decide which",
    "rehabilitation therapies you would recommend, based on your clinical judgment.",
    "",
    "For EVERY therapy column choose Yes or No from the drop-down list.",
    "More than one therapy may be Yes for a case.",
    "Please rate independently: do not discuss cases with other raters.",
    "Use the Comments column for anything else (e.g. medical or surgical needs).",
    "",
    "Your answers are used only to evaluate a research prototype; they are not",
    "used for patient care.",
]

hdr_fill = PatternFill("solid", fgColor="DDEBF7")
for rater in RATERS:
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Instructions"
    for i, line in enumerate(INSTRUCTIONS, 1):
        ws0.cell(i, 1, line).font = Font(bold=(i == 1), size=12 if i == 1 else 11)
    ws0.cell(len(INSTRUCTIONS) + 2, 1, "Rater name:").font = Font(bold=True)
    ws0.cell(len(INSTRUCTIONS) + 3, 1, "Specialty:").font = Font(bold=True)
    ws0.cell(len(INSTRUCTIONS) + 4, 1, "Years of experience:").font = Font(bold=True)
    ws0.column_dimensions["A"].width = 90

    ws = wb.create_sheet("Cases")
    head = ["Case_ID", "Gene", "Condition", "Phenotypes"] + THERAPY_CLASSES + ["Comments"]
    for j, h in enumerate(head, 1):
        c = ws.cell(1, j, h)
        c.font = Font(bold=True)
        c.fill = hdr_fill
        c.alignment = Alignment(wrap_text=True, vertical="center")
    dv = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
    ws.add_data_validation(dv)
    for i, (cid, (_, r)) in enumerate(zip(case_ids, cases.iterrows()), 2):
        vals = [cid, str(r.get("gene", "")), str(r.get("condition", "")),
                clean_phen(r[phen_col])]
        for j, v in enumerate(vals, 1):
            ws.cell(i, j, v).alignment = Alignment(wrap_text=True, vertical="top")
        for j in range(5, 5 + len(THERAPY_CLASSES)):
            dv.add(ws.cell(i, j))
    widths = [9, 14, 30, 70] + [13] * len(THERAPY_CLASSES) + [30]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    ws.row_dimensions[1].height = 45
    ws.freeze_panes = "E2"
    wb.save(OUT_DIR / f"rating_sheet_{rater}.xlsx")

print(f"{len(chosen)} cases from {key.disease_group.nunique()} disease groups")
print("Therapy coverage in the selected cases (rule labels):")
for t in THERAPY_CLASSES:
    print(f"  {t:32s} {sum(t in labels[r] for r in chosen)}")
print("Saved in:", OUT_DIR)
