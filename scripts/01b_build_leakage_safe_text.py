from pathlib import Path
import ast
import json
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

SPLIT_DIR = BASE_DIR / "processed_data" / "splits"

FILES = {
    "train": SPLIT_DIR / "train_dataset.csv",
    "validation": SPLIT_DIR / "validation_dataset.csv",
    "test": SPLIT_DIR / "test_dataset.csv",
}


# ============================================================
# CONVERT SAVED TRIGGER DICTIONARY BACK TO PYTHON DICT
# ============================================================

def parse_trigger_terms(value):

    if pd.isna(value):
        return {}

    if isinstance(value, dict):
        return value

    text = str(value).strip()

    try:
        return json.loads(text)
    except Exception:
        return ast.literal_eval(text)


# ============================================================
# REMOVE EXACT HPO TERMS THAT CREATED THERAPY LABELS
# ============================================================

def remove_trigger_terms(row):

    phenotype_text = str(
        row.get("phenotype_text", "")
    )

    trigger_map = parse_trigger_terms(
        row.get("therapy_trigger_terms", "{}")
    )

    # All HPO terms responsible for target construction
    trigger_terms = set()

    for therapy, terms in trigger_map.items():

        for term in terms:
            trigger_terms.add(
                str(term).strip().lower()
            )

    # Original HPO phenotype terms
    phenotype_terms = [
        term.strip()
        for term in phenotype_text.split(";")
        if term.strip()
    ]

    # Remove exact target-triggering terms
    remaining_terms = [
        term
        for term in phenotype_terms
        if term.lower() not in trigger_terms
    ]

    return "; ".join(remaining_terms)


# ============================================================
# BUILD BIOBERT INPUT
# ============================================================

def build_input_text(row):

    parts = []

    gene = row.get("gene", "")
    condition = row.get("condition", "")
    phenotype = row.get(
        "masked_phenotype_text",
        ""
    )

    if pd.notna(gene) and str(gene).strip():
        parts.append(str(gene).strip())

    if pd.notna(condition) and str(condition).strip():
        parts.append(str(condition).strip())

    if (
        pd.notna(phenotype)
        and str(phenotype).strip()
    ):
        parts.append(str(phenotype).strip())

    return " ".join(parts)


# ============================================================
# PROCESS SPLITS
# ============================================================

for split_name, input_file in FILES.items():

    print("\nProcessing:", split_name)

    df = pd.read_csv(input_file)

    df["masked_phenotype_text"] = df.apply(
        remove_trigger_terms,
        axis=1
    )

    df["input_text"] = df.apply(
        build_input_text,
        axis=1
    )

    # --------------------------------------------------------
    # AUDIT
    # --------------------------------------------------------

    empty_masked = (
        df["masked_phenotype_text"]
        .fillna("")
        .str.strip()
        .eq("")
        .sum()
    )

    print("Rows:", len(df))
    print(
        "Rows with no remaining phenotype terms:",
        empty_masked
    )

    output_file = (
        SPLIT_DIR
        / f"{split_name}_leakage_safe_biobert_input.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("Saved:", output_file)

    print("\nSample:")
    print(
        df[
            [
                "gene",
                "condition",
                "phenotype_text",
                "masked_phenotype_text",
                "input_text",
            ]
        ]
        .head(3)
        .to_string(index=False)
    )


print(
    "\nLeakage-safe BioBERT input files created successfully."
)