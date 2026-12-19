from pathlib import Path
import json
import ast

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

SPLIT_DIR = BASE_DIR / "processed_data" / "splits"

OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / "functional_scores"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FILES = {
    "train":
        SPLIT_DIR
        / "train_leakage_safe_biobert_input.csv",

    "validation":
        SPLIT_DIR
        / "validation_leakage_safe_biobert_input.csv",

    "test":
        SPLIT_DIR
        / "test_leakage_safe_biobert_input.csv",
}


# ============================================================
# FUNCTIONAL-DOMAIN PHENOTYPE TERMS
#
# IMPORTANT:
# These terms are applied ONLY to masked_phenotype_text.
# The exact HPO terms that generated therapy_plan have already
# been removed before this script is executed.
#
# These are NOT clinical diagnostic scores.
# They are deterministic simulated functional-burden features.
# ============================================================

MEMORY_TERMS = {
    "amnesia",
    "anterograde amnesia",
    "retrograde amnesia",
    "forgetfulness",
    "confusion",
    "dementia",
    "cognitive decline",
    "mental deterioration",
    "developmental regression",
    "loss of acquired skills",
}


BALANCE_TERMS = {
    "gait disturbance",
    "gait imbalance",
    "unsteady gait",
    "frequent falls",
    "difficulty walking",
    "inability to walk",
    "delayed ability to walk",
    "poor head control",
    "dysmetria",
    "intention tremor",
    "postural instability",
    "spastic gait",
    "steppage gait",
    "broad-based gait",
    "impaired tandem gait",
}


REACTION_TERMS = {
    "bradykinesia",
    "psychomotor retardation",
    "lethargy",
    "reduced responsiveness",
    "reduced eye contact",
    "poor visual behavior for age",
    "abnormal nonverbal communicative behavior",
    "attention deficit",
    "inattention",
    "slow pupillary light response",
}


# ============================================================
# TEXT PROCESSING
# ============================================================

def phenotype_set(text):

    if pd.isna(text):
        return set()

    return {
        term.strip().lower()
        for term in str(text).split(";")
        if term.strip()
    }


# ============================================================
# COUNT DOMAIN-SPECIFIC IMPAIRMENT TERMS
# ============================================================

def domain_count(text, term_set):

    phenotypes = phenotype_set(text)

    return len(
        phenotypes.intersection(term_set)
    )


# ============================================================
# CONVERT COUNTS TO SIMULATED 0-100 SCORES
#
# We avoid arbitrary phenotype-specific clinical weights.
#
# Score construction:
#
# count = 0  -> 100
# increasing count -> lower score
#
# Scaling reference is estimated from TRAIN only.
# ============================================================

def derive_reference(counts):

    positive = counts[counts > 0]

    if len(positive) == 0:
        return 1.0

    # Robust training-only reference
    reference = np.percentile(
        positive,
        95
    )

    return max(
        float(reference),
        1.0
    )


def count_to_score(counts, reference):

    scores = (
        100.0
        * (
            1.0
            - np.minimum(
                counts / reference,
                1.0
            )
        )
    )

    return np.round(
        scores,
        2
    )


# ============================================================
# LOAD ALL THREE SPLITS
# ============================================================

datasets = {}

for split_name, file_path in FILES.items():

    print(
        "\nLoading:",
        split_name
    )

    df = pd.read_csv(
        file_path
    )

    required = [
        "masked_phenotype_text",
        "therapy_trigger_terms",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{split_name}: missing columns {missing}"
        )

    datasets[split_name] = df


# ============================================================
# SAFETY CHECK:
# CONFIRM THERAPY TRIGGER TERMS ARE NOT PRESENT
# IN masked_phenotype_text
# ============================================================

def parse_trigger_map(value):

    if pd.isna(value):
        return {}

    if isinstance(value, dict):
        return value

    text = str(value)

    try:
        return json.loads(text)

    except Exception:
        return ast.literal_eval(text)


def has_trigger_leakage(row):

    remaining = phenotype_set(
        row["masked_phenotype_text"]
    )

    trigger_map = parse_trigger_map(
        row["therapy_trigger_terms"]
    )

    triggers = set()

    for terms in trigger_map.values():

        for term in terms:
            triggers.add(
                str(term)
                .strip()
                .lower()
            )

    return len(
        remaining.intersection(triggers)
    ) > 0


for split_name, df in datasets.items():

    leakage_count = (
        df.apply(
            has_trigger_leakage,
            axis=1
        )
        .sum()
    )

    print(
        f"{split_name} trigger-term leakage:",
        leakage_count
    )

    if leakage_count != 0:

        raise ValueError(
            f"Trigger leakage detected in "
            f"{split_name}"
        )


# ============================================================
# GENERATE RAW DOMAIN COUNTS
# ============================================================

for split_name, df in datasets.items():

    df["memory_impairment_count"] = (
        df["masked_phenotype_text"]
        .apply(
            lambda x:
            domain_count(
                x,
                MEMORY_TERMS
            )
        )
    )

    df["balance_impairment_count"] = (
        df["masked_phenotype_text"]
        .apply(
            lambda x:
            domain_count(
                x,
                BALANCE_TERMS
            )
        )
    )

    df["reaction_impairment_count"] = (
        df["masked_phenotype_text"]
        .apply(
            lambda x:
            domain_count(
                x,
                REACTION_TERMS
            )
        )
    )


# ============================================================
# DERIVE NORMALIZATION REFERENCES FROM TRAIN ONLY
# ============================================================

train_df = datasets["train"]

memory_reference = derive_reference(
    train_df["memory_impairment_count"]
    .to_numpy(dtype=float)
)

balance_reference = derive_reference(
    train_df["balance_impairment_count"]
    .to_numpy(dtype=float)
)

reaction_reference = derive_reference(
    train_df["reaction_impairment_count"]
    .to_numpy(dtype=float)
)


print("\nTraining-derived references:")

print(
    "Memory:",
    memory_reference
)

print(
    "Balance:",
    balance_reference
)

print(
    "Reaction:",
    reaction_reference
)


# ============================================================
# CONVERT COUNTS TO SCORES
# ============================================================

for split_name, df in datasets.items():

    df["memory_score"] = count_to_score(
        df["memory_impairment_count"]
        .to_numpy(dtype=float),
        memory_reference
    )

    df["balance_score"] = count_to_score(
        df["balance_impairment_count"]
        .to_numpy(dtype=float),
        balance_reference
    )

    df["reaction_score"] = count_to_score(
        df["reaction_impairment_count"]
        .to_numpy(dtype=float),
        reaction_reference
    )


# ============================================================
# SAVE REFERENCES FOR REPRODUCIBILITY
# ============================================================

reference_file = (
    OUTPUT_DIR
    / "functional_score_reference.json"
)

with open(
    reference_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "memory_reference":
                memory_reference,

            "balance_reference":
                balance_reference,

            "reaction_reference":
                reaction_reference,

            "score_definition":
                "100 * (1 - min(domain_count/reference, 1))",

            "reference_source":
                "95th percentile of positive domain counts "
                "in training data only"
        },
        f,
        indent=4
    )


# ============================================================
# SAVE DATASETS
# ============================================================

for split_name, df in datasets.items():

    output_file = (
        OUTPUT_DIR
        / f"{split_name}_functional_scores.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print(
        "\nSaved:",
        output_file
    )


# ============================================================
# AUDIT SCORE DISTRIBUTIONS
# ============================================================

for split_name, df in datasets.items():

    print("\n" + "=" * 65)

    print(
        split_name.upper()
    )

    print("=" * 65)

    print(
        df[
            [
                "memory_score",
                "balance_score",
                "reaction_score",
            ]
        ].describe()
    )

    print(
        "\nCases with impairment indicators:"
    )

    print(
        "Memory:",
        (
            df[
                "memory_impairment_count"
            ] > 0
        ).sum()
    )

    print(
        "Balance:",
        (
            df[
                "balance_impairment_count"
            ] > 0
        ).sum()
    )

    print(
        "Reaction:",
        (
            df[
                "reaction_impairment_count"
            ] > 0
        ).sum()
    )


print(
    "\nFunctional-score generation completed."
)