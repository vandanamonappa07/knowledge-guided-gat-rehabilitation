from pathlib import Path
import ast
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

RESULT_DIR = BASE_DIR / "results"

GAT_RESULT_FILE = (
    RESULT_DIR
    / "improved_gat"
    / "improved_gat_therapy_results.csv"
)

GRAPHSAGE_RESULT_FILE = (
    RESULT_DIR
    / "hybrid_graphsage"
    / "hybrid_graphsage_therapy_results.csv"
)

SCORE_DIR = (
    BASE_DIR
    / "processed_data"
    / "functional_scores"
)

OUTPUT_DIR = (
    RESULT_DIR
    / "section4_outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. THERAPY ORDER
#
# Ordered according to test-set support
# ============================================================

THERAPY_ORDER = [
    "Cognitive Stimulation Therapy",
    "Physiotherapy",
    "Neurological Rehabilitation",
    "Behavioral Therapy",
    "Auditory Rehabilitation",
    "Speech Therapy",
    "Visual Rehabilitation",
    "Sensory Integration Therapy",
    "Daily Living Skills Training",
]


SHORT_NAMES = {
    "Cognitive Stimulation Therapy": "Cognitive",
    "Physiotherapy": "Physiotherapy",
    "Neurological Rehabilitation": "Neurological",
    "Behavioral Therapy": "Behavioral",
    "Auditory Rehabilitation": "Auditory",
    "Speech Therapy": "Speech",
    "Visual Rehabilitation": "Visual",
    "Sensory Integration Therapy": "Sensory",
    "Daily Living Skills Training": "Daily Living",
}


# ============================================================
# 3. LOAD DATASET SPLITS
# ============================================================

train_df = pd.read_csv(
    SCORE_DIR
    / "train_functional_scores.csv"
)

val_df = pd.read_csv(
    SCORE_DIR
    / "validation_functional_scores.csv"
)

test_df = pd.read_csv(
    SCORE_DIR
    / "test_functional_scores.csv"
)


# ============================================================
# 4. PARSE THERAPY PLAN
# ============================================================

def parse_labels(value):

    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    text = str(value).strip()

    try:
        output = json.loads(text)

    except Exception:
        output = ast.literal_eval(text)

    if isinstance(output, str):
        return [output]

    return list(output)


# ============================================================
# 5. COUNT THERAPY DISTRIBUTION
# ============================================================

def therapy_counts(df):

    counts = {}

    for therapy in THERAPY_ORDER:

        counts[therapy] = (
            df["therapy_plan"]
            .apply(
                lambda labels:
                therapy in parse_labels(labels)
            )
            .sum()
        )

    return counts


train_counts = therapy_counts(
    train_df
)

val_counts = therapy_counts(
    val_df
)

test_counts = therapy_counts(
    test_df
)


distribution_rows = []

for therapy in THERAPY_ORDER:

    distribution_rows.append(
        {
            "Therapy":
                therapy,

            "Train":
                train_counts[therapy],

            "Validation":
                val_counts[therapy],

            "Test":
                test_counts[therapy],

            "Total":
                train_counts[therapy]
                + val_counts[therapy]
                + test_counts[therapy],
        }
    )


distribution_df = pd.DataFrame(
    distribution_rows
)


distribution_df.to_csv(
    OUTPUT_DIR
    / "Table_8_Therapy_Distribution.csv",
    index=False
)


print("\n")
print("=" * 90)
print("TABLE 8 - THERAPY DISTRIBUTION")
print("=" * 90)

print(
    distribution_df.to_string(
        index=False
    )
)


# ============================================================
# 6. FIGURE - THERAPY DISTRIBUTION
# ============================================================

plot_distribution = (
    distribution_df
    .sort_values(
        "Total",
        ascending=True
    )
)


plt.figure(
    figsize=(10, 6)
)

plt.barh(
    [
        SHORT_NAMES[x]
        for x in plot_distribution["Therapy"]
    ],
    plot_distribution["Total"]
)

plt.xlabel(
    "Number of Positive Cases"
)

plt.ylabel(
    "Therapy Category"
)

plt.title(
    "Distribution of Rehabilitation Therapy Categories"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "Figure_Therapy_Distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 7. LOAD GAT RESULTS
# ============================================================

if not GAT_RESULT_FILE.exists():

    raise FileNotFoundError(
        f"GAT result not found:\n"
        f"{GAT_RESULT_FILE}"
    )


gat_df = pd.read_csv(
    GAT_RESULT_FILE
)


# ============================================================
# 8. STANDARDIZE COLUMN NAMES
# ============================================================

gat_df.columns = [
    str(c).strip()
    for c in gat_df.columns
]


# ============================================================
# 9. ORDER GAT RESULTS BY DATASET STRENGTH
# ============================================================

gat_df["Therapy"] = pd.Categorical(
    gat_df["Therapy"],
    categories=THERAPY_ORDER,
    ordered=True
)

gat_df = (
    gat_df
    .sort_values(
        "Therapy"
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# 10. SAVE PAPER-READY GAT TABLE
# ============================================================

gat_table = gat_df[
    [
        "Therapy",
        "Support",
        "Precision",
        "Recall",
        "F1",
        "PR_AUC",
        "ROC_AUC",
    ]
].copy()


for column in [
    "Precision",
    "Recall",
    "F1",
    "PR_AUC",
    "ROC_AUC",
]:

    gat_table[column] = (
        gat_table[column]
        .round(2)
    )


gat_table.to_csv(
    OUTPUT_DIR
    / "Table_9_Hybrid_GAT_Therapy_Results.csv",
    index=False
)


print("\n")
print("=" * 100)
print("TABLE 9 - HYBRID GAT THERAPY RESULTS")
print("=" * 100)

print(
    gat_table.to_string(
        index=False
    )
)


# ============================================================
# 11. FIGURE - GAT F1 BY THERAPY
# ============================================================

gat_plot = (
    gat_table
    .sort_values(
        "Support",
        ascending=True
    )
)


plt.figure(
    figsize=(10, 6)
)

plt.barh(
    [
        SHORT_NAMES[str(x)]
        for x in gat_plot["Therapy"]
    ],
    gat_plot["F1"]
)

plt.xlabel(
    "F1-score (%)"
)

plt.ylabel(
    "Therapy Category"
)

plt.title(
    "Therapy-wise F1-score of the Hybrid GAT"
)

plt.xlim(
    0,
    100
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "Figure_GAT_Therapy_F1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. FIGURE - GAT PRECISION / RECALL / F1
# ============================================================

x = np.arange(
    len(gat_table)
)

width = 0.25


plt.figure(
    figsize=(13, 7)
)


plt.bar(
    x - width,
    gat_table["Precision"],
    width,
    label="Precision"
)

plt.bar(
    x,
    gat_table["Recall"],
    width,
    label="Recall"
)

plt.bar(
    x + width,
    gat_table["F1"],
    width,
    label="F1-score"
)


plt.xticks(
    x,
    [
        SHORT_NAMES[str(x)]
        for x in gat_table["Therapy"]
    ],
    rotation=45,
    ha="right"
)

plt.ylabel(
    "Performance (%)"
)

plt.xlabel(
    "Therapy Category"
)

plt.title(
    "Therapy-wise Precision, Recall and F1-score of Hybrid GAT"
)

plt.ylim(
    0,
    100
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "Figure_GAT_Precision_Recall_F1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. LOAD GRAPHSAGE RESULTS
# ============================================================

if not GRAPHSAGE_RESULT_FILE.exists():

    raise FileNotFoundError(
        f"GraphSAGE result not found:\n"
        f"{GRAPHSAGE_RESULT_FILE}"
    )


sage_df = pd.read_csv(
    GRAPHSAGE_RESULT_FILE
)


sage_df.columns = [
    str(c).strip()
    for c in sage_df.columns
]


sage_df["Therapy"] = pd.Categorical(
    sage_df["Therapy"],
    categories=THERAPY_ORDER,
    ordered=True
)


sage_df = (
    sage_df
    .sort_values(
        "Therapy"
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# 14. GAT VS GRAPHSAGE F1 TABLE
# ============================================================

comparison_df = pd.DataFrame(
    {
        "Therapy":
            THERAPY_ORDER,

        "Support":
            gat_table["Support"]
            .astype(int)
            .to_numpy(),

        "GraphSAGE_F1":
            sage_df["F1"]
            .to_numpy(),

        "GAT_F1":
            gat_table["F1"]
            .to_numpy(),
    }
)


comparison_df[
    "Higher_F1_Model"
] = np.where(
    comparison_df["GAT_F1"]
    > comparison_df["GraphSAGE_F1"],

    "GAT",

    np.where(
        comparison_df["GraphSAGE_F1"]
        > comparison_df["GAT_F1"],

        "GraphSAGE",

        "Equal"
    )
)


comparison_df[
    "GraphSAGE_F1"
] = (
    comparison_df[
        "GraphSAGE_F1"
    ].round(2)
)


comparison_df[
    "GAT_F1"
] = (
    comparison_df[
        "GAT_F1"
    ].round(2)
)


comparison_df.to_csv(
    OUTPUT_DIR
    / "Table_10_GraphSAGE_vs_GAT_F1.csv",
    index=False
)


print("\n")
print("=" * 100)
print("TABLE 10 - GRAPHSAGE VS GAT")
print("=" * 100)

print(
    comparison_df.to_string(
        index=False
    )
)


# ============================================================
# 15. FULL GRAPHSAGE VS GAT COMPARISON
# ============================================================

full_comparison = pd.DataFrame(
    {
        "Therapy":
            THERAPY_ORDER,

        "Support":
            gat_table[
                "Support"
            ].astype(int),

        "GAT_Precision":
            gat_table[
                "Precision"
            ],

        "GraphSAGE_Precision":
            sage_df[
                "Precision"
            ].round(2),

        "GAT_Recall":
            gat_table[
                "Recall"
            ],

        "GraphSAGE_Recall":
            sage_df[
                "Recall"
            ].round(2),

        "GAT_F1":
            gat_table[
                "F1"
            ],

        "GraphSAGE_F1":
            sage_df[
                "F1"
            ].round(2),

        "GAT_PR_AUC":
            gat_table[
                "PR_AUC"
            ],

        "GraphSAGE_PR_AUC":
            sage_df[
                "PR_AUC"
            ].round(2),

        "GAT_ROC_AUC":
            gat_table[
                "ROC_AUC"
            ],

        "GraphSAGE_ROC_AUC":
            sage_df[
                "ROC_AUC"
            ].round(2),
    }
)


full_comparison.to_csv(
    OUTPUT_DIR
    / "Full_GraphSAGE_vs_GAT_Comparison.csv",
    index=False
)


# ============================================================
# 16. FIGURE - GAT VS GRAPHSAGE F1
# ============================================================

x = np.arange(
    len(comparison_df)
)

width = 0.36


plt.figure(
    figsize=(13, 7)
)


plt.bar(
    x - width / 2,
    comparison_df[
        "GraphSAGE_F1"
    ],
    width,
    label="GraphSAGE"
)


plt.bar(
    x + width / 2,
    comparison_df[
        "GAT_F1"
    ],
    width,
    label="GAT"
)


plt.xticks(
    x,
    [
        SHORT_NAMES[x]
        for x
        in comparison_df[
            "Therapy"
        ]
    ],
    rotation=45,
    ha="right"
)


plt.ylabel(
    "F1-score (%)"
)

plt.xlabel(
    "Therapy Category"
)

plt.title(
    "Therapy-wise F1-score Comparison of GraphSAGE and GAT"
)

plt.ylim(
    0,
    100
)

plt.legend()

plt.tight_layout()


plt.savefig(
    OUTPUT_DIR
    / "Figure_GraphSAGE_vs_GAT_F1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 17. ADEQUATELY REPRESENTED CLASSES ONLY
#
# Do not delete rare classes from full results.
# This is an additional analysis table.
# ============================================================

adequate_support = (
    comparison_df[
        "Support"
    ] >= 50
)


adequate_df = (
    comparison_df[
        adequate_support
    ]
    .copy()
)


adequate_df.to_csv(
    OUTPUT_DIR
    / "GraphSAGE_vs_GAT_Adequately_Represented_Classes.csv",
    index=False
)


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 90)
print("SECTION 4 OUTPUT GENERATION COMPLETED")
print("=" * 90)


print(
    "\nOutput directory:"
)

print(
    OUTPUT_DIR
)


print(
    "\nGenerated files:"
)

for file_path in sorted(
    OUTPUT_DIR.iterdir()
):

    print(
        "-",
        file_path.name
    )