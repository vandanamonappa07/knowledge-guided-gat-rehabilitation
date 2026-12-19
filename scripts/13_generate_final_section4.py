# ============================================================
# 13_generate_final_section4.py
#
# Generates paper-ready Section 4 tables and figures
#
# FINAL LEAKAGE-CONTROLLED EXPERIMENT
# ============================================================

from pathlib import Path
import ast
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

RESULT_DIR = BASE_DIR / "results"

OUTPUT_DIR = (
    RESULT_DIR
    / "final_section4"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. INPUT FILES
# ============================================================

SCORE_DIR = (
    BASE_DIR
    / "processed_data"
    / "functional_scores"
)


TRAIN_FILE = (
    SCORE_DIR
    / "train_functional_scores.csv"
)

VAL_FILE = (
    SCORE_DIR
    / "validation_functional_scores.csv"
)

TEST_FILE = (
    SCORE_DIR
    / "test_functional_scores.csv"
)


# ------------------------------------------------------------
# GAT RESULTS
# ------------------------------------------------------------

GAT_FILE = (
    RESULT_DIR
    / "improved_gat"
    / "improved_gat_therapy_results.csv"
)


# ------------------------------------------------------------
# GRAPHSAGE RESULTS
# ------------------------------------------------------------

SAGE_FILE = (
    RESULT_DIR
    / "hybrid_graphsage"
    / "hybrid_graphsage_therapy_results.csv"
)


# ============================================================
# 3. OPTIONAL FILES
#
# Script will automatically use them if they exist.
# ============================================================

TRAINING_HISTORY_FILE = (
    RESULT_DIR
    / "improved_gat"
    / "gat_training_history.csv"
)

ABLATION_FILE = (
    RESULT_DIR
    / "ablation"
    / "final_ablation_results.csv"
)

BASELINE_FILE = (
    RESULT_DIR
    / "baselines"
    / "final_baseline_therapy_results.csv"
)

EXPERT_FILE = (
    RESULT_DIR
    / "expert_validation"
    / "expert_validation_25_cases.csv"
)


# ============================================================
# 4. THERAPY ORDER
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

    "Cognitive Stimulation Therapy":
        "Cognitive",

    "Physiotherapy":
        "Physiotherapy",

    "Neurological Rehabilitation":
        "Neurological",

    "Behavioral Therapy":
        "Behavioral",

    "Auditory Rehabilitation":
        "Auditory",

    "Speech Therapy":
        "Speech",

    "Visual Rehabilitation":
        "Visual",

    "Sensory Integration Therapy":
        "Sensory",

    "Daily Living Skills Training":
        "Daily Living",
}


# ============================================================
# 5. HELPER: PARSE THERAPY PLAN
# ============================================================

def parse_labels(value):

    if isinstance(value, list):

        return value


    if pd.isna(value):

        return []


    text = str(
        value
    ).strip()


    try:

        output = json.loads(
            text
        )

    except Exception:

        output = ast.literal_eval(
            text
        )


    if isinstance(
        output,
        str
    ):

        return [output]


    return list(
        output
    )


# ============================================================
# 6. LOAD SPLITS
# ============================================================

print("\nLoading datasets...")


train_df = pd.read_csv(
    TRAIN_FILE
)

val_df = pd.read_csv(
    VAL_FILE
)

test_df = pd.read_csv(
    TEST_FILE
)


print(
    "Train:",
    len(train_df)
)

print(
    "Validation:",
    len(val_df)
)

print(
    "Test:",
    len(test_df)
)


# ============================================================
# 7. THERAPY COUNTS
# ============================================================

def get_counts(df):

    result = {}

    for therapy in THERAPY_ORDER:

        count = (
            df["therapy_plan"]
            .apply(
                lambda x:
                    therapy
                    in parse_labels(x)
            )
            .sum()
        )

        result[
            therapy
        ] = int(
            count
        )

    return result


train_counts = get_counts(
    train_df
)

val_counts = get_counts(
    val_df
)

test_counts = get_counts(
    test_df
)


distribution_rows = []


for therapy in THERAPY_ORDER:

    distribution_rows.append(
        {
            "Therapy":
                therapy,

            "Train":
                train_counts[
                    therapy
                ],

            "Validation":
                val_counts[
                    therapy
                ],

            "Test":
                test_counts[
                    therapy
                ],

            "Total":
                (
                    train_counts[
                        therapy
                    ]
                    +
                    val_counts[
                        therapy
                    ]
                    +
                    test_counts[
                        therapy
                    ]
                ),
        }
    )


distribution_df = pd.DataFrame(
    distribution_rows
)


# ============================================================
# 8. SAVE THERAPY DISTRIBUTION TABLE
# ============================================================

distribution_file = (
    OUTPUT_DIR
    / "Table_8_Therapy_Distribution.csv"
)


distribution_df.to_csv(
    distribution_file,
    index=False
)


print("\n")
print("=" * 90)

print(
    "THERAPY DISTRIBUTION"
)

print("=" * 90)


print(
    distribution_df.to_string(
        index=False
    )
)


# ============================================================
# 9. FIGURE: THERAPY DISTRIBUTION
# ============================================================

plot_df = (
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
        for x
        in plot_df[
            "Therapy"
        ]
    ],

    plot_df[
        "Total"
    ]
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
# 10. LOAD GAT RESULTS
# ============================================================

if not GAT_FILE.exists():

    raise FileNotFoundError(
        f"\nGAT results not found:\n"
        f"{GAT_FILE}"
    )


gat_df = pd.read_csv(
    GAT_FILE
)


gat_df.columns = [
    str(c).strip()
    for c in gat_df.columns
]


# ============================================================
# 11. ORDER GAT RESULTS BY SUPPORT
# ============================================================

gat_df[
    "Therapy"
] = pd.Categorical(

    gat_df[
        "Therapy"
    ],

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
# 12. PAPER-READY GAT TABLE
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


metric_columns = [

    "Precision",

    "Recall",

    "F1",

    "PR_AUC",

    "ROC_AUC",
]


for col in metric_columns:

    gat_table[col] = (
        gat_table[col]
        .round(2)
    )


gat_table.to_csv(

    OUTPUT_DIR
    / "Table_9_Final_GAT_Therapy_Performance.csv",

    index=False
)


print("\n")
print("=" * 105)

print(
    "FINAL GAT THERAPY-WISE RESULTS"
)

print("=" * 105)


print(
    gat_table.to_string(
        index=False
    )
)


# ============================================================
# 13. FIGURE 7:
# PRECISION / RECALL / F1
# ============================================================

x = np.arange(
    len(
        gat_table
    )
)

width = 0.25


plt.figure(
    figsize=(13, 7)
)


plt.bar(

    x - width,

    gat_table[
        "Precision"
    ],

    width,

    label="Precision"
)


plt.bar(

    x,

    gat_table[
        "Recall"
    ],

    width,

    label="Recall"
)


plt.bar(

    x + width,

    gat_table[
        "F1"
    ],

    width,

    label="F1-score"
)


plt.xticks(

    x,

    [
        SHORT_NAMES[
            str(therapy)
        ]

        for therapy
        in gat_table[
            "Therapy"
        ]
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
    "Therapy-wise Performance of the Proposed BioBERT-GAT Framework"
)

plt.ylim(
    0,
    100
)

plt.legend()

plt.tight_layout()


plt.savefig(

    OUTPUT_DIR
    / "Figure_7_GAT_Precision_Recall_F1.png",

    dpi=300,

    bbox_inches="tight"
)


plt.close()


# ============================================================
# 14. FIGURE:
# SUPPORT VS F1
#
# Useful for class imbalance discussion
# ============================================================

plt.figure(
    figsize=(9, 6)
)


plt.scatter(

    gat_table[
        "Support"
    ],

    gat_table[
        "F1"
    ]
)


for _, row in gat_table.iterrows():

    plt.annotate(

        SHORT_NAMES[
            str(
                row[
                    "Therapy"
                ]
            )
        ],

        (
            row[
                "Support"
            ],

            row[
                "F1"
            ]
        )
    )


plt.xlabel(
    "Number of Positive Test Cases"
)

plt.ylabel(
    "F1-score (%)"
)

plt.title(
    "Relationship Between Test Support and Therapy-wise F1-score"
)

plt.ylim(
    0,
    100
)

plt.tight_layout()


plt.savefig(

    OUTPUT_DIR
    / "Figure_Support_vs_GAT_F1.png",

    dpi=300,

    bbox_inches="tight"
)


plt.close()


# ============================================================
# 15. LOAD GRAPHSAGE
# ============================================================

if not SAGE_FILE.exists():

    raise FileNotFoundError(
        f"\nGraphSAGE results not found:\n"
        f"{SAGE_FILE}"
    )


sage_df = pd.read_csv(
    SAGE_FILE
)


sage_df.columns = [

    str(c).strip()

    for c in sage_df.columns
]


sage_df[
    "Therapy"
] = pd.Categorical(

    sage_df[
        "Therapy"
    ],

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
# 16. GAT VS GRAPHSAGE TABLE
# ============================================================

graph_comparison = pd.DataFrame(
    {
        "Therapy":
            THERAPY_ORDER,

        "Support":
            gat_table[
                "Support"
            ].astype(
                int
            ),

        "GraphSAGE_Precision":
            sage_df[
                "Precision"
            ].round(2),

        "GAT_Precision":
            gat_table[
                "Precision"
            ],

        "GraphSAGE_Recall":
            sage_df[
                "Recall"
            ].round(2),

        "GAT_Recall":
            gat_table[
                "Recall"
            ],

        "GraphSAGE_F1":
            sage_df[
                "F1"
            ].round(2),

        "GAT_F1":
            gat_table[
                "F1"
            ],

        "GraphSAGE_PR_AUC":
            sage_df[
                "PR_AUC"
            ].round(2),

        "GAT_PR_AUC":
            gat_table[
                "PR_AUC"
            ],

        "GraphSAGE_ROC_AUC":
            sage_df[
                "ROC_AUC"
            ].round(2),

        "GAT_ROC_AUC":
            gat_table[
                "ROC_AUC"
            ],
    }
)


graph_comparison.to_csv(

    OUTPUT_DIR
    / "Table_10_Full_GraphSAGE_vs_GAT.csv",

    index=False
)


# ============================================================
# 17. SMALL F1 COMPARISON TABLE
# ============================================================

f1_comparison = graph_comparison[
    [
        "Therapy",
        "Support",
        "GraphSAGE_F1",
        "GAT_F1",
    ]
].copy()


def winner(row):

    if row["GAT_F1"] > row["GraphSAGE_F1"]:

        return "GAT"

    elif row["GraphSAGE_F1"] > row["GAT_F1"]:

        return "GraphSAGE"

    return "Equal"


f1_comparison[
    "Higher_F1"
] = f1_comparison.apply(
    winner,
    axis=1
)


f1_comparison.to_csv(

    OUTPUT_DIR
    / "Table_10_GraphSAGE_vs_GAT_F1.csv",

    index=False
)


print("\n")
print("=" * 100)

print(
    "GRAPHSAGE VS GAT - F1"
)

print("=" * 100)


print(
    f1_comparison.to_string(
        index=False
    )
)


# ============================================================
# 18. FIGURE 8:
# GRAPHSAGE VS GAT F1
# ============================================================

x = np.arange(
    len(
        f1_comparison
    )
)

width = 0.36


plt.figure(
    figsize=(13, 7)
)


plt.bar(

    x - width / 2,

    f1_comparison[
        "GraphSAGE_F1"
    ],

    width,

    label="GraphSAGE"
)


plt.bar(

    x + width / 2,

    f1_comparison[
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
        in f1_comparison[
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
    / "Figure_8_GraphSAGE_vs_GAT_F1.png",

    dpi=300,

    bbox_inches="tight"
)


plt.close()


# ============================================================
# 19. ADEQUATELY REPRESENTED CLASSES
#
# support >= 50
# ============================================================

adequate_graph = graph_comparison[
    graph_comparison[
        "Support"
    ] >= 50
].copy()


adequate_graph.to_csv(

    OUTPUT_DIR
    / "GraphSAGE_vs_GAT_Support_50_or_More.csv",

    index=False
)


# ============================================================
# 20. FIGURE 6:
# TRAINING / VALIDATION CURVE
#
# OPTIONAL:
# expects:
#
# Epoch
# Train_Loss
# Validation_Loss
#
# ============================================================

if TRAINING_HISTORY_FILE.exists():

    history = pd.read_csv(
        TRAINING_HISTORY_FILE
    )


    print(
        "\nTraining history found."
    )


    plt.figure(
        figsize=(8, 5)
    )


    if (
        "Train_Loss"
        in history.columns
    ):

        plt.plot(

            history[
                "Epoch"
            ],

            history[
                "Train_Loss"
            ],

            label="Training Loss"
        )


    if (
        "Validation_Loss"
        in history.columns
    ):

        plt.plot(

            history[
                "Epoch"
            ],

            history[
                "Validation_Loss"
            ],

            label="Validation Loss"
        )


    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.title(
        "Training and Validation Performance of BioBERT-GAT"
    )

    plt.legend()

    plt.tight_layout()


    plt.savefig(

        OUTPUT_DIR
        / "Figure_6_GAT_Training_Validation_Curve.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close()


else:

    print(
        "\nFigure 6 not generated:"
    )

    print(
        "GAT training history file is not available yet."
    )


# ============================================================
# 21. ABLATION STUDY
#
# OPTIONAL
#
# Expected file:
#
# final_ablation_results.csv
#
# Columns:
#
# Model
# Micro_Precision
# Micro_Recall
# Micro_F1
# Hamming_Loss
#
# ============================================================

if ABLATION_FILE.exists():

    ablation_df = pd.read_csv(
        ABLATION_FILE
    )


    ablation_df.to_csv(

        OUTPUT_DIR
        / "Table_11_Final_Ablation.csv",

        index=False
    )


    x = np.arange(
        len(
            ablation_df
        )
    )


    width = 0.25


    plt.figure(
        figsize=(11, 6)
    )


    plt.bar(

        x - width,

        ablation_df[
            "Micro_Precision"
        ],

        width,

        label="Micro Precision"
    )


    plt.bar(

        x,

        ablation_df[
            "Micro_Recall"
        ],

        width,

        label="Micro Recall"
    )


    plt.bar(

        x + width,

        ablation_df[
            "Micro_F1"
        ],

        width,

        label="Micro F1"
    )


    plt.xticks(

        x,

        ablation_df[
            "Model"
        ],

        rotation=25,

        ha="right"
    )


    plt.ylabel(
        "Performance (%)"
    )

    plt.title(
        "Ablation Study of Functional Assessment Features"
    )

    plt.ylim(
        0,
        100
    )

    plt.legend()

    plt.tight_layout()


    plt.savefig(

        OUTPUT_DIR
        / "Figure_9_Final_Ablation.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close()


else:

    print(
        "\nAblation results not available yet."
    )

    print(
        "Figure 9 and ablation table skipped."
    )


# ============================================================
# 22. BASELINE COMPARISON
#
# OPTIONAL
#
# Expected long-form CSV columns:
#
# Model
# Therapy
# Support
# Precision
# Recall
# F1
# PR_AUC
# ROC_AUC
# ============================================================

if BASELINE_FILE.exists():

    baseline_df = pd.read_csv(
        BASELINE_FILE
    )


    # --------------------------------------------------------
    # Add graph results
    # --------------------------------------------------------

    gat_long = gat_table.copy()

    gat_long[
        "Model"
    ] = "GAT"


    sage_long = sage_df[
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


    sage_long[
        "Model"
    ] = "GraphSAGE"


    combined_models = pd.concat(

        [
            baseline_df,
            sage_long,
            gat_long,
        ],

        ignore_index=True
    )


    combined_models.to_csv(

        OUTPUT_DIR
        / "Table_12_All_Model_Therapy_Results.csv",

        index=False
    )


    # --------------------------------------------------------
    # F1 table
    # --------------------------------------------------------

    supported = combined_models[
        combined_models[
            "Support"
        ] >= 50
    ].copy()


    f1_pivot = supported.pivot_table(

        index="Therapy",

        columns="Model",

        values="F1"
    )


    f1_pivot = f1_pivot.reindex(
        THERAPY_ORDER
    )


    f1_pivot.to_csv(

        OUTPUT_DIR
        / "Table_12_RF_MLP_GraphSAGE_GAT_F1.csv"
    )


    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    ax = f1_pivot.plot(
        kind="bar",
        figsize=(13, 7)
    )


    ax.set_ylabel(
        "F1-score (%)"
    )

    ax.set_xlabel(
        "Therapy Category"
    )

    ax.set_title(
        "Comparison of Machine Learning and Graph-Based Models"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.ylim(
        0,
        100
    )

    plt.tight_layout()


    plt.savefig(

        OUTPUT_DIR
        / "Figure_Model_Comparison_F1.png",

        dpi=300,

        bbox_inches="tight"
    )


    plt.close()


else:

    print(
        "\nFinal RF / MLP / LR baseline file not available."
    )

    print(
        "Final baseline comparison skipped."
    )


# ============================================================
# 23. EXPERT VALIDATION
#
# OPTIONAL
#
# No values are invented.
# ============================================================

if EXPERT_FILE.exists():

    expert_df = pd.read_csv(
        EXPERT_FILE
    )


    expert_df.to_csv(

        OUTPUT_DIR
        / "Table_Expert_Validation_25_Cases.csv",

        index=False
    )


    print(
        "\nExpert-validation table generated."
    )


else:

    print(
        "\n25-case expert-validation file not found."
    )

    print(
        "Expert validation output skipped."
    )


# ============================================================
# 24. SUMMARY TEXT FILE
# ============================================================

summary_file = (
    OUTPUT_DIR
    / "section4_summary.txt"
)


with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "FINAL SECTION 4 DATA SUMMARY\n"
    )

    f.write(
        "=" * 60
        + "\n\n"
    )

    f.write(
        f"Total cases: "
        f"{len(train_df) + len(val_df) + len(test_df)}\n"
    )

    f.write(
        f"Training cases: "
        f"{len(train_df)}\n"
    )

    f.write(
        f"Validation cases: "
        f"{len(val_df)}\n"
    )

    f.write(
        f"Test cases: "
        f"{len(test_df)}\n\n"
    )


    f.write(
        "THERAPY-WISE FINAL GAT RESULTS\n"
    )

    f.write(
        "-" * 60
        + "\n"
    )


    f.write(
        gat_table.to_string(
            index=False
        )
    )


    f.write(
        "\n\nGRAPHSAGE VS GAT\n"
    )

    f.write(
        "-" * 60
        + "\n"
    )


    f.write(
        f1_comparison.to_string(
            index=False
        )
    )


# ============================================================
# 25. FINAL OUTPUT LIST
# ============================================================

print("\n")
print("=" * 90)

print(
    "SECTION 4 OUTPUT GENERATION COMPLETED"
)

print("=" * 90)


print(
    "\nSaved in:"
)

print(
    OUTPUT_DIR
)


print(
    "\nFiles generated:"
)


for file_path in sorted(
    OUTPUT_DIR.iterdir()
):

    print(
        " -",
        file_path.name
    )