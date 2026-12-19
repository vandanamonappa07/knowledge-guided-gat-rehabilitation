from pathlib import Path
import ast
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix
)

from torch_geometric.nn import GATConv


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

FEATURE_DIR = BASE_DIR / "processed_data" / "features"
GRAPH_DIR = BASE_DIR / "processed_data" / "graphs"
SCORE_DIR = BASE_DIR / "processed_data" / "functional_scores"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_FILE = (
    MODEL_DIR
    / "best_gat_model.pt"
)

THRESHOLD_FILE = (
    RESULT_DIR
    / "therapy_thresholds.json"
)


# ============================================================
# THERAPY CLASSES
# ============================================================

THERAPY_CLASSES = [
    "Auditory Rehabilitation",
    "Behavioral Therapy",
    "Cognitive Stimulation Therapy",
    "Daily Living Skills Training",
    "Neurological Rehabilitation",
    "Physiotherapy",
    "Sensory Integration Therapy",
    "Speech Therapy",
    "Visual Rehabilitation",
]

NUM_CLASSES = len(
    THERAPY_CLASSES
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Device:",
    device
)


# ============================================================
# MODEL DEFINITION
# ============================================================

class RehabilitationGAT(nn.Module):

    def __init__(
        self,
        input_dim=771,
        num_classes=9,
        dropout=0.30
    ):

        super().__init__()

        self.dropout = nn.Dropout(
            dropout
        )

        self.gat1 = GATConv(
            input_dim,
            32,
            heads=4,
            concat=True,
            dropout=dropout,
            add_self_loops=False
        )

        self.gat2 = GATConv(
            128,
            32,
            heads=2,
            concat=True,
            dropout=dropout,
            add_self_loops=False
        )

        self.gat3 = GATConv(
            64,
            32,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=False
        )

        self.classifier = nn.Linear(
            32,
            num_classes
        )


    def forward(
        self,
        x,
        edge_index
    ):

        x = self.gat1(
            x,
            edge_index
        )

        x = torch.nn.functional.elu(
            x
        )

        x = self.dropout(
            x
        )

        x = self.gat2(
            x,
            edge_index
        )

        x = torch.nn.functional.elu(
            x
        )

        x = self.dropout(
            x
        )

        x = self.gat3(
            x,
            edge_index
        )

        x = torch.nn.functional.elu(
            x
        )

        x = self.dropout(
            x
        )

        return self.classifier(
            x
        )


# ============================================================
# LOAD MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_FILE,
    map_location=device,
    weights_only=False
)

model = RehabilitationGAT(
    input_dim=771,
    num_classes=NUM_CLASSES,
    dropout=0.30
).to(device)

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model.eval()

print(
    "Loaded best epoch:",
    checkpoint["epoch"]
)


# ============================================================
# LOAD THRESHOLDS
# ============================================================

with open(
    THRESHOLD_FILE,
    "r",
    encoding="utf-8"
) as f:

    threshold_data = json.load(
        f
    )


threshold_dict = (
    threshold_data[
        "thresholds"
    ]
)

thresholds = np.array(
    [
        threshold_dict[
            therapy
        ]
        for therapy
        in THERAPY_CLASSES
    ],
    dtype=np.float32
)


print(
    "\nFrozen thresholds:"
)

for therapy, threshold in zip(
    THERAPY_CLASSES,
    thresholds
):

    print(
        f"{therapy:35s} : "
        f"{threshold:.2f}"
    )


# ============================================================
# LOAD FEATURES
# ============================================================

train_x = np.load(
    FEATURE_DIR
    / "train_features_771.npy"
).astype(np.float32)

test_x = np.load(
    FEATURE_DIR
    / "test_features_771.npy"
).astype(np.float32)


combined_x = np.concatenate(
    [
        train_x,
        test_x
    ],
    axis=0
).astype(np.float32)


x = torch.tensor(
    combined_x,
    dtype=torch.float32,
    device=device
)


# ============================================================
# LOAD TEST GRAPH
# ============================================================

test_edge_np = np.load(
    GRAPH_DIR
    / "test_edge_index.npy"
).astype(np.int64)

edge_index = torch.tensor(
    test_edge_np,
    dtype=torch.long,
    device=device
)


# ============================================================
# LOAD TEST LABELS
# ============================================================

test_df = pd.read_csv(
    SCORE_DIR
    / "test_functional_scores.csv"
)


def parse_therapy_plan(value):

    if isinstance(
        value,
        list
    ):
        return value

    if pd.isna(
        value
    ):
        return []

    text = str(
        value
    ).strip()

    try:

        result = json.loads(
            text
        )

    except Exception:

        result = ast.literal_eval(
            text
        )

    if isinstance(
        result,
        str
    ):
        return [result]

    return list(
        result
    )


class_to_index = {
    therapy: index
    for index, therapy
    in enumerate(
        THERAPY_CLASSES
    )
}


def create_label_matrix(df):

    y = np.zeros(
        (
            len(df),
            NUM_CLASSES
        ),
        dtype=np.int32
    )

    for row_index, value in enumerate(
        df["therapy_plan"]
    ):

        therapies = parse_therapy_plan(
            value
        )

        for therapy in therapies:

            if therapy in class_to_index:

                y[
                    row_index,
                    class_to_index[
                        therapy
                    ]
                ] = 1

    return y


y_true = create_label_matrix(
    test_df
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

N_TRAIN = len(
    train_x
)

N_TEST = len(
    test_x
)


with torch.no_grad():

    all_logits = model(
        x,
        edge_index
    )

    test_logits = all_logits[
        N_TRAIN:
        N_TRAIN + N_TEST
    ]

    y_prob = (
        torch.sigmoid(
            test_logits
        )
        .cpu()
        .numpy()
    )


y_pred = (
    y_prob
    >= thresholds.reshape(
        1,
        -1
    )
).astype(
    np.int32
)


print(
    "\nTest probability shape:",
    y_prob.shape
)

print(
    "Test prediction shape:",
    y_pred.shape
)


# ============================================================
# OVERALL MULTI-LABEL METRICS
# ============================================================

exact_match = accuracy_score(
    y_true,
    y_pred
)

hamming = hamming_loss(
    y_true,
    y_pred
)

micro_precision = precision_score(
    y_true,
    y_pred,
    average="micro",
    zero_division=0
)

micro_recall = recall_score(
    y_true,
    y_pred,
    average="micro",
    zero_division=0
)

micro_f1 = f1_score(
    y_true,
    y_pred,
    average="micro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)


# ============================================================
# ROC-AUC / PR-AUC
# Only classes having both positive and negative test examples
# are valid for ROC-AUC.
# ============================================================

valid_auc_indices = []

for i in range(
    NUM_CLASSES
):

    unique_values = np.unique(
        y_true[:, i]
    )

    if len(
        unique_values
    ) == 2:

        valid_auc_indices.append(
            i
        )


if valid_auc_indices:

    macro_roc_auc = roc_auc_score(
        y_true[
            :,
            valid_auc_indices
        ],
        y_prob[
            :,
            valid_auc_indices
        ],
        average="macro"
    )

    macro_pr_auc = average_precision_score(
        y_true[
            :,
            valid_auc_indices
        ],
        y_prob[
            :,
            valid_auc_indices
        ],
        average="macro"
    )

else:

    macro_roc_auc = np.nan
    macro_pr_auc = np.nan


# ============================================================
# MCC
# ============================================================

mcc_values = []

for i in range(
    NUM_CLASSES
):

    if len(
        np.unique(
            y_true[:, i]
        )
    ) < 2:

        mcc = np.nan

    else:

        mcc = matthews_corrcoef(
            y_true[:, i],
            y_pred[:, i]
        )

    mcc_values.append(
        mcc
    )


mean_mcc = np.nanmean(
    mcc_values
)


# ============================================================
# PRINT OVERALL RESULTS
# ============================================================

print("\n")
print("=" * 75)
print("FINAL FROZEN TEST RESULTS")
print("=" * 75)

print(
    f"Exact Match Accuracy : "
    f"{exact_match * 100:.2f}%"
)

print(
    f"Hamming Loss         : "
    f"{hamming:.4f}"
)

print(
    f"Micro Precision      : "
    f"{micro_precision * 100:.2f}%"
)

print(
    f"Micro Recall         : "
    f"{micro_recall * 100:.2f}%"
)

print(
    f"Micro F1             : "
    f"{micro_f1 * 100:.2f}%"
)

print(
    f"Macro F1             : "
    f"{macro_f1 * 100:.2f}%"
)

print(
    f"Macro ROC-AUC        : "
    f"{macro_roc_auc * 100:.2f}%"
)

print(
    f"Macro PR-AUC         : "
    f"{macro_pr_auc * 100:.2f}%"
)

print(
    f"Mean MCC             : "
    f"{mean_mcc * 100:.2f}%"
)


# ============================================================
# THERAPY-WISE RESULTS
# ============================================================

therapy_rows = []


for i, therapy in enumerate(
    THERAPY_CLASSES
):

    yt = y_true[
        :,
        i
    ]

    yp = y_pred[
        :,
        i
    ]

    prob = y_prob[
        :,
        i
    ]


    precision = precision_score(
        yt,
        yp,
        zero_division=0
    )

    recall = recall_score(
        yt,
        yp,
        zero_division=0
    )

    f1 = f1_score(
        yt,
        yp,
        zero_division=0
    )


    if len(
        np.unique(
            yt
        )
    ) == 2:

        roc_auc = roc_auc_score(
            yt,
            prob
        )

        pr_auc = average_precision_score(
            yt,
            prob
        )

        mcc = matthews_corrcoef(
            yt,
            yp
        )

    else:

        roc_auc = np.nan
        pr_auc = np.nan
        mcc = np.nan


    tn, fp, fn, tp = confusion_matrix(
        yt,
        yp,
        labels=[0, 1]
    ).ravel()


    therapy_rows.append(
        {
            "therapy_category":
                therapy,

            "test_positive_cases":
                int(
                    yt.sum()
                ),

            "threshold":
                float(
                    thresholds[i]
                ),

            "precision":
                precision,

            "recall":
                recall,

            "f1":
                f1,

            "roc_auc":
                roc_auc,

            "pr_auc":
                pr_auc,

            "mcc":
                mcc,

            "tp":
                int(tp),

            "fp":
                int(fp),

            "tn":
                int(tn),

            "fn":
                int(fn),
        }
    )


therapy_df = pd.DataFrame(
    therapy_rows
)


print("\n")
print("=" * 75)
print("THERAPY-WISE TEST RESULTS")
print("=" * 75)

display_df = (
    therapy_df.copy()
)

for column in [
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "mcc",
]:

    display_df[
        column
    ] = (
        display_df[
            column
        ]
        * 100
    ).round(
        2
    )


print(
    display_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

overall_results = pd.DataFrame(
    [
        {
            "exact_match_accuracy":
                exact_match,

            "hamming_loss":
                hamming,

            "micro_precision":
                micro_precision,

            "micro_recall":
                micro_recall,

            "micro_f1":
                micro_f1,

            "macro_f1":
                macro_f1,

            "macro_roc_auc":
                macro_roc_auc,

            "macro_pr_auc":
                macro_pr_auc,

            "mean_mcc":
                mean_mcc,
        }
    ]
)


overall_results.to_csv(
    RESULT_DIR
    / "final_test_metrics.csv",
    index=False
)


therapy_df.to_csv(
    RESULT_DIR
    / "therapy_wise_test_metrics.csv",
    index=False
)


np.save(
    RESULT_DIR
    / "test_probabilities.npy",
    y_prob
)

np.save(
    RESULT_DIR
    / "test_predictions.npy",
    y_pred
)

np.save(
    RESULT_DIR
    / "test_true_labels.npy",
    y_true
)


print("\nResults saved in:")
print(
    RESULT_DIR
)

print(
    "\nFinal test evaluation completed."
)