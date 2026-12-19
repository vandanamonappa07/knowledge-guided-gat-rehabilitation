from pathlib import Path
import ast
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import f1_score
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

RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "best_gat_model.pt"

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

NUM_CLASSES = len(THERAPY_CLASSES)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# ============================================================
# MODEL
# ============================================================

class RehabilitationGAT(nn.Module):

    def __init__(
        self,
        input_dim=771,
        num_classes=9,
        dropout=0.30
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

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

        x = torch.nn.functional.elu(x)
        x = self.dropout(x)

        x = self.gat2(
            x,
            edge_index
        )

        x = torch.nn.functional.elu(x)
        x = self.dropout(x)

        x = self.gat3(
            x,
            edge_index
        )

        x = torch.nn.functional.elu(x)
        x = self.dropout(x)

        return self.classifier(x)


# ============================================================
# LOAD CHECKPOINT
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
    checkpoint["model_state_dict"]
)

model.eval()

print(
    "Loaded best epoch:",
    checkpoint["epoch"]
)


# ============================================================
# LOAD FEATURES
# ============================================================

train_x = np.load(
    FEATURE_DIR / "train_features_771.npy"
).astype(np.float32)

val_x = np.load(
    FEATURE_DIR / "validation_features_771.npy"
).astype(np.float32)


combined_x = np.concatenate(
    [
        train_x,
        val_x
    ],
    axis=0
)


x = torch.tensor(
    combined_x,
    dtype=torch.float32,
    device=device
)


# ============================================================
# LOAD VALIDATION GRAPH
# ============================================================

edge_index_np = np.load(
    GRAPH_DIR
    / "validation_edge_index.npy"
).astype(np.int64)

edge_index = torch.tensor(
    edge_index_np,
    dtype=torch.long,
    device=device
)


# ============================================================
# LOAD VALIDATION LABELS
# ============================================================

val_df = pd.read_csv(
    SCORE_DIR
    / "validation_functional_scores.csv"
)


def parse_therapy_plan(value):

    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    text = str(value).strip()

    try:
        result = json.loads(text)

    except Exception:
        result = ast.literal_eval(text)

    if isinstance(result, str):
        return [result]

    return list(result)


class_to_index = {
    therapy: index
    for index, therapy
    in enumerate(THERAPY_CLASSES)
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
                    class_to_index[therapy]
                ] = 1

    return y


val_y = create_label_matrix(
    val_df
)


# ============================================================
# MODEL PROBABILITIES
# ============================================================

N_TRAIN = len(train_x)
N_VAL = len(val_x)

with torch.no_grad():

    logits = model(
        x,
        edge_index
    )

    val_logits = logits[
        N_TRAIN:
        N_TRAIN + N_VAL
    ]

    val_probabilities = (
        torch.sigmoid(
            val_logits
        )
        .cpu()
        .numpy()
    )


print(
    "Validation probability shape:",
    val_probabilities.shape
)


# ============================================================
# THRESHOLD SEARCH
#
# Optimize F1 independently for each therapy
# using VALIDATION ONLY.
# ============================================================

candidate_thresholds = np.arange(
    0.05,
    0.96,
    0.01
)


best_thresholds = {}
threshold_rows = []


for class_index, therapy in enumerate(
    THERAPY_CLASSES
):

    y_true = val_y[
        :,
        class_index
    ]

    y_prob = val_probabilities[
        :,
        class_index
    ]


    best_threshold = 0.50
    best_f1 = -1.0


    for threshold in candidate_thresholds:

        y_pred = (
            y_prob >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score

            best_threshold = float(
                threshold
            )


    best_thresholds[
        therapy
    ] = round(
        best_threshold,
        2
    )


    threshold_rows.append(
        {
            "therapy_category":
                therapy,

            "validation_positive_cases":
                int(y_true.sum()),

            "optimal_threshold":
                round(
                    best_threshold,
                    2
                ),

            "validation_f1":
                round(
                    best_f1,
                    4
                )
        }
    )


# ============================================================
# RESULTS
# ============================================================

threshold_df = pd.DataFrame(
    threshold_rows
)


print("\n")
print("=" * 75)
print("VALIDATION-OPTIMIZED THRESHOLDS")
print("=" * 75)

print(
    threshold_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

with open(
    THRESHOLD_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "selection_dataset":
                "validation",

            "optimization_metric":
                "per-class F1",

            "thresholds":
                best_thresholds
        },
        f,
        indent=4
    )


threshold_df.to_csv(
    RESULT_DIR
    / "validation_threshold_results.csv",
    index=False
)


print(
    "\nThresholds saved:",
    THRESHOLD_FILE
)

print(
    "\nIMPORTANT:"
)

print(
    "Test labels were not used "
    "for threshold selection."
)

print(
    "These thresholds must now be frozen "
    "for final test evaluation."
)