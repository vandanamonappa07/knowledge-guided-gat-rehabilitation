from pathlib import Path
import ast
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from torch_geometric.nn import GATConv


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

EMBEDDING_DIR = (
    BASE_DIR
    / "processed_data"
    / "embeddings_leakage_safe"
)

SCORE_DIR = (
    BASE_DIR
    / "processed_data"
    / "functional_scores"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
)

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "gat_optimization"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. THERAPY CLASSES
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

class_to_index = {
    therapy: i
    for i, therapy in enumerate(THERAPY_CLASSES)
}


# ============================================================
# 4. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# ============================================================
# 5. LOAD BIOBERT EMBEDDINGS
# ============================================================

train_embeddings = np.load(
    EMBEDDING_DIR
    / "train_biobert_embeddings.npy"
).astype(np.float32)

val_embeddings = np.load(
    EMBEDDING_DIR
    / "validation_biobert_embeddings.npy"
).astype(np.float32)

print("Train embeddings:", train_embeddings.shape)
print("Validation embeddings:", val_embeddings.shape)


# ============================================================
# 6. LOAD FUNCTIONAL SCORES
# ============================================================

train_df = pd.read_csv(
    SCORE_DIR
    / "train_functional_scores.csv"
)

val_df = pd.read_csv(
    SCORE_DIR
    / "validation_functional_scores.csv"
)

score_columns = [
    "memory_score",
    "balance_score",
    "reaction_score",
]

train_scores_raw = (
    train_df[score_columns]
    .astype(float)
    .to_numpy()
)

val_scores_raw = (
    val_df[score_columns]
    .astype(float)
    .to_numpy()
)


# ============================================================
# 7. LOAD EXISTING TRAIN-FITTED SCALER
# ============================================================

SCALER_FILE = (
    MODEL_DIR
    / "functional_score_scaler.joblib"
)

scaler = joblib.load(
    SCALER_FILE
)

train_scores = scaler.transform(
    train_scores_raw
).astype(np.float32)

val_scores = scaler.transform(
    val_scores_raw
).astype(np.float32)


# ============================================================
# 8. CREATE 771-D NODE FEATURES
# ============================================================

train_features = np.concatenate(
    [
        train_embeddings,
        train_scores
    ],
    axis=1
).astype(np.float32)

val_features = np.concatenate(
    [
        val_embeddings,
        val_scores
    ],
    axis=1
).astype(np.float32)

assert train_features.shape[1] == 771
assert val_features.shape[1] == 771


# ============================================================
# 9. LABEL PARSING
# ============================================================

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


def create_label_matrix(df):

    y = np.zeros(
        (
            len(df),
            NUM_CLASSES
        ),
        dtype=np.float32
    )

    for row_index, value in enumerate(
        df["therapy_plan"]
    ):

        therapies = parse_therapy_plan(value)

        for therapy in therapies:

            therapy = str(therapy).strip()

            if therapy in class_to_index:

                y[
                    row_index,
                    class_to_index[therapy]
                ] = 1.0

    return y


train_y_np = create_label_matrix(
    train_df
)

val_y_np = create_label_matrix(
    val_df
)


# ============================================================
# 10. NORMALIZED REPRESENTATIONS FOR GRAPH SEARCH
# ============================================================

train_embedding_norm = normalize(
    train_embeddings,
    norm="l2"
).astype(np.float32)

val_embedding_norm = normalize(
    val_embeddings,
    norm="l2"
).astype(np.float32)

train_score_norm = normalize(
    train_scores,
    norm="l2"
).astype(np.float32)

val_score_norm = normalize(
    val_scores,
    norm="l2"
).astype(np.float32)


# ============================================================
# 11. GRAPH CONSTRUCTION
# ============================================================

def build_graphs(
    top_k,
    biobert_weight,
    functional_weight
):

    train_graph_features = np.concatenate(
        [
            train_embedding_norm * biobert_weight,
            train_score_norm * functional_weight,
        ],
        axis=1
    ).astype(np.float32)

    val_graph_features = np.concatenate(
        [
            val_embedding_norm * biobert_weight,
            val_score_norm * functional_weight,
        ],
        axis=1
    ).astype(np.float32)


    # --------------------------------------------------------
    # TRAIN GRAPH
    # --------------------------------------------------------

    neighbor_count = min(
        top_k + 1,
        len(train_graph_features)
    )

    knn = NearestNeighbors(
        n_neighbors=neighbor_count,
        metric="cosine",
        algorithm="brute"
    )

    knn.fit(
        train_graph_features
    )

    _, neighbor_indices = knn.kneighbors(
        train_graph_features
    )

    train_edges = set()

    for node_index, neighbors in enumerate(
        neighbor_indices
    ):

        train_edges.add(
            (
                node_index,
                node_index
            )
        )

        for neighbor in neighbors:

            neighbor = int(neighbor)

            if neighbor == node_index:
                continue

            train_edges.add(
                (
                    node_index,
                    neighbor
                )
            )

            train_edges.add(
                (
                    neighbor,
                    node_index
                )
            )

    train_edge_index = np.asarray(
        sorted(train_edges),
        dtype=np.int64
    ).T


    # --------------------------------------------------------
    # VALIDATION GRAPH
    # Train nodes + validation nodes
    # Validation nodes receive messages from training only.
    # --------------------------------------------------------

    eval_knn = NearestNeighbors(
        n_neighbors=min(
            top_k,
            len(train_graph_features)
        ),
        metric="cosine",
        algorithm="brute"
    )

    eval_knn.fit(
        train_graph_features
    )

    _, val_neighbors = eval_knn.kneighbors(
        val_graph_features
    )

    val_edges = set(
        map(
            tuple,
            train_edge_index.T
        )
    )

    n_train = len(
        train_graph_features
    )

    for local_idx, neighbors in enumerate(
        val_neighbors
    ):

        global_idx = (
            n_train
            + local_idx
        )

        val_edges.add(
            (
                global_idx,
                global_idx
            )
        )

        for train_neighbor in neighbors:

            train_neighbor = int(
                train_neighbor
            )

            val_edges.add(
                (
                    train_neighbor,
                    global_idx
                )
            )

    val_edge_index = np.asarray(
        sorted(val_edges),
        dtype=np.int64
    ).T

    return (
        train_edge_index,
        val_edge_index
    )


# ============================================================
# 12. GAT MODEL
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
# 13. VALIDATION THRESHOLD TUNING
# ============================================================

candidate_thresholds = np.arange(
    0.05,
    0.96,
    0.02
)


def tune_thresholds(
    y_true,
    probabilities
):

    thresholds = np.zeros(
        NUM_CLASSES,
        dtype=np.float32
    )

    for i in range(
        NUM_CLASSES
    ):

        best_threshold = 0.50
        best_f1 = -1.0

        for threshold in candidate_thresholds:

            pred = (
                probabilities[:, i]
                >= threshold
            ).astype(int)

            score = f1_score(
                y_true[:, i],
                pred,
                zero_division=0
            )

            if score > best_f1:

                best_f1 = score
                best_threshold = float(
                    threshold
                )

        thresholds[i] = (
            best_threshold
        )

    return thresholds


# ============================================================
# 14. CONFIGURATION GRID
# ============================================================

TOP_K_VALUES = [
    5,
    10,
    15,
    20
]

SIMILARITY_WEIGHTS = [
    (1.0, 0.0),
    (0.9, 0.1),
    (0.8, 0.2),
    (0.7, 0.3),
]

POS_WEIGHT_CAPS = [
    5.0,
    10.0,
    15.0,
    20.0
]


# ============================================================
# 15. TRAINING SETTINGS
# ============================================================

MAX_EPOCHS = 180
PATIENCE = 20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 5e-4


# ============================================================
# 16. PREPARE STATIC TENSORS
# ============================================================

train_x = torch.tensor(
    train_features,
    dtype=torch.float32,
    device=device
)

train_y = torch.tensor(
    train_y_np,
    dtype=torch.float32,
    device=device
)

combined_val_x_np = np.concatenate(
    [
        train_features,
        val_features
    ],
    axis=0
).astype(np.float32)

combined_val_x = torch.tensor(
    combined_val_x_np,
    dtype=torch.float32,
    device=device
)

val_y = torch.tensor(
    val_y_np,
    dtype=torch.float32,
    device=device
)

N_TRAIN = len(
    train_features
)

N_VAL = len(
    val_features
)


# ============================================================
# 17. TRAINING FUNCTION
# ============================================================

def train_configuration(
    train_edge_index_np,
    val_edge_index_np,
    pos_weight_cap
):

    torch.manual_seed(SEED)

    model = RehabilitationGAT(
        input_dim=771,
        num_classes=NUM_CLASSES,
        dropout=0.30
    ).to(device)


    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    positive_counts = train_y_np.sum(
        axis=0
    )

    negative_counts = (
        len(train_y_np)
        - positive_counts
    )

    pos_weight_np = (
        negative_counts
        / np.maximum(
            positive_counts,
            1
        )
    ).astype(np.float32)

    pos_weight_np = np.clip(
        pos_weight_np,
        1.0,
        pos_weight_cap
    )

    pos_weight = torch.tensor(
        pos_weight_np,
        dtype=torch.float32,
        device=device
    )


    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )


    train_edge_index = torch.tensor(
        train_edge_index_np,
        dtype=torch.long,
        device=device
    )

    val_edge_index = torch.tensor(
        val_edge_index_np,
        dtype=torch.long,
        device=device
    )


    best_val_loss = float("inf")
    best_state = None

    patience_count = 0


    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        # TRAIN

        model.train()

        optimizer.zero_grad()

        logits = model(
            train_x,
            train_edge_index
        )

        loss = criterion(
            logits,
            train_y
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()


        # VALIDATION LOSS

        model.eval()

        with torch.no_grad():

            all_val_logits = model(
                combined_val_x,
                val_edge_index
            )

            val_logits = all_val_logits[
                N_TRAIN:
                N_TRAIN + N_VAL
            ]

            val_loss = criterion(
                val_logits,
                val_y
            )


        val_loss_value = (
            val_loss.item()
        )


        if (
            val_loss_value
            < best_val_loss - 1e-5
        ):

            best_val_loss = (
                val_loss_value
            )

            best_state = {
                k: v.detach().cpu().clone()
                for k, v
                in model.state_dict().items()
            }

            patience_count = 0

        else:

            patience_count += 1


        if patience_count >= PATIENCE:
            break


    # --------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------

    model.load_state_dict(
        best_state
    )

    model.eval()


    # --------------------------------------------------------
    # VALIDATION PROBABILITIES
    # --------------------------------------------------------

    with torch.no_grad():

        all_val_logits = model(
            combined_val_x,
            val_edge_index
        )

        val_logits = all_val_logits[
            N_TRAIN:
            N_TRAIN + N_VAL
        ]

        probabilities = (
            torch.sigmoid(
                val_logits
            )
            .cpu()
            .numpy()
        )


    thresholds = tune_thresholds(
        val_y_np,
        probabilities
    )

    predictions = (
        probabilities
        >= thresholds.reshape(
            1,
            -1
        )
    ).astype(
        np.int32
    )


    micro_precision = precision_score(
        val_y_np,
        predictions,
        average="micro",
        zero_division=0
    )

    micro_recall = recall_score(
        val_y_np,
        predictions,
        average="micro",
        zero_division=0
    )

    micro_f1 = f1_score(
        val_y_np,
        predictions,
        average="micro",
        zero_division=0
    )

    macro_f1 = f1_score(
        val_y_np,
        predictions,
        average="macro",
        zero_division=0
    )


    return {
        "model_state":
            best_state,

        "thresholds":
            thresholds,

        "validation_loss":
            best_val_loss,

        "micro_precision":
            micro_precision,

        "micro_recall":
            micro_recall,

        "micro_f1":
            micro_f1,

        "macro_f1":
            macro_f1,
    }


# ============================================================
# 18. GRID SEARCH
# ============================================================

results = []

best_configuration = None
best_micro_f1 = -1.0

configuration_number = 0

total_configurations = (
    len(TOP_K_VALUES)
    * len(SIMILARITY_WEIGHTS)
    * len(POS_WEIGHT_CAPS)
)

print(
    "\nTotal configurations:",
    total_configurations
)


for top_k in TOP_K_VALUES:

    for (
        biobert_weight,
        functional_weight
    ) in SIMILARITY_WEIGHTS:


        print(
            "\nBuilding graph:",
            f"K={top_k}, "
            f"BioBERT={biobert_weight}, "
            f"Functional={functional_weight}"
        )


        train_edge_index_np, val_edge_index_np = (
            build_graphs(
                top_k,
                biobert_weight,
                functional_weight
            )
        )


        for pos_weight_cap in POS_WEIGHT_CAPS:

            configuration_number += 1

            print(
                f"\n[{configuration_number}/"
                f"{total_configurations}] "
                f"K={top_k} | "
                f"B={biobert_weight:.1f} | "
                f"F={functional_weight:.1f} | "
                f"WeightCap={pos_weight_cap:.0f}"
            )


            outcome = train_configuration(
                train_edge_index_np,
                val_edge_index_np,
                pos_weight_cap
            )


            row = {
                "top_k":
                    top_k,

                "biobert_weight":
                    biobert_weight,

                "functional_weight":
                    functional_weight,

                "pos_weight_cap":
                    pos_weight_cap,

                "validation_loss":
                    outcome[
                        "validation_loss"
                    ],

                "micro_precision":
                    outcome[
                        "micro_precision"
                    ],

                "micro_recall":
                    outcome[
                        "micro_recall"
                    ],

                "micro_f1":
                    outcome[
                        "micro_f1"
                    ],

                "macro_f1":
                    outcome[
                        "macro_f1"
                    ],
            }


            results.append(
                row
            )


            print(
                f"Validation "
                f"Micro-F1="
                f"{outcome['micro_f1']:.4f} | "
                f"Macro-F1="
                f"{outcome['macro_f1']:.4f} | "
                f"Precision="
                f"{outcome['micro_precision']:.4f} | "
                f"Recall="
                f"{outcome['micro_recall']:.4f}"
            )


            if (
                outcome["micro_f1"]
                > best_micro_f1
            ):

                best_micro_f1 = (
                    outcome[
                        "micro_f1"
                    ]
                )

                best_configuration = {
                    **row,

                    "model_state":
                        outcome[
                            "model_state"
                        ],

                    "thresholds":
                        outcome[
                            "thresholds"
                        ],
                }


# ============================================================
# 19. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    by=[
        "micro_f1",
        "macro_f1"
    ],
    ascending=False
)

results_df.to_csv(
    RESULT_DIR
    / "gat_optimization_results.csv",
    index=False
)


# ============================================================
# 20. SAVE BEST CONFIGURATION
# ============================================================

BEST_MODEL_FILE = (
    MODEL_DIR
    / "optimized_gat_model.pt"
)


torch.save(
    {
        "model_state_dict":
            best_configuration[
                "model_state"
            ],

        "therapy_classes":
            THERAPY_CLASSES,

        "top_k":
            best_configuration[
                "top_k"
            ],

        "biobert_weight":
            best_configuration[
                "biobert_weight"
            ],

        "functional_weight":
            best_configuration[
                "functional_weight"
            ],

        "pos_weight_cap":
            best_configuration[
                "pos_weight_cap"
            ],

        "validation_micro_f1":
            best_configuration[
                "micro_f1"
            ],

        "validation_macro_f1":
            best_configuration[
                "macro_f1"
            ],

        "thresholds":
            best_configuration[
                "thresholds"
            ],

        "seed":
            SEED
    },
    BEST_MODEL_FILE
)


# ============================================================
# 21. PRINT BEST RESULTS
# ============================================================

print("\n")
print("=" * 80)
print("BEST VALIDATION CONFIGURATION")
print("=" * 80)

print(
    "Top-K:",
    best_configuration[
        "top_k"
    ]
)

print(
    "BioBERT weight:",
    best_configuration[
        "biobert_weight"
    ]
)

print(
    "Functional weight:",
    best_configuration[
        "functional_weight"
    ]
)

print(
    "Positive-weight cap:",
    best_configuration[
        "pos_weight_cap"
    ]
)

print(
    "Validation Micro Precision:",
    round(
        best_configuration[
            "micro_precision"
        ] * 100,
        2
    ),
    "%"
)

print(
    "Validation Micro Recall:",
    round(
        best_configuration[
            "micro_recall"
        ] * 100,
        2
    ),
    "%"
)

print(
    "Validation Micro F1:",
    round(
        best_configuration[
            "micro_f1"
        ] * 100,
        2
    ),
    "%"
)

print(
    "Validation Macro F1:",
    round(
        best_configuration[
            "macro_f1"
        ] * 100,
        2
    ),
    "%"
)

print(
    "\nBest model saved:",
    BEST_MODEL_FILE
)

print(
    "\nIMPORTANT:"
)

print(
    "The TEST dataset was not loaded "
    "or evaluated anywhere in this script."
)

print(
    "Use a new untouched final holdout "
    "before making the optimized GAT "
    "your final reported model."
)