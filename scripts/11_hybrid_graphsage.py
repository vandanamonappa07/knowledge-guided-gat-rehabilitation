from pathlib import Path
import ast
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from torch_geometric.nn import SAGEConv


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

FEATURE_DIR = (
    BASE_DIR
    / "processed_data"
    / "features"
)

SCORE_DIR = (
    BASE_DIR
    / "processed_data"
    / "functional_scores"
)

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "hybrid_graphsage"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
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

NUM_CLASSES = len(
    THERAPY_CLASSES
)

class_to_index = {
    therapy: i
    for i, therapy
    in enumerate(
        THERAPY_CLASSES
    )
}


# ============================================================
# 4. SETTINGS
#
# Keep these identical to the improved Hybrid GAT.
# ============================================================

SEMANTIC_K = 10

MAX_GENE_NEIGHBORS = 5

MAX_CONDITION_NEIGHBORS = 5

DROPOUT = 0.25

LEARNING_RATE = 0.0007

WEIGHT_DECAY = 5e-4

POS_WEIGHT_CAP = 10.0

MAX_EPOCHS = 250

PATIENCE = 35


# ============================================================
# 5. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("HYBRID GRAPHSAGE")
print("=" * 70)

print(
    "Device:",
    device
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# 6. LOAD LEAKAGE-CONTROLLED 771-D FEATURES
#
# 768 masked BioBERT
# +
# memory
# +
# balance
# +
# reaction
# ============================================================

X_train = np.load(
    FEATURE_DIR
    / "train_features_771.npy"
).astype(np.float32)

X_val = np.load(
    FEATURE_DIR
    / "validation_features_771.npy"
).astype(np.float32)

X_test = np.load(
    FEATURE_DIR
    / "test_features_771.npy"
).astype(np.float32)


print("\nFeature shapes:")

print(
    "Train:",
    X_train.shape
)

print(
    "Validation:",
    X_val.shape
)

print(
    "Test:",
    X_test.shape
)


if X_train.shape != (4706, 771):
    raise ValueError(
        f"Unexpected train feature shape: "
        f"{X_train.shape}"
    )

if X_val.shape != (1026, 771):
    raise ValueError(
        f"Unexpected validation feature shape: "
        f"{X_val.shape}"
    )

if X_test.shape != (865, 771):
    raise ValueError(
        f"Unexpected test feature shape: "
        f"{X_test.shape}"
    )


# ============================================================
# 7. LOAD CASE DATA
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


print("\nCase counts:")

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
# 8. TARGET LABEL PARSING
# ============================================================

def parse_labels(value):

    if isinstance(
        value,
        list
    ):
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


def create_y(df):

    y = np.zeros(
        (
            len(df),
            NUM_CLASSES
        ),
        dtype=np.float32
    )

    for row_idx, value in enumerate(
        df["therapy_plan"]
    ):

        labels = parse_labels(
            value
        )

        for label in labels:

            label = str(
                label
            ).strip()

            if label in class_to_index:

                y[
                    row_idx,
                    class_to_index[
                        label
                    ]
                ] = 1.0

    return y


y_train = create_y(
    train_df
)

y_val = create_y(
    val_df
)

y_test = create_y(
    test_df
)


print("\nLabel shapes:")

print(
    "Train:",
    y_train.shape
)

print(
    "Validation:",
    y_val.shape
)

print(
    "Test:",
    y_test.shape
)


# ============================================================
# 9. GRAPH REPRESENTATION
#
# Same as Hybrid GAT:
#
# 85% BioBERT representation
# 15% functional-score representation
# ============================================================

def graph_representation(X):

    bio = normalize(
        X[:, :768],
        norm="l2"
    )

    functional = normalize(
        X[:, 768:],
        norm="l2"
    )

    graph_features = np.concatenate(
        [
            bio * 0.85,
            functional * 0.15
        ],
        axis=1
    ).astype(
        np.float32
    )

    return graph_features


G_train = graph_representation(
    X_train
)

G_val = graph_representation(
    X_val
)

G_test = graph_representation(
    X_test
)


# ============================================================
# 10. PREPARE GENE AND CONDITION INFORMATION
# ============================================================

def normalize_text(value):

    if pd.isna(
        value
    ):
        return ""

    return (
        str(value)
        .strip()
        .lower()
    )


def gene_set(value):

    text = normalize_text(
        value
    )

    genes = {
        gene.strip()
        for gene
        in text.split(";")
        if gene.strip()
    }

    return genes


train_genes = [
    gene_set(x)
    for x
    in train_df["gene"]
]

val_genes = [
    gene_set(x)
    for x
    in val_df["gene"]
]

test_genes = [
    gene_set(x)
    for x
    in test_df["gene"]
]


train_conditions = [
    normalize_text(x)
    for x
    in train_df["condition"]
]

val_conditions = [
    normalize_text(x)
    for x
    in val_df["condition"]
]

test_conditions = [
    normalize_text(x)
    for x
    in test_df["condition"]
]


# ============================================================
# 11. BUILD TRAINING LOOKUP TABLES
# ============================================================

def build_gene_lookup(
    gene_lists
):

    lookup = {}

    for idx, genes in enumerate(
        gene_lists
    ):

        for gene in genes:

            lookup.setdefault(
                gene,
                []
            ).append(
                idx
            )

    return lookup


def build_condition_lookup(
    conditions
):

    lookup = {}

    for idx, condition in enumerate(
        conditions
    ):

        if condition:

            lookup.setdefault(
                condition,
                []
            ).append(
                idx
            )

    return lookup


gene_lookup = build_gene_lookup(
    train_genes
)

condition_lookup = (
    build_condition_lookup(
        train_conditions
    )
)


# ============================================================
# 12. SEMANTIC KNN
# ============================================================

semantic_knn = NearestNeighbors(
    n_neighbors=SEMANTIC_K + 1,
    metric="cosine",
    algorithm="brute"
)

semantic_knn.fit(
    G_train
)

_, train_semantic_neighbors = (
    semantic_knn.kneighbors(
        G_train
    )
)


# ============================================================
# 13. HELPER FOR NEIGHBOR LIMIT
# ============================================================

def deterministic_subset(
    candidates,
    maximum
):

    unique_candidates = sorted(
        set(candidates)
    )

    return unique_candidates[
        :maximum
    ]


# ============================================================
# 14. BUILD HYBRID TRAINING GRAPH
#
# Relationships:
#
# 1. Semantic similarity
# 2. Shared gene
# 3. Same condition
#
# Therapy labels are NEVER used.
# ============================================================

train_edges = set()


for i in range(
    len(train_df)
):

    # --------------------------------------------------------
    # SELF LOOP
    # --------------------------------------------------------

    train_edges.add(
        (
            i,
            i
        )
    )


    # --------------------------------------------------------
    # A. SEMANTIC NEIGHBORS
    # --------------------------------------------------------

    for j in (
        train_semantic_neighbors[i]
    ):

        j = int(
            j
        )

        if j == i:
            continue

        train_edges.add(
            (
                i,
                j
            )
        )

        train_edges.add(
            (
                j,
                i
            )
        )


    # --------------------------------------------------------
    # B. SHARED GENE
    # --------------------------------------------------------

    gene_candidates = []

    for gene in (
        train_genes[i]
    ):

        gene_candidates.extend(
            gene_lookup.get(
                gene,
                []
            )
        )


    gene_candidates = [
        j
        for j
        in gene_candidates
        if j != i
    ]


    for j in deterministic_subset(
        gene_candidates,
        MAX_GENE_NEIGHBORS
    ):

        train_edges.add(
            (
                i,
                j
            )
        )

        train_edges.add(
            (
                j,
                i
            )
        )


    # --------------------------------------------------------
    # C. SAME CONDITION
    # --------------------------------------------------------

    condition = (
        train_conditions[i]
    )


    if condition:

        condition_candidates = (
            condition_lookup.get(
                condition,
                []
            )
        )

    else:

        condition_candidates = []


    condition_candidates = [
        j
        for j
        in condition_candidates
        if j != i
    ]


    for j in deterministic_subset(
        condition_candidates,
        MAX_CONDITION_NEIGHBORS
    ):

        train_edges.add(
            (
                i,
                j
            )
        )

        train_edges.add(
            (
                j,
                i
            )
        )


train_edge_index_np = np.asarray(
    sorted(
        train_edges
    ),
    dtype=np.int64
).T


print(
    "\nHybrid training graph edges:",
    train_edge_index_np.shape[1]
)


# ============================================================
# 15. BUILD VALIDATION / TEST HYBRID GRAPH
#
# Evaluation nodes connect only TO TRAINING nodes.
#
# No validation-validation edges.
# No test-test edges.
# ============================================================

def build_eval_graph(
    eval_G,
    eval_genes,
    eval_conditions
):

    n_train = len(
        train_df
    )


    eval_knn = NearestNeighbors(
        n_neighbors=SEMANTIC_K,
        metric="cosine",
        algorithm="brute"
    )

    eval_knn.fit(
        G_train
    )


    _, semantic_neighbors = (
        eval_knn.kneighbors(
            eval_G
        )
    )


    edges = set(
        map(
            tuple,
            train_edge_index_np.T
        )
    )


    for local_idx in range(
        len(eval_G)
    ):

        global_idx = (
            n_train
            + local_idx
        )


        # ----------------------------------------------------
        # SELF LOOP
        # ----------------------------------------------------

        edges.add(
            (
                global_idx,
                global_idx
            )
        )


        # ----------------------------------------------------
        # A. SEMANTIC TRAINING NEIGHBORS
        # ----------------------------------------------------

        for j in (
            semantic_neighbors[
                local_idx
            ]
        ):

            edges.add(
                (
                    int(j),
                    global_idx
                )
            )


        # ----------------------------------------------------
        # B. SHARED GENE TRAINING NEIGHBORS
        # ----------------------------------------------------

        gene_candidates = []

        for gene in (
            eval_genes[
                local_idx
            ]
        ):

            gene_candidates.extend(
                gene_lookup.get(
                    gene,
                    []
                )
            )


        for j in deterministic_subset(
            gene_candidates,
            MAX_GENE_NEIGHBORS
        ):

            edges.add(
                (
                    j,
                    global_idx
                )
            )


        # ----------------------------------------------------
        # C. SAME CONDITION TRAINING NEIGHBORS
        # ----------------------------------------------------

        condition = (
            eval_conditions[
                local_idx
            ]
        )


        if condition:

            condition_candidates = (
                condition_lookup.get(
                    condition,
                    []
                )
            )

        else:

            condition_candidates = []


        for j in deterministic_subset(
            condition_candidates,
            MAX_CONDITION_NEIGHBORS
        ):

            edges.add(
                (
                    j,
                    global_idx
                )
            )


    edge_index = np.asarray(
        sorted(
            edges
        ),
        dtype=np.int64
    ).T


    return edge_index


val_edge_index_np = (
    build_eval_graph(
        G_val,
        val_genes,
        val_conditions
    )
)

test_edge_index_np = (
    build_eval_graph(
        G_test,
        test_genes,
        test_conditions
    )
)


print(
    "Hybrid validation graph edges:",
    val_edge_index_np.shape[1]
)

print(
    "Hybrid test graph edges:",
    test_edge_index_np.shape[1]
)


# ============================================================
# 16. HYBRID GRAPHSAGE MODEL
#
# Same general hidden dimensions as Hybrid GAT.
#
# Only graph aggregation mechanism changes.
# ============================================================

class HybridGraphSAGE(
    nn.Module
):

    def __init__(
        self,
        input_dim=771,
        num_classes=9
    ):

        super().__init__()


        # ----------------------------------------------------
        # GraphSAGE Layer 1
        # 771 -> 128
        # ----------------------------------------------------

        self.sage1 = SAGEConv(
            input_dim,
            128
        )

        self.norm1 = nn.LayerNorm(
            128
        )


        # ----------------------------------------------------
        # GraphSAGE Layer 2
        # 128 -> 64
        # ----------------------------------------------------

        self.sage2 = SAGEConv(
            128,
            64
        )

        self.norm2 = nn.LayerNorm(
            64
        )


        # ----------------------------------------------------
        # Residual projection
        # ----------------------------------------------------

        self.residual2 = nn.Linear(
            128,
            64
        )


        # ----------------------------------------------------
        # GraphSAGE Layer 3
        # 64 -> 64
        # ----------------------------------------------------

        self.sage3 = SAGEConv(
            64,
            64
        )

        self.norm3 = nn.LayerNorm(
            64
        )


        # ----------------------------------------------------
        # 9-Therapy classifier
        # ----------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                64,
                32
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                32,
                num_classes
            )
        )


    def forward(
        self,
        x,
        edge_index
    ):

        # ----------------------------------------------------
        # LAYER 1
        # ----------------------------------------------------

        x1 = self.sage1(
            x,
            edge_index
        )

        x1 = self.norm1(
            x1
        )

        x1 = (
            torch.nn.functional.relu(
                x1
            )
        )

        x1 = (
            torch.nn.functional.dropout(
                x1,
                p=DROPOUT,
                training=self.training
            )
        )


        # ----------------------------------------------------
        # LAYER 2
        # ----------------------------------------------------

        x2 = self.sage2(
            x1,
            edge_index
        )


        x2 = (
            x2
            + self.residual2(
                x1
            )
        )


        x2 = self.norm2(
            x2
        )


        x2 = (
            torch.nn.functional.relu(
                x2
            )
        )


        x2 = (
            torch.nn.functional.dropout(
                x2,
                p=DROPOUT,
                training=self.training
            )
        )


        # ----------------------------------------------------
        # LAYER 3
        # ----------------------------------------------------

        x3 = self.sage3(
            x2,
            edge_index
        )


        x3 = (
            x3
            + x2
        )


        x3 = self.norm3(
            x3
        )


        x3 = (
            torch.nn.functional.relu(
                x3
            )
        )


        # ----------------------------------------------------
        # OUTPUT LOGITS
        # ----------------------------------------------------

        logits = self.classifier(
            x3
        )


        return logits


# ============================================================
# 17. CLASS WEIGHTS
#
# TRAINING DATA ONLY
# ============================================================

positive_counts = (
    y_train.sum(
        axis=0
    )
)

negative_counts = (
    len(
        y_train
    )
    - positive_counts
)


pos_weight_np = (
    negative_counts
    / np.maximum(
        positive_counts,
        1
    )
)


pos_weight_np = np.clip(
    pos_weight_np,
    1.0,
    POS_WEIGHT_CAP
)


print(
    "\nTraining positive-class weights:"
)

for therapy, weight in zip(
    THERAPY_CLASSES,
    pos_weight_np
):

    print(
        f"{therapy:35s} "
        f"{weight:.4f}"
    )


# ============================================================
# 18. TENSORS
# ============================================================

train_x_t = torch.tensor(
    X_train,
    dtype=torch.float32,
    device=device
)

train_y_t = torch.tensor(
    y_train,
    dtype=torch.float32,
    device=device
)

train_edge_t = torch.tensor(
    train_edge_index_np,
    dtype=torch.long,
    device=device
)


combined_val_x = np.concatenate(
    [
        X_train,
        X_val
    ],
    axis=0
).astype(
    np.float32
)


val_x_t = torch.tensor(
    combined_val_x,
    dtype=torch.float32,
    device=device
)

val_edge_t = torch.tensor(
    val_edge_index_np,
    dtype=torch.long,
    device=device
)


N_TRAIN = len(
    X_train
)


# ============================================================
# 19. INITIALIZE MODEL
# ============================================================

model = HybridGraphSAGE(
    input_dim=771,
    num_classes=NUM_CLASSES
).to(
    device
)


criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        pos_weight_np,
        dtype=torch.float32,
        device=device
    )
)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


print("\nModel:")
print(model)


# ============================================================
# 20. THERAPY-SPECIFIC VALIDATION THRESHOLD TUNING
# ============================================================

THRESHOLD_GRID = np.arange(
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


    for class_index in range(
        NUM_CLASSES
    ):

        best_threshold = 0.50

        best_f1 = -1.0


        for threshold in (
            THRESHOLD_GRID
        ):

            predictions = (
                probabilities[
                    :,
                    class_index
                ]
                >= threshold
            ).astype(
                int
            )


            score = f1_score(
                y_true[
                    :,
                    class_index
                ],
                predictions,
                zero_division=0
            )


            if score > best_f1:

                best_f1 = (
                    score
                )

                best_threshold = (
                    threshold
                )


        thresholds[
            class_index
        ] = (
            best_threshold
        )


    return thresholds


# ============================================================
# 21. TRAIN
#
# Model checkpoint selection:
# validation Micro-F1 only.
# ============================================================

best_micro_f1 = -1.0

best_state = None

best_thresholds = None

best_epoch = 0

patience_count = 0


print("\n")
print("=" * 70)
print("STARTING HYBRID GRAPHSAGE TRAINING")
print("=" * 70)


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    optimizer.zero_grad()


    train_logits = model(
        train_x_t,
        train_edge_t
    )


    loss = criterion(
        train_logits,
        train_y_t
    )


    loss.backward()


    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=5.0
    )


    optimizer.step()


    # --------------------------------------------------------
    # Validate every 5 epochs
    # --------------------------------------------------------

    if epoch % 5 != 0:
        continue


    model.eval()


    with torch.no_grad():

        all_val_logits = model(
            val_x_t,
            val_edge_t
        )


        val_logits = (
            all_val_logits[
                N_TRAIN:
            ]
        )


        val_probabilities = (
            torch.sigmoid(
                val_logits
            )
            .cpu()
            .numpy()
        )


    thresholds = tune_thresholds(
        y_val,
        val_probabilities
    )


    val_predictions = (
        val_probabilities
        >= thresholds.reshape(
            1,
            -1
        )
    ).astype(
        int
    )


    micro_f1 = f1_score(
        y_val,
        val_predictions,
        average="micro",
        zero_division=0
    )


    print(
        f"Epoch {epoch:03d} | "
        f"Loss={loss.item():.4f} | "
        f"Validation Micro-F1="
        f"{micro_f1:.4f}"
    )


    # --------------------------------------------------------
    # SAVE BEST
    # --------------------------------------------------------

    if micro_f1 > best_micro_f1:

        best_micro_f1 = (
            micro_f1
        )

        best_thresholds = (
            thresholds.copy()
        )

        best_epoch = (
            epoch
        )


        best_state = {
            key:
                value
                .detach()
                .cpu()
                .clone()

            for key, value
            in model.state_dict().items()
        }


        patience_count = 0


    else:

        patience_count += 5


    if (
        patience_count
        >= PATIENCE
    ):

        print(
            "\nEarly stopping."
        )

        break


# ============================================================
# 22. LOAD BEST MODEL
# ============================================================

if best_state is None:

    raise RuntimeError(
        "No valid GraphSAGE checkpoint was created."
    )


model.load_state_dict(
    best_state
)

model.eval()


print("\n")
print("=" * 70)
print("BEST VALIDATION MODEL")
print("=" * 70)

print(
    "Best epoch:",
    best_epoch
)

print(
    "Best validation Micro-F1:",
    f"{best_micro_f1 * 100:.2f}%"
)


print(
    "\nValidation-selected thresholds:"
)

for therapy, threshold in zip(
    THERAPY_CLASSES,
    best_thresholds
):

    print(
        f"{therapy:35s} "
        f"{threshold:.2f}"
    )


# ============================================================
# 23. FROZEN TEST EVALUATION
# ============================================================

combined_test_x = np.concatenate(
    [
        X_train,
        X_test
    ],
    axis=0
).astype(
    np.float32
)


test_x_t = torch.tensor(
    combined_test_x,
    dtype=torch.float32,
    device=device
)


test_edge_t = torch.tensor(
    test_edge_index_np,
    dtype=torch.long,
    device=device
)


with torch.no_grad():

    all_test_logits = model(
        test_x_t,
        test_edge_t
    )


    test_logits = (
        all_test_logits[
            N_TRAIN:
        ]
    )


    test_probabilities = (
        torch.sigmoid(
            test_logits
        )
        .cpu()
        .numpy()
    )


test_predictions = (
    test_probabilities
    >= best_thresholds.reshape(
        1,
        -1
    )
).astype(
    int
)


# ============================================================
# 24. REQUIRED OVERALL METRICS ONLY
# ============================================================

micro_precision = precision_score(
    y_test,
    test_predictions,
    average="micro",
    zero_division=0
)

micro_recall = recall_score(
    y_test,
    test_predictions,
    average="micro",
    zero_division=0
)

micro_f1 = f1_score(
    y_test,
    test_predictions,
    average="micro",
    zero_division=0
)


print("\n")
print("=" * 80)
print("HYBRID GRAPHSAGE - OVERALL TEST RESULTS")
print("=" * 80)

print(
    f"Micro Precision : "
    f"{micro_precision * 100:.2f}%"
)

print(
    f"Micro Recall    : "
    f"{micro_recall * 100:.2f}%"
)

print(
    f"Micro F1        : "
    f"{micro_f1 * 100:.2f}%"
)


# ============================================================
# 25. PRIMARY RESULT:
# INDIVIDUAL THERAPY PERFORMANCE
# ============================================================

therapy_rows = []


for class_index, therapy in enumerate(
    THERAPY_CLASSES
):

    y_true_class = y_test[
        :,
        class_index
    ]


    y_pred_class = test_predictions[
        :,
        class_index
    ]


    probability_class = (
        test_probabilities[
            :,
            class_index
        ]
    )


    precision = precision_score(
        y_true_class,
        y_pred_class,
        zero_division=0
    )


    recall = recall_score(
        y_true_class,
        y_pred_class,
        zero_division=0
    )


    f1 = f1_score(
        y_true_class,
        y_pred_class,
        zero_division=0
    )


    if len(
        np.unique(
            y_true_class
        )
    ) == 2:

        pr_auc = (
            average_precision_score(
                y_true_class,
                probability_class
            )
        )

        roc_auc = (
            roc_auc_score(
                y_true_class,
                probability_class
            )
        )

    else:

        pr_auc = np.nan

        roc_auc = np.nan


    therapy_rows.append(
        {
            "Therapy":
                therapy,

            "Support":
                int(
                    y_true_class.sum()
                ),

            "Precision":
                precision * 100,

            "Recall":
                recall * 100,

            "F1":
                f1 * 100,

            "PR_AUC":
                pr_auc * 100,

            "ROC_AUC":
                roc_auc * 100,
        }
    )


therapy_results = pd.DataFrame(
    therapy_rows
)


print("\n")
print("=" * 105)

print(
    "HYBRID GRAPHSAGE - INDIVIDUAL THERAPY RESULTS"
)

print("=" * 105)


print(
    therapy_results
    .round(2)
    .to_string(
        index=False
    )
)


# ============================================================
# 26. SAVE RESULTS
# ============================================================

THERAPY_RESULTS_FILE = (
    RESULT_DIR
    / "hybrid_graphsage_therapy_results.csv"
)


therapy_results.to_csv(
    THERAPY_RESULTS_FILE,
    index=False
)


overall_results = pd.DataFrame(
    [
        {
            "Micro_Precision":
                micro_precision * 100,

            "Micro_Recall":
                micro_recall * 100,

            "Micro_F1":
                micro_f1 * 100,

            "Best_Validation_Micro_F1":
                best_micro_f1 * 100,

            "Best_Epoch":
                best_epoch,
        }
    ]
)


overall_results.to_csv(
    RESULT_DIR
    / "hybrid_graphsage_overall_results.csv",
    index=False
)


np.save(
    RESULT_DIR
    / "hybrid_graphsage_test_probabilities.npy",
    test_probabilities
)


np.save(
    RESULT_DIR
    / "hybrid_graphsage_test_predictions.npy",
    test_predictions
)


with open(
    RESULT_DIR
    / "hybrid_graphsage_thresholds.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            therapy:
                float(
                    best_thresholds[
                        i
                    ]
                )

            for i, therapy
            in enumerate(
                THERAPY_CLASSES
            )
        },
        f,
        indent=4
    )


MODEL_FILE = (
    MODEL_DIR
    / "hybrid_graphsage.pt"
)


torch.save(
    {
        "model_state_dict":
            best_state,

        "best_epoch":
            best_epoch,

        "validation_micro_f1":
            best_micro_f1,

        "thresholds":
            best_thresholds,

        "therapy_classes":
            THERAPY_CLASSES,

        "input_dimension":
            771,

        "graph_definition":
            {
                "semantic_k":
                    SEMANTIC_K,

                "bio_weight":
                    0.85,

                "functional_weight":
                    0.15,

                "max_gene_neighbors":
                    MAX_GENE_NEIGHBORS,

                "max_condition_neighbors":
                    MAX_CONDITION_NEIGHBORS,
            },

        "architecture":
            {
                "layer1":
                    "SAGEConv(771,128)",

                "layer2":
                    "SAGEConv(128,64)",

                "layer3":
                    "SAGEConv(64,64)",

                "dropout":
                    DROPOUT,
            },

        "experiment":
            "Leakage-controlled Hybrid GraphSAGE"
    },

    MODEL_FILE
)


# ============================================================
# 27. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("HYBRID GRAPHSAGE COMPLETED")
print("=" * 80)

print(
    "Model:",
    MODEL_FILE
)

print(
    "Therapy results:",
    THERAPY_RESULTS_FILE
)

print(
    "\nGraph relationships:"
)

print(
    "1. Leakage-safe semantic similarity"
)

print(
    "2. Shared gene"
)

print(
    "3. Same condition"
)

print(
    "4. Functional similarity"
)

print(
    "\nTherapy labels were NOT used "
    "for graph construction."
)

print(
    "Thresholds were selected using "
    "VALIDATION data only."
)