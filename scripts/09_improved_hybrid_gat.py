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

from torch_geometric.nn import GATConv


# ============================================================
# 1. SETTINGS
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

FEATURE_DIR = BASE_DIR / "processed_data" / "features"
SCORE_DIR = BASE_DIR / "processed_data" / "functional_scores"
RESULT_DIR = BASE_DIR / "results" / "improved_gat"
MODEL_DIR = BASE_DIR / "models"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CLASSES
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
# 3. HYPERPARAMETERS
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
# 4. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# ============================================================
# 5. LOAD DATA
# ============================================================

X_train = np.load(
    FEATURE_DIR / "train_features_771.npy"
).astype(np.float32)

X_val = np.load(
    FEATURE_DIR / "validation_features_771.npy"
).astype(np.float32)

X_test = np.load(
    FEATURE_DIR / "test_features_771.npy"
).astype(np.float32)


train_df = pd.read_csv(
    SCORE_DIR / "train_functional_scores.csv"
)

val_df = pd.read_csv(
    SCORE_DIR / "validation_functional_scores.csv"
)

test_df = pd.read_csv(
    SCORE_DIR / "test_functional_scores.csv"
)


print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# ============================================================
# 6. LABEL ENCODING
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


def create_y(df):

    y = np.zeros(
        (len(df), NUM_CLASSES),
        dtype=np.float32
    )

    for row_idx, value in enumerate(df["therapy_plan"]):

        labels = parse_labels(value)

        for label in labels:

            if label in class_to_index:

                y[
                    row_idx,
                    class_to_index[label]
                ] = 1.0

    return y


y_train = create_y(train_df)
y_val = create_y(val_df)
y_test = create_y(test_df)


# ============================================================
# 7. NORMALIZE TEXT/FUNCTION FEATURES FOR SEMANTIC GRAPH
#
# First 768 = BioBERT
# Last 3   = functional scores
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

    return np.concatenate(
        [
            bio * 0.85,
            functional * 0.15
        ],
        axis=1
    ).astype(np.float32)


G_train = graph_representation(X_train)
G_val = graph_representation(X_val)
G_test = graph_representation(X_test)


# ============================================================
# 8. CLEAN GENE / CONDITION
# ============================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    return (
        str(value)
        .strip()
        .lower()
    )


def gene_set(value):

    text = normalize_text(value)

    genes = {
        gene.strip()
        for gene in text.split(";")
        if gene.strip()
    }

    return genes


train_genes = [
    gene_set(x)
    for x in train_df["gene"]
]

val_genes = [
    gene_set(x)
    for x in val_df["gene"]
]

test_genes = [
    gene_set(x)
    for x in test_df["gene"]
]


train_conditions = [
    normalize_text(x)
    for x in train_df["condition"]
]

val_conditions = [
    normalize_text(x)
    for x in val_df["condition"]
]

test_conditions = [
    normalize_text(x)
    for x in test_df["condition"]
]


# ============================================================
# 9. CREATE LOOKUP TABLES
# ============================================================

def build_gene_lookup(gene_lists):

    lookup = {}

    for idx, genes in enumerate(gene_lists):

        for gene in genes:

            lookup.setdefault(
                gene,
                []
            ).append(idx)

    return lookup


def build_condition_lookup(conditions):

    lookup = {}

    for idx, condition in enumerate(conditions):

        if condition:

            lookup.setdefault(
                condition,
                []
            ).append(idx)

    return lookup


gene_lookup = build_gene_lookup(
    train_genes
)

condition_lookup = build_condition_lookup(
    train_conditions
)


# ============================================================
# 10. TRAIN SEMANTIC KNN
# ============================================================

knn = NearestNeighbors(
    n_neighbors=SEMANTIC_K + 1,
    metric="cosine",
    algorithm="brute"
)

knn.fit(G_train)

_, train_semantic_neighbors = (
    knn.kneighbors(G_train)
)


# ============================================================
# 11. BUILD TRAIN HYBRID GRAPH
# ============================================================

def deterministic_subset(
    candidates,
    maximum
):

    candidates = sorted(
        set(candidates)
    )

    return candidates[:maximum]


train_edges = set()


for i in range(len(train_df)):

    # self loop
    train_edges.add((i, i))

    # --------------------------------------------------------
    # A. semantic neighbors
    # --------------------------------------------------------

    for j in train_semantic_neighbors[i]:

        j = int(j)

        if i == j:
            continue

        train_edges.add((i, j))
        train_edges.add((j, i))


    # --------------------------------------------------------
    # B. shared gene neighbors
    # --------------------------------------------------------

    gene_candidates = []

    for gene in train_genes[i]:

        gene_candidates.extend(
            gene_lookup.get(
                gene,
                []
            )
        )

    gene_candidates = [
        j
        for j in gene_candidates
        if j != i
    ]

    for j in deterministic_subset(
        gene_candidates,
        MAX_GENE_NEIGHBORS
    ):

        train_edges.add((i, j))
        train_edges.add((j, i))


    # --------------------------------------------------------
    # C. same-condition neighbors
    # --------------------------------------------------------

    condition = train_conditions[i]

    condition_candidates = (
        condition_lookup.get(
            condition,
            []
        )
        if condition
        else []
    )

    condition_candidates = [
        j
        for j in condition_candidates
        if j != i
    ]

    for j in deterministic_subset(
        condition_candidates,
        MAX_CONDITION_NEIGHBORS
    ):

        train_edges.add((i, j))
        train_edges.add((j, i))


train_edge_index_np = np.asarray(
    sorted(train_edges),
    dtype=np.int64
).T


print(
    "Hybrid train edges:",
    train_edge_index_np.shape[1]
)


# ============================================================
# 12. BUILD EVALUATION HYBRID GRAPH
# ============================================================

def build_eval_graph(
    eval_G,
    eval_genes,
    eval_conditions
):

    n_train = len(train_df)

    eval_knn = NearestNeighbors(
        n_neighbors=SEMANTIC_K,
        metric="cosine",
        algorithm="brute"
    )

    eval_knn.fit(G_train)

    _, semantic_neighbors = (
        eval_knn.kneighbors(eval_G)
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

        edges.add(
            (
                global_idx,
                global_idx
            )
        )


        # ----------------------------------------------------
        # Semantic training neighbors
        # ----------------------------------------------------

        for j in semantic_neighbors[
            local_idx
        ]:

            j = int(j)

            # message direction train -> evaluation
            edges.add(
                (
                    j,
                    global_idx
                )
            )


        # ----------------------------------------------------
        # Shared genes
        # ----------------------------------------------------

        gene_candidates = []

        for gene in eval_genes[
            local_idx
        ]:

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
        # Same condition
        # ----------------------------------------------------

        condition = eval_conditions[
            local_idx
        ]

        condition_candidates = (
            condition_lookup.get(
                condition,
                []
            )
            if condition
            else []
        )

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


    return np.asarray(
        sorted(edges),
        dtype=np.int64
    ).T


val_edge_index_np = build_eval_graph(
    G_val,
    val_genes,
    val_conditions
)

test_edge_index_np = build_eval_graph(
    G_test,
    test_genes,
    test_conditions
)


print(
    "Validation hybrid edges:",
    val_edge_index_np.shape[1]
)

print(
    "Test hybrid edges:",
    test_edge_index_np.shape[1]
)


# ============================================================
# 13. IMPROVED GAT
#
# Residual + LayerNorm
# ============================================================

class ImprovedGAT(nn.Module):

    def __init__(
        self,
        input_dim=771,
        num_classes=9
    ):

        super().__init__()


        # Layer 1
        self.gat1 = GATConv(
            input_dim,
            32,
            heads=4,
            concat=True,
            dropout=DROPOUT,
            add_self_loops=False
        )

        self.norm1 = nn.LayerNorm(
            128
        )


        # Layer 2
        self.gat2 = GATConv(
            128,
            32,
            heads=2,
            concat=True,
            dropout=DROPOUT,
            add_self_loops=False
        )

        self.norm2 = nn.LayerNorm(
            64
        )


        # Residual projection
        self.residual2 = nn.Linear(
            128,
            64
        )


        # Layer 3
        self.gat3 = GATConv(
            64,
            64,
            heads=1,
            concat=False,
            dropout=DROPOUT,
            add_self_loops=False
        )

        self.norm3 = nn.LayerNorm(
            64
        )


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

        # Layer 1
        x1 = self.gat1(
            x,
            edge_index
        )

        x1 = self.norm1(
            x1
        )

        x1 = torch.nn.functional.elu(
            x1
        )


        # Layer 2
        x2 = self.gat2(
            x1,
            edge_index
        )

        residual = self.residual2(
            x1
        )

        x2 = x2 + residual

        x2 = self.norm2(
            x2
        )

        x2 = torch.nn.functional.elu(
            x2
        )


        # Layer 3
        x3 = self.gat3(
            x2,
            edge_index
        )

        x3 = x3 + x2

        x3 = self.norm3(
            x3
        )

        x3 = torch.nn.functional.elu(
            x3
        )


        return self.classifier(
            x3
        )


# ============================================================
# 14. CLASS WEIGHTS
# ============================================================

positive_counts = y_train.sum(
    axis=0
)

negative_counts = (
    len(y_train)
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


# ============================================================
# 15. TENSORS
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


val_combined_x = np.concatenate(
    [
        X_train,
        X_val
    ],
    axis=0
)

val_x_t = torch.tensor(
    val_combined_x,
    dtype=torch.float32,
    device=device
)

val_edge_t = torch.tensor(
    val_edge_index_np,
    dtype=torch.long,
    device=device
)


# ============================================================
# 16. MODEL
# ============================================================

model = ImprovedGAT().to(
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


# ============================================================
# 17. VALIDATION THRESHOLD FUNCTION
# ============================================================

threshold_grid = np.arange(
    0.05,
    0.96,
    0.02
)


def tune_thresholds(
    y_true,
    probabilities
):

    thresholds = np.zeros(
        NUM_CLASSES
    )

    for i in range(
        NUM_CLASSES
    ):

        best_f1 = -1
        best_threshold = 0.5

        for threshold in threshold_grid:

            prediction = (
                probabilities[:, i]
                >= threshold
            ).astype(int)

            score = f1_score(
                y_true[:, i],
                prediction,
                zero_division=0
            )

            if score > best_f1:

                best_f1 = score
                best_threshold = threshold

        thresholds[i] = (
            best_threshold
        )

    return thresholds


# ============================================================
# 18. TRAIN BY VALIDATION MICRO-F1
# ============================================================

best_micro_f1 = -1
best_state = None
best_thresholds = None
best_epoch = 0

patience_count = 0


N_TRAIN = len(
    X_train
)


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    # TRAIN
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
        5.0
    )

    optimizer.step()


    # --------------------------------------------------------
    # Every 5 epochs evaluate validation F1
    # --------------------------------------------------------

    if epoch % 5 != 0:
        continue


    model.eval()

    with torch.no_grad():

        all_logits = model(
            val_x_t,
            val_edge_t
        )

        val_logits = all_logits[
            N_TRAIN:
        ]

        probabilities = (
            torch.sigmoid(
                val_logits
            )
            .cpu()
            .numpy()
        )


    thresholds = tune_thresholds(
        y_val,
        probabilities
    )

    predictions = (
        probabilities
        >= thresholds.reshape(
            1,
            -1
        )
    ).astype(int)


    micro_f1 = f1_score(
        y_val,
        predictions,
        average="micro",
        zero_division=0
    )


    print(
        f"Epoch {epoch:03d} | "
        f"Loss={loss.item():.4f} | "
        f"Validation Micro-F1="
        f"{micro_f1:.4f}"
    )


    if micro_f1 > best_micro_f1:

        best_micro_f1 = micro_f1
        best_thresholds = thresholds
        best_epoch = epoch

        best_state = {
            key:
                value.detach()
                .cpu()
                .clone()
            for key, value
            in model.state_dict().items()
        }

        patience_count = 0

    else:

        patience_count += 5


    if patience_count >= PATIENCE:
        break


# ============================================================
# 19. LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    best_state
)

model.eval()


print("\nBest epoch:", best_epoch)

print(
    "Best validation Micro-F1:",
    round(
        best_micro_f1 * 100,
        2
    ),
    "%"
)


# ============================================================
# 20. TEST
# ============================================================

test_combined_x = np.concatenate(
    [
        X_train,
        X_test
    ],
    axis=0
)

test_x_t = torch.tensor(
    test_combined_x,
    dtype=torch.float32,
    device=device
)

test_edge_t = torch.tensor(
    test_edge_index_np,
    dtype=torch.long,
    device=device
)


with torch.no_grad():

    logits = model(
        test_x_t,
        test_edge_t
    )

    test_logits = logits[
        N_TRAIN:
    ]

    test_prob = (
        torch.sigmoid(
            test_logits
        )
        .cpu()
        .numpy()
    )


test_pred = (
    test_prob
    >= best_thresholds.reshape(
        1,
        -1
    )
).astype(int)


# ============================================================
# 21. ONLY REQUIRED OVERALL METRICS
# ============================================================

overall_precision = precision_score(
    y_test,
    test_pred,
    average="micro",
    zero_division=0
)

overall_recall = recall_score(
    y_test,
    test_pred,
    average="micro",
    zero_division=0
)

overall_f1 = f1_score(
    y_test,
    test_pred,
    average="micro",
    zero_division=0
)


print("\n" + "=" * 70)

print("OVERALL TEST RESULTS")

print("=" * 70)

print(
    f"Micro Precision : "
    f"{overall_precision * 100:.2f}%"
)

print(
    f"Micro Recall    : "
    f"{overall_recall * 100:.2f}%"
)

print(
    f"Micro F1        : "
    f"{overall_f1 * 100:.2f}%"
)


# ============================================================
# 22. PRIMARY RESULT:
# INDIVIDUAL 9-THERAPY PERFORMANCE
# ============================================================

rows = []


for i, therapy in enumerate(
    THERAPY_CLASSES
):

    yt = y_test[:, i]
    yp = test_pred[:, i]
    probability = test_prob[:, i]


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
        np.unique(yt)
    ) == 2:

        pr_auc = average_precision_score(
            yt,
            probability
        )

        roc_auc = roc_auc_score(
            yt,
            probability
        )

    else:

        pr_auc = np.nan
        roc_auc = np.nan


    rows.append(
        {
            "Therapy":
                therapy,

            "Support":
                int(
                    yt.sum()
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
    rows
)


print("\n")
print("=" * 100)

print(
    "INDIVIDUAL THERAPY RESULTS"
)

print("=" * 100)


print(
    therapy_results.round(
        2
    ).to_string(
        index=False
    )
)


# ============================================================
# 23. SAVE
# ============================================================

therapy_results.to_csv(
    RESULT_DIR
    / "improved_gat_therapy_results.csv",
    index=False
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

        "graph_definition":
            {
                "semantic_k":
                    SEMANTIC_K,

                "gene_neighbors":
                    MAX_GENE_NEIGHBORS,

                "condition_neighbors":
                    MAX_CONDITION_NEIGHBORS,
            }
    },

    MODEL_DIR
    / "improved_hybrid_gat.pt"
)


print(
    "\nImproved hybrid GAT completed."
)