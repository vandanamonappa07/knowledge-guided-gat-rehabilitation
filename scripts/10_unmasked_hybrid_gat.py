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

# IMPORTANT:
# These must contain the ORIGINAL UNMASKED BioBERT embeddings.
EMBEDDING_DIR = (
    BASE_DIR
    / "processed_data"
    / "embeddings_unmasked"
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
    / "unmasked_hybrid_gat"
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
    in enumerate(THERAPY_CLASSES)
}


# ============================================================
# 4. SETTINGS
#
# Keep identical to improved MASKED hybrid GAT.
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

print("Device:", device)


# ============================================================
# 6. LOAD UNMASKED BIOBERT EMBEDDINGS
# ============================================================

train_embeddings = np.load(
    EMBEDDING_DIR
    / "train_biobert_embeddings.npy"
).astype(np.float32)

val_embeddings = np.load(
    EMBEDDING_DIR
    / "validation_biobert_embeddings.npy"
).astype(np.float32)

test_embeddings = np.load(
    EMBEDDING_DIR
    / "test_biobert_embeddings.npy"
).astype(np.float32)


print("\nUNMASKED BioBERT embeddings:")

print(
    "Train:",
    train_embeddings.shape
)

print(
    "Validation:",
    val_embeddings.shape
)

print(
    "Test:",
    test_embeddings.shape
)


if train_embeddings.shape != (4706, 768):
    raise ValueError(
        f"Unexpected train shape: "
        f"{train_embeddings.shape}"
    )

if val_embeddings.shape != (1026, 768):
    raise ValueError(
        f"Unexpected validation shape: "
        f"{val_embeddings.shape}"
    )

if test_embeddings.shape != (865, 768):
    raise ValueError(
        f"Unexpected test shape: "
        f"{test_embeddings.shape}"
    )


# ============================================================
# 7. LOAD DATA
#
# Functional scores remain exactly the SAME as the
# leakage-controlled experiment.
#
# Thus only BioBERT masking changes in this ablation.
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


print("\nCases:")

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
# 8. FUNCTIONAL SCORES
# ============================================================

score_columns = [
    "memory_score",
    "balance_score",
    "reaction_score",
]


train_scores_raw = (
    train_df[
        score_columns
    ]
    .astype(float)
    .to_numpy()
)

val_scores_raw = (
    val_df[
        score_columns
    ]
    .astype(float)
    .to_numpy()
)

test_scores_raw = (
    test_df[
        score_columns
    ]
    .astype(float)
    .to_numpy()
)


# ============================================================
# 9. USE EXISTING TRAIN-FITTED SCALER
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

test_scores = scaler.transform(
    test_scores_raw
).astype(np.float32)


# ============================================================
# 10. CREATE 771-D UNMASKED FEATURES
#
# ONLY difference:
#
# 768 UNMASKED BioBERT
# +
# same 3 functional scores
# ============================================================

X_train = np.concatenate(
    [
        train_embeddings,
        train_scores
    ],
    axis=1
).astype(np.float32)

X_val = np.concatenate(
    [
        val_embeddings,
        val_scores
    ],
    axis=1
).astype(np.float32)

X_test = np.concatenate(
    [
        test_embeddings,
        test_scores
    ],
    axis=1
).astype(np.float32)


print("\nMultimodal features:")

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


# ============================================================
# 11. TARGET LABELS
# ============================================================

def parse_labels(value):

    if isinstance(
        value,
        list
    ):
        return value

    if pd.isna(value):
        return []

    text = str(value).strip()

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

    return list(output)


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
                    class_to_index[label]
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


# ============================================================
# 12. GRAPH REPRESENTATION
#
# Same graph formulation as improved masked GAT.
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
# 13. GENE / CONDITION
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

    text = normalize_text(
        value
    )

    return {
        gene.strip()
        for gene in text.split(";")
        if gene.strip()
    }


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
# 14. LOOKUP TABLES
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
# 15. SEMANTIC KNN
# ============================================================

knn = NearestNeighbors(
    n_neighbors=SEMANTIC_K + 1,
    metric="cosine",
    algorithm="brute"
)

knn.fit(
    G_train
)

_, train_semantic_neighbors = (
    knn.kneighbors(
        G_train
    )
)


# ============================================================
# 16. HELPER
# ============================================================

def deterministic_subset(
    candidates,
    maximum
):

    candidates = sorted(
        set(candidates)
    )

    return candidates[
        :maximum
    ]


# ============================================================
# 17. TRAIN HYBRID GRAPH
# ============================================================

train_edges = set()


for i in range(
    len(train_df)
):

    # self-loop
    train_edges.add(
        (i, i)
    )


    # --------------------------------------------------------
    # Semantic neighbors
    # --------------------------------------------------------

    for j in (
        train_semantic_neighbors[i]
    ):

        j = int(j)

        if i == j:
            continue

        train_edges.add(
            (i, j)
        )

        train_edges.add(
            (j, i)
        )


    # --------------------------------------------------------
    # Gene relationships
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

        train_edges.add(
            (i, j)
        )

        train_edges.add(
            (j, i)
        )


    # --------------------------------------------------------
    # Condition relationships
    # --------------------------------------------------------

    condition = (
        train_conditions[i]
    )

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
        for j
        in condition_candidates
        if j != i
    ]


    for j in deterministic_subset(
        condition_candidates,
        MAX_CONDITION_NEIGHBORS
    ):

        train_edges.add(
            (i, j)
        )

        train_edges.add(
            (j, i)
        )


train_edge_index_np = (
    np.asarray(
        sorted(
            train_edges
        ),
        dtype=np.int64
    ).T
)


print(
    "\nTrain hybrid edges:",
    train_edge_index_np.shape[1]
)


# ============================================================
# 18. EVALUATION GRAPH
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

        edges.add(
            (
                global_idx,
                global_idx
            )
        )


        # Semantic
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


        # Gene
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


        # Condition
        condition = (
            eval_conditions[
                local_idx
            ]
        )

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
    "Validation hybrid edges:",
    val_edge_index_np.shape[1]
)

print(
    "Test hybrid edges:",
    test_edge_index_np.shape[1]
)


# ============================================================
# 19. IMPROVED GAT
# ============================================================

class ImprovedGAT(
    nn.Module
):

    def __init__(
        self,
        input_dim=771,
        num_classes=9
    ):

        super().__init__()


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

        self.residual2 = nn.Linear(
            128,
            64
        )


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

        x1 = self.gat1(
            x,
            edge_index
        )

        x1 = self.norm1(
            x1
        )

        x1 = (
            torch.nn.functional.elu(
                x1
            )
        )


        x2 = self.gat2(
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
            torch.nn.functional.elu(
                x2
            )
        )


        x3 = self.gat3(
            x2,
            edge_index
        )

        x3 = x3 + x2

        x3 = self.norm3(
            x3
        )

        x3 = (
            torch.nn.functional.elu(
                x3
            )
        )


        return self.classifier(
            x3
        )


# ============================================================
# 20. POSITIVE WEIGHTS
# ============================================================

positive_counts = (
    y_train.sum(
        axis=0
    )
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
# 21. TENSORS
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
).astype(np.float32)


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
# 22. MODEL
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
# 23. VALIDATION THRESHOLDS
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

        best_f1 = -1.0
        best_threshold = 0.50

        for threshold in (
            threshold_grid
        ):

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
                best_threshold = (
                    threshold
                )


        thresholds[i] = (
            best_threshold
        )


    return thresholds


# ============================================================
# 24. TRAIN
#
# Model selection based ONLY on validation Micro-F1.
# ============================================================

best_micro_f1 = -1.0

best_state = None

best_thresholds = None

best_epoch = 0

patience_count = 0


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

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


    # evaluate every 5 epochs
    if epoch % 5 != 0:
        continue


    model.eval()


    with torch.no_grad():

        all_logits = model(
            val_x_t,
            val_edge_t
        )

        val_logits = (
            all_logits[
                N_TRAIN:
            ]
        )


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

        best_micro_f1 = (
            micro_f1
        )

        best_thresholds = (
            thresholds.copy()
        )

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


    if (
        patience_count
        >= PATIENCE
    ):

        print(
            "\nEarly stopping."
        )

        break


# ============================================================
# 25. LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    best_state
)

model.eval()


print(
    "\nBest epoch:",
    best_epoch
)

print(
    "Best validation Micro-F1:",
    f"{best_micro_f1 * 100:.2f}%"
)


# ============================================================
# 26. TEST
# ============================================================

combined_test_x = np.concatenate(
    [
        X_train,
        X_test
    ],
    axis=0
).astype(np.float32)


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
# 27. ONLY REQUIRED OVERALL METRICS
# ============================================================

micro_precision = precision_score(
    y_test,
    test_pred,
    average="micro",
    zero_division=0
)

micro_recall = recall_score(
    y_test,
    test_pred,
    average="micro",
    zero_division=0
)

micro_f1 = f1_score(
    y_test,
    test_pred,
    average="micro",
    zero_division=0
)


print("\n")
print("=" * 80)

print(
    "UNMASKED HYBRID GAT - OVERALL"
)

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
# 28. PRIMARY RESULT:
# INDIVIDUAL 9 THERAPY RESULTS
# ============================================================

rows = []


for i, therapy in enumerate(
    THERAPY_CLASSES
):

    yt = y_test[
        :,
        i
    ]

    yp = test_pred[
        :,
        i
    ]

    prob = test_prob[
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

        pr_auc = (
            average_precision_score(
                yt,
                prob
            )
        )

        roc_auc = (
            roc_auc_score(
                yt,
                prob
            )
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
    "UNMASKED INDIVIDUAL THERAPY RESULTS"
)

print("=" * 100)


print(
    therapy_results
    .round(2)
    .to_string(
        index=False
    )
)


# ============================================================
# 29. SAVE SEPARATELY
# ============================================================

therapy_results.to_csv(
    RESULT_DIR
    / "unmasked_hybrid_gat_therapy_results.csv",
    index=False
)


np.save(
    RESULT_DIR
    / "unmasked_test_probabilities.npy",
    test_prob
)


np.save(
    RESULT_DIR
    / "unmasked_test_predictions.npy",
    test_pred
)


with open(
    RESULT_DIR
    / "unmasked_thresholds.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            therapy:
                float(
                    best_thresholds[i]
                )

            for i, therapy
            in enumerate(
                THERAPY_CLASSES
            )
        },
        f,
        indent=4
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

        "experiment":
            "UNMASKED phenotype upper-bound ablation",

        "semantic_k":
            SEMANTIC_K,

        "max_gene_neighbors":
            MAX_GENE_NEIGHBORS,

        "max_condition_neighbors":
            MAX_CONDITION_NEIGHBORS,
    },

    MODEL_DIR
    / "unmasked_hybrid_gat.pt"
)


print("\n")
print(
    "Unmasked hybrid GAT experiment completed."
)

print(
    "Results saved separately in:"
)

print(
    RESULT_DIR
)

print(
    "\nIMPORTANT:"
)

print(
    "This is an UNMASKED upper-bound/ablation experiment."
)

print(
    "Do not replace the leakage-controlled "
    "masked result with this result."
)