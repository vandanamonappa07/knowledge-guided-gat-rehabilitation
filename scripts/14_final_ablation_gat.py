# ============================================================
# 14_final_ablation_gat.py
#
# FINAL LEAKAGE-CONTROLLED ABLATION STUDY
#
# Variants:
# A1 = BioBERT only
# A2 = BioBERT + Memory
# A3 = BioBERT + Memory + Balance
# A4 = BioBERT + Memory + Balance + Reaction
#
# Output:
# results\ablation\final_ablation_results.csv
# results\ablation\Figure_9_Final_Ablation.png
# ============================================================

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
    hamming_loss
)

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from torch_geometric.nn import GATConv

import matplotlib.pyplot as plt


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
    / "ablation"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
    / "ablation"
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
# 3. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 80)
print("FINAL LEAKAGE-CONTROLLED GAT ABLATION STUDY")
print("=" * 80)

print("Device:", device)


# ============================================================
# 4. THERAPY CLASSES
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
# 5. FINAL GAT SETTINGS
#
# Keep identical to final improved Hybrid GAT
# ============================================================

SEMANTIC_K = 10

MAX_GENE_NEIGHBORS = 5

MAX_CONDITION_NEIGHBORS = 5

BIO_WEIGHT = 0.85

FUNCTION_WEIGHT = 0.15

DROPOUT = 0.25

LEARNING_RATE = 0.0007

WEIGHT_DECAY = 5e-4

POS_WEIGHT_CAP = 10.0

MAX_EPOCHS = 250

PATIENCE = 35

VALIDATE_EVERY = 5


# ============================================================
# 6. LOAD FINAL 771-D LEAKAGE-SAFE FEATURES
#
# Columns:
# 0:768   = masked BioBERT
# 768     = memory
# 769     = balance
# 770     = reaction
# ============================================================

X_train_full = np.load(
    FEATURE_DIR
    / "train_features_771.npy"
).astype(np.float32)

X_val_full = np.load(
    FEATURE_DIR
    / "validation_features_771.npy"
).astype(np.float32)

X_test_full = np.load(
    FEATURE_DIR
    / "test_features_771.npy"
).astype(np.float32)


print("\nFull feature matrices:")

print("Train      :", X_train_full.shape)
print("Validation :", X_val_full.shape)
print("Test       :", X_test_full.shape)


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


# ============================================================
# 8. LABEL PARSING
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

    for row_idx, value in enumerate(
        df["therapy_plan"]
    ):

        labels = parse_labels(value)

        for label in labels:

            label = str(label).strip()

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
# 9. PREPARE GENE AND CONDITION DATA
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
# 10. GENE / CONDITION LOOKUPS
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
# 11. HELPER
# ============================================================

def deterministic_subset(
    candidates,
    maximum
):

    candidates = sorted(
        set(candidates)
    )

    return candidates[:maximum]


# ============================================================
# 12. ABLATION VARIANTS
#
# Feature indices:
#
# BioBERT = 0:768
# Memory  = 768
# Balance = 769
# Reaction= 770
# ============================================================

ABLATION_VARIANTS = {

    "BioBERT only":
        list(range(768)),

    "BioBERT + Memory":
        list(range(769)),

    "BioBERT + Memory + Balance":
        list(range(770)),

    "BioBERT + Memory + Balance + Reaction":
        list(range(771)),
}


# ============================================================
# 13. GRAPH REPRESENTATION
#
# Graph is reconstructed for each ablation variant
# using the same graph-construction procedure.
#
# If no functional feature is present:
# semantic graph uses BioBERT only.
#
# If functional features are present:
# 85% BioBERT + 15% available functional features.
# ============================================================

def graph_representation(X):

    bio = normalize(
        X[:, :768],
        norm="l2"
    )

    # BioBERT only
    if X.shape[1] == 768:

        return bio.astype(
            np.float32
        )

    functional = normalize(
        X[:, 768:],
        norm="l2"
    )

    return np.concatenate(
        [
            bio * BIO_WEIGHT,
            functional * FUNCTION_WEIGHT
        ],
        axis=1
    ).astype(np.float32)


# ============================================================
# 14. BUILD TRAIN HYBRID GRAPH
# ============================================================

def build_train_graph(
    G_train
):

    semantic_knn = NearestNeighbors(
        n_neighbors=SEMANTIC_K + 1,
        metric="cosine",
        algorithm="brute"
    )

    semantic_knn.fit(
        G_train
    )

    _, semantic_neighbors = (
        semantic_knn.kneighbors(
            G_train
        )
    )


    edges = set()


    for i in range(
        len(train_df)
    ):

        # ----------------------------------------------------
        # Self loop
        # ----------------------------------------------------

        edges.add(
            (i, i)
        )


        # ----------------------------------------------------
        # Semantic neighbors
        # ----------------------------------------------------

        for j in semantic_neighbors[i]:

            j = int(j)

            if i == j:
                continue

            edges.add(
                (i, j)
            )

            edges.add(
                (j, i)
            )


        # ----------------------------------------------------
        # Shared gene
        # ----------------------------------------------------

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

            edges.add(
                (i, j)
            )

            edges.add(
                (j, i)
            )


        # ----------------------------------------------------
        # Same condition
        # ----------------------------------------------------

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
            for j in condition_candidates
            if j != i
        ]

        for j in deterministic_subset(
            condition_candidates,
            MAX_CONDITION_NEIGHBORS
        ):

            edges.add(
                (i, j)
            )

            edges.add(
                (j, i)
            )


    edge_index = np.asarray(
        sorted(edges),
        dtype=np.int64
    ).T


    return edge_index


# ============================================================
# 15. BUILD VALIDATION / TEST GRAPH
# ============================================================

def build_eval_graph(
    G_train,
    G_eval,
    train_edge_index,
    eval_genes,
    eval_conditions
):

    n_train = len(
        train_df
    )

    semantic_knn = NearestNeighbors(
        n_neighbors=SEMANTIC_K,
        metric="cosine",
        algorithm="brute"
    )

    semantic_knn.fit(
        G_train
    )

    _, semantic_neighbors = (
        semantic_knn.kneighbors(
            G_eval
        )
    )


    edges = set(
        map(
            tuple,
            train_edge_index.T
        )
    )


    for local_idx in range(
        len(G_eval)
    ):

        global_idx = (
            n_train
            + local_idx
        )


        # Self loop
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

            edges.add(
                (
                    int(j),
                    global_idx
                )
            )


        # ----------------------------------------------------
        # Shared gene training neighbors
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
        # Same condition training neighbors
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


# ============================================================
# 16. FINAL HYBRID GAT
#
# Same architecture used in final improved GAT
# ============================================================

class AblationGAT(nn.Module):

    def __init__(
        self,
        input_dim,
        num_classes=9
    ):

        super().__init__()


        # ----------------------------------------------------
        # GAT Layer 1
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # GAT Layer 2
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # GAT Layer 3
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Classifier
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
        # Layer 1
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Layer 2
        # ----------------------------------------------------

        x2 = self.gat2(
            x1,
            edge_index
        )

        x2 = (
            x2
            +
            self.residual2(
                x1
            )
        )

        x2 = self.norm2(
            x2
        )

        x2 = torch.nn.functional.elu(
            x2
        )


        # ----------------------------------------------------
        # Layer 3
        # ----------------------------------------------------

        x3 = self.gat3(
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

        x3 = torch.nn.functional.elu(
            x3
        )


        return self.classifier(
            x3
        )


# ============================================================
# 17. CLASS WEIGHTS
#
# Calculated from TRAINING labels only.
# Same for every ablation variant.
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
# 18. THRESHOLD OPTIMIZATION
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


    for class_idx in range(
        NUM_CLASSES
    ):

        best_threshold = 0.50

        best_f1 = -1.0


        for threshold in (
            THRESHOLD_GRID
        ):

            prediction = (
                probabilities[
                    :,
                    class_idx
                ]
                >= threshold
            ).astype(int)


            score = f1_score(
                y_true[
                    :,
                    class_idx
                ],
                prediction,
                zero_division=0
            )


            if score > best_f1:

                best_f1 = score

                best_threshold = (
                    threshold
                )


        thresholds[
            class_idx
        ] = best_threshold


    return thresholds


# ============================================================
# 19. TRAIN ONE ABLATION VARIANT
# ============================================================

def run_variant(
    variant_name,
    feature_indices
):

    print("\n")
    print("=" * 90)
    print("ABLATION VARIANT:", variant_name)
    print("=" * 90)


    # --------------------------------------------------------
    # Reset reproducibility before EVERY model
    # --------------------------------------------------------

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            SEED
        )


    # --------------------------------------------------------
    # Select features
    # --------------------------------------------------------

    X_train = (
        X_train_full[
            :,
            feature_indices
        ]
        .copy()
        .astype(np.float32)
    )

    X_val = (
        X_val_full[
            :,
            feature_indices
        ]
        .copy()
        .astype(np.float32)
    )

    X_test = (
        X_test_full[
            :,
            feature_indices
        ]
        .copy()
        .astype(np.float32)
    )


    input_dim = X_train.shape[1]


    print(
        "Input dimension:",
        input_dim
    )


    # --------------------------------------------------------
    # Build graph representation
    # --------------------------------------------------------

    G_train = graph_representation(
        X_train
    )

    G_val = graph_representation(
        X_val
    )

    G_test = graph_representation(
        X_test
    )


    # --------------------------------------------------------
    # Build hybrid graphs
    # --------------------------------------------------------

    train_edge_np = (
        build_train_graph(
            G_train
        )
    )


    val_edge_np = (
        build_eval_graph(
            G_train,
            G_val,
            train_edge_np,
            val_genes,
            val_conditions
        )
    )


    test_edge_np = (
        build_eval_graph(
            G_train,
            G_test,
            train_edge_np,
            test_genes,
            test_conditions
        )
    )


    print(
        "Train edges:",
        train_edge_np.shape[1]
    )

    print(
        "Validation edges:",
        val_edge_np.shape[1]
    )

    print(
        "Test edges:",
        test_edge_np.shape[1]
    )


    # --------------------------------------------------------
    # Torch tensors
    # --------------------------------------------------------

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
        train_edge_np,
        dtype=torch.long,
        device=device
    )


    N_TRAIN = len(
        X_train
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
        val_edge_np,
        dtype=torch.long,
        device=device
    )


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = AblationGAT(
        input_dim=input_dim,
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


    # --------------------------------------------------------
    # Best model variables
    # --------------------------------------------------------

    best_micro_f1 = -1.0

    best_state = None

    best_thresholds = None

    best_epoch = 0

    patience_count = 0


    history_rows = []


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        model.train()

        optimizer.zero_grad()


        logits = model(
            train_x_t,
            train_edge_t
        )


        loss = criterion(
            logits,
            train_y_t
        )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )


        optimizer.step()


        # ----------------------------------------------------
        # Validation every 5 epochs
        # ----------------------------------------------------

        if (
            epoch
            % VALIDATE_EVERY
            != 0
        ):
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


            val_prob = (
                torch.sigmoid(
                    val_logits
                )
                .cpu()
                .numpy()
            )


        thresholds = tune_thresholds(
            y_val,
            val_prob
        )


        val_pred = (
            val_prob
            >= thresholds.reshape(
                1,
                -1
            )
        ).astype(int)


        validation_micro_f1 = (
            f1_score(
                y_val,
                val_pred,
                average="micro",
                zero_division=0
            )
        )


        history_rows.append(
            {
                "Epoch":
                    epoch,

                "Train_Loss":
                    float(
                        loss.item()
                    ),

                "Validation_Micro_F1":
                    float(
                        validation_micro_f1
                    )
            }
        )


        print(

            f"Epoch {epoch:03d} | "

            f"Loss={loss.item():.4f} | "

            f"Validation Micro-F1="
            f"{validation_micro_f1:.4f}"
        )


        # ----------------------------------------------------
        # BEST MODEL
        # ----------------------------------------------------

        if (
            validation_micro_f1
            > best_micro_f1
        ):

            best_micro_f1 = (
                validation_micro_f1
            )

            best_thresholds = (
                thresholds.copy()
            )

            best_epoch = epoch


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

            patience_count += (
                VALIDATE_EVERY
            )


        if (
            patience_count
            >= PATIENCE
        ):

            print(
                "Early stopping."
            )

            break


    # --------------------------------------------------------
    # Restore best model
    # --------------------------------------------------------

    model.load_state_dict(
        best_state
    )

    model.eval()


    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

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
        test_edge_np,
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


    # --------------------------------------------------------
    # REQUIRED ABLATION METRICS
    # --------------------------------------------------------

    micro_precision = (
        precision_score(
            y_test,
            test_pred,
            average="micro",
            zero_division=0
        )
    )


    micro_recall = (
        recall_score(
            y_test,
            test_pred,
            average="micro",
            zero_division=0
        )
    )


    micro_f1 = (
        f1_score(
            y_test,
            test_pred,
            average="micro",
            zero_division=0
        )
    )


    hloss = hamming_loss(
        y_test,
        test_pred
    )


    print("\nBEST EPOCH:", best_epoch)

    print(
        "Best Validation Micro-F1:",
        f"{best_micro_f1 * 100:.2f}%"
    )

    print("\nTEST RESULTS")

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

    print(
        f"Hamming Loss    : "
        f"{hloss:.4f}"
    )


    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    safe_name = (
        variant_name
        .replace(" ", "_")
        .replace("+", "plus")
    )


    pd.DataFrame(
        history_rows
    ).to_csv(

        RESULT_DIR
        / f"{safe_name}_history.csv",

        index=False
    )


    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    torch.save(

        {
            "model_state_dict":
                best_state,

            "variant":
                variant_name,

            "input_dim":
                input_dim,

            "best_epoch":
                best_epoch,

            "best_validation_micro_f1":
                best_micro_f1,

            "thresholds":
                best_thresholds,
        },

        MODEL_DIR
        / f"{safe_name}.pt"
    )


    # --------------------------------------------------------
    # Return table row
    # --------------------------------------------------------

    return {

        "Model":
            variant_name,

        "Input_Dimension":
            input_dim,

        "Best_Epoch":
            best_epoch,

        "Validation_Micro_F1":
            best_micro_f1 * 100,

        "Micro_Precision":
            micro_precision * 100,

        "Micro_Recall":
            micro_recall * 100,

        "Micro_F1":
            micro_f1 * 100,

        "Hamming_Loss":
            hloss,
    }


# ============================================================
# 20. RUN ALL FOUR VARIANTS
# ============================================================

results = []


for variant_name, indices in (
    ABLATION_VARIANTS.items()
):

    result = run_variant(
        variant_name,
        indices
    )

    results.append(
        result
    )


# ============================================================
# 21. FINAL TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


# Paper-ready rounding
for column in [
    "Validation_Micro_F1",
    "Micro_Precision",
    "Micro_Recall",
    "Micro_F1",
]:

    results_df[
        column
    ] = (
        results_df[
            column
        ]
        .round(2)
    )


results_df[
    "Hamming_Loss"
] = (
    results_df[
        "Hamming_Loss"
    ]
    .round(4)
)


FINAL_FILE = (
    RESULT_DIR
    / "final_ablation_results.csv"
)


results_df.to_csv(
    FINAL_FILE,
    index=False
)


print("\n")
print("=" * 100)
print("FINAL ABLATION RESULTS")
print("=" * 100)


print(
    results_df[
        [
            "Model",
            "Micro_Precision",
            "Micro_Recall",
            "Micro_F1",
            "Hamming_Loss",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# 22. FIGURE 9
# ============================================================

plot_df = results_df.copy()


x = np.arange(
    len(plot_df)
)

width = 0.25


plt.figure(
    figsize=(11, 6)
)


plt.bar(

    x - width,

    plot_df[
        "Micro_Precision"
    ],

    width,

    label="Micro Precision"
)


plt.bar(

    x,

    plot_df[
        "Micro_Recall"
    ],

    width,

    label="Micro Recall"
)


plt.bar(

    x + width,

    plot_df[
        "Micro_F1"
    ],

    width,

    label="Micro F1"
)


plt.xticks(

    x,

    [
        "BioBERT",
        "+ Memory",
        "+ Memory\n+ Balance",
        "+ Memory\n+ Balance\n+ Reaction",
    ]
)


plt.ylabel(
    "Performance (%)"
)

plt.xlabel(
    "Feature Configuration"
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


FIGURE_FILE = (
    RESULT_DIR
    / "Figure_9_Final_Ablation.png"
)


plt.savefig(
    FIGURE_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 23. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 80)

print(
    "ABLATION STUDY COMPLETED"
)

print("=" * 80)


print(
    "\nFinal table:"
)

print(
    FINAL_FILE
)


print(
    "\nFigure 9:"
)

print(
    FIGURE_FILE
)


print(
    "\nIMPORTANT:"
)

print(
    "All four models used the same group-wise split, "
    "training labels, GAT architecture, validation-only "
    "threshold selection and independent test set."
)