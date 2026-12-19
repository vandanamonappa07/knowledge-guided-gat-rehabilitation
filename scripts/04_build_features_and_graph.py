from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize


# ============================================================
# PATHS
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

FEATURE_DIR = (
    BASE_DIR
    / "processed_data"
    / "features"
)

GRAPH_DIR = (
    BASE_DIR
    / "processed_data"
    / "graphs"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
)

FEATURE_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

TOP_K = 10

BIOBERT_WEIGHT = 0.80
FUNCTIONAL_WEIGHT = 0.20


# ============================================================
# INPUT FILES
# ============================================================

EMBEDDING_FILES = {
    "train":
        EMBEDDING_DIR
        / "train_biobert_embeddings.npy",

    "validation":
        EMBEDDING_DIR
        / "validation_biobert_embeddings.npy",

    "test":
        EMBEDDING_DIR
        / "test_biobert_embeddings.npy",
}


SCORE_FILES = {
    "train":
        SCORE_DIR
        / "train_functional_scores.csv",

    "validation":
        SCORE_DIR
        / "validation_functional_scores.csv",

    "test":
        SCORE_DIR
        / "test_functional_scores.csv",
}


# ============================================================
# LOAD EMBEDDINGS
# ============================================================

embeddings = {}

for split, file_path in EMBEDDING_FILES.items():

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing embedding file:\n{file_path}"
        )

    embeddings[split] = np.load(
        file_path
    ).astype(np.float32)

    print(
        split,
        "embedding shape:",
        embeddings[split].shape
    )


# ============================================================
# LOAD FUNCTIONAL SCORES
# ============================================================

score_columns = [
    "memory_score",
    "balance_score",
    "reaction_score",
]

score_frames = {}

for split, file_path in SCORE_FILES.items():

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing score file:\n{file_path}"
        )

    df = pd.read_csv(
        file_path
    )

    missing = [
        col
        for col in score_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{split}: missing score columns {missing}"
        )

    score_frames[split] = df


# ============================================================
# CHECK ROW ALIGNMENT
# ============================================================

for split in [
    "train",
    "validation",
    "test"
]:

    if (
        len(score_frames[split])
        != embeddings[split].shape[0]
    ):

        raise ValueError(
            f"Row mismatch for {split}: "
            f"{len(score_frames[split])} score rows vs "
            f"{embeddings[split].shape[0]} embeddings"
        )


# ============================================================
# STANDARDIZE FUNCTIONAL SCORES
# Fit ONLY on training data
# ============================================================

train_scores = (
    score_frames["train"][
        score_columns
    ]
    .astype(float)
    .to_numpy()
)

val_scores = (
    score_frames["validation"][
        score_columns
    ]
    .astype(float)
    .to_numpy()
)

test_scores = (
    score_frames["test"][
        score_columns
    ]
    .astype(float)
    .to_numpy()
)


scaler = StandardScaler()

scaled_scores = {}

scaled_scores["train"] = (
    scaler.fit_transform(
        train_scores
    )
    .astype(np.float32)
)

scaled_scores["validation"] = (
    scaler.transform(
        val_scores
    )
    .astype(np.float32)
)

scaled_scores["test"] = (
    scaler.transform(
        test_scores
    )
    .astype(np.float32)
)


SCALER_FILE = (
    MODEL_DIR
    / "functional_score_scaler.joblib"
)

joblib.dump(
    scaler,
    SCALER_FILE
)

print(
    "\nScaler saved:",
    SCALER_FILE
)


# ============================================================
# CREATE 771-D MULTIMODAL FEATURES
# ============================================================

features = {}

for split in [
    "train",
    "validation",
    "test"
]:

    features[split] = np.concatenate(
        [
            embeddings[split],
            scaled_scores[split]
        ],
        axis=1
    ).astype(np.float32)

    if features[split].shape[1] != 771:

        raise ValueError(
            f"{split}: expected 771 features, "
            f"received {features[split].shape[1]}"
        )

    output_file = (
        FEATURE_DIR
        / f"{split}_features_771.npy"
    )

    np.save(
        output_file,
        features[split]
    )

    print(
        split,
        "feature shape:",
        features[split].shape
    )

    print(
        "Saved:",
        output_file
    )


# ============================================================
# PREPARE GRAPH SIMILARITY FEATURES
#
# BioBERT and functional scores are normalized separately
# and then combined using 80/20 weighting.
# ============================================================

graph_features = {}

for split in [
    "train",
    "validation",
    "test"
]:

    normalized_embeddings = normalize(
        embeddings[split],
        norm="l2"
    ).astype(np.float32)

    normalized_functional = normalize(
        scaled_scores[split],
        norm="l2"
    ).astype(np.float32)

    graph_features[split] = np.concatenate(
        [
            normalized_embeddings
            * BIOBERT_WEIGHT,

            normalized_functional
            * FUNCTIONAL_WEIGHT,
        ],
        axis=1
    ).astype(np.float32)


# ============================================================
# BUILD TRAINING GRAPH ONLY
# ============================================================

train_graph_features = (
    graph_features["train"]
)

n_train = len(train_graph_features)

neighbor_count = min(
    TOP_K + 1,
    n_train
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

    # self-loop
    train_edges.add(
        (
            node_index,
            node_index
        )
    )

    for neighbor_index in neighbors:

        neighbor_index = int(
            neighbor_index
        )

        if neighbor_index == node_index:
            continue

        # bidirectional training edges
        train_edges.add(
            (
                node_index,
                neighbor_index
            )
        )

        train_edges.add(
            (
                neighbor_index,
                node_index
            )
        )


train_edge_index = np.asarray(
    sorted(train_edges),
    dtype=np.int64
).T


TRAIN_EDGE_FILE = (
    GRAPH_DIR
    / "train_edge_index.npy"
)

np.save(
    TRAIN_EDGE_FILE,
    train_edge_index
)


print("\nTraining graph:")
print("Nodes:", n_train)
print(
    "Edges:",
    train_edge_index.shape[1]
)


# ============================================================
# CONNECT EVALUATION NODES TO TRAINING NODES ONLY
#
# No validation-validation edges
# No test-test edges
# No validation/test -> training modification
# ============================================================

def build_eval_edges(
    eval_graph_features,
    split_name
):

    n_eval = len(
        eval_graph_features
    )

    n_neighbors = min(
        TOP_K,
        n_train
    )

    eval_knn = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="cosine",
        algorithm="brute"
    )

    # Fit using TRAINING graph features only
    eval_knn.fit(
        train_graph_features
    )

    _, neighbor_indices = (
        eval_knn.kneighbors(
            eval_graph_features
        )
    )


    # Combined graph indexing:
    #
    # training nodes: 0 ... n_train-1
    # evaluation nodes:
    # n_train ... n_train+n_eval-1

    edges = set(
        map(
            tuple,
            train_edge_index.T
        )
    )


    for eval_local_index, neighbors in enumerate(
        neighbor_indices
    ):

        eval_global_index = (
            n_train
            + eval_local_index
        )

        # self-loop for evaluation node
        edges.add(
            (
                eval_global_index,
                eval_global_index
            )
        )

        for train_neighbor in neighbors:

            train_neighbor = int(
                train_neighbor
            )

            # Allow TRAIN -> EVAL message flow
            edges.add(
                (
                    train_neighbor,
                    eval_global_index
                )
            )


    edge_index = np.asarray(
        sorted(edges),
        dtype=np.int64
    ).T


    output_file = (
        GRAPH_DIR
        / f"{split_name}_edge_index.npy"
    )

    np.save(
        output_file,
        edge_index
    )


    print(
        f"\n{split_name.capitalize()} graph:"
    )

    print(
        "Training nodes:",
        n_train
    )

    print(
        "Evaluation nodes:",
        n_eval
    )

    print(
        "Combined nodes:",
        n_train + n_eval
    )

    print(
        "Edges:",
        edge_index.shape[1]
    )

    print(
        "Saved:",
        output_file
    )


    return edge_index


validation_edge_index = (
    build_eval_edges(
        graph_features["validation"],
        "validation"
    )
)

test_edge_index = (
    build_eval_edges(
        graph_features["test"],
        "test"
    )
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL FEATURE / GRAPH SUMMARY")
print("=" * 65)

print(
    "Train features:",
    features["train"].shape
)

print(
    "Validation features:",
    features["validation"].shape
)

print(
    "Test features:",
    features["test"].shape
)

print(
    "\nTrain graph edges:",
    train_edge_index.shape
)

print(
    "Validation graph edges:",
    validation_edge_index.shape
)

print(
    "Test graph edges:",
    test_edge_index.shape
)

print(
    "\nNo therapy labels were used "
    "for feature generation or graph construction."
)

print(
    "Feature and graph construction completed."
)