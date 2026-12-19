from pathlib import Path
import ast
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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

SCORE_DIR = (
    BASE_DIR
    / "processed_data"
    / "functional_scores"
)

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. THERAPY CATEGORIES
# Fixed order for all experiments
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

print("Number of therapy classes:", NUM_CLASSES)


# ============================================================
# 4. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# 5. LOAD FEATURES
# ============================================================

train_x_np = np.load(
    FEATURE_DIR / "train_features_771.npy"
).astype(np.float32)

val_x_np = np.load(
    FEATURE_DIR / "validation_features_771.npy"
).astype(np.float32)

print("\nFeature shapes:")
print("Train:", train_x_np.shape)
print("Validation:", val_x_np.shape)

assert train_x_np.shape == (4706, 771)
assert val_x_np.shape == (1026, 771)


# ============================================================
# 6. LOAD GRAPHS
# ============================================================

train_edge_np = np.load(
    GRAPH_DIR / "train_edge_index.npy"
).astype(np.int64)

val_edge_np = np.load(
    GRAPH_DIR / "validation_edge_index.npy"
).astype(np.int64)

print("\nGraph shapes:")
print("Train:", train_edge_np.shape)
print("Validation:", val_edge_np.shape)


# ============================================================
# 7. LOAD LABEL DATA
# ============================================================

train_df = pd.read_csv(
    SCORE_DIR / "train_functional_scores.csv"
)

val_df = pd.read_csv(
    SCORE_DIR / "validation_functional_scores.csv"
)

if "therapy_plan" not in train_df.columns:
    raise ValueError(
        "therapy_plan column missing from training data."
    )

if "therapy_plan" not in val_df.columns:
    raise ValueError(
        "therapy_plan column missing from validation data."
    )


# ============================================================
# 8. PARSE THERAPY PLAN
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


# ============================================================
# 9. MULTI-HOT LABEL ENCODING
# ============================================================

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
        dtype=np.float32
    )

    unknown_labels = set()

    for row_index, value in enumerate(
        df["therapy_plan"]
    ):

        therapies = parse_therapy_plan(
            value
        )

        for therapy in therapies:

            therapy = str(
                therapy
            ).strip()

            if therapy in class_to_index:

                y[
                    row_index,
                    class_to_index[therapy]
                ] = 1.0

            else:

                unknown_labels.add(
                    therapy
                )

    if unknown_labels:

        raise ValueError(
            "Unknown therapy labels found:\n"
            + "\n".join(
                sorted(unknown_labels)
            )
        )

    return y


train_y_np = create_label_matrix(
    train_df
)

val_y_np = create_label_matrix(
    val_df
)


print("\nLabel matrix shapes:")
print("Train:", train_y_np.shape)
print("Validation:", val_y_np.shape)


# ============================================================
# 10. TRAINING LABEL DISTRIBUTION
# ============================================================

positive_counts = train_y_np.sum(
    axis=0
)

negative_counts = (
    len(train_y_np)
    - positive_counts
)


print("\nTraining therapy distribution:")

for therapy, count in zip(
    THERAPY_CLASSES,
    positive_counts
):

    print(
        f"{therapy:35s} : "
        f"{int(count)}"
    )


# ============================================================
# 11. POSITIVE CLASS WEIGHTS
#
# Calculated ONLY from training labels.
# ============================================================

pos_weight_np = (
    negative_counts
    / np.maximum(
        positive_counts,
        1
    )
).astype(np.float32)


print("\nRaw positive weights:")

for therapy, weight in zip(
    THERAPY_CLASSES,
    pos_weight_np
):

    print(
        f"{therapy:35s} : "
        f"{weight:.4f}"
    )


# ============================================================
# IMPORTANT:
# Extremely rare classes can create enormous weights.
#
# We cap weights to improve training stability.
# This does NOT add artificial samples.
# ============================================================

MAX_POS_WEIGHT = 20.0

pos_weight_np = np.clip(
    pos_weight_np,
    1.0,
    MAX_POS_WEIGHT
)


print("\nWeights used for training:")

for therapy, weight in zip(
    THERAPY_CLASSES,
    pos_weight_np
):

    print(
        f"{therapy:35s} : "
        f"{weight:.4f}"
    )


# ============================================================
# 12. CONVERT TO TENSORS
# ============================================================

train_x = torch.tensor(
    train_x_np,
    dtype=torch.float32,
    device=device
)

train_y = torch.tensor(
    train_y_np,
    dtype=torch.float32,
    device=device
)

train_edge_index = torch.tensor(
    train_edge_np,
    dtype=torch.long,
    device=device
)


# Validation graph contains:
#
# [training nodes]
# +
# [validation nodes]
#
# Therefore validation feature matrix must also contain both.
# ============================================================

val_combined_x_np = np.concatenate(
    [
        train_x_np,
        val_x_np
    ],
    axis=0
).astype(np.float32)


val_combined_x = torch.tensor(
    val_combined_x_np,
    dtype=torch.float32,
    device=device
)

val_edge_index = torch.tensor(
    val_edge_np,
    dtype=torch.long,
    device=device
)

val_y = torch.tensor(
    val_y_np,
    dtype=torch.float32,
    device=device
)


N_TRAIN = train_x_np.shape[0]
N_VAL = val_x_np.shape[0]


# ============================================================
# 13. DEFINE 3-LAYER GAT
#
# Layer 1: 4 attention heads
# Layer 2: 2 attention heads
# Layer 3: 1 attention head
# Fully connected output layer -> 9 logits
# ============================================================

class RehabilitationGAT(nn.Module):

    def __init__(
        self,
        input_dim=771,
        hidden1=128,
        hidden2=64,
        hidden3=32,
        num_classes=9,
        dropout=0.30
    ):

        super().__init__()

        self.dropout = nn.Dropout(
            dropout
        )

        # ----------------------------------------------------
        # GAT Layer 1
        # 128 total dimensions:
        # 32 x 4 heads
        # ----------------------------------------------------

        self.gat1 = GATConv(
            in_channels=input_dim,
            out_channels=32,
            heads=4,
            concat=True,
            dropout=dropout,
            add_self_loops=False
        )


        # ----------------------------------------------------
        # GAT Layer 2
        # Input = 32*4 = 128
        # Output = 32*2 = 64
        # ----------------------------------------------------

        self.gat2 = GATConv(
            in_channels=128,
            out_channels=32,
            heads=2,
            concat=True,
            dropout=dropout,
            add_self_loops=False
        )


        # ----------------------------------------------------
        # GAT Layer 3
        # Input = 64
        # Output = 32
        # ----------------------------------------------------

        self.gat3 = GATConv(
            in_channels=64,
            out_channels=32,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=False
        )


        # ----------------------------------------------------
        # Fully connected output layer
        #
        # NO sigmoid here.
        # BCEWithLogitsLoss applies sigmoid internally.
        # ----------------------------------------------------

        self.classifier = nn.Linear(
            hidden3,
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


        logits = self.classifier(
            x
        )

        return logits


# ============================================================
# 14. INITIALIZE MODEL
# ============================================================

model = RehabilitationGAT(
    input_dim=771,
    num_classes=NUM_CLASSES
).to(device)


print("\nModel:")
print(model)


# ============================================================
# 15. LOSS
# ============================================================

pos_weight = torch.tensor(
    pos_weight_np,
    dtype=torch.float32,
    device=device
)


criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# ============================================================
# 16. OPTIMIZER
# ============================================================

LEARNING_RATE = 0.001
WEIGHT_DECAY = 5e-4

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# 17. TRAINING SETTINGS
# ============================================================

MAX_EPOCHS = 300

PATIENCE = 30

best_val_loss = float("inf")

epochs_without_improvement = 0


BEST_MODEL_FILE = (
    MODEL_DIR
    / "best_gat_model.pt"
)


HISTORY_FILE = (
    RESULT_DIR
    / "gat_training_history.csv"
)


history = []


# ============================================================
# 18. TRAINING LOOP
# ============================================================

print("\n")
print("=" * 70)
print("STARTING GAT TRAINING")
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
        train_x,
        train_edge_index
    )

    train_loss = criterion(
        train_logits,
        train_y
    )

    train_loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=5.0
    )

    optimizer.step()


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        val_all_logits = model(
            val_combined_x,
            val_edge_index
        )

        # Validation nodes are appended after training nodes.
        val_logits = val_all_logits[
            N_TRAIN:
            N_TRAIN + N_VAL
        ]

        val_loss = criterion(
            val_logits,
            val_y
        )


    train_loss_value = (
        train_loss.item()
    )

    val_loss_value = (
        val_loss.item()
    )


    history.append(
        {
            "epoch": epoch,
            "train_loss":
                train_loss_value,
            "validation_loss":
                val_loss_value
        }
    )


    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    if (
        epoch == 1
        or epoch % 10 == 0
    ):

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: "
            f"{train_loss_value:.6f} | "
            f"Validation Loss: "
            f"{val_loss_value:.6f}"
        )


    # --------------------------------------------------------
    # EARLY STOPPING / BEST MODEL
    # --------------------------------------------------------

    if (
        val_loss_value
        < best_val_loss - 1e-5
    ):

        best_val_loss = (
            val_loss_value
        )

        epochs_without_improvement = 0


        torch.save(
            {
                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "validation_loss":
                    best_val_loss,

                "therapy_classes":
                    THERAPY_CLASSES,

                "input_dim": 771,

                "architecture": {
                    "gat1_heads": 4,
                    "gat2_heads": 2,
                    "gat3_heads": 1,
                    "dropout": 0.30
                },

                "pos_weight":
                    pos_weight_np,

                "seed":
                    SEED
            },
            BEST_MODEL_FILE
        )


        print(
            f"  -> Best model saved "
            f"(validation loss "
            f"{best_val_loss:.6f})"
        )


    else:

        epochs_without_improvement += 1


    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            "\nEarly stopping."
        )

        print(
            "No validation-loss improvement "
            f"for {PATIENCE} epochs."
        )

        break


# ============================================================
# 19. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    HISTORY_FILE,
    index=False
)


# ============================================================
# 20. FINAL TRAINING SUMMARY
# ============================================================

checkpoint = torch.load(
    BEST_MODEL_FILE,
    map_location=device
)


print("\n")
print("=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print(
    "Best epoch:",
    checkpoint["epoch"]
)

print(
    "Best validation loss:",
    checkpoint["validation_loss"]
)

print(
    "Best model:",
    BEST_MODEL_FILE
)

print(
    "Training history:",
    HISTORY_FILE
)

print(
    "\nIMPORTANT:"
)

print(
    "Test dataset was NOT used "
    "during model training."
)

print(
    "Next step: validation threshold "
    "selection followed by one-time "
    "test evaluation."
)