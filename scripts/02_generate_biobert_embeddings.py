from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModel


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

SPLIT_DIR = (
    BASE_DIR
    / "processed_data"
    / "splits"
)

EMBEDDING_DIR = (
    BASE_DIR
    / "processed_data"
    / "embeddings_leakage_safe"
)

EMBEDDING_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FILES = {
    "train":
        SPLIT_DIR
        / "train_leakage_safe_biobert_input.csv",

    "validation":
        SPLIT_DIR
        / "validation_leakage_safe_biobert_input.csv",

    "test":
        SPLIT_DIR
        / "test_leakage_safe_biobert_input.csv",
}


# ============================================================
# BIOBERT SETTINGS
# ============================================================

MODEL_NAME = "dmis-lab/biobert-base-cased-v1.2"

MAX_LENGTH = 512

# Start with 32.
# If memory is sufficient, you can later try 64.
BATCH_SIZE = 32


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("DEVICE INFORMATION")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

else:

    print(
        "GPU not available. "
        "BioBERT inference will use CPU."
    )


# ============================================================
# LOAD BIOBERT
# ============================================================

print("\nLoading BioBERT...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = AutoModel.from_pretrained(
    MODEL_NAME
)

model = model.to(device)

model.eval()

print("BioBERT loaded successfully.")

print(
    "Hidden dimension:",
    model.config.hidden_size
)


# ============================================================
# EMBEDDING GENERATION
# ============================================================

def generate_embeddings(
    texts,
    batch_size=BATCH_SIZE
):

    all_embeddings = []

    total = len(texts)

    for start in range(
        0,
        total,
        batch_size
    ):

        end = min(
            start + batch_size,
            total
        )

        batch_texts = texts[
            start:end
        ]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(device)
            for key, value
            in encoded.items()
        }

        with torch.inference_mode():

            outputs = model(
                **encoded
            )

        # ----------------------------------------------------
        # CLS token embedding
        # ----------------------------------------------------

        cls_embeddings = (
            outputs
            .last_hidden_state[:, 0, :]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        all_embeddings.append(
            cls_embeddings
        )


        # ----------------------------------------------------
        # Free GPU memory after batch
        # ----------------------------------------------------

        del encoded
        del outputs

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


        print(
            f"\rProcessed "
            f"{end}/{total}",
            end="",
            flush=True
        )

    print()

    embeddings = np.vstack(
        all_embeddings
    )

    return embeddings


# ============================================================
# PROCESS EACH SPLIT
# ============================================================

for split_name, input_file in FILES.items():

    print("\n")
    print("=" * 60)
    print(
        f"PROCESSING: {split_name.upper()}"
    )
    print("=" * 60)


    # --------------------------------------------------------
    # Output file
    # --------------------------------------------------------

    output_file = (
        EMBEDDING_DIR
        / f"{split_name}_biobert_embeddings.npy"
    )


    # --------------------------------------------------------
    # Skip if already completed
    # --------------------------------------------------------

    if output_file.exists():

        existing = np.load(
            output_file,
            mmap_mode="r"
        )

        print(
            "Embedding file already exists."
        )

        print(
            "Existing shape:",
            existing.shape
        )

        if existing.shape[1] == 768:

            print(
                "Skipping this split."
            )

            continue

        else:

            print(
                "Existing file has wrong shape. "
                "Regenerating..."
            )


    # --------------------------------------------------------
    # Read input data
    # --------------------------------------------------------

    if not input_file.exists():

        raise FileNotFoundError(
            f"Input file not found:\n"
            f"{input_file}"
        )


    df = pd.read_csv(
        input_file
    )


    if "input_text" not in df.columns:

        raise ValueError(
            f"'input_text' column missing "
            f"from {input_file}"
        )


    texts = (
        df["input_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )


    print(
        "Number of cases:",
        len(texts)
    )


    # --------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------

    embeddings = generate_embeddings(
        texts
    )


    # --------------------------------------------------------
    # Validate dimensions
    # --------------------------------------------------------

    expected_rows = len(df)

    if embeddings.shape[0] != expected_rows:

        raise ValueError(
            "Embedding row count mismatch.\n"
            f"Expected: {expected_rows}\n"
            f"Received: {embeddings.shape[0]}"
        )


    if embeddings.shape[1] != 768:

        raise ValueError(
            "BioBERT embedding dimension "
            "must be 768.\n"
            f"Received: {embeddings.shape[1]}"
        )


    # --------------------------------------------------------
    # Save immediately after each split
    # --------------------------------------------------------

    np.save(
        output_file,
        embeddings
    )


    print(
        "Embedding shape:",
        embeddings.shape
    )

    print(
        "Saved:",
        output_file
    )


    # --------------------------------------------------------
    # Release RAM
    # --------------------------------------------------------

    del embeddings
    del df
    del texts

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# FINAL VERIFICATION
# ============================================================

print("\n")
print("=" * 60)
print("FINAL EMBEDDING CHECK")
print("=" * 60)

expected_shapes = {
    "train": (4706, 768),
    "validation": (1026, 768),
    "test": (865, 768),
}


for split_name, expected_shape in expected_shapes.items():

    file_path = (
        EMBEDDING_DIR
        / f"{split_name}_biobert_embeddings.npy"
    )

    if not file_path.exists():

        print(
            split_name,
            "-> FILE MISSING"
        )

        continue


    arr = np.load(
        file_path,
        mmap_mode="r"
    )

    print(
        split_name,
        "->",
        arr.shape,
        "| Expected:",
        expected_shape,
        "|",
        "OK"
        if arr.shape == expected_shape
        else "CHECK"
    )


print(
    "\nLeakage-safe BioBERT embedding "
    "generation completed."
)