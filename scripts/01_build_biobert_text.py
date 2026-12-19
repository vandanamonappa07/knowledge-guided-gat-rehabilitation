from pathlib import Path
import pandas as pd


BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

SPLIT_DIR = BASE_DIR / "processed_data" / "splits"

FILES = {
    "train": SPLIT_DIR / "train_dataset.csv",
    "validation": SPLIT_DIR / "validation_dataset.csv",
    "test": SPLIT_DIR / "test_dataset.csv",
}


def build_input_text(row):

    parts = []

    if pd.notna(row.get("gene")):
        parts.append(str(row["gene"]).strip())

    if pd.notna(row.get("condition")):
        parts.append(str(row["condition"]).strip())

    if pd.notna(row.get("phenotype_text")):
        parts.append(str(row["phenotype_text"]).strip())

    return " ".join(parts)


for split_name, file_path in FILES.items():

    print(f"\nProcessing {split_name}...")

    df = pd.read_csv(file_path)

    df["input_text"] = df.apply(
        build_input_text,
        axis=1
    )

    output_file = (
        SPLIT_DIR
        / f"{split_name}_biobert_input.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print(
        f"{split_name} rows:",
        len(df)
    )

    print(
        "Saved:",
        output_file
    )

    print("\nSample input text:")
    print(
        df["input_text"]
        .head(3)
        .to_string(index=False)
    )

print("\nBioBERT input text files created successfully.")