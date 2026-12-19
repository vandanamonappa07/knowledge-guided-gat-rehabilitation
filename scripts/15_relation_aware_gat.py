from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

SPLIT_DIR = BASE_DIR / "processed_data" / "splits"
FEATURE_DIR = BASE_DIR / "processed_data" / "features"

RELATION_DIR = BASE_DIR / "processed_data" / "relation_graphs"
RELATION_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(SPLIT_DIR / "train_dataset.csv")
val = pd.read_csv(SPLIT_DIR / "validation_dataset.csv")
test = pd.read_csv(SPLIT_DIR / "test_dataset.csv")

X_train = np.load(FEATURE_DIR / "train_features_771.npy")
X_val = np.load(FEATURE_DIR / "validation_features_771.npy")
X_test = np.load(FEATURE_DIR / "test_features_771.npy")

assert len(train) == len(X_train)
assert len(val) == len(X_val)
assert len(test) == len(X_test)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("Relation graph folder:", RELATION_DIR)