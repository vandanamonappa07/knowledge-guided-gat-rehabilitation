from pathlib import Path
import torch


BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

MODEL_FILE = (
    BASE_DIR
    / "models"
    / "best_gat_model.pt"
)


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


checkpoint = torch.load(
    MODEL_FILE,
    map_location=device,
    weights_only=False
)


print("=" * 60)
print("TRAINED MODEL CHECK")
print("=" * 60)

print(
    "Best epoch:",
    checkpoint["epoch"]
)

print(
    "Best validation loss:",
    checkpoint["validation_loss"]
)

print(
    "Therapy classes:",
    len(checkpoint["therapy_classes"])
)

print(
    "Input dimension:",
    checkpoint["input_dim"]
)

print(
    "Architecture:",
    checkpoint["architecture"]
)

print(
    "\nModel checkpoint loaded successfully."
)