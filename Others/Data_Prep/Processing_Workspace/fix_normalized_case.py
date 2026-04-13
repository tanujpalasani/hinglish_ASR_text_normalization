import pandas as pd
from pathlib import Path

# Path resolution by folder role
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR.parent
RAW_DIR = DATASET_DIR / "Raw_Source"

# Define paths
base_path = SCRIPT_DIR / "hinglishNorm_cleaned.csv"
extra_path = RAW_DIR / "disaster_additions.csv"

# Load files
base = pd.read_csv(base_path)
extra = pd.read_csv(extra_path)

# Convert normalized text to lowercase
base["normalized"] = base["normalized"].astype(str).str.lower().str.strip()
extra["normalized"] = extra["normalized"].astype(str).str.lower().str.strip()

# Optional: ensure noisy is also lowercase
base["noisy"] = base["noisy"].astype(str).str.lower().str.strip()
extra["noisy"] = extra["noisy"].astype(str).str.lower().str.strip()

# Save back
base.to_csv(SCRIPT_DIR / "hinglishNorm_cleaned_fixed.csv", index=False)
extra.to_csv(SCRIPT_DIR / "disaster_additions_fixed.csv", index=False)

print("Normalized columns successfully lowercased!")
