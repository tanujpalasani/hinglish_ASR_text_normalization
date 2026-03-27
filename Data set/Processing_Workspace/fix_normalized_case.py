import pandas as pd
import os

# Get directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Define paths
base_path = os.path.join(script_dir, "hinglishNorm_cleaned.csv")
extra_path = os.path.join(script_dir, "disaster_additions.csv")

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
base.to_csv(os.path.join(script_dir, "hinglishNorm_cleaned_fixed.csv"), index=False)
extra.to_csv(os.path.join(script_dir, "disaster_additions_fixed.csv"), index=False)

print("Normalized columns successfully lowercased!")
