# merge_and_resplit.py
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Path resolution by folder role
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR.parent
FINAL_DIR = DATASET_DIR / "Final_Output"
BASE_PATH = SCRIPT_DIR / "hinglishNorm_cleaned_fixed.csv"
EXTRA_PATH = SCRIPT_DIR / "disaster_additions_fixed.csv"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

# Load
base = pd.read_csv(BASE_PATH)
extra = pd.read_csv(EXTRA_PATH)

# Ensure column names
base = base.rename(columns={base.columns[0]:"noisy", base.columns[1]:"normalized"}) if 'noisy' not in base.columns else base
extra = extra.rename(columns={extra.columns[0]:"noisy", extra.columns[1]:"normalized"}) if 'noisy' not in extra.columns else extra

# Keep only needed cols
base = base[['noisy','normalized']].copy()
extra = extra[['noisy','normalized']].copy()

# Optional minimal normalization already done (stripping)
base['noisy'] = base['noisy'].astype(str).str.strip()
base['normalized'] = base['normalized'].astype(str).str.strip()
extra['noisy'] = extra['noisy'].astype(str).str.strip()
extra['normalized'] = extra['normalized'].astype(str).str.strip()

# Tag source (optional, useful later)
base['source'] = 'base'
extra['source'] = 'disaster'

# Combine
combined = pd.concat([base, extra], ignore_index=True)

# Drop exact duplicate pairs (keep first occurrence)
before = len(combined)
combined = combined.drop_duplicates(subset=['noisy','normalized'], keep='first').reset_index(drop=True)
after = len(combined)

# Shuffle
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

# Save full combined dataset
combined.to_csv(FINAL_DIR / "hinglishNorm_final.csv", index=False)

# Create new splits 80/10/10
train, temp = train_test_split(combined, test_size=0.20, random_state=42, shuffle=True)
val, test = train_test_split(temp, test_size=0.50, random_state=42, shuffle=True)

train.to_csv(FINAL_DIR / "train.csv", index=False)
val.to_csv(FINAL_DIR / "val.csv", index=False)
test.to_csv(FINAL_DIR / "test.csv", index=False)

# Print summary
print(f"Combined rows before dedupe: {before}")
print(f"Combined rows after dedupe : {after}")
print(f"Saved hinglishNorm_final.csv -> rows: {len(combined)}")
print(f"Saved splits -> train: {len(train)}, val: {len(val)}, test: {len(test)}")
