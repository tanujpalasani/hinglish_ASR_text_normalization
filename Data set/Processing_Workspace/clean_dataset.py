# clean_dataset.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Path resolution (safe)
script_dir = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(script_dir, "hinglishNorm.csv")

print("Loading:", input_path)
# load CSV (robust)
try:
    df = pd.read_csv(input_path)
except Exception as e:
    df = pd.read_csv(input_path, encoding='utf-8', engine='python')

print("Initial rows:", len(df))

# Ensure expected columns
cols = [c.lower() for c in df.columns]
if "noisy" not in cols or "normalized" not in cols:
    # attempt to rename heuristically
    if "inputtext" in cols and "normalizedtext" in cols:
        df = df.rename(columns={df.columns[cols.index("inputtext")]:"noisy",
                                df.columns[cols.index("normalizedtext")]:"normalized"})
    else:
        # fallback: first -> noisy, last -> normalized
        df = df.rename(columns={df.columns[0]:"noisy", df.columns[-1]:"normalized"})

# Basic stats before cleaning
initial_rows = len(df)
dupes_before = df.duplicated(subset=['noisy','normalized']).sum()
same_before = (df['noisy'].astype(str).str.strip().str.lower() == df['normalized'].astype(str).str.strip().str.lower()).sum()
print(f"Before cleaning: rows={initial_rows}, duplicate_pairs={dupes_before}, noisy==normalized={same_before}")

# Drop unused columns if present
for col in list(df.columns):
    if col.lower() == 'tags':
        df = df.drop(columns=[col])

# Keep only required columns
df = df[['noisy','normalized']].copy()

# Drop NA and strip whitespace
df = df.dropna(subset=['noisy','normalized'])
df['noisy'] = df['noisy'].astype(str).str.strip()
df['normalized'] = df['normalized'].astype(str).str.strip()

# Lowercase noisy column to mimic ASR output
df['noisy'] = df['noisy'].str.lower()

# Drop exact duplicate pairs
dupes_removed = df.duplicated(subset=['noisy','normalized']).sum()
df = df.drop_duplicates(subset=['noisy','normalized'])

# Remove rows where noisy == normalized (case-insensitive)
same_mask = df['noisy'].str.lower() == df['normalized'].str.lower()
same_removed_count = same_mask.sum()
df = df[~same_mask]

# Remove very short or very long noisy sentences
min_tokens = 2
max_tokens = 60
token_lens = df['noisy'].str.split().str.len()
short_removed = (token_lens < min_tokens).sum()
long_removed = (token_lens > max_tokens).sum()
df = df[(token_lens >= min_tokens) & (token_lens <= max_tokens)].reset_index(drop=True)

# Save cleaned file
cleaned_path = os.path.join(script_dir, "hinglishNorm_cleaned.csv")
df.to_csv(cleaned_path, index=False)

# Create splits 80/10/10
train, temp = train_test_split(df, test_size=0.20, random_state=42, shuffle=True)
val, test = train_test_split(temp, test_size=0.50, random_state=42, shuffle=True)

train.to_csv(os.path.join(script_dir, "train.csv"), index=False)
val.to_csv(os.path.join(script_dir, "val.csv"), index=False)
test.to_csv(os.path.join(script_dir, "test.csv"), index=False)

# Report
print("Cleaning complete.")
print(f"Removed duplicate pairs: {dupes_before - df.duplicated(subset=['noisy','normalized']).sum() + 0}") 
# (dupes_before - current duplicates (should be 0) approximated)
print(f"Removed same noisy==normalized rows: {same_removed_count}")
print(f"Removed short (<{min_tokens}) sentences: {short_removed}")
print(f"Removed long (>{max_tokens}) sentences: {long_removed}")
print(f"Cleaned rows saved to: {cleaned_path}  (rows={len(df)})")
print(f"Train/Val/Test sizes: {len(train)}/{len(val)}/{len(test)}")
