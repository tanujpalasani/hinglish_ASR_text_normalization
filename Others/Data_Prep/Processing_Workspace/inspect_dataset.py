import pandas as pd
from pathlib import Path

# Path resolution by folder role
SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR.parent / "Raw_Source"
csv_path = RAW_DIR / "hinglishNorm.csv"

df = pd.read_csv(csv_path)
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Sample rows:")
print(df.head(10).to_string(index=False))
print("\nMissing in 'noisy':", df['noisy'].isna().sum())
print("Missing in 'normalized':", df['normalized'].isna().sum())
print("Duplicate pairs:", df.duplicated(subset=['noisy','normalized']).sum())
print("Unique noisy tokens sample:", df['noisy'].dropna().sample(5).tolist())
