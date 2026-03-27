import pandas as pd
import os

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "hinglishNorm.csv")

df = pd.read_csv(csv_path)
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Sample rows:")
print(df.head(10).to_string(index=False))
print("\nMissing in 'noisy':", df['noisy'].isna().sum())
print("Missing in 'normalized':", df['normalized'].isna().sum())
print("Duplicate pairs:", df.duplicated(subset=['noisy','normalized']).sum())
print("Unique noisy tokens sample:", df['noisy'].dropna().sample(5).tolist())
