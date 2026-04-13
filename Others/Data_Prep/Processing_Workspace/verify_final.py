# verify_final.py
import pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
FINAL_DIR = SCRIPT_DIR.parent / "Final_Output"

for fn in ["hinglishNorm_final.csv","train.csv","val.csv","test.csv"]:
    file_path = FINAL_DIR / fn
    df = pd.read_csv(file_path)
    print(f"\n{fn} -> rows: {len(df)}")
    print(" sample 5:")
    print(df[['noisy','normalized']].sample(5, random_state=1).to_string(index=False))
    df['tok_len'] = df['noisy'].str.split().str.len()
    print(" noisy token length mean/median/max:", df['tok_len'].mean(), df['tok_len'].median(), df['tok_len'].max())
