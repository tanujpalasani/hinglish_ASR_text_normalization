
import pandas as pd
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

def main():
    try:
        df = pd.read_csv(SCRIPT_DIR / "mt5_predictions.csv")
    except FileNotFoundError:
        print("mt5_predictions.csv not found. Run eval_mt5.py first.")
        return

    # Normalize whitespace for comparison
    df['normalized_clean'] = df['normalized'].astype(str).str.strip()
    df['prediction_clean'] = df['prediction'].astype(str).str.strip()

    correct_predictions = df[df['normalized_clean'] == df['prediction_clean']]

    accuracy = len(correct_predictions) / len(df) * 100
    
    output_file = SCRIPT_DIR / "correct_predictions.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"Total Test Samples: {len(df)}\n")
        f.write(f"Correct Predictions: {len(correct_predictions)}\n")
        f.write(f"Accuracy: {accuracy:.2f}%\n")
        f.write("\n" + "="*80 + "\n")
        f.write("CORRECTLY PREDICTED SENTENCES\n")
        f.write("="*80 + "\n")
        f.write(f"{'Noisy Input':<50} | {'Ground Truth / Prediction':<50}\n")
        f.write("-" * 100 + "\n")

        for _, row in correct_predictions.iterrows():
            noisy = row['noisy']
            target = row['normalized']
            f.write(f"{noisy:<50} | {target:<50}\n")

    print(f"Analysis complete.")
    print(f"Total: {len(df)}, Correct: {len(correct_predictions)} ({accuracy:.2f}%)")
    print(f"Full list saved to {output_file}")
    
    # Print first 20 for immediate view
    print("\nSample of correct predictions:")
    print(correct_predictions[['noisy', 'normalized']].head(20).to_string(index=False))

if __name__ == "__main__":
    main()
