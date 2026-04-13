
import pandas as pd
import sys
import string
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

def remove_punct(s):
    return s.translate(str.maketrans('', '', string.punctuation))

def main():
    try:
        df = pd.read_csv(SCRIPT_DIR / "mt5_predictions.csv")
    except FileNotFoundError:
        print("mt5_predictions.csv not found.")
        return

    # Filter for disaster source
    disaster_df = df[df['source'].astype(str).str.contains('disaster', case=False, na=False)].copy()

    # Normalize whitespace/stripping
    disaster_df['normalized_clean'] = disaster_df['normalized'].astype(str).str.strip()
    disaster_df['prediction_clean'] = disaster_df['prediction'].astype(str).str.strip()
    
    exact_matches = disaster_df[disaster_df['normalized_clean'] == disaster_df['prediction_clean']]
    
    output_file = SCRIPT_DIR / "disaster_matches.txt"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"Total Disaster Samples found: {len(disaster_df)}\n")
        f.write(f"Exact Matches: {len(exact_matches)}\n")
        f.write("\n" + "="*80 + "\n")
        f.write("EXACT MATCH DISASTER SENTENCES\n")
        f.write("="*80 + "\n")
        
        if len(exact_matches) > 0:
            for _, row in exact_matches.iterrows():
                f.write(f"Input:      {row['noisy']}\n")
                f.write(f"Target:     {row['normalized']}\n")
                f.write(f"Prediction: {row['prediction']}\n")
                f.write("-" * 50 + "\n")
        else:
            f.write("No exact matches found.\n")

        # Check for Close matches
        f.write("\n" + "="*80 + "\n")
        f.write("CLOSE MATCHES (Ignoring punctuation)\n")
        f.write("="*80 + "\n")
        
        count = 0
        for _, row in disaster_df.iterrows():
            if row['normalized_clean'] == row['prediction_clean']:
                continue
                
            norm_no_punct = remove_punct(row['normalized_clean'])
            pred_no_punct = remove_punct(row['prediction_clean'])
            
            if norm_no_punct == pred_no_punct:
                f.write(f"Input:      {row['noisy']}\n")
                f.write(f"Target:     {row['normalized']}\n")
                f.write(f"Prediction: {row['prediction']}\n")
                f.write("-" * 50 + "\n")
                count += 1
        
        f.write(f"Total Close Matches found: {count}\n")

    print(f"Analysis saved to {output_file}")
    # Print summary to stdout
    print(f"Total: {len(disaster_df)}, Exact: {len(exact_matches)}, Close: {count}")

if __name__ == "__main__":
    main()
