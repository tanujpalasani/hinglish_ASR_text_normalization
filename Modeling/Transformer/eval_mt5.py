import pandas as pd
import numpy as np
import torch
from transformers import MT5ForConditionalGeneration, AutoTokenizer
import evaluate
from tqdm import tqdm
import sys
from pathlib import Path

# ---------------------------
# PATHS
# ---------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
TEST_PATH = PROJECT_ROOT / "Data set" / "Final_Output" / "test.csv"
MODEL_PATH = SCRIPT_DIR / "mt5_hinglish_norm"

# ---------------------------
# METRICS
# ---------------------------
wer_metric = evaluate.load("wer")
bleu_metric = evaluate.load("sacrebleu")

def main():
    # 1. Load Data
    try:
        df = pd.read_csv(TEST_PATH)
    except FileNotFoundError:
        print(f"Error: Test file not found at {TEST_PATH}")
        sys.exit(1)
        
    inputs = df['noisy'].tolist()
    references = df['normalized'].tolist()

    # 2. Load Model
    print(f"Loading model from {MODEL_PATH}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
        model = MT5ForConditionalGeneration.from_pretrained(MODEL_PATH)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
    except OSError:
        print(f"Error: Could not find model directory '{MODEL_PATH}'.")
        print("Please ensure you have downloaded the trained model from Colab and placed it here.")
        sys.exit(1)

    print(f"Evaluating on {len(inputs)} test examples...")

    # 3. Generate Predictions
    predictions = []
    
    batch_size = 16
    for i in tqdm(range(0, len(inputs), batch_size)):
        batch_texts = inputs[i : i + batch_size]
        batch_inputs = ["normalize hinglish sentence to standard text: " + t for t in batch_texts]
        
        encoded = tokenizer(
            batch_inputs, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=64
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **encoded, 
                max_length=64, 
                num_beams=4, 
                early_stopping=True
            )
            
        batch_preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        predictions.extend(batch_preds)

    # 4. Compute Metrics
    print("\nComputing metrics...")
    
    # WER
    wer_score = wer_metric.compute(predictions=predictions, references=references)
    
    # BLEU
    bleu_score = bleu_metric.compute(predictions=predictions, references=[[r] for r in references])['score']
    
    # Exact Match
    exact_match = np.mean([
        p.strip() == r.strip() for p, r in zip(predictions, references)
    ]) * 100

    print("-" * 30)
    print(f"WER:         {wer_score:.4f}")
    print(f"BLEU:        {bleu_score:.4f}")
    print(f"Exact Match: {exact_match:.2f}%")
    print("-" * 30)

    # Save Results
    df['prediction'] = predictions
    output_path = SCRIPT_DIR / "mt5_predictions.csv"
    df.to_csv(output_path, index=False)
    print("Predictions saved to 'mt5_predictions.csv'")

if __name__ == "__main__":
    main()
