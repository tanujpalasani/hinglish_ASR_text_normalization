import torch
from transformers import MT5ForConditionalGeneration, AutoTokenizer
import sys
from pathlib import Path

# ---------------------------
# CONFIG
# ---------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "mt5_hinglish_norm"
MAX_LEN = 64

def load_model(model_dir):
    print(f"Loading model from {model_dir}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        model = MT5ForConditionalGeneration.from_pretrained(model_dir)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        print(f"Model loaded on {device}")
        return tokenizer, model, device
    except OSError:
        print(f"Error: Could not find model directory '{model_dir}'.")
        print("Please ensure you have downloaded the trained model from Colab and placed it here.")
        sys.exit(1)

def normalize(text, tokenizer, model, device):
    input_text = "normalize hinglish sentence to standard text: " + text
    inputs = tokenizer(
        input_text, 
        return_tensors="pt", 
        max_length=MAX_LEN, 
        truncation=True
    ).to(device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_length=MAX_LEN, 
            num_beams=4, 
            early_stopping=True
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def main():
    tokenizer, model, device = load_model(MODEL_PATH)
    
    print("\n--- MT5 Hinglish Normalizer (Type 'q' to exit) ---")
    
    while True:
        text = input("\nEnter Hinglish text: ").strip()
        if text.lower() in ['q', 'quit', 'exit']:
            break
        
        if not text:
            continue
            
        normalized = normalize(text, tokenizer, model, device)
        print(f"Normalized: {normalized}")

if __name__ == "__main__":
    main()
