# Hinglish ASR Text Normalization

An NLP project for normalizing noisy Hinglish (Romanized Hindi + English) text into cleaner standardized text, with both a rule-based baseline and a fine-tuned mT5 transformer model.

## Project Structure

- `app.py`: Streamlit UI for interactive normalization.
- `Data set/Processing_Workspace/`: cleaning, merge, split, and verification scripts.
- `Data set/Final_Output/`: final dataset and train/val/test splits.
- `Modeling/Baseline/`: rule-based baseline + evaluation.
- `Modeling/Transformer/`: mT5 training, evaluation, inference, and analysis scripts.

## Features

- Data cleaning pipeline for noisy-normalized text pairs.
- Baseline normalizer (regex replacement rules).
- mT5 seq2seq training and evaluation.
- Metrics: Exact Match, WER, BLEU.
- Streamlit app with batch input, diff highlighting, confidence heuristic, and CSV export.

## Quick Start

### 1. Create and activate environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
pip install streamlit
```

### 3. Run app

```powershell
streamlit run app.py
```

## Training and Evaluation

### Train mT5

```powershell
cd Modeling/Transformer
python train_mt5.py
```

### Evaluate mT5

```powershell
cd Modeling/Transformer
python eval_mt5.py
```

### Run baseline evaluation

```powershell
cd Modeling/Baseline
python baseline_eval.py
```

## Notes on Model Artifacts

The trained checkpoint file (`model.safetensors`) is very large and is excluded from git in `.gitignore` to keep the repository pushable on GitHub. If needed, store/release model weights separately (for example: GitHub Release assets, Google Drive, or Hugging Face Hub) and download them into:

- `Modeling/Transformer/mt5_hinglish_norm/`

## Requirements

Core dependencies in `requirements.txt`:

- pandas
- scikit-learn
- transformers
- datasets
- sentencepiece
- accelerate
- evaluate
- sacrebleu
- torch

## License

Add a license file if you plan to distribute this project publicly.
