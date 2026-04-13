# Hinglish ASR Text Normalization

An NLP project for normalizing noisy Hinglish (Romanized Hindi + English) text into cleaner standardized text, with both a rule-based baseline and a fine-tuned mT5 transformer model.

## Project Structure

- `app.py`: Streamlit UI for interactive normalization.
- `Data set/Final_Output/`: final dataset and train/val/test splits.
- `Modeling/Baseline/`: rule-based baseline + evaluation.
- `Modeling/Transformer/`: mT5 training, evaluation, and inference scripts + model.
- `Others/`: archived non-runtime files organized by purpose:
	- `Others/Data_Prep/Raw_Source/`: original raw datasets.
	- `Others/Data_Prep/Processing_Workspace/`: data preparation scripts and intermediates.
	- `Others/Model_Analysis/`: analysis scripts and output artifacts.
	- `Others/Notebooks/`: Colab notebooks.
	- `Others/Docs/`: additional project documentation.

## Path-Safe Usage (No CWD Confusion)

Run all commands from the project root folder.

Core run files remain in top-level runtime folders. Archived files are under `Others/`.

## Features

- Data cleaning pipeline for noisy-normalized text pairs.
- Baseline normalizer (regex replacement rules).
- mT5 seq2seq training and evaluation.
- Metrics: Exact Match, WER, BLEU.
- Streamlit app with batch input, diff highlighting, confidence heuristic, and CSV export.

## Quick Start

### 1. Create and activate environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run app

```powershell
streamlit run app.py
```

## Training and Evaluation

### Train mT5

```powershell
python "Modeling/Transformer/train_mt5.py"
```

### Evaluate mT5

```powershell
python "Modeling/Transformer/eval_mt5.py"
```

### Optional: Run archived analysis scripts

```powershell
python "Others/Model_Analysis/analyze_results.py"
python "Others/Model_Analysis/filter_disaster.py"
```

### Run baseline evaluation

```powershell
python "Modeling/Baseline/baseline_eval.py"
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
- streamlit

## License

Add a license file if you plan to distribute this project publicly.
