## 1. Project Overview

- Project Name: Hinglish ASR Text Normalization using mT5
- Problem Statement: Noisy Romanized Hindi-English (Hinglish) transcripts from ASR systems contain shorthand, spelling variability, punctuation loss, and mixed-language structure that reduce downstream usability in emergency and general communication settings.
- Objective: Learn a sequence-to-sequence normalization model that converts noisy Hinglish text into standardized target text, with a baseline-vs-transformer evaluation and an interactive inference UI.
- Real-world Use Case: Disaster-response and emergency message normalization (for triage, routing, and readability) plus general conversational Hinglish normalization for user-facing applications.

## 2. Core Features

- End-to-end data engineering workflow for Hinglish parallel text creation and split generation.
- Rule-based baseline normalizer with deterministic regex substitutions for shorthand expansion.
- Transformer-based normalizer (google/mt5-small) fine-tuned on Hinglish normalization pairs.
- Multi-metric evaluation pipeline with Exact Match, WER, and BLEU.
- Batch inference pipeline that writes prediction artifacts to CSV.
- Error-analysis utilities for:
  - global correct-prediction extraction,
  - disaster-only subset matching,
  - punctuation-insensitive close-match inspection.
- Streamlit web interface with:
  - single/multi-line input,
  - context mode selector (General vs Disaster/Emergency),
  - normalized-output table,
  - change highlighting,
  - heuristic confidence badge,
  - CSV export.

## 3. NLP Techniques Used

- Text preprocessing:
  - Whitespace stripping and normalization.
  - Case normalization:
    - `noisy` field lowercased in dataset cleaning to mimic ASR-like input.
    - `normalized` lowercased in fixed dataset pipeline.
  - Filtering heuristics:
    - drop NA pairs,
    - remove duplicate `(noisy, normalized)` pairs,
    - remove identity pairs (`noisy == normalized`, case-insensitive),
    - remove extreme lengths (`<2` tokens or `>60` tokens).
- Feature representation:
  - Subword tokenization using `AutoTokenizer` (fast tokenizer backend for mT5 checkpoints).
  - Prefix-conditioned task prompting:
    - training script uses `"normalize: " + input`.
    - inference/eval/UI use `"normalize hinglish sentence to standard text: " + input`.
- Models used:
  - Baseline: lightweight rule-based regex replacement normalizer.
  - Main model: `MT5ForConditionalGeneration` (`google/mt5-small`) fine-tuned for seq2seq text normalization.
- Decoding strategy:
  - Beam search (`num_beams=4`) with early stopping and max length constraints.
- Fine-tuning/custom pipeline:
  - Hugging Face `Seq2SeqTrainer` training setup.
  - Label masking for padded target tokens (`-100`) to exclude from loss.
  - Best-model selection on validation WER (`metric_for_best_model="wer"`, lower is better).

## 4. Data Details

- Dataset source (public/custom):
  - Base dataset: `hinglishNorm` corpus (archived in `Others/Data_Prep/Raw_Source/`).
  - Custom augmentation: `disaster_additions.csv` merged into final dataset.
- Size of dataset:
  - Final combined dataset: 10,710 rows.
  - Source composition:
    - base: 10,495
    - disaster: 215
- Data cleaning steps (implemented in processing scripts):
  - Load robustly and normalize schema to `noisy`, `normalized`.
  - Remove irrelevant columns (`tags` if present).
  - Drop nulls and trim strings.
  - Lowercase noisy text; later pipeline lowercases normalized text too.
  - Remove exact duplicate pairs.
  - Remove unchanged pairs (`noisy` equals `normalized`).
  - Remove very short/very long entries by token count.
  - Merge base + disaster additions and reshuffle.
- Train/test split:
  - Split ratio: `80/10/10`.
  - Train: 8,568
  - Validation: 1,071
  - Test: 1,071

## 5. Model Performance

- Transformer (mT5) on test predictions (`mt5_predictions.csv`, 1,071 samples):
  - Exact Match: `30.2521%`
  - Mean sentence-level WER: `0.268725`
  - Corpus BLEU: `56.1437`
- Baseline (rule-based) on same test split:
  - Exact Match: `4.8553%`
  - WER: `0.459328`
- Relative comparison (Transformer vs Baseline):
  - Exact Match gain: `+25.40` percentage points (`30.25% - 4.86%`).
  - Exact Match multiplier: `~6.23x`.
  - WER reduction: `~41.50%` relative reduction (`(0.4593 - 0.2687) / 0.4593`).
- Disaster-focused evaluation snapshot:
  - Disaster rows in test predictions: 17
  - Exact matches on disaster subset: 0
  - Punctuation-insensitive close matches: 3
  - Indicates semantic recovery in some cases but weak strict-form exactness in disaster subset.

## 6. System Architecture

- End-to-end pipeline (step-by-step):
  1. Raw data ingestion from base Hinglish pairs and custom disaster additions.
  2. Cleaning and normalization of columns, casing, NA/duplicate/identity/length filtering.
  3. Merge base + disaster rows; random shuffle; stratified-style practical split by random seed (80/10/10).
  4. Convert CSV splits to Hugging Face `DatasetDict`.
  5. Tokenize source-target pairs for mT5 seq2seq training.
  6. Fine-tune `google/mt5-small` with seq2seq trainer and metric-driven checkpointing.
  7. Evaluate on held-out test set; generate and save predictions.
  8. Run post-hoc analysis scripts (correct predictions and disaster-only checks).
  9. Serve inference through Streamlit UI with batch line handling and downloadable outputs.
- Data flow through the system:
  - `Others/Data_Prep/Raw_Source/*` -> `Others/Data_Prep/Processing_Workspace/*` -> `Data set/Final_Output/{train,val,test}.csv` -> training/eval/inference scripts -> `Others/Model_Analysis/mt5_predictions.csv` + analysis text files -> Streamlit runtime inference.
- Backend + frontend interaction:
  - Frontend: Streamlit app accepts user text input and mode selection.
  - Backend: cached model/tokenizer load, seq2seq generation, diff highlighting, confidence heuristic, and CSV result export.

## 7. Tech Stack

- Programming Languages:
  - Python
- Libraries/Frameworks:
  - `transformers` (mT5 model, tokenizer, trainer)
  - `datasets`
  - `torch`
  - `evaluate`
  - `sacrebleu`
  - `pandas`
  - `scikit-learn`
  - `streamlit`
  - `sentencepiece`
  - `accelerate`
- Tools:
  - Local virtual environment (`.venv`)
  - CSV-based artifact pipeline
  - Colab notebooks for training workflow variants (`Run_on_Colab*.ipynb`)

## 8. Deployment / Usage

- Is it deployed?
  - No production deployment descriptor is present.
  - A runnable local app is implemented via Streamlit (`app.py`).
- How users interact with it:
  - Launch app locally.
  - Choose context mode (General Hinglish or Disaster/Emergency).
  - Enter one or multiple lines.
  - Click Normalize to generate standardized outputs.
  - Inspect word-level highlighted changes and confidence badge.
  - Download normalized outputs as CSV.
- Screens / workflow:
  - Single-page flow with:
    - input panel,
    - process action,
    - rich HTML comparison table,
    - download button.

## 9. Challenges & Solutions

- Challenge: noisy, inconsistent Hinglish text quality and mixed formatting.
  - Solution: multi-stage cleaning (schema fixing, NA removal, dedupe, identity-pair removal, token-length filtering, casing normalization).
- Challenge: limited disaster-domain examples vs broad base dataset.
  - Solution: explicit disaster augmentation and source tagging for targeted post-evaluation analysis.
- Challenge: weak baseline generalization on unconstrained spelling variation.
  - Solution: shift from rule-based substitution to generative seq2seq transformer fine-tuning.
- Challenge: maintaining practical usability for non-technical users.
  - Solution: Streamlit interface with multi-line input, diff visualization, confidence indicator, and exportable CSV.
- Challenge: strict exact-match sensitivity to punctuation/casing.
  - Solution: additional close-match analysis that ignores punctuation to surface near-correct generations.

## 10. Key Achievements

- Built a complete data-to-deployment-style NLP normalization pipeline, not just a standalone model script.
- Increased test exact-match performance from `4.86%` (baseline) to `30.25%` (mT5).
- Reduced WER from `0.4593` to `0.2687` on the same test split.
- Achieved corpus BLEU `56.14` on held-out test data.
- Integrated disaster-focused evaluation and diagnostics, enabling domain-specific quality tracking.
- Delivered a user-consumable inference app with explainability-style output highlighting.

## 11. Code Highlights

- Data engineering modules:
  - `Others/Data_Prep/Processing_Workspace/clean_dataset.py`
  - `Others/Data_Prep/Processing_Workspace/fix_normalized_case.py`
  - `Others/Data_Prep/Processing_Workspace/merge_and_resplit.py`
  - `Others/Data_Prep/Processing_Workspace/verify_final.py`
- Baseline modules:
  - `Modeling/Baseline/baseline_normalizer.py` (regex replacement dictionary and deterministic normalization)
  - `Modeling/Baseline/baseline_eval.py` (custom dynamic-programming WER and exact-match reporting)
- Transformer modules:
  - `Modeling/Transformer/train_mt5.py` (Hugging Face trainer setup, preprocessing, compute_metrics, checkpoint strategy)
  - `Modeling/Transformer/eval_mt5.py` (batched generation + metrics + prediction artifact output)
  - `Modeling/Transformer/infer_mt5.py` (CLI interactive inference)
  - `Others/Model_Analysis/analyze_results.py` and `filter_disaster.py` (result slicing and domain analysis)
- Application module:
  - `app.py` (cached model load, task-conditioned inference, diff highlighting, confidence heuristics, CSV export UI)

## 12. Resume-Ready Insights (VERY IMPORTANT)

- Built an end-to-end Hinglish ASR normalization pipeline combining data cleaning, seq2seq fine-tuning, evaluation, and a Streamlit inference app for real-time usage.
- Developed and benchmarked a rule-based baseline against a fine-tuned `google/mt5-small` model on a 10,710-sample dataset, improving exact-match accuracy from `4.86%` to `30.25%`.
- Reduced test-set word error rate by `~41.5%` (from `0.4593` to `0.2687`) through transformer-based generation with beam search decoding.
- Achieved a held-out corpus BLEU score of `56.14` on 1,071 test samples using a custom Hinglish-to-standard-text normalization task.
- Engineered reproducible 80/10/10 data splits (8,568/1,071/1,071) with robust preprocessing: deduplication, identity-pair filtering, casing normalization, and token-length constraints.
- Added disaster-domain data augmentation (215 custom rows) and implemented source-aware error analysis to quantify emergency-context behavior separately from base data.
- Implemented an interactive UX with word-level change highlighting, confidence heuristics, and CSV export to improve interpretability and practical adoption by non-technical users.
- Built supporting analysis tooling to isolate exact and punctuation-insensitive matches, enabling actionable debugging of generation errors beyond raw aggregate scores.
