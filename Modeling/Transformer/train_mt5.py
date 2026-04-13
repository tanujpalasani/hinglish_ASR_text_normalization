import pandas as pd
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    MT5ForConditionalGeneration,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
import evaluate
import torch
from pathlib import Path

# ---------------------------
# PATHS
# ---------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
TRAIN_PATH = PROJECT_ROOT / "Data set" / "Final_Output" / "train.csv"
VAL_PATH = PROJECT_ROOT / "Data set" / "Final_Output" / "val.csv"
TEST_PATH = PROJECT_ROOT / "Data set" / "Final_Output" / "test.csv"

MODEL_NAME = "google/mt5-small"
OUTPUT_DIR = str(SCRIPT_DIR / "mt5_hinglish_norm")

# ---------------------------
# LOAD DATA
# ---------------------------
train_df = pd.read_csv(TRAIN_PATH)
val_df   = pd.read_csv(VAL_PATH)
test_df  = pd.read_csv(TEST_PATH)

train_df = train_df.rename(columns={"noisy": "input", "normalized": "target"})
val_df   = val_df.rename(columns={"noisy": "input", "normalized": "target"})
test_df  = test_df.rename(columns={"noisy": "input", "normalized": "target"})

dataset = DatasetDict({
    "train": Dataset.from_pandas(train_df[["input", "target"]]),
    "validation": Dataset.from_pandas(val_df[["input", "target"]]),
    "test": Dataset.from_pandas(test_df[["input", "target"]])
})

# ---------------------------
# TOKENIZER & MODEL
# ---------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = MT5ForConditionalGeneration.from_pretrained(MODEL_NAME)

# ---------------------------
# PREPROCESSING
# ---------------------------
MAX_INPUT_LEN = 64
MAX_TARGET_LEN = 64

def preprocess(batch):
    inputs = ["normalize: " + text for text in batch["input"]]
    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding="max_length",
        text_target=batch["target"]
    )
    model_inputs["labels"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label]
        for label in model_inputs["labels"]
    ]
    return model_inputs

tokenized_ds = dataset.map(
    preprocess,
    batched=True,
    remove_columns=dataset["train"].column_names
)

# ---------------------------
# METRICS
# ---------------------------
bleu = evaluate.load("sacrebleu")
wer  = evaluate.load("wer")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = np.argmax(preds, axis=-1) if preds.ndim == 3 else preds

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    bleu_score = bleu.compute(
        predictions=decoded_preds,
        references=[[l] for l in decoded_labels]
    )["score"]

    wer_score = wer.compute(
        predictions=decoded_preds,
        references=decoded_labels
    )

    exact_match = np.mean([
        p.strip() == r.strip()
        for p, r in zip(decoded_preds, decoded_labels)
    ])

    return {
        "bleu": bleu_score,
        "wer": wer_score,
        "exact_match": exact_match
    }

# ---------------------------
# TRAINING ARGS (CPU SAFE)
# ---------------------------
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=200,

    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,  # effective batch = 4

    num_train_epochs=3,
    learning_rate=3e-4,

    predict_with_generate=True,
    save_total_limit=2,

    fp16=False,
    bf16=False,

    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,

    report_to="none"
)

# ---------------------------
# TRAINER
# ---------------------------
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["validation"],
    tokenizer=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model),
    compute_metrics=compute_metrics
)

# ---------------------------
# TRAIN
# ---------------------------
trainer.train()

# ---------------------------
# FINAL TEST EVAL
# ---------------------------
test_metrics = trainer.evaluate(tokenized_ds["test"])
print("\nFINAL TEST METRICS:", test_metrics)

# ---------------------------
# SAVE MODEL
# ---------------------------
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\nModel saved to:", OUTPUT_DIR)