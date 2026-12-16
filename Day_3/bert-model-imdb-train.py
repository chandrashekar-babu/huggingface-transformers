from collections import Counter
import numpy as np
import torch
from accelerate import Accelerator
from datasets import load_dataset
from evaluate import load as load_metric
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    pipeline,
)

device = Accelerator().device
print(f"Using device: {device} | PyTorch: {torch.__version__}")

raw_ds = load_dataset("stanfordnlp/imdb")
print("Raw splits:", raw_ds)


# Balanced, reproducible subset for fast classroom runs (increase for production!)
small_train = raw_ds["train"].shuffle(seed=42)
small_test = raw_ds["test"].shuffle(seed=42).select(range(1000))

# Stratified 80/20 train/val split preserves exact class balance
split = small_train.train_test_split(test_size=0.2, stratify_by_column="label", seed=42)
dataset = {
    "train": split["train"],
    "validation": split["test"],
    "test": small_test,
}
for name, d in dataset.items():
    print(f"  {name:<11}: {len(d):>5} rows | labels={dict(Counter(d['label']))}")

#model_id = "distilbert/distilbert-base-uncased"  # Swap to "bert-base-uncased" or "answerdotai/ModernBERT-base"
model_id = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_id)

def tokenize_batch(examples):
    return tokenizer(examples["text"], truncation=True, max_length=256)

tokenized = {
    split_name: ds.map(tokenize_batch, batched=True, remove_columns=["text"])
    for split_name, ds in dataset.items()
}

id2label = {0: "NEGATIVE", 1: "POSITIVE"}
label2id = {"NEGATIVE": 0, "POSITIVE": 1}

num_classes = dataset["train"].features["label"].num_classes
#id2label = dataset["train"].features["label"].int2str
#label2id = dataset["train"].features["label"].str2int

# MPS (Apple Silicon) SDPA attention does not support dropout during training, so use eager attention
model = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    num_labels=num_classes,
    id2label=id2label,
    label2id=label2id,
    attn_implementation="eager",
)

total_p = sum(p.numel() for p in model.parameters())
train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params: {total_p:,} | Trainable: {train_p:,} ({100 * train_p / total_p:.1f}%)")

# Partial Fine-tuning: Only update the last layers while keeping the rest of the model frozen

for name, param in model.named_parameters():
    if "classifier" in name or "pooler" in name or "layer.9" in name or "layer.10" in name or "layer.11" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

total_p = sum(p.numel() for p in model.parameters())
train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params: {total_p:,} | Trainable: {train_p:,} ({100 * train_p / total_p:.1f}%)")


acc_metric = load_metric("accuracy")
f1_metric = load_metric("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": acc_metric.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1_metric.compute(predictions=preds, references=labels, average="weighted")["f1"],
    }

class BestMetricCallback(TrainerCallback):
    def __init__(self):
        self.best_acc = 0.0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and metrics.get("eval_accuracy", 0.0) > self.best_acc:
            self.best_acc = metrics["eval_accuracy"]
            print(f"  [Callback] Step {state.global_step}: new best eval_accuracy = {self.best_acc:.4f}")

# NOTE (Transformers 4.x -> 5.x Migration):
# - Replaced `evaluation_strategy="epoch"` with `eval_strategy="epoch"`
# - Replaced `Trainer(..., tokenizer=tokenizer)` with `Trainer(..., processing_class=tokenizer)`
# - Removed deprecated `logging_dir=` and `warmup_ratio=` (use int or float `warmup_steps=`)

#use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
#use_fp16 = torch.cuda.is_available() and not use_bf16

use_bf16 = False
use_fp16 = True

training_args = TrainingArguments(
    output_dir="../../imdb-distilbert-finetuned",
    num_train_epochs=20,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=0.1,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    logging_steps=25,
    #bf16=use_bf16,
    #fp16=use_fp16,
    report_to="none",
    seed=42,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    processing_class=tokenizer,
    #data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(early_stopping_patience=2),
        BestMetricCallback(),
    ],
)

trainer.train()