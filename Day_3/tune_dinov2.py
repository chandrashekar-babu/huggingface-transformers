"""Standalone DINOv2 Fine-Tuning on ChessMan (Transformers 5.x + PyTorch 2.11+)."""
from pathlib import Path
import zipfile
import numpy as np
import torch
from datasets import load_dataset
from evaluate import load as load_metric
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)

def main():
    data_dir = Path("chessman_data")
    if not data_dir.exists():
        with zipfile.ZipFile("chessman.zip", "r") as zf:
            zf.extractall(data_dir)
    img_root = next((p.parent for p in data_dir.rglob("King") if p.is_dir()), data_dir)

    ds = load_dataset("imagefolder", data_dir=str(img_root))["train"]
    labels = ds.features["label"].names
    id2label = {i: name for i, name in enumerate(labels)}
    label2id = {name: i for i, name in enumerate(labels)}
    splits = ds.train_test_split(test_size=0.2, stratify_by_column="label", seed=42)

    model_id = "facebook/dinov2-small"
    processor = AutoImageProcessor.from_pretrained(model_id)

    def transform(batch):
        inputs = processor([img.convert("RGB") for img in batch["image"]], return_tensors="pt")
        inputs["labels"] = batch["label"]
        return inputs

    train_ds = splits["train"].with_transform(transform)
    val_ds = splits["test"].with_transform(transform)

    def collate_fn(examples):
        return {
            "pixel_values": torch.stack([e["pixel_values"] for e in examples]),
            "labels": torch.tensor([e["labels"] for e in examples], dtype=torch.long),
        }

    model = AutoModelForImageClassification.from_pretrained(
        model_id, num_labels=len(labels), id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
    )
    acc = load_metric("accuracy")
    args = TrainingArguments(
        output_dir="./chessman-dinov2",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=5e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        remove_unused_columns=False,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=processor,
        data_collator=collate_fn,
        compute_metrics=lambda ep: acc.compute(predictions=np.argmax(ep.predictions, axis=-1), references=ep.label_ids),
    )
    trainer.train()
    print("Eval:", trainer.evaluate())

if __name__ == "__main__":
    main()
