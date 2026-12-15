# Day 3 — The Trainer API & Custom PyTorch Loops (Modules 5 & 6)

**Course:** HuggingFace Transformers: API, Models and Fine-Tuning Techniques  
**Author:** Chandrashekar Babu (`training@chandrashekar.info`)  
**Target Stack:** Python 3.14 · PyTorch 2.11+ · Transformers 5.x · `datasets` · `evaluate` · `scikit-learn`

## Extra Dependencies
```bash
uv pip install evaluate scikit-learn tqdm pillow
```

## Slide-to-Notebook Map
| File | Modules / Slides | Focus |
| :--- | :--- | :--- |
| `01_trainer_imdb_finetuning.ipynb` | Module 5 (Slides 3–20) | Stratified IMDB splits, dynamic padding, v5 `TrainingArguments` (`eval_strategy=`, `processing_class=`), `compute_metrics`, callbacks & error analysis |
| `02_trainer_vision_chessman.ipynb` | Module 5 (Slides 21–23) | Vision fine-tuning (`DINOv2` / `ViT`) on local `chessman.zip` with `.with_transform()` |
| `03_custom_pytorch_training_loop.ipynb` | Module 6 (Slides 25–39) | Pure PyTorch 2.11+ loop (`torch.accelerator`, `torch.optim.AdamW`, `torch.amp.autocast`, gradient accumulation, manual early stopping) |
| `tune_dinov2.py` | Module 5 (CLI script) | Standalone production script for ChessMan DINOv2 fine-tuning |
