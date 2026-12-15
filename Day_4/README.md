# Day 4 — PEFT, LoRA, Quantization & QLoRA (Modules 7 & 8)

**Course:** HuggingFace Transformers: API, Models and Fine-Tuning Techniques  
**Author:** Chandrashekar Babu (`training@chandrashekar.info`)  
**Target Stack:** Python 3.14 · PyTorch 2.11+ · Transformers 5.x · `peft` · `bitsandbytes`

## Extra Dependencies
```bash
uv pip install peft accelerate
# On NVIDIA CUDA GPUs, also install bitsandbytes for 4-bit NF4 / QLoRA:
uv pip install bitsandbytes
```

## Slide-to-Notebook Map
| File | Modules / Slides | Focus |
| :--- | :--- | :--- |
| `01_peft_lora_finetuning.ipynb` | Module 7 (Slides 3–18) | Target module discovery, LoRA rank sweep (`r=4..32`), GPT-2 LoRA training, adapter saving & `merge_and_unload()` |
| `02_peft_methods_gallery.ipynb` | Module 7 (Slides 4–6, 15) | Side-by-side comparison of LoRA, LoHa, IA³, Prompt Tuning, Prefix Tuning & BOFT on `SmolLM2-135M` |
| `03_quantization_and_qlora.ipynb` | Module 8 (Slides 20–39) | Asymmetric INT8 math from scratch, `BitsAndBytesConfig` NF4 + Double Quantization & QLoRA training |
| `peft_examples/` | Reference Scripts | Standalone examples for Prompt/Prefix/P-Tuning, IA³, BOFT, X-LoRA & QLoRA |
