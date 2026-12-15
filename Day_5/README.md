# Day 5 — Instruction Fine-Tuning, Evaluation & Deployment (Modules 9 & 10)

**Course:** HuggingFace Transformers: API, Models and Fine-Tuning Techniques  
**Author:** Chandrashekar Babu (`training@chandrashekar.info`)  
**Target Stack:** Python 3.14 · PyTorch 2.11+ · Transformers 5.x · `trl` · `peft` · `evaluate` · `gradio` · `onnxruntime`

## Extra Dependencies
```bash
uv pip install trl peft evaluate rouge_score gradio onnx onnxruntime
# Optional (NVIDIA CUDA GPUs only):
uv pip install unsloth
```

## Slide-to-Notebook Map
| File | Modules / Slides | Focus |
| :--- | :--- | :--- |
| `01_instruction_tuning_and_sft.ipynb` | Module 9 (Slides 3–16) | Chat templates, `data/chandra_biography_instruct.jsonl`, TRL `SFTTrainer` + LoRA, Unsloth + GGUF reference |
| `02_evaluation_and_onnx_export.ipynb` | Module 10 (Slides 18–26) | `evaluate` (Accuracy/F1/ROUGE/BLEU), Perplexity, ONNX export & PyTorch vs. ONNX Runtime CPU benchmark |
| `03_gradio_and_hub_deployment.ipynb` | Module 10 (Slides 27–33) | `gr.Interface`, `gr.ChatInterface`, HF Spaces bundle & `HfApi().upload_folder()` |
| `demos/` | Standalone Apps | Production-ready Gradio & ONNX scripts |
| `../Bonus_RAG_and_Agents/` | Bonus (Slides 36–43) | Dedicated RAG (FAISS + `sentence-transformers`) & Agentic AI (`smolagents` + tool calling) folder! |
