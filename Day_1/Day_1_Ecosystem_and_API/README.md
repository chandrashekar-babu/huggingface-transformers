# Day 1: Introduction to Transformers, HuggingFace Ecosystem & API Foundation

> **Course:** HuggingFace Transformers: API, Models and Fine-Tuning Techniques  
> **Author:** Chandrashekar Babu (`training@chandrashekar.info`)  
> **Target Stack:** Python 3.14 · PyTorch 2.11+ · Transformers 5.x · `huggingface_hub >= 1.0`

Cleaned, output-free Jupyter notebooks and companion scripts synchronized to **Day 1 (Modules 1 & 2)** of [HuggingFace_Transformers_Course_Syllabus.md](../HuggingFace_Transformers_Course_Syllabus.md) and **Day_1_Slides.pdf**.

---

## Environment Setup (`Python 3.14` + `uv`)

```bash
python3.14 -m venv hf5_env
source hf5_env/bin/activate   # Windows: hf5_env\Scripts\activate
pip install uv

uv pip install "torch>=2.11" torchvision torchaudio \
    "transformers[torch]>=5.0" "huggingface_hub>=1.0" \
    datasets tokenizers evaluate accelerate timm \
    python-dotenv jupyter ipywidgets \
    numpy scikit-learn matplotlib seaborn pandas
```

---

## Directory Contents & Slide Mapping

| File | Module | Slide Range | Topics Covered |
| :--- | :---: | :---: | :--- |
| `01_setup_hub_and_models.ipynb` | Module 1 | Slides 14–19 | Python 3.14 / PyTorch 2.11+ / Transformers 5.x verification, `torch.accelerator`, HF Hub `HfApi` & `hf` CLI, `AutoConfig` / `AutoModel` / `AutoModelFor*`, `stanfordnlp/imdb` dataset exploration |
| `02_pipelines_and_v5_migration.ipynb` | Module 2 | Slides 20–30, 36–41 | Native v5 `pipeline()` (`sentiment-analysis`, `text-classification`, `ner`, `fill-mask`, `text-generation`), **v4 → v5 migration cells** (commented deprecated `question-answering`, `summarization`, `translation` + working v5 chat & low-level `AutoModelFor*` alternatives), decoding params, batching benchmark |
| `03_tokenizers_and_batching.ipynb` | Module 2 | Slides 31–35, 38 | Unified v5 `TokenizersBackend`, WordPiece vs. Byte-Level BPE vs. SentencePiece, special tokens, dynamic/fixed padding, left-padding for GPT-2, attention masks, `token_type_ids` |
| `list_hugging_face_models.py` | Module 1 | Slide 15 | Standalone script querying top downloaded text-classification models via `HfApi` |

---

## Key Transformers 5.x Highlights in Day 1

- **PyTorch-Only Core:** Transformers 5.x drops native TensorFlow/JAX backends and pairs directly with PyTorch 2.11+ (`torch.accelerator.current_accelerator()`).
- **Removed Legacy Pipelines:** `question-answering`, `summarization`, `translation_*`, and `text2text-generation` were removed in v5. `02_pipelines_and_v5_migration.ipynb` keeps the legacy v4 snippets commented for reference alongside working v5 `text-generation` chat and `AutoModelForQuestionAnswering` replacements.
- **Unified Tokenizers:** Replaces the legacy Slow/Fast tokenizer split with a unified `TokenizersBackend`.
- **`huggingface_hub >= 1.0`:** Uses `httpx` instead of `requests`, `model.id`, and the modern `hf` CLI.
