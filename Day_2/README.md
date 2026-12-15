# Day 2 — Model Architectures & Multimodal Transformers (Modules 3 & 4)

**Course:** HuggingFace Transformers: API, Models and Fine-Tuning Techniques  
**Author:** Chandrashekar Babu (`training@chandrashekar.info`)  
**Target Stack:** Python 3.14 · PyTorch 2.11+ · Transformers 5.x · `huggingface_hub >= 1.0`

## Extra Dependencies for Multimodal Labs
```bash
uv pip install pillow soundfile librosa sentencepiece
```

## Slide-to-Notebook Map
| Notebook | Modules / Slides | Focus |
| :--- | :--- | :--- |
| `01_encoder_bert_embeddings.ipynb` | Module 3 (Slides 3–10, 17–18) | BERT/ModernBERT configs, contextual embeddings, `[CLS]` vs. mean pooling, sequence/token/QA heads |
| `02_decoder_gpt_generation.ipynb` | Module 3 (Slides 11–16, 19–21) | Autoregressive loop, Greedy/Beam/Top-K/Top-P/Temp sweeps, `SmolLM2-135M-Instruct` chat, speed benchmarks |
| `03_seq2seq_and_multimodal.ipynb` | Module 4 (Slides 22–41) | Transformers 5.x Seq2Seq (`Flan-T5`, `NLLB-200`, legacy v4 comments), ViT, SegFormer, CLIP, Whisper ASR, Bark TTS |

## Local Sample Assets (`assets/`)
- `cat_on_couch.png`, `tulip.jpeg`, `tulip2.jpeg` — used in ViT, SegFormer, and CLIP labs
- `my_voice_16k.wav` — 16 kHz audio sample for Whisper ASR lab
