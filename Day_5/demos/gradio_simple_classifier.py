"""Polished Gradio Sentiment Demo (Transformers 5.x + PyTorch 2.11+)."""
import gradio as gr
import torch
from transformers import pipeline

device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
classifier = pipeline(
    "text-classification",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    top_k=None,
    device=device,
)

def classify_sentiment(text: str) -> dict[str, float]:
    if not text.strip():
        return {}
    return {r["label"]: float(r["score"]) for r in classifier(text)[0]}

demo = gr.Interface(
    fn=classify_sentiment,
    inputs=gr.Textbox(label="Enter review text", lines=3, placeholder="Type here..."),
    outputs=gr.Label(label="Sentiment"),
    title="Sentiment Analysis Demo (Transformers 5.x)",
    description="DistilBERT fine-tuned on SST-2 — model loaded once at startup.",
    examples=[
        ["This movie was absolutely fantastic!"],
        ["Terrible waste of time and money."],
        ["Great cinematography, though the pacing was slow."],
    ],
)

if __name__ == "__main__":
    demo.launch(share=False)
