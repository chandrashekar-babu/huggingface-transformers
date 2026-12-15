"""Polished Gradio ChatInterface using SmolLM2-135M-Instruct (Transformers 5.x)."""
import gradio as gr
import torch
from transformers import pipeline

device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
generator = pipeline(
    "text-generation",
    model="HuggingFaceTB/SmolLM2-135M-Instruct",  # Swap to "google/gemma-3-1b-it" if HF_TOKEN set
    device=device,
)

def chat_response(message: str, history: list) -> str:
    messages = [{"role": "system", "content": "You are a helpful, concise assistant."}]
    for item in history:
        if isinstance(item, dict):
            messages.append({"role": item["role"], "content": item["content"]})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            messages.append({"role": "user", "content": item[0]})
            if item[1]:
                messages.append({"role": "assistant", "content": item[1]})
    messages.append({"role": "user", "content": message})
    out = generator(messages, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9)
    return out[0]["generated_text"][-1]["content"]

demo = gr.ChatInterface(
    fn=chat_response,
    title="Instruction-Tuned Chat Assistant",
    examples=[
        "What is LoRA fine-tuning?",
        "Write a Python function to check if a string is a palindrome.",
    ],
)

if __name__ == "__main__":
    demo.launch(share=False)
