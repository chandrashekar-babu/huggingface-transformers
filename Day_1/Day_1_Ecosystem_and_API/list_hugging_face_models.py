"""Explore HuggingFace Hub models programmatically (huggingface_hub >= 1.0)."""
import os
from dotenv import load_dotenv
from huggingface_hub import HfApi, login

load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(token=hf_token, add_to_git_credential=False)

api = HfApi()

print("Top 10 text-classification models by downloads:")
for model in api.list_models(filter="text-classification", sort="downloads", limit=10):
    print(f"  {model.id:<56} | {model.downloads:>12,} downloads")
