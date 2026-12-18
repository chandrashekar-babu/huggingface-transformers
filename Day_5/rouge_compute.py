# uv pip install evaluate rouge_score nltk absl-py
import evaluate

# Load the ROUGE metric
rouge = evaluate.load("rouge")

predictions = [
    "The cat sat quietly on the mat.",
    "Hugging Face provides tools for evaluating NLP models."
]
references = [
    "The cat sat on the mat.",
    "Hugging Face offers libraries to evaluate natural language models."
]

# Compute aggregated F1 scores
results = rouge.compute(
    predictions=predictions,
    references=references,
    use_stemmer=True  # Matches word roots (e.g., "evaluating" -> "evaluat")
)

for metric, score in results.items():
    print(f"{metric}: {score:.4f}")

