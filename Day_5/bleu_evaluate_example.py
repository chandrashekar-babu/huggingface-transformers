import evaluate

bleu = evaluate.load("bleu")

predictions = [
    "hello there general kenobi",
    "foo bar foobar",
]
references = [
    ["hello there general kenobi", "hello there!"],
    ["foo bar foobar"],
]

results = bleu.compute(predictions=predictions, references=references)
print(results)

