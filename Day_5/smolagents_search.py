from smolagents import (
    TransformersModel, InferenceClientModel,
    CodeAgent, DuckDuckGoSearchTool
)

#model = InferenceClientModel()
model = TransformersModel(
    model_id="HuggingFaceTB/SmolLM3-3B",
    temperature=0.2,          # less wandering
    max_new_tokens=1500,      # headroom in case some reasoning remains
    device_map="auto",        # use the GPU/MPS if there is one
)

agent = CodeAgent(tools=[DuckDuckGoSearchTool()], 
                  model=model, max_steps=5)

# SmolLM3's chat template turns off thinking when "/no_think" is in the system prompt
agent.prompt_templates["system_prompt"] += "\n/no_think"

if __name__ == '__main__':
    import readline
    print("Welcome to the search agent! Type 'exit' or 'quit' to leave.")

    while True:
        prompt = input("Enter your prompt: ")
        if prompt.lower() in ["exit", "quit"]:
            break
        if not prompt.strip():
            continue
        tool_names = ", ".join(n for n in agent.tools if n != "final_answer")
        hint = f"\nUse these tools: {tool_names}. Then call final_answer with the result."
        result = agent.run(prompt + hint, reset=False)
        print(result)