from smolagents import (
    TransformersModel, InferenceClientModel,
    CodeAgent, tool,
)

from dotenv import load_dotenv
load_dotenv("/Users/chandra/.config/api_keys/env.sh")

@tool
def get_current_weather(city: str, units: str = "metric") -> str:
    """
    Fetches the current weather for a city from OpenWeatherMap.

    Args:
        city: City name, optionally with a country code, e.g. "Paris" or "Paris,FR".
        units: "metric" (Celsius), "imperial" (Fahrenheit) or "standard" (Kelvin).

    Returns:
        A string describing the current weather or an error message.
    """
    import os
    import requests

    api_key = os.environ.get("OWM_API_KEY")
    if not api_key:
        return "Error: OWM_API_KEY is not set in the environment."

    try:
        resp = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": api_key, "units": units},
            timeout=10,
        )
    except requests.RequestException as e:
        return f"Error: request failed: {e}"

    if resp.status_code != 200:
        # OWM returns {"cod": ..., "message": ...} on errors (401 bad key, 404 city not found)
        try:
            msg = resp.json().get("message", resp.text)
        except ValueError:
            msg = resp.text
        return f"Error {resp.status_code}: {msg}"

    d = resp.json()
    unit = {"metric": "°C", "imperial": "°F"}.get(units, "K")
    speed = "mph" if units == "imperial" else "m/s"
    return (
        f"{d['name']}, {d['sys']['country']}: {d['weather'][0]['description']}, "
        f"{d['main']['temp']}{unit} (feels like {d['main']['feels_like']}{unit}), "
        f"humidity {d['main']['humidity']}%, wind {d['wind']['speed']} {speed}"
    )


#model = InferenceClientModel()
model = TransformersModel(
    model_id="HuggingFaceTB/SmolLM3-3B",
    temperature=0.2,          # less wandering
    max_new_tokens=1500,      # headroom in case some reasoning remains
    device_map="auto",        # use the GPU/MPS if there is one
)

agent = CodeAgent(tools=[get_current_weather], model=model, max_steps=5)

# SmolLM3's chat template turns off thinking when "/no_think" is in the system prompt
agent.prompt_templates["system_prompt"] += "\n/no_think"

if __name__ == '__main__':
    import rlcompleter
    print("Welcome to the weather agent! Type 'exit' or 'quit' to leave.")

    while True:
        prompt = input("Enter your prompt: ")
        if prompt.lower() in ["exit", "quit"]:
            break
        if not prompt.strip():
            continue
        result = agent.run(prompt + "\nUse the get_current_weather tool, then call final_answer with the result.")
        print(result)