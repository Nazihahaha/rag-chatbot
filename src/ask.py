import sys
import json
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()
client = genai.Client()

MODEL = "gemini-3.5-flash"


def parse_reply(text):
    """Turn the model's text into a dict, or return None if it isn't valid JSON."""
    if not text:
        return None
    text = text.strip()
    # models sometimes wrap JSON in ```json ... ``` fences
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def call_model(prompt, retries=3):
    """Call the API. Retry on rate limits (429). Return text, or None on failure."""
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
            )
            return response.text
        except errors.APIError as e:
            if e.code == 429 and attempt < retries - 1:
                wait = 3 * (attempt + 1)
                print(f"Rate limit hit, waiting {wait}s...")
                time.sleep(wait)
                continue
            print(f"API error {e.code}: {e.message}")
            return None
    return None


def ask(question):
    """Always returns a dict. If something went wrong, it contains an 'error' key."""
    prompt = question + ' Reply ONLY as JSON like this: {"answer": "...", "confidence": "low, medium or high"}'

    raw = call_model(prompt)
    if raw is None:
        return {"error": "api_failed"}

    data = parse_reply(raw)
    if not isinstance(data, dict):
        return {"error": "bad_json", "raw": raw}

    for key in ["answer", "confidence"]:
        if key not in data:
            return {"error": f"missing_key_{key}", "raw": raw}

    return data


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is retrieval-augmented generation?"
    result = ask(question)

    if "error" in result:
        print("Error:", result["error"])
        if "raw" in result:
            print("Model said:", result["raw"])
    else:
        print("Answer:", result["answer"])
        print("Confidence:", result["confidence"])