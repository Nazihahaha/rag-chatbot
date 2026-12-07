import sys
import json
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

question = " ".join(sys.argv[1:]) or "What is retrieval-augmented generation?"

prompt = question + ' Reply ONLY as JSON like this: {"answer": "...", "confidence": "low, medium or high"}'

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=prompt,
    
)

data = json.loads(response.text)
required = ["answer", "confidence"]

for key in required:
    if key not in data:
        print(f"Error: the response is missing the key '{key}'")
        break
else:
    print("Answer:", data["answer"])
    print("Confidence:", data["confidence"])