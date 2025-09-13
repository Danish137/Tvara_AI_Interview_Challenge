import os
import requests
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("API key not found. Please set GEMINI_API_KEY in your .env file.")

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"

def generate_content(prompt):
    headers = {
        "Content-Type": "application/json"
    }
    params = {
        "key": API_KEY
    }
    data = {
        "contents": [
            {"parts": [{"text": prompt}]}
        ]
    }

    response = requests.post(API_URL, headers=headers, params=params, json=data)
    response.raise_for_status()
    return response.json()

if __name__ == "__main__":
    user_input = input("Enter your prompt: ")
    result = generate_content(user_input)

    # Extract and print model response
    try:
        output_text = result["candidates"][0]["content"]["parts"][0]["text"]
        print("\nModel response:\n", output_text)
    except Exception as e:
        print("Error extracting response:", e)
        print("Raw response:", result)
