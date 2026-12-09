import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))

print(f"Groq key starts with: {os.getenv('GROQ_API_KEY', 'NOT SET')[:10]}...")

import groq
print(f"Groq package version: {groq.__version__}")

client = groq.Groq(api_key=os.getenv('GROQ_API_KEY'))

# List available models first
print("\n--- Available Models ---")
try:
    models = client.models.list()
    for m in models.data:
        print(f"  {m.id}")
except Exception as e:
    print(f"  Error listing models: {e}")

# Try a simple call
print("\n--- Test Call ---")
try:
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Say hello"}],
        max_tokens=10
    )
    print(f"  Success: {resp.choices[0].message.content}")
except Exception as e:
    print(f"  Error: {e}")
