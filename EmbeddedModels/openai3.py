import os
from openai import OpenAI
from dotenv import load_dotenv

# Load API key
load_dotenv()
client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)

# Multiple inputs
texts = [
    "The capital of India is New Delhi.",
    "I love machine learning.",
    "LangChain makes working with LLMs easier."
]

# Create embeddings
response = client.embeddings.create(
    model="BAAI/bge-multilingual-gemma2",
    input=texts
)

# Print results
for i, item in enumerate(response.data):
    embedding = item.embedding
    print(f"Text: {texts[i]}")
    print(f"Embedding length: {len(embedding)}")
    print(f"First 10 values: {embedding[:10]}")  # Show first 10 numbers
    print("-" * 50)
