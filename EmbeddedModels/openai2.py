import os
from openai import OpenAI
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Initialize client
client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)

# Take user input
user_text = input("Enter text to embed: ")

# Get embeddings
response = client.embeddings.create(
    model="BAAI/bge-multilingual-gemma2",
    input=user_text
)

# Extract embedding vector
embedding = response.data[0].embedding

print(f"\n✅ Embedding generated for: {user_text}")
print(f"📏 Embedding dimension: {len(embedding)}")
print(f"🔢 First 10 numbers: {embedding[:10]}")
