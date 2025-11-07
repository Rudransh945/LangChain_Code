import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)

response = client.embeddings.create(
    model="BAAI/bge-multilingual-gemma2",
    input="helloworld"
)
embedding = response.data[0].embedding

print(embedding[:10])