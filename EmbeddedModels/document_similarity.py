import os
from openai import OpenAI
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()
client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)
texts = [
    "Rachit is a mutki gand and he is a gay bottome",
    "Keshav is a bhosadika chakka",
    "Jayant is a chutiya and a bakchod",
    "Pravira is my cuti and i love her so much",
    
]
user_text = input("Enter text to embed: ")

response_texts = client.embeddings.create(
    model="BAAI/bge-multilingual-gemma2",
    input=texts
)
text_embeddings = [item.embedding for item in response_texts.data] 

response_user = client.embeddings.create(
    model="BAAI/bge-multilingual-gemma2",
    input=user_text
)
user_embedding = response_user.data[0].embedding 

scores = cosine_similarity([user_embedding],text_embeddings)[0]

# for text, score in zip(texts, scores):
#     print(f"Similarity with '{text}': {score:.4f}")


# print(f"Similarity scores: {scores}")
index, score = sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]
# print(query)
print(texts[index])
print("similarity score is:", score)