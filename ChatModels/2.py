import os
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()


client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)

response = client.chat.completions.create(
    model="Qwen/Qwen3-4B-fast",
    messages=[
        {
            "role": "user",
            "content": """write a 5 line poem on a girl named pravira"""
        },
        # {
        #     "role": "assistant",
        #     "content": "I am fine, how can I help you?"
        # },
        # {
        #     "role": "user",
        #     "content": "what is my name?"
        # }
    ],
    
    temperature=0.6,
    top_p=0.95,
)

print(response.to_json())