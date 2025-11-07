import os
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()
client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)

response = client.chat.completions.create(
    model="meta-llama/Meta-Llama-3.1-8B-Instruct",
    max_tokens=512,
    temperature=1.2,
    top_p=0.9,
    extra_body={
        "top_k": 50
    },
    messages=[
        {
             "role": "system",
             "content": "give direct asnwer "
         },
         {
              "role": "user",
            "content": "write a 6 line poem on a girl named pravira and a boy rudransh about there love story"
         },

        # {
        #     "role": "user",
        #     "content": "what is 2+2?"
        # },
        # {
        #     "role": "user",
        #     "content": "what is my name?"
        # }
        ],
)

# print(response.to_json().content)
print(response.choices[0].message.content)
