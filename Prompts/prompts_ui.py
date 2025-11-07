import os
from openai import OpenAI
from dotenv import load_dotenv
import streamlit as st

# Load API key
load_dotenv()
client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)

st.header("Reasearch Tool")

# Ask user for prompt
user_prompt = st.text_input("Enter your prompt: ")

# Call the model
response = client.chat.completions.create(
    model="meta-llama/Meta-Llama-3.1-8B-Instruct",
    max_tokens=512,
    temperature=1.2,
    top_p=0.9,
    extra_body={"top_k": 50},
    messages=[
        # {
        #     "role": "system",
        #     "content": "give direct answer"
        # },
        {
            "role": "user",
            "content": user_prompt   # <-- user input here
        }
    ],
)

if st.button("Get Response"):
    st.write(response.choices[0].message.content)

# Print the model's response
# print("\nModel Response:")
# print(response.choices[0].message.content)
