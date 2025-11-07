import os
from openai import OpenAI
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate,load_prompt

# Load API key
load_dotenv()
client = OpenAI(
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)

st.header("Reasearch Tool")

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

# template = load_prompt("""Please summarize the research paper titled \"{paper_input}\" with the following specifications:\nExplanation Style: {style_input}  \nExplanation Length: {length_input}  \n1. Mathematical Details:  \n   - Include relevant mathematical equations if present in the paper.  \n   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.  \n2. Analogies:  \n   - Use relatable analogies to simplify complex ideas.  \nIf certain information is not available in the paper, respond with: \"Insufficient information available\" instead of guessing.  \nEnsure the summary is clear, accurate, and aligned with the provided style and length.""")
from langchain_core.prompts import PromptTemplate

# template = PromptTemplate(
#     input_variables=["paper_input", "style_input", "length_input"],
#     template="""
# Please summarize the research paper titled "{paper_input}" with the following specifications:
# Explanation Style: {style_input}
# Explanation Length: {length_input}

# 1. Mathematical Details:
#    - Include relevant mathematical equations if present in the paper.
#    - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
# 2. Analogies:
#    - Use relatable analogies to simplify complex ideas.

# If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.

# Ensure the summary is clear, accurate, and aligned with the provided style and length.
# """,
# validate_template = True
# )

template = load_prompt("template.json")


if st.button("Get Response"):
     user_prompt = template.format(
          paper_input=paper_input,
          style_input=style_input,
          length_input=length_input
          )
     # Ask user for prompt
     # # user_prompt = st.text_input("Enter your prompt: ")
     # # Call the model
     response = client.chat.completions.create(
          model="meta-llama/Meta-Llama-3.1-8B-Instruct",
          max_tokens=512,
          temperature=1.2,
          top_p=0.9,
          extra_body={"top_k": 50},
          messages=[
               {
                    "role": "user",
                    "content": user_prompt # <-- user input here
                    }
                    ],
                    )
     # if st.button("Get Response"):
     st.write(response.choices[0].message.content)
