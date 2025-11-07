from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.messages import SystemMessage , HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
    # SystemMessage(content = "You are a helpful {domain} expert."),
    # HumanMessage(content= "Explain in simple terms, what is {topic} ")
    ('system', "You are a helpful {domain} expert."),
    ('user', "Explain in simple terms, what is {topic} ")
])
prompt = chat_template.invoke({"domain": "harry potter" , "topic": "Hogwarts"})
print(prompt)