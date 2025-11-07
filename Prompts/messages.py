from langchain_core.messages import SystemMessage , HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    # model_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)

model  = ChatHuggingFace(llm=llm)

messages = [
    SystemMessage(content="you are a helpfull assistant"),
    HumanMessage(content = "Tell me about LangChain")
]
result = model.invoke(messages)
messages.append(AIMessage(content=result.content))
print(messages)
