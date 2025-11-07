from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.messages import SystemMessage , HumanMessage, AIMessage

load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    # model_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)

model  = ChatHuggingFace(llm=llm)

chat_history = [
    SystemMessage(content="you are a helpfull assistant"),
]

while True:
    user_input = input("You: ")

    chat_history.append(HumanMessage(content=user_input))    

    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the chat. Goodbye!")
        break

    messages = [{"role": "system", "content": "give direct answers"}] + chat_history

    result = model.invoke(messages)
    print("AI:", result.content)

    chat_history.append(AIMessage(content=result.content))
   
print(chat_history)    