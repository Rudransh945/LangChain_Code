from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate

load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    # model_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)
model  = ChatHuggingFace(llm=llm)

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template= 'write a detailed report on the {topic}',
    input_variables =['topic']
)

# 2nd prompt -> summary
template2 = PromptTemplate(
    template = ' Write a 5 line summary on the following text. /n {text}',
    input_variables = ['text']
)

prompt1 = template1.invoke({'topic':'black hole'})

result = model.invoke(prompt1)

prompt2 = template2.invoke({'text':result.content})
result2 = model.invoke(prompt2)
print(result.content)
print('-'*50)
print(result2.content)
