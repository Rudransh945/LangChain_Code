from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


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

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser
result = chain.invoke({'topic':'black hole'})
print(result)
