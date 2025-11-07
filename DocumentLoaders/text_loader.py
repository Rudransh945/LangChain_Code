from langchain.document_loaders import TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import PromptTemplate


load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    # model_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)
model  = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template = 'write a summary of the followin text \n {text}',
    input_variables = ['text']
)
parser = StrOutputParser()
chain = prompt | model | parser

loader = TextLoader('example.txt', encoding='utf8')
docs = loader.load()


result = chain.invoke({'text':docs[0].page_content})
print(result)
