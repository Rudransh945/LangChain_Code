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

prompt1 = PromptTemplate(
    template = 'generate a detaile report on {topic}',
    input_variables = ['topic']
)

prompt2 = PromptTemplate(
    template = 'generate a 5 pointer summary from the following text \n {text}',
    input_variables = ['text']
)

parser = StrOutputParser()
chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({'topic': 'Outdated and boring education system of engineering in india'})
print(result)
print('-*-'*30)
print(prompt1)
print('-*-'*30)
print(prompt2)

chain.get_graph().print_ascii()