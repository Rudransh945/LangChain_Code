from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableParallel, RunnableSequence

load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    # model_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)
model  = ChatHuggingFace(llm=llm)
prompt1 = PromptTemplate(
    template = 'Generate a tweeet about {topic}',
    input_variables =['topic']
)
prompt2 = PromptTemplate(
    template= 'Genetrate a linkedIn post about {topic}',
    input_variables = ['topic']
)
parser = StrOutputParser()

parallele_chain = RunnableParallel({
    'tweet': RunnableSequence(prompt1, model, parser),
    'linkedIn_post': RunnableSequence(prompt2, model, parser)
})
result = parallele_chain.invoke({'topic':'AI'})
print(result)
