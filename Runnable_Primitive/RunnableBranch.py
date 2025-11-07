from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableParallel, RunnableSequence, RunnablePassthrough, RunnableLambda, RunnableBranch

load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    # model_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)
model  = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template = 'write a detailed report on {topic}',
    input_variables = ['topic']
)
prompt2 = PromptTemplate(
    template = 'summarize the following text {text} in 5 lines',
    input_variables = ['text']
)
parser = StrOutputParser()

report_gen_chain = RunnableSequence(prompt1, model, parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split())>400, RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough()
)
final_chain = RunnableSequence(report_gen_chain, branch_chain)
result = final_chain.invoke({'topic':'Agentic AI'})
print(result)