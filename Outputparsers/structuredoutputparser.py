from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain.output_parsers import StructuredOutputParser , ResponseSchema
from langchain_core.prompts import PromptTemplate


load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    # model_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)
model  = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name = 'fact_1', description= 'fact 1 about the topic'),
    ResponseSchema(name = 'fact_2', description= 'fact 2 about the topic'),
    ResponseSchema(name = 'fact_3', description= 'fact 3 about the topic')
]
parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template = 'give three facts about the {topic} \n {format_instructions}',
    input_variables = ['topic'],
    partial_variables = {'format_instructions': parser.get_format_instructions()}

)
# prompt = template.invoke({'topic' : 'balck hole'})
# result = model.invoke(prompt)
# print(result.content)
# final_result = parser.parse(result.content)

# print(final_result)

chain = template | model | parser
result = chain.invoke({'topic': 'black hole'})
print(result)