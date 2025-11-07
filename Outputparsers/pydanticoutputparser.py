from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel , Field

load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    # model_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)
model  = ChatHuggingFace(llm=llm)

class person(BaseModel):
    name : str = Field(description="name of the person")
    age : int = Field(gt = 18 , description="Age of the person")
    city : str = Field(description='Name of the city the person belongs to')
parser = PydanticOutputParser(pydantic_object=person)

template = PromptTemplate(
    template = ("Generate the name, age, and city of a fictional {place} person.\n\n"
        "Return ONLY a JSON object and nothing else.\n"
        "{format_instructions}"),
    input_variables= ["place"],
    partial_variables = {'format_instructions': parser.get_format_instructions()}

)

# prompt = template.invoke({'place':'Indian'})

# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# # print(result.content)
# # print('-*-'*25)
# # print(final_result)
# print(prompt)

chain = template | model | parser
final_result = chain.invoke({'place':'atlantis'})
print(final_result)