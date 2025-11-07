from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os


load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceTB/SmolLM3-3B",   
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
    pipeline_kwargs={"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.7},
)


model = ChatHuggingFace(llm=llm)


result = model.invoke([{"role": "system","content": "give direct asnwer "},{"role": "user", "content": "write a 10 line poem on a girl named anandita and tell her that how i loved her but now time has cahnged , now i don't love her anymore"}])
print(result.content)   