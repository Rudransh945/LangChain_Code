from langchain_community.document_loaders import WebBaseLoader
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
    template = 'Answer the following question \n {question} from the text \n {text}',
    input_variables = ['question','text']
)

parser = StrOutputParser()

url = "https://www.flipkart.com/asus-vivobook-s16-oled-2025-backlit-keyboard-metal-body-qualcomm-snapdragon-x-16-gb-512-gb-ssd-windows-11-home-s3607qa-sh079ws-thin-light-laptop/p/itma802a754ee9ca?pid=COMHCQ5EYFADM4PZ&lid=LSTCOMHCQ5EYFADM4PZEX9VZJ&marketplace=FLIPKART&store=6bo%2Fb5g&srno=b_1_1&otracker=clp_metro_expandable_5_12.metroExpandable.METRO_EXPANDABLE_Asus_gaming-laptops-store_PUCYCBKIVJML_wp3&otracker1=hp_rich_navigation_PINNED_neo%2Fmerchandising_NA_NAV_EXPANDABLE_navigationCard_cc_13_L1_view-all&fm=neo%2Fmerchandising&iid=en_sTu8q70uW_Jrlra5jhHAWdQHV65PVYxubOneN1Gx5bJ8AM-R2XEFxHhfOsgg8JFXYfzu2Gtr48K2y4K23WtbSvUFjCTyOHoHZs-Z5_PS_w0%3D&ppt=clp&ppn=gaming-laptops-store&ssid=m6cdxpqsxs0000001759545519300"
loader = WebBaseLoader(url)
docs = loader.load()

chain = prompt | model | parser
user_input = input("Please enter your question: ")
result = chain.invoke({'question':user_input, 'text':docs})
print(result)