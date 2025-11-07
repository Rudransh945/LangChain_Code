import os
from langchain_openai import ChatOpenAI

def get_llm():
    """helper func to init the nebius """
    nebius_api_key=os.getenv("NEBIUS_API_KEY")
    nebius_base_url="https://api.studio.nebius.com/v1/"
    nebius_model_name="Qwen/Qwen3-4B-fast"

    return ChatOpenAI(
        model=nebius_model_name,
        api_key=nebius_api_key,
        base_url=nebius_base_url,
        temperature=0.7 
    )