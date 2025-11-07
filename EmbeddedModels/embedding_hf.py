from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
documents= [
    "The capital of India is New Delhi.",
    "I love machine learning.",
    "LangChain makes working with LLMs easier."
]
vector = embedding.embed_documents(documents)
print(str(vector))