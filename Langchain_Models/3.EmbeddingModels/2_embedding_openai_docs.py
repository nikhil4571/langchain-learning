from langchain_em import OpenAiEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAiEmbeddings(model='text-embedding-3-large',dimesnion=32)

document =[
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]
result = embedding.embed_query(document)

print(str(result))
