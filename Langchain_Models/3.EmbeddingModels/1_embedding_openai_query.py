from langchain_em import OpenAiEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAiEmbeddings(model='text-embedding-3-large',dimesnion=32)
result = embedding.embed_query("Delhi is the capital of India")

print(str(result))
