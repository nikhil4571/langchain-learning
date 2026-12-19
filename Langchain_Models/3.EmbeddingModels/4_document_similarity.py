from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
documents = [
    "Python is a high-level programming language used for web development, automation, and AI.",
    "LangChain is a framework used to develop applications powered by large language models.",
    "Retrieval Augmented Generation (RAG) combines information retrieval with language generation.",
    "Hugging Face provides pretrained machine learning models for NLP, computer vision, and AI.",
    "Embeddings convert text into numerical vectors that capture semantic meaning.",
    "Vector databases store embeddings and enable similarity-based searches.",
    "FAISS is a library developed by Meta for efficient similarity search.",
    "Large Language Models can generate human-like text based on their training and context.",
    "FastAPI is a Python framework used to build high-performance REST APIs.",
    "Docker packages applications and their dependencies into portable containers."
]

query = "tell me about RAG"

doc_embedding = embedding.embed_documents(documents)

query_embedding = embedding.embed_query(query)

score = cosine_similarity([query_embedding],doc_embedding)
print(sort(list(enumerate(score))))


