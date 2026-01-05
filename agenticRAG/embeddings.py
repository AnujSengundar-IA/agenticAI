from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

def get_embeddings():
    return OllamaEmbeddings(model="embeddinggemma:latest")

def get_vectorstore():
    return Chroma(collection_name="agenticRAG", embedding_function=get_embeddings())

def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": 3})