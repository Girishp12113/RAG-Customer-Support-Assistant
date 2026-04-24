import os
import sys

print("Importing HuggingFaceEmbeddings...")
from langchain_huggingface import HuggingFaceEmbeddings
print("Initializing HuggingFaceEmbeddings...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Done initializing HuggingFaceEmbeddings!")

print("Importing Chroma...")
from langchain_chroma import Chroma
print("Initializing Chroma...")
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings,
)
print("Done initializing Chroma!")
