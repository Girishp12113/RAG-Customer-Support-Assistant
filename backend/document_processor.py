import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DB_DIR = "chroma_db"


def _get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def init_vector_db(pdf_path: str = "support_manual.pdf"):
    if not os.path.exists(pdf_path):
        print(f"Error: {pdf_path} not found.")
        return None

    print(f"Loading {pdf_path}...")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    print(f"  Loaded {len(docs)} page(s). Splitting into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100
    )
    splits = text_splitter.split_documents(docs)
    print(f"  Created {len(splits)} chunks.")

    print("Initialising embeddings (this may take a moment)...")
    embeddings = _get_embeddings()

    print("Storing embeddings in ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )

    print("Vector database initialised successfully.")
    return vectorstore


def get_retriever():
    if not os.path.exists(DB_DIR):
        print("ChromaDB not found. Run init_vector_db() first.")
        return None
    embeddings = _get_embeddings()
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
    )
    return vectorstore.as_retriever(search_kwargs={"k": 3})


if __name__ == "__main__":
    init_vector_db()
