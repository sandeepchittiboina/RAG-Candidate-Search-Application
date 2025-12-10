import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import RESUMES_DIR

def load_documents(directory: str) -> List[Document]:
    """Loads PDF and Text documents from the specified directory."""
    documents = []
    if not os.path.exists(directory):
        print(f"Directory not found: {directory}")
        return documents

    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        if filename.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
        elif filename.endswith(".txt"):
            loader = TextLoader(file_path)
            documents.extend(loader.load())
        # Add more extensions if needed
        
    print(f"Loaded {len(documents)} documents from {directory}")
    return documents

def split_documents(documents: List[Document]) -> List[Document]:
    """Splits documents into smaller chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks

def ingest_data() -> List[Document]:
    """Orchestrates loading and splitting."""
    docs = load_documents(str(RESUMES_DIR))
    chunks = split_documents(docs)
    return chunks

if __name__ == "__main__":
    # Test ingestion
    ingest_data()
