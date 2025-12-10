import shutil
import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from src.config import CHROMA_DB_DIR, EMBEDDING_MODEL_NAME, OPENAI_API_KEY
from src.data_ingestion import ingest_data

def save_to_chroma(chunks):
    """Saves document chunks to ChromaDB."""
    # Check if DB exists and remove valid directory if we want a fresh start
    if os.path.exists(CHROMA_DB_DIR):
        shutil.rmtree(CHROMA_DB_DIR)

    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        openai_api_key=OPENAI_API_KEY
    )

    print("Creating vector store...")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DB_DIR)
    )
    print(f"Saved {len(chunks)} chunks to {CHROMA_DB_DIR}")

def main():
    print("Starting data ingestion...")
    chunks = ingest_data()
    if not chunks:
        print("No data found to ingest.")
        return
    save_to_chroma(chunks)
    print("Vector store build complete.")

if __name__ == "__main__":
    main()
