# RAG Candidate Search Application

A Python application that uses Retrieval-Augmented Generation (RAG) to screen resumes against natural language hiring requirements.

## Features
- **Ingestion**: Parses PDF and Text resumes, splits them into chunks, and stores them in a local Chroma vector database.
- **Search**: Uses OpenAI embeddings to find relevant resume sections and GPT-3.5/4 to generate a ranked list of candidates with justifications.
- **Interface**: Provides both a CLI and a FastAPI endpoint.

## Prerequisites
- Python 3.8+
- An OpenAI API Key

## Setup

1.  **Clone/Open the project repository.**
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Configure Environment:**
    - Rename `.env.example` to `.env`
    - Add your OpenAI API key: `OPENAI_API_KEY=sk-....`
    ```bash
    cp .env.example .env
    # Edit .env with your key
    ```
4.  **Add Resumes:**
    - Place your PDF or TXT resume files in the `Resumes` directory (or `data/resumes` if configured).

## Usage

### 1. Build the Vector Store
Run this command successfully once to index the resumes. You need to run it again only if you add new resumes.
```bash
python -m src.build_vector_store
```

### 2. Run the Application

#### CLI Mode (Default)
Interactive command line interface to query candidates.
```bash
python -m src.app
# OR
python -m src.app --mode cli
```

#### API Mode
Start the FastAPI server.
```bash
python -m src.app --mode api
```
The API will be available at `http://localhost:8000`.
- **Swagger UI**: Visit `http://localhost:8000/docs` to test the API.
- **Endpoint**: `POST /search_candidates`
    ```json
    {
      "query": "Machine Learning Engineer with 3 years experience",
      "top_k": 5
    }
    ```

## Project Structure
- `src/config.py`: Configuration settings.
- `src/data_ingestion.py`: Loading and splitting documents.
- `src/build_vector_store.py`: Script to populate ChromaDB.
- `src/rag_search.py`: Core RAG logic.
- `src/app.py`: Main entry point (CLI & API).
