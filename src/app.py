import uvicorn
import argparse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from src.rag_search import search_candidates

app = FastAPI(title="RAG Candidate Search App")

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class SearchResponse(BaseModel):
    query: str
    response: str
    source_documents: List[str]

@app.post("/search_candidates", response_model=SearchResponse)
def api_search_candidates(request: SearchRequest):
    """
    Search for candidates via API.
    """
    try:
        result = search_candidates(request.query, request.top_k)
        return SearchResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def run_cli():
    print("Welcome to the RAG Candidate Search CLI!")
    print("Type 'exit' to quit.")
    
    while True:
        query = input("\nEnter your hiring requirement: ")
        if query.lower() in ["exit", "quit", "q"]:
            break
        
        try:
            result = search_candidates(query)
            print("\n" + "="*50)
            print("SEARCH RESULTS")
            print("="*50)
            print(result['response'])
            print("\n" + "="*50)
        except Exception as e:
            print(f"Error during search: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG Candidate Search App")
    parser.add_argument("--mode", choices=["api", "cli"], default="cli", help="Run mode: 'api' or 'cli'")
    parser.add_argument("--host", default="0.0.0.0", help="Host for API server")
    parser.add_argument("--port", type=int, default=8000, help="Port for API server")
    
    args = parser.parse_args()
    
    if args.mode == "api":
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        run_cli()
