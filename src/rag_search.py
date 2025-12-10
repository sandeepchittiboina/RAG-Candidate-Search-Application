from typing import List, Dict, Any
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from src.config import CHROMA_DB_DIR, EMBEDDING_MODEL_NAME, LLM_MODEL_NAME, OPENAI_API_KEY

def get_vectorstore():
    """Loads the existing ChromaDB."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set")

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        openai_api_key=OPENAI_API_KEY
    )
    
    db = Chroma(
        persist_directory=str(CHROMA_DB_DIR),
        embedding_function=embeddings
    )
    return db

def search_candidates(query: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Searches for candidates matching the query and uses an LLM to explain the match.
    """
    vectorstore = get_vectorstore()
    
    # 1. Retrieve relevant chunks
    print(f"Searching for: {query}")
    results = vectorstore.similarity_search(query, k=top_k)
    
    if not results:
        return {"message": "No relevant candidates found.", "candidates": []}

    # Prepare context for the LLM
    context_text = "\n\n---\n\n".join([doc.page_content for doc in results])
    
    # 2. Generate response with LLM
    
    PROMPT_TEMPLATE = """
    You are an expert HR recruiter assistant. 
    Your goal is to evaluate the following candidate resume excerpts based on the hiring requirement.
    
    Hiring Requirement: "{query}"
    
    Resume Excerpts:
    {context}
    
    Please provide a structured response listing the top suitable candidates found in the excerpts.
    For each candidate, provide:
    - Name (if available in the text, otherwise likely inferred or "Unknown")
    - Key Skills matching the requirement
    - Experience summary
    - Why they are a good fit (Justification)
    
    If multiple excerpts belong to the same person, aggregate the info.
    If no one fits well, clearly state that.
    """
    
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    model = ChatOpenAI(model=LLM_MODEL_NAME, openai_api_key=OPENAI_API_KEY)
    
    chain = prompt | model
    
    response_msg = chain.invoke({"query": query, "context": context_text})
    
    return {
        "query": query,
        "response": response_msg.content,
        "source_documents": [doc.page_content for doc in results]
    }

if __name__ == "__main__":
    # Test run
    test_query = "Python developer with 3 years experience"
    result = search_candidates(test_query)
    print("\n--- LLM Analysis ---\n")
    print(result['response'])
