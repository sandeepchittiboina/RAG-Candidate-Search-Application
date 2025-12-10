import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESUMES_DIR = BASE_DIR / "Resumes"  # Using the discovered Resumes directory
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Model Config
EMBEDDING_MODEL_NAME = "text-embedding-3-small" # or "text-embedding-ada-002"
LLM_MODEL_NAME = "gpt-3.5-turbo"

# OpenAI API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    print("Warning: OPENAI_API_KEY is not set in environment variables.")
