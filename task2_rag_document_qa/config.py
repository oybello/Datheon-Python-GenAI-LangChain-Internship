import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Secrets and model names (from .env) ---
API_KEY = os.getenv("GEMINI_API_KEY")
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
 
# --- Folders ---
BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "document_qa"
 
# --- Chunking and retrieval settings ---
CHUNK_SIZE = 500       # max characters per chunk
CHUNK_OVERLAP = 100    # characters shared between neighbouring chunks
TOP_K = 4              # how many chunks to retrieve for each question
 
# --- The exact sentence the assistant must use when the answer is not in the documents ---
NOT_FOUND_MESSAGE = "I could not find this in the provided documents."
