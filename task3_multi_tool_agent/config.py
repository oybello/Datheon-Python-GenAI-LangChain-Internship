import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Secrets and model name (from .env) ---
API_KEY = os.getenv("GEMINI_API_KEY")
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# --- Folders ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"          # the ONLY folder the file reader may open
DATA_DIR.mkdir(exist_ok=True)

# --- Agent and tool limits ---
MAX_STEPS = 8            # safety stop: maximum think-act rounds per question
MAX_FILE_CHARS = 6000    # longest file text sent back to the model
SEARCH_RESULTS = 5       # web results returned per search
SEARCH_TIMEOUT = 30      # seconds to wait for search engines (the library default of 5 is too short on slow connections)
ALLOWED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf"}
