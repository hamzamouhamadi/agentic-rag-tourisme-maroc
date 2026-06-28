import os
from dotenv import load_dotenv

load_dotenv()

# === API Keys ===
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# === Modèles ===
GROQ_MODEL = "llama-3.3-70b-versatile"   
OLLAMA_MODEL = "llama3.2:3b"             
EMBEDDING_MODEL = "nomic-embed-text"     

# === Chemins ===
DATA_RAW = "data/raw"
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "tourism_morocco"

# === Paramètres RAG ===
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
