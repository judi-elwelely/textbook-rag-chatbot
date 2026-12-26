"""All settings of the RAG pipeline in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

SAMPLE_PDF = ROOT / "data" / "chapter7_deep_learning_openstax.pdf"

# Chunking (in characters)
CHUNK_SIZE = 900
CHUNK_OVERLAP = 250

# Embeddings: the bundled folder is used first, so no download is needed.
_LOCAL_MODEL = ROOT / "models" / "all-MiniLM-L6-v2"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or (
    str(_LOCAL_MODEL) if _LOCAL_MODEL.exists() else "sentence-transformers/all-MiniLM-L6-v2"
)

# Retrieval
TOP_K = 4
# Guard 1, before the LLM: cosine similarity of the best chunk.
MIN_SIMILARITY = 0.25        # below this the question is refused at once
SURE_SIMILARITY = 0.40       # between the two values, the question's words must also match
MIN_WORD_COVERAGE = 0.75     # share of the question's important words found in the passages
# Guard 3, after the LLM: share of the answer's words that come from the passages.
MIN_SUPPORT = 0.50

# Language model
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-120b"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "").strip() or "http://localhost:11434"
