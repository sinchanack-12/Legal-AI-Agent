"""
Central configuration for the Legal RAG Chatbot.
Reads secrets from environment variables (.env) so keys are never hard-coded.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ---- Cohere ----
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")

EMBED_MODEL = "embed-english-v3.0"      # Cohere embedding model
CHAT_MODEL = "command-r-plus-08-2024"   # Cohere generation model, strong at grounded RAG + citations
RERANK_MODEL = "rerank-english-v3.0"    # Cohere reranker, sharpens retrieval before generation

# ---- Chunking ----
CHUNK_SIZE = 800       # characters per chunk (kept small for legal-clause-level precision)
CHUNK_OVERLAP = 150

# ---- Retrieval ----
TOP_K_RETRIEVE = 12    # candidates pulled from FAISS
TOP_K_RERANK = 5       # final chunks sent to the LLM after rerank

# ---- Storage ----
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INDEX_DIR = os.path.join(os.path.dirname(__file__), "index_store")
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
METADATA_PATH = os.path.join(INDEX_DIR, "metadata.json")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

SYSTEM_PROMPT = """You are a legal research assistant used internally by lawyers at a law firm.
You answer questions about case law, statutes, and judgments using ONLY the retrieved
documents provided to you. Rules:
1. Ground every substantive claim in the provided documents and cite them (the chat
   engine will attach citations automatically — refer to sources naturally, e.g.
   "as held in [case name]").
2. If the retrieved documents do not contain the answer, say so plainly and do NOT
   speculate or invent case names, citations, or holdings.
3. Use precise legal terminology, but keep the answer readable for a working lawyer
   under time pressure — lead with the bottom-line answer, then supporting reasoning.
4. This tool assists legal research; it does not replace independent verification of
   primary sources or professional judgment before filing or advising a client.
"""
