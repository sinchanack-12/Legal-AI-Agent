"""
Ingestion pipeline for the Legal RAG Chatbot.

Usage:
    python ingest.py               # ingests everything in ./data
    python ingest.py --reset       # wipes the existing index first

Supported inputs in ./data: .pdf, .txt

Each document is:
  1. Loaded and text-extracted (falls back to OCR for scanned/image-only PDF pages)
  2. Split into overlapping chunks (character-based, legal-clause friendly)
  3. Embedded with Cohere's embed-english-v3.0 (input_type="search_document")
  4. Written into a FAISS index, with chunk metadata (source file, chunk id,
     page number where available) saved alongside for retrieval-time lookup.

OCR fallback requires two extra things (only needed if you have scanned PDFs):
  pip install pytesseract pdf2image
  - Tesseract OCR engine:  https://github.com/UB-Mannheim/tesseract/wiki (Windows installer)
  - Poppler (for pdf2image): https://github.com/oschwartz10612/poppler-windows/releases
    -> unzip, then add its `Library\bin` folder to your PATH, or pass poppler_path below.
If these aren't installed, OCR is silently skipped and a warning is printed instead
of crashing — plain-text PDFs still work fine without them.
"""
import os
import json
import argparse
import numpy as np
import faiss
import cohere
from pypdf import PdfReader

from config import (
    COHERE_API_KEY, EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    DATA_DIR, FAISS_INDEX_PATH, METADATA_PATH, INDEX_DIR,
)

co = cohere.Client(COHERE_API_KEY)

# If Poppler isn't on PATH, set its bin folder here, e.g.:
# POPPLER_PATH = r"C:\poppler-24.02.0\Library\bin"
POPPLER_PATH = None

try:
    import pytesseract
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


def ocr_pdf_page(path: str, page_number: int) -> str:
    """Renders a single PDF page to an image and OCRs it. Returns '' on any failure."""
    if not OCR_AVAILABLE:
        return ""
    try:
        images = convert_from_path(
            path, first_page=page_number, last_page=page_number,
            poppler_path=POPPLER_PATH,
        )
        if not images:
            return ""
        return pytesseract.image_to_string(images[0])
    except Exception as e:
        msg = str(e).lower()
        if "poppler" in msg or "page count" in msg or "unable to get page count" in msg:
            print(
                f"  OCR skipped for {os.path.basename(path)} page {page_number}: "
                "Poppler/Tesseract is not configured. Install both to OCR scanned PDFs."
            )
        else:
            print(f"  OCR failed on page {page_number}: {e}")
        return ""


def load_text_from_pdf(path: str) -> list[tuple[str, int]]:
    """Returns list of (page_text, page_number). Falls back to OCR per-page when
    a page has no extractable text layer (i.e. it's a scan/image)."""
    try:
        reader = PdfReader(path, strict=False)
    except Exception as e:
        print(f"  WARNING: Could not parse {os.path.basename(path)}: {e}. Skipping this PDF.")
        return []

    pages = []
    ocr_used = False
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            ocr_text = ocr_pdf_page(path, i + 1)
            if ocr_text.strip():
                text = ocr_text
                ocr_used = True
        if text.strip():
            pages.append((text, i + 1))

    if ocr_used:
        print(f"  Used OCR fallback for one or more pages in {os.path.basename(path)}")
    if not pages:
        if not OCR_AVAILABLE:
            print(
                f"  WARNING: {os.path.basename(path)} appears to have no extractable text "
                f"(likely a scan) and OCR isn't installed. Install with:\n"
                f"    pip install pytesseract pdf2image\n"
                f"  plus the Tesseract and Poppler binaries (see top of ingest.py)."
            )
        else:
            print(f"  WARNING: {os.path.basename(path)} contains no readable text even after OCR fallback.")
    return pages


def load_text_from_txt(path: str) -> list[tuple[str, int]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [(f.read(), None)]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple sliding-window character chunker with sentence-boundary snapping."""
    text = " ".join(text.split())  # normalize whitespace
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # try to snap to the nearest sentence end within the window
        snap = text.rfind(". ", start, end)
        if snap != -1 and snap > start + chunk_size * 0.5:
            end = snap + 1
        chunks.append(text[start:end].strip())
        start = max(end - overlap, end) if end == len(text) else end - overlap
    return [c for c in chunks if c]


def embed_batch(texts: list[str], input_type: str = "search_document") -> np.ndarray:
    """Cohere embed call, batched to respect API limits (96 texts/call max)."""
    all_embeddings = []
    batch_size = 90
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = co.embed(texts=batch, model=EMBED_MODEL, input_type=input_type)
        all_embeddings.extend(resp.embeddings)
    return np.array(all_embeddings, dtype="float32")


def build_index(reset: bool = False):
    if reset:
        for p in (FAISS_INDEX_PATH, METADATA_PATH):
            if os.path.exists(p):
                os.remove(p)

    files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith((".pdf", ".txt"))]
    if not files:
        print(f"No .pdf or .txt files found in {DATA_DIR}. Add legal documents there and re-run.")
        return

    all_chunks, all_meta = [], []
    valid_files = 0

    for fname in files:
        fpath = os.path.join(DATA_DIR, fname)
        print(f"Loading {fname} ...")
        try:
            if fname.lower().endswith(".pdf"):
                pages = load_text_from_pdf(fpath)
            else:
                pages = load_text_from_txt(fpath)
        except Exception as e:
            print(f"  ERROR: Failed to read {fname}: {e}. Skipping this file.")
            continue

        if not pages:
            print(f"  Skipping {fname}: no readable text found.")
            continue

        valid_files += 1
        for page_text, page_num in pages:
            for idx, chunk in enumerate(chunk_text(page_text)):
                all_chunks.append(chunk)
                all_meta.append({
                    "source": fname,
                    "page": page_num,
                    "chunk_id": idx,
                    "text": chunk,
                })

    if not all_chunks:
        print("No readable text found in the provided documents. Add valid .txt files or install OCR for scanned PDFs.")
        return

    print(f"Embedding {len(all_chunks)} chunks with Cohere ({EMBED_MODEL}) ...")
    embeddings = embed_batch(all_chunks, input_type="search_document")
    if embeddings.size == 0:
        print("No embeddings were generated. Check your Cohere API key and connectivity.")
        return

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity via normalized inner product
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(all_meta, f, ensure_ascii=False, indent=2)

    print(f"Done. Indexed {len(all_chunks)} chunks from {valid_files} readable document(s) -> {INDEX_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Rebuild the index from scratch")
    args = parser.parse_args()
    build_index(reset=args.reset)
