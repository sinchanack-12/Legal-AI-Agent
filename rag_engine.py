"""
Retrieval-Augmented Generation engine.

Pipeline per query:
  1. Embed the query (Cohere, input_type="search_query")
  2. Vector search in FAISS -> top TOP_K_RETRIEVE candidate chunks
  3. Cohere Rerank -> narrow to TOP_K_RERANK most relevant chunks
  4. Cohere Chat (command-r-plus) with `documents=` for grounded, cited answers
"""
import os
import json
import numpy as np
import faiss
import cohere

from config import (
    COHERE_API_KEY, EMBED_MODEL, CHAT_MODEL, RERANK_MODEL,
    TOP_K_RETRIEVE, TOP_K_RERANK, FAISS_INDEX_PATH, METADATA_PATH,
    SYSTEM_PROMPT,
)

co = cohere.Client(COHERE_API_KEY)


class LegalRAGEngine:
    def __init__(self):
        if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(METADATA_PATH):
            raise FileNotFoundError(
                "No index found. Run `python ingest.py` after adding documents to ./data first."
            )
        self.index = faiss.read_index(FAISS_INDEX_PATH)
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def _embed_query(self, query: str) -> np.ndarray:
        resp = co.embed(texts=[query], model=EMBED_MODEL, input_type="search_query")
        vec = np.array(resp.embeddings, dtype="float32")
        faiss.normalize_L2(vec)
        return vec

    def retrieve(self, query: str, k: int = TOP_K_RETRIEVE) -> list[dict]:
        qvec = self._embed_query(query)
        scores, ids = self.index.search(qvec, k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            meta = dict(self.metadata[idx])
            meta["score"] = float(score)
            results.append(meta)
        return results

    def rerank(self, query: str, candidates: list[dict], top_n: int = TOP_K_RERANK) -> list[dict]:
        if not candidates:
            return []
        docs = [c["text"] for c in candidates]
        resp = co.rerank(query=query, documents=docs, top_n=min(top_n, len(docs)), model=RERANK_MODEL)
        reranked = []
        for r in resp.results:
            item = dict(candidates[r.index])
            item["relevance_score"] = r.relevance_score
            reranked.append(item)
        return reranked

    def answer(self, query: str, chat_history: list[dict] | None = None) -> dict:
        """
        Returns {"text": answer, "citations": [...], "sources": [...]}
        chat_history: list of {"role": "USER"/"CHATBOT", "message": str} for follow-ups
        """
        candidates = self.retrieve(query)
        top_chunks = self.rerank(query, candidates)

        if not top_chunks:
            return {
                "text": "I couldn't find anything relevant in the indexed documents for that "
                        "question. Try rephrasing, or confirm the relevant case/statute has been ingested.",
                "citations": [],
                "sources": [],
            }

        # Cohere chat's native RAG: pass retrieved passages as `documents`,
        # it grounds the answer and returns citation spans automatically.
        documents = [
            {
                "id": f"{c['source']}-p{c.get('page')}-c{c['chunk_id']}",
                "text": c["text"],
                "source": c["source"],
                "page": str(c.get("page")),
            }
            for c in top_chunks
        ]

        resp = co.chat(
            model=CHAT_MODEL,
            message=query,
            chat_history=chat_history or [],
            preamble=SYSTEM_PROMPT,
            documents=documents,
        )

        citations = []
        if getattr(resp, "citations", None):
            for c in resp.citations:
                citations.append({
                    "text": c.text,
                    "document_ids": c.document_ids,
                })

        sources = sorted({f"{c['source']} (p.{c.get('page')})" for c in top_chunks})

        return {"text": resp.text, "citations": citations, "sources": sources}
