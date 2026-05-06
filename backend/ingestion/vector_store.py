"""
vector_store.py
Manages the ChromaDB vector store.
Handles upserts (delete old chunks → insert new) and similarity search.
"""

import os
from typing import List, Dict, Optional
import chromadb
from chromadb.utils import embedding_functions

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
COLLECTION_NAME = "college_knowledge"

# Using sentence-transformers locally — no API key needed for embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"[VectorStore] Collection has {self.collection.count()} documents.")

    def upsert_documents(self, documents: List[Dict]):
        """
        Upsert a list of document chunks.
        For each unique source, deletes old chunks first, then inserts fresh ones.
        This prevents stale/duplicate content after a PDF or page update.
        """
        if not documents:
            print("[VectorStore] No documents to upsert.")
            return

        # Group by source so we can delete-then-insert per source
        sources = list({doc["source"] for doc in documents})

        for source in sources:
            # Delete all existing chunks for this source
            existing = self.collection.get(where={"source": source})
            if existing["ids"]:
                self.collection.delete(ids=existing["ids"])
                print(f"[VectorStore] Deleted {len(existing['ids'])} old chunks for: {source}")

        # Insert new chunks
        ids = [doc["id"] for doc in documents]
        texts = [doc["text"] for doc in documents]
        metadatas = [
            {
                "source": doc["source"],
                "source_type": doc.get("source_type", "unknown"),
                "chunk_index": doc.get("chunk_index", 0),
                "page_title": doc.get("page_title", ""),
            }
            for doc in documents
        ]

        # ChromaDB has a batch size limit — insert in batches of 100
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            self.collection.upsert(
                ids=ids[i : i + batch_size],
                documents=texts[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        print(f"[VectorStore] Inserted {len(documents)} chunks across {len(sources)} sources.")

    def query(self, query_text: str, n_results: int = 5) -> List[Dict]:
        """
        Search the vector store for the most relevant chunks.

        Returns a list of dicts: {text, source, source_type, page_title, distance}
        """
        if self.collection.count() == 0:
            print("[VectorStore] Warning: collection is empty. Run ingestion first.")
            return []

        results = self.collection.query(
            query_texts=[query_text],
            n_results=min(n_results, self.collection.count()),
        )

        hits = []
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            hits.append({
                "text": doc,
                "source": meta.get("source", ""),
                "source_type": meta.get("source_type", ""),
                "page_title": meta.get("page_title", ""),
                "distance": round(distance, 4),
            })
        return hits

    def get_stats(self) -> Dict:
        count = self.collection.count()
        return {"total_chunks": count, "collection": COLLECTION_NAME}
