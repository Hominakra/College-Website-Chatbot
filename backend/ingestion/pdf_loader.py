"""
pdf_loader.py
Loads PDFs from a folder, splits them into chunks,
and returns them ready for embedding.
"""

import os
import hashlib
import json
from pathlib import Path
from pypdf import PdfReader
from typing import List, Dict

HASH_STORE_PATH = "./data/hash_store/pdf_hashes.json"


def _load_hash_store() -> Dict[str, str]:
    """Load previously stored file hashes from disk."""
    if os.path.exists(HASH_STORE_PATH):
        with open(HASH_STORE_PATH, "r") as f:
            return json.load(f)
    return {}


def _save_hash_store(store: Dict[str, str]):
    """Persist file hashes to disk."""
    os.makedirs(os.path.dirname(HASH_STORE_PATH), exist_ok=True)
    with open(HASH_STORE_PATH, "w") as f:
        json.dump(store, f, indent=2)


def _file_hash(filepath: str) -> str:
    """Compute MD5 hash of a file to detect changes."""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks.
    Overlap ensures context isn't lost at chunk boundaries.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 50]  # discard tiny leftover chunks


def _extract_text_from_pdf(filepath: str) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(filepath)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)
    return "\n\n".join(pages_text)


def load_pdfs(pdf_folder: str) -> List[Dict]:
    """
    Main entry point. Scans the PDF folder, detects changes via hash,
    and returns a list of changed/new document chunks.

    Returns:
        List of dicts with keys: id, text, metadata, source, is_new
    """
    pdf_folder = Path(pdf_folder)
    if not pdf_folder.exists():
        print(f"[PDF Loader] Folder not found: {pdf_folder}")
        return []

    hash_store = _load_hash_store()
    documents = []
    updated_hashes = dict(hash_store)

    pdf_files = list(pdf_folder.glob("*.pdf"))
    if not pdf_files:
        print("[PDF Loader] No PDF files found in folder.")
        return []

    for pdf_path in pdf_files:
        filepath = str(pdf_path)
        current_hash = _file_hash(filepath)
        filename = pdf_path.name

        # Skip if unchanged
        if hash_store.get(filepath) == current_hash:
            print(f"[PDF Loader] Skipping unchanged: {filename}")
            continue

        print(f"[PDF Loader] Processing: {filename}")
        try:
            full_text = _extract_text_from_pdf(filepath)
            if not full_text.strip():
                print(f"[PDF Loader] Warning: No text extracted from {filename}")
                continue

            chunks = _chunk_text(full_text)
            for i, chunk in enumerate(chunks):
                documents.append({
                    "id": f"{filename}_chunk_{i}",
                    "text": chunk,
                    "source": filename,
                    "source_type": "pdf",
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                })

            updated_hashes[filepath] = current_hash
            print(f"[PDF Loader] {filename} → {len(chunks)} chunks")

        except Exception as e:
            print(f"[PDF Loader] Error processing {filename}: {e}")

    _save_hash_store(updated_hashes)
    print(f"[PDF Loader] Done. {len(documents)} new/updated chunks ready.")
    return documents
