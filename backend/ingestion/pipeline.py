"""
pipeline.py
Orchestrates the full ingestion pipeline:
  1. Load PDFs (changed/new only)
  2. Scrape websites (changed/new only)
  3. Upsert everything into ChromaDB
"""

import os
from dotenv import load_dotenv

load_dotenv()

from backend.ingestion.pdf_loader import load_pdfs
from backend.ingestion.web_scraper import scrape_websites
from backend.ingestion.vector_store import VectorStore


def run_ingestion(force: bool = False):
    """
    Run the full ingestion pipeline.

    Args:
        force: If True, bypasses hash checks and re-indexes everything.
               Useful for first run or full reset.
    """
    print("\n" + "=" * 50)
    print("  College Chatbot — Ingestion Pipeline")
    print("=" * 50)

    if force:
        print("⚠  Force mode: clearing hash stores for full re-index...")
        for path in [
            "./data/hash_store/pdf_hashes.json",
            "./data/hash_store/web_hashes.json",
        ]:
            if os.path.exists(path):
                os.remove(path)

    # ── PDFs ──────────────────────────────────────────────────
    pdf_folder = os.getenv("PDF_FOLDER", "./data/pdfs")
    print(f"\n[1/3] Loading PDFs from: {pdf_folder}")
    pdf_docs = load_pdfs(pdf_folder)

    # ── Websites ──────────────────────────────────────────────
    raw_urls = os.getenv("WEBSITE_URLS", "")
    seed_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]

    print(f"\n[2/3] Scraping {len(seed_urls)} website URL(s)...")
    if seed_urls:
        web_docs = scrape_websites(seed_urls, crawl_depth=1)
    else:
        print("[Pipeline] No WEBSITE_URLS set — skipping web scraping.")
        web_docs = []

    # ── Upsert ────────────────────────────────────────────────
    all_docs = pdf_docs + web_docs
    print(f"\n[3/3] Upserting {len(all_docs)} chunks into ChromaDB...")

    if all_docs:
        vs = VectorStore()
        vs.upsert_documents(all_docs)
        stats = vs.get_stats()
        print(f"\n✅ Ingestion complete. Total chunks in store: {stats['total_chunks']}")
    else:
        print("\n✅ Nothing changed — vector store is already up to date.")

    print("=" * 50 + "\n")


if __name__ == "__main__":
    import sys
    force = "--force" in sys.argv
    run_ingestion(force=force)
