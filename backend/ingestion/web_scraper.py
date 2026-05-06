"""
web_scraper.py
Scrapes college website pages, detects changes via hash,
and returns chunks ready for embedding.
"""

import hashlib
import json
import os
import re
import time
from typing import List, Dict
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

HASH_STORE_PATH = "./data/hash_store/web_hashes.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; CollegeChatbot/1.0; +https://yourcollege.edu)"
    )
}


def _load_hash_store() -> Dict[str, str]:
    if os.path.exists(HASH_STORE_PATH):
        with open(HASH_STORE_PATH, "r") as f:
            return json.load(f)
    return {}


def _save_hash_store(store: Dict[str, str]):
    os.makedirs(os.path.dirname(HASH_STORE_PATH), exist_ok=True)
    with open(HASH_STORE_PATH, "w") as f:
        json.dump(store, f, indent=2)


def _text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _clean_text(soup: BeautifulSoup) -> str:
    """Remove nav, footer, scripts, styles — keep main content."""
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    # Try to find the main content area
    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id=re.compile(r"(content|main|body)", re.I))
        or soup.find(class_=re.compile(r"(content|main|body)", re.I))
        or soup.body
    )

    text = (main or soup).get_text(separator="\n")
    # Collapse excessive whitespace
    lines = [line.strip() for line in text.splitlines()]
    lines = [l for l in lines if len(l) > 2]
    return "\n".join(lines)


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 50]


def _discover_links(base_url: str, soup: BeautifulSoup, max_links: int = 30) -> List[str]:
    """
    Find internal links on a page to allow shallow crawling.
    Only follows links within the same domain.
    """
    base_domain = urlparse(base_url).netloc
    links = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        parsed = urlparse(href)
        # Only same domain, no fragments, no query strings
        if parsed.netloc == base_domain and not parsed.fragment:
            clean = parsed._replace(query="", fragment="").geturl()
            links.add(clean)
            if len(links) >= max_links:
                break
    return list(links)


def scrape_websites(
    seed_urls: List[str],
    crawl_depth: int = 1,
) -> List[Dict]:
    """
    Main entry point. Scrapes seed URLs and optionally one level of linked pages.
    Skips pages whose text content hasn't changed since the last run.

    Args:
        seed_urls:   List of URLs from .env WEBSITE_URLS
        crawl_depth: 0 = seed URLs only, 1 = seed + their direct links

    Returns:
        List of dicts with keys: id, text, source, source_type, chunk_index
    """
    hash_store = _load_hash_store()
    updated_hashes = dict(hash_store)

    # Build full URL list
    all_urls: List[str] = list(seed_urls)
    if crawl_depth >= 1:
        discovered: List[str] = []
        for url in seed_urls:
            try:
                resp = requests.get(url, headers=HEADERS, timeout=10)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                discovered.extend(_discover_links(url, soup))
                time.sleep(0.5)
            except Exception as e:
                print(f"[Web Scraper] Could not discover links on {url}: {e}")
        all_urls = list(dict.fromkeys(all_urls + discovered))  # deduplicate, preserve order

    documents: List[Dict] = []

    for url in all_urls:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            page_text = _clean_text(soup)

            if not page_text.strip():
                continue

            current_hash = _text_hash(page_text)

            # Skip unchanged pages
            if hash_store.get(url) == current_hash:
                print(f"[Web Scraper] Skipping unchanged: {url}")
                continue

            page_title = soup.title.string.strip() if soup.title else url
            chunks = _chunk_text(page_text)

            for i, chunk in enumerate(chunks):
                documents.append({
                    "id": f"web_{_text_hash(url)}_chunk_{i}",
                    "text": chunk,
                    "source": url,
                    "source_type": "webpage",
                    "page_title": page_title,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                })

            updated_hashes[url] = current_hash
            print(f"[Web Scraper] {url} → {len(chunks)} chunks")
            time.sleep(0.5)  # be polite to the server

        except Exception as e:
            print(f"[Web Scraper] Error scraping {url}: {e}")

    _save_hash_store(updated_hashes)
    print(f"[Web Scraper] Done. {len(documents)} new/updated chunks ready.")
    return documents
