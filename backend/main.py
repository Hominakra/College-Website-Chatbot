"""
main.py
FastAPI application — exposes:
  POST /chat        → answer a user question using RAG + Claude
  POST /ingest      → manually trigger re-ingestion (admin use)
  GET  /stats       → vector store statistics
  GET  /health      → health check
"""

import os
from contextlib import asynccontextmanager

#import anthropic
#import google.generativeai as genai
#from google import genai
from groq import Groq
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from backend.ingestion.vector_store import VectorStore
from backend.scheduler.scheduler import start_scheduler

# ── Globals ───────────────────────────────────────────────────────────────────
vector_store: VectorStore = None
scheduler = None
#anthropic_client: anthropic.Anthropic = None
#model = None
client = None

SYSTEM_PROMPT = """You are a helpful assistant for a college website. 
Your job is to answer questions from students, parents, and visitors 
using only the information provided in the context below.

Rules:
- Only answer using the provided context. Do not use outside knowledge.
- If the context doesn't contain enough information, say so honestly and 
  suggest the user contact the college directly.
- Keep answers clear, friendly, and concise.
- If relevant, mention which document or page the information comes from.
- Do not make up fees, dates, or requirements.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vector_store, scheduler, client

    """Initialize resources on startup, clean up on shutdown."""
    #global vector_store, scheduler, anthropic_client

    print("[Startup] Initializing vector store...")
    vector_store = VectorStore()

    print("[Startup] Starting nightly scheduler...")
    scheduler = start_scheduler()

    #print("[Startup] Initializing Anthropic client...")
    #anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    print("[Startup] Initializing Gemini client...")
    #client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    #genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    #model = genai.GenerativeModel("gemini-1.5-flash")
    #model="gemini-1.5-flash-001"
    #model = genai.GenerativeModel("gemini-1.5-flash-latest")

    print("[Startup] ✅ Server ready.")
    yield

    # Shutdown
    if scheduler:
        scheduler.shutdown()
    print("[Shutdown] Server stopped.")


app = FastAPI(
    title="College Chatbot API",
    description="RAG-powered chatbot for college websites",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
allowed_origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    conversation_history: list = []  # list of {"role": "user"|"assistant", "content": str}


class ChatResponse(BaseModel):
    answer: str
    sources: list
    chunks_used: int


class IngestRequest(BaseModel):
    force: bool = False


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    return vector_store.get_stats()


@app.post("/ingest")
def ingest(req: IngestRequest):
    """
    Manually trigger re-ingestion.
    Pass force=true to bypass hash checks and re-index everything.
    """
    from backend.ingestion.pipeline import run_ingestion
    try:
        run_ingestion(force=req.force)
        return {"status": "ok", "stats": vector_store.get_stats()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Answer a user question using RAG + Claude.

    Flow:
      1. Retrieve top-5 relevant chunks from ChromaDB
      2. Build a context-stuffed prompt
      3. Call Claude claude-sonnet-4-20250514
      4. Return answer + source citations
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # 1. Retrieve relevant context
    hits = vector_store.query(req.question, n_results=5)

    if not hits:
        return ChatResponse(
            answer=(
                "I don't have enough information to answer that question yet. "
                "Please contact the college directly for assistance."
            ),
            sources=[],
            chunks_used=0,
        )

    # 2. Build context block
    context_parts = []
    for i, hit in enumerate(hits, 1):
        source_label = hit.get("page_title") or hit.get("source", "Unknown")
        context_parts.append(f"[{i}] Source: {source_label}\n{hit['text']}")
    context_block = "\n\n---\n\n".join(context_parts)

    # 3. Build messages (supports multi-turn conversation)
    messages = list(req.conversation_history)
    messages.append({
        "role": "user",
        "content": (
            f"Context from college documents:\n\n{context_block}\n\n"
            f"---\n\nQuestion: {req.question}"
        ),
    })

    # 4. Call Claude
    try:
        # Remove the entire Gemini prompt/response block, replace with:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": (
                    f"Context from college documents:\n\n{context_block}\n\n"
                    f"---\n\nQuestion: {req.question}"
                )},
            ],
            max_tokens=1024,
        )
        answer = response.choices[0].message.content


        #response = anthropic_client.messages.create(
        #    model="claude-sonnet-4-20250514",
        #    max_tokens=1024,
        #    system=SYSTEM_PROMPT,
        #    messages=messages,
        #)
        #answer = response.content[0].text

        # prompt = f"""
        # {SYSTEM_PROMPT}

        # Context from college documents:
        # {context_block}

        # ---

        # Question: {req.question}
        # """
        
        # response = client.models.generate_content(
        #     model="gemini-2.0-flash",
        #     contents=prompt,
        #     #contents=[{"role": "user", "parts": [prompt]}],
        # )
        # try:
        #     answer = response.text
        # except:
        #     answer = response.candidates[0].content.parts[0].text


        #response = model.generate_content(prompt)
        #answer = response.text
    #except anthropic.APIError as e:
    except Exception as e:
        #raise HTTPException(status_code=502, detail=f"Claude API error: {e}")
        raise HTTPException(status_code=502, detail=f"LLM error: {e}")

    # 5. Build source citations (deduplicate by source URL/filename)
    seen = set()
    sources = []
    for hit in hits:
        src = hit["source"]
        if src not in seen:
            seen.add(src)
            sources.append({
                "source": src,
                "type": hit["source_type"],
                "title": hit.get("page_title", ""),
            })

    return ChatResponse(answer=answer, sources=sources, chunks_used=len(hits))
