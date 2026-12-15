"""
main.py — Multi-agent RAG backend for Sniff & Tell
Deploy on Hugging Face Spaces (Docker)
Pipeline
────────
  1. Guard agent    — verifies query is dog-related & family-safe
  2. Vector store   — cosine search over gemini_embeddings.npy / gemini_docs.json
  3. Eval agent     — decides if VS can answer; if yes, cleans it
  4. Tavily search  — fallback when VS is insufficient
  5. Web agent      — cleans Tavily snippets into a final answer
Returns
────────
  { "response": "...", "source": "vector" | "tavily" | "blocked" }
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  SWITCHING LLM PROVIDERS
  ────────────────────────
  Only two things to change:
    1. Set LLM_BACKEND at the top of CONFIG to your desired provider:
         "cloudflare"  — Cloudflare Workers AI  (default, with Gemini fallback)
         "gemini"      — Google Gemini
         "openai"      — OpenAI-compatible endpoint
    2. Make sure the matching env vars are set (see each provider class).
  That's it. No other code changes required.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tavily import TavilyClient

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — the only section you should ever need to touch
# ═══════════════════════════════════════════════════════════════════════════════

# ── LLM provider ──────────────────────────────────────────────────────────────
LLM_BACKEND = "cloudflare"   # ← "cloudflare" | "gemini" | "openai"

# ── Cloudflare settings (used when LLM_BACKEND = "cloudflare") ────────────────
CF_MODEL     = "@cf/google/gemma-4-26b-a4b-it"
CF_TIMEOUT   = 25   # seconds per attempt — fail fast so retries/Gemini fallback finish in time
CF_RETRIES   = 2    # retry attempts on transient TLS / connection drops
# Required env vars:  CF_ACCOUNT_ID, CF_API_TOKEN

# ── Gemini settings (used as primary when LLM_BACKEND="gemini", or as fallback) ─
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.8-flash",
]
# Required env vars:  GEMINI_API_KEY

# ── OpenAI-compatible settings (used when LLM_BACKEND = "openai") ─────────────
OPENAI_MODEL    = "gpt-4o-mini"
OPENAI_BASE_URL = "https://api.openai.com/v1"
# Required env vars:  OPENAI_API_KEY

# ── Embedding (Gemini) ────────────────────────────────────────────────────────
GOOGLE_EMBED_MODEL = "gemini-embedding-001"
GOOGLE_EMBED_DIMS  = 512   # must match what was used when building the index

# ── Vector index files (must be present at runtime) ───────────────────────────
EMBEDDINGS_PATH = "gemini_embeddings.npy"   # (N, 512) float32
DOCS_PATH       = "gemini_docs.json"        # {"documents": [...], "metadatas": [...], "ids": [...]}

# ── Retrieval settings ────────────────────────────────────────────────────────
N_VECTOR_RESULTS = 3
N_TAVILY_RESULTS = 3
BREED_BOOST      = 0.15   # cosine-score bonus when query mentions a known breed
                           # set to 0.0 to disable

# ═══════════════════════════════════════════════════════════════════════════════
# LLM PROVIDER ABSTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

class LLMProvider(ABC):
    """Minimal interface every LLM backend must implement."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Send a plain-text prompt, return a plain-text response."""
        ...


# ── Cloudflare Workers AI ─────────────────────────────────────────────────────

class CloudflareLLMProvider(LLMProvider):
    """
    Uses Cloudflare Workers AI via the REST messages endpoint.
    Required env vars: CF_ACCOUNT_ID, CF_API_TOKEN
    """

    def __init__(self, model: str = CF_MODEL):
        account_id = os.environ["CF_ACCOUNT_ID"]
        api_token  = os.environ["CF_API_TOKEN"]
        self.model   = model
        self.url     = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{account_id}/ai/run/{model}"
        )
        self.headers = {"Authorization": f"Bearer {api_token}"}
        self.client  = httpx.Client(
            http2=False,
            timeout=CF_TIMEOUT,
            limits=httpx.Limits(max_keepalive_connections=0),
            transport=httpx.HTTPTransport(retries=1),
        )

    def generate(self, prompt: str) -> str:
        payload = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user",   "content": prompt},
            ]
        }

        last_exc: Exception | None = None
        for attempt in range(1, CF_RETRIES + 1):
            try:
                resp = self.client.post(
                    self.url,
                    headers=self.headers,
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                log.warning(f"[CF] Attempt {attempt}/{CF_RETRIES} connection error: {exc}")
                if attempt < CF_RETRIES:
                    time.sleep(0.5 * attempt)
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                log.warning(f"[CF] Attempt {attempt}/{CF_RETRIES} HTTP {exc.response.status_code}")
                if exc.response.status_code >= 500 and attempt < CF_RETRIES:
                    time.sleep(0.5 * attempt)
                else:
                    raise
        else:
            raise last_exc  # type: ignore[misc]

        # Cloudflare returns different shapes depending on the model family:
        #
        #   Older / text-generation models:
        #     {"result": {"response": "..."}, ...}
        #
        #   Newer chat / instruct models (Gemma 4, Llama 3.x, etc.):
        #     {"result": {"choices": [{"message": {"content": "..."}}]}, ...}
        result = data.get("result", {})

        if isinstance(result.get("response"), str):
            return result["response"].strip()

        choices = result.get("choices")
        if choices and isinstance(choices, list):
            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, str):
                return content.strip()

        log.error(f"[CF] Unexpected response shape: {data}")
        raise ValueError(
            f"Could not parse Cloudflare response. "
            f"'result' keys were: {list(result.keys())}"
        )


# ── Google Gemini ─────────────────────────────────────────────────────────────

class GeminiLLMProvider(LLMProvider):
    """
    Uses the Google Gemini SDK with automatic model fallback.
    Required env vars: GEMINI_API_KEY
    """

    def __init__(self, models: list[str] | None = None):
        from google import genai
        self.models = models or GEMINI_MODELS
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def generate(self, prompt: str) -> str:
        last_err: Exception | None = None
        for model_name in self.models:
            try:
                resp = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return resp.text.strip()
            except Exception as exc:
                log.warning(f"[Gemini] Model {model_name!r} failed: {exc}")
                last_err = exc
        raise RuntimeError(f"All Gemini models failed: {last_err}") from last_err


# ── OpenAI-compatible ─────────────────────────────────────────────────────────

class OpenAILLMProvider(LLMProvider):
    """
    Uses any OpenAI-compatible chat completions endpoint.
    Required env vars: OPENAI_API_KEY
    Override OPENAI_BASE_URL for other providers (Together, Groq, Mistral, etc.).
    """

    def __init__(self, model: str = OPENAI_MODEL, base_url: str = OPENAI_BASE_URL):
        from openai import OpenAI
        self.model  = model
        self.client = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=base_url,
        )

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()


# ── Fallback wrapper ──────────────────────────────────────────────────────────

class FallbackLLMProvider(LLMProvider):
    """Tries primary provider first; falls back to backup on any error."""

    def __init__(self, primary: LLMProvider, backup: LLMProvider):
        self.primary = primary
        self.backup  = backup

    def generate(self, prompt: str) -> str:
        try:
            return self.primary.generate(prompt)
        except Exception as exc:
            log.warning(f"[LLM] Primary provider failed ({exc}); falling back to backup…")
            return self.backup.generate(prompt)


# ── Factory ───────────────────────────────────────────────────────────────────

def build_llm_provider() -> LLMProvider:
    if LLM_BACKEND == "cloudflare":
        cf = CloudflareLLMProvider()
        if os.environ.get("GEMINI_API_KEY"):
            return FallbackLLMProvider(primary=cf, backup=GeminiLLMProvider())
        return cf
    if LLM_BACKEND == "gemini":
        return GeminiLLMProvider()
    if LLM_BACKEND == "openai":
        return OpenAILLMProvider()
    raise ValueError(
        f"Unknown LLM_BACKEND: {LLM_BACKEND!r}. "
        f"Choose 'cloudflare', 'gemini', or 'openai'."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# STARTUP — load heavy objects once
# ═══════════════════════════════════════════════════════════════════════════════

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("sniff_tell")

# Global singletons populated in lifespan()
_llm:              LLMProvider | None = None
_tavily:           TavilyClient | None = None
_embeddings_norm:  np.ndarray | None = None   # (N, 512) pre-normalised
_documents:        list[str] = []
_metadatas:        list[dict] = []
_ids:              list = []
_breed_per_doc:    list[str | None] = []
_known_breeds:     list[str] = []             # sorted longest-first for matching


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _llm, _tavily
    global _embeddings_norm, _documents, _metadatas, _ids
    global _breed_per_doc, _known_breeds

    log.info(f"CWD: {os.getcwd()} | files: {os.listdir('.')}")

    log.info(f"Initialising LLM provider: {LLM_BACKEND!r}…")
    _llm = build_llm_provider()
    log.info("  LLM provider ready ✓")

    # ── Load numpy vector index ────────────────────────────────────────────────
    log.info(f"Loading vector index from {EMBEDDINGS_PATH!r} + {DOCS_PATH!r}…")
    embeddings = np.load(EMBEDDINGS_PATH)          # (N, 512) float32
    with open(DOCS_PATH) as f:
        db = json.load(f)

    _documents = db["documents"]
    _metadatas = db.get("metadatas", [{}] * len(_documents))
    _ids       = db.get("ids", list(range(len(_documents))))

    # Pre-normalise once so cosine similarity is a cheap dot product at query time
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    _embeddings_norm = embeddings / np.where(norms == 0, 1, norms)

    # Build breed lookup (longest-first so "golden retriever" matches before "retriever")
    _breed_per_doc = [
        m.get("breed", "").strip().lower() if isinstance(m, dict) else None
        for m in _metadatas
    ]
    _known_breeds = sorted(
        {b for b in _breed_per_doc if b},
        key=len,
        reverse=True,
    )
    log.info(
        f"  Vector index ready — {len(_documents)} documents, "
        f"{len(_known_breeds)} breeds ✓"
    )

    # ── Tavily ─────────────────────────────────────────────────────────────────
    log.info("Initialising Tavily client…")
    _tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

    log.info("All services ready ✓")
    yield
    log.info("Shutting down.")


app = FastAPI(title="Sniff & Tell RAG", lifespan=lifespan, redirect_slashes=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════════
# REQUEST / RESPONSE MODELS
# ═══════════════════════════════════════════════════════════════════════════════

class AskRequest(BaseModel):
    dog_breed: str
    question:  str

class AskResponse(BaseModel):
    response: str
    source:   str   # "vector" | "tavily" | "blocked"

# ═══════════════════════════════════════════════════════════════════════════════
# EMBEDDING  (Gemini only)
# ═══════════════════════════════════════════════════════════════════════════════

def get_query_embedding(text: str) -> np.ndarray:
    """
    Embed a query string with Gemini and return a normalised (GOOGLE_EMBED_DIMS,)
    float32 numpy vector ready for a dot-product cosine search.
    Always uses GEMINI_API_KEY regardless of LLM_BACKEND.
    """
    from google import genai
    from google.genai import types

    # Reuse the Gemini client when available; otherwise create a lightweight one.
    if isinstance(_llm, GeminiLLMProvider):
        client = _llm.client
    elif isinstance(_llm, FallbackLLMProvider) and isinstance(_llm.backup, GeminiLLMProvider):
        client = _llm.backup.client
    else:
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    resp = client.models.embed_content(
        model=GOOGLE_EMBED_MODEL,
        contents=[text],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=GOOGLE_EMBED_DIMS,
        ),
    )
    vec  = np.array(resp.embeddings[0].values, dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


# ═══════════════════════════════════════════════════════════════════════════════
# VECTOR SEARCH  (numpy cosine + optional breed boost)
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_breed(query: str) -> str | None:
    """Return the first known breed found in the query, or None."""
    q = query.lower()
    for breed in _known_breeds:
        if breed in q:
            return breed
    return None


def vector_search(query: str, n: int = N_VECTOR_RESULTS) -> list[str]:
    """
    Return the top-n document strings most similar to the query.
    Applies a breed boost when the query mentions a known breed.
    """
    q_vec  = get_query_embedding(query)          # (512,)
    scores = _embeddings_norm @ q_vec            # (N,) cosine similarities

    if BREED_BOOST > 0:
        matched = _detect_breed(query)
        if matched:
            log.info(f"[VS] Breed detected: {matched!r} — applying +{BREED_BOOST} boost")
            for i, b in enumerate(_breed_per_doc):
                if b == matched:
                    scores[i] += BREED_BOOST

    top_idx = np.argpartition(scores, -n)[-n:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    results = [_documents[i] for i in top_idx]
    log.info(f"[VS] Retrieved {len(results)} documents (top score: {scores[top_idx[0]]:.4f})")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# AGENTS  (all call _llm.generate() — provider-agnostic)
# ═══════════════════════════════════════════════════════════════════════════════

def agent_guard(breed: str, question: str) -> bool:
    """Returns True only when the query is dog-related AND family-appropriate."""
    prompt = f"""You are a content moderator for a family-friendly dog information app.
A user is asking about the dog breed "{breed}" and their question is:
"{question}"
Answer with exactly ONE word:
  YES — if the question is relevant to dogs or pets and is completely family-appropriate.
  NO  — if the question is off-topic, harmful, adult, or inappropriate in any way."""

    answer = _llm.generate(prompt).upper()
    log.info(f"[Guard] breed={breed!r} → {answer!r}")
    return answer.startswith("YES")


def agent_eval_and_answer(breed: str, question: str, context_docs: list[str]) -> str | None:
    """Returns a clean answer from vector-store context, or None if insufficient."""
    context = "\n\n---\n\n".join(context_docs)
    prompt = f"""You are a friendly dog expert working inside a dog breed app.
The user wants to know about the breed "{breed}" and asked:
"{question}"
Below are raw excerpts retrieved from a dog knowledge base:
════════════════════════════════════
{context}
════════════════════════════════════
Your task:
  • If the excerpts contain enough information to answer the question,
    write a clear, warm, helpful answer in 2–4 sentences. Start directly
    with the answer — no preamble.
  • If the excerpts do NOT contain enough information, reply with exactly
    the single word: INSUFFICIENT"""

    answer = _llm.generate(prompt)
    if answer.upper().strip() == "INSUFFICIENT":
        log.info("[Eval] Vector store insufficient — falling back to Tavily")
        return None
    log.info("[Eval] Vector store answered the question ✓")
    return answer


def agent_clean_tavily(breed: str, question: str, tavily_results: list[dict]) -> str:
    """Turns raw Tavily snippets into a friendly user-facing answer."""
    snippets = "\n\n".join(
        f"[{i+1}] {r.get('content', '').strip()[:500]}"
        for i, r in enumerate(tavily_results[:N_TAVILY_RESULTS])
    )
    prompt = f"""You are a friendly dog expert.
The user asked about the breed "{breed}":
"{question}"
Here are web search results:
════════════════════════════════════
{snippets}
════════════════════════════════════
Write a clear, warm, helpful answer in 2–4 sentences based on the above.
Start directly with the answer — no preamble."""

    log.info("[Web agent] Cleaning Tavily results ✓")
    return _llm.generate(prompt)

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/ask", response_model=AskResponse)
@app.post("/ask/", response_model=AskResponse)
async def ask(req: AskRequest):
    breed    = req.dog_breed.strip()
    question = req.question.strip()

    if not breed or not question:
        raise HTTPException(status_code=422, detail="breed and question are required")

    # ── Step 1: Guard ──────────────────────────────────────────────────────────
    if not agent_guard(breed, question):
        return AskResponse(
            response="I can only help with family-friendly dog questions! 🐾",
            source="blocked",
        )

    # ── Step 2: Vector store retrieval ─────────────────────────────────────────
    docs = vector_search(f"{breed} {question}", n=N_VECTOR_RESULTS)

    # ── Step 3: Can the vector store answer? ───────────────────────────────────
    if docs:
        answer = agent_eval_and_answer(breed, question, docs)
        if answer:
            return AskResponse(response=answer, source="vector")

    # ── Step 4: Tavily fallback ────────────────────────────────────────────────
    search_query = f"{breed} dog breed {question}"
    log.info(f"[Tavily] Searching: {search_query!r}")
    tavily_resp  = _tavily.search(query=search_query, max_results=N_TAVILY_RESULTS)
    results      = tavily_resp.get("results", [])

    if not results:
        return AskResponse(
            response="Sorry, I couldn't find enough information on that topic right now. "
                     "Try rephrasing your question!",
            source="tavily",
        )

    return AskResponse(
        response=agent_clean_tavily(breed, question, results),
        source="tavily",
    )


# ── Health check ───────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":      "ok",
        "llm_backend": LLM_BACKEND,
        "vector_docs": len(_documents),
        "embed_model": GOOGLE_EMBED_MODEL,
    }
