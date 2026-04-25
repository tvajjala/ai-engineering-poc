"""
utils/llm_client.py
───────────────────
Centralised LLM client factory — the single source of truth for provider config.

DESIGN PATTERN: Adapter / Factory
  All modules call get_langchain_llm() instead of instantiating provider SDKs
  directly.  Swap providers by editing ONE env var, not every file.

COST INSIGHT:
  @lru_cache on the factory means the same ChatModel object is reused across
  calls in a process — avoiding repeated TCP connection setup (~10-50ms saved
  per call at scale).
"""

import os
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


# ─────────────────────────────────────────────────────────────────────────────
# Token Usage Tracker
# ─────────────────────────────────────────────────────────────────────────────
class TokenTracker:
    """
    Accumulates token usage across all LLM calls in a session.
    Import `token_tracker` anywhere to see running totals.

    WHY THIS MATTERS:
      Before optimising, you need to MEASURE.  This tracker lets you
      compare "naive prompt" vs "optimised prompt" side-by-side with real numbers.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.input_tokens  = 0
        self.output_tokens = 0
        self.calls         = 0

    def add(self, input_t: int, output_t: int):
        self.input_tokens  += input_t
        self.output_tokens += output_t
        self.calls         += 1

    def summary(self) -> str:
        # Approximate cost: Claude Haiku pricing $0.25/$1.25 per M tokens
        in_cost  = self.input_tokens  / 1_000_000 * 0.25
        out_cost = self.output_tokens / 1_000_000 * 1.25
        return (
            f"API calls: {self.calls} | "
            f"Input: {self.input_tokens:,} tokens (${in_cost:.5f}) | "
            f"Output: {self.output_tokens:,} tokens (${out_cost:.5f}) | "
            f"Session total: ${in_cost + out_cost:.5f}"
        )


# Singleton — import this in any module to see cumulative session cost
token_tracker = TokenTracker()


# ─────────────────────────────────────────────────────────────────────────────
# LLM Factory
# ─────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=8)
def get_langchain_llm(provider: str = "anthropic", smart: bool = False):
    """
    Returns a LangChain BaseChatModel — works identically regardless of provider.

    Args:
        provider: "anthropic" | "openai" | "ollama"
        smart:    True → use the more capable (costlier) model variant

    Examples:
        llm = get_langchain_llm()                    # Anthropic Haiku (fast + cheap)
        llm = get_langchain_llm(smart=True)          # Anthropic Sonnet (smarter)
        llm = get_langchain_llm("openai")            # GPT-4o-mini
        llm = get_langchain_llm("ollama")            # qwen2.5-coder:7b (free, local)
    """
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        model = (
            os.getenv("ANTHROPIC_SMART_MODEL", "claude-sonnet-4-20250514")
            if smart else
            os.getenv("ANTHROPIC_MODEL", "claude-haiku-3-5-20251001")
        )
        return ChatAnthropic(
            model=model,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            max_tokens=2048,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )

    elif provider == "ollama":
        # No API key — runs locally. Great for dev/prototyping without cost.
        # Matches the qwen2.5-coder:7b setup you already have with Cline.
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    raise ValueError(f"Unknown provider: {provider!r}. Use: anthropic | openai | ollama")


# ─────────────────────────────────────────────────────────────────────────────
# Embedding Factory
# ─────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=4)
def get_embeddings(provider: str = "local"):
    """
    Returns a LangChain Embeddings object.

    ┌─────────────────┬────────────┬───────────┬──────────────────────────┐
    │ provider        │ dimensions │ cost      │ use case                 │
    ├─────────────────┼────────────┼───────────┼──────────────────────────┤
    │ local           │ 384        │ FREE      │ dev / prototyping        │
    │ openai          │ 1536       │ $0.02/1M  │ production quality       │
    │ ollama          │ varies     │ FREE      │ local air-gapped env     │
    └─────────────────┴────────────┴───────────┴──────────────────────────┘

    CONCEPT — HOW EMBEDDINGS WORK:
      1. A transformer encoder reads your text
      2. It outputs a dense float vector (e.g. [0.12, -0.34, 0.89, ...])
      3. Semantically similar texts produce similar vectors
      4. "Similarity" = cosine distance between vectors in N-dimensional space
      5. Vector DBs store these vectors and find nearest neighbours in <10ms
         even for millions of documents using HNSW / IVF index structures
    """
    if provider == "local":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        # all-MiniLM-L6-v2: 384-dim, ~80MB download, fast on CPU
        # Good enough for most RAG use cases in dev
        return HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    elif provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        )

    elif provider == "ollama":
        from langchain_community.embeddings import OllamaEmbeddings
        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    raise ValueError(f"Unknown embedding provider: {provider!r}")
