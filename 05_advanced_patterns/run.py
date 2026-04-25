"""
MODULE 05 — Advanced Patterns: Cost Optimisation, Caching & Streaming
═══════════════════════════════════════════════════════════════════════════════

CONCEPTS COVERED:
  05a  Token counting — measure before you optimise
  05b  Prompt caching — reuse prefix tokens (50–90% savings)
  05c  Semantic caching — cache by meaning, not exact string
  05d  LLM routing — cheap model for simple, expensive for hard
  05e  Streaming — fail fast, better UX
  05f  Batching — parallelise multiple calls efficiently
  05g  Cost comparison table — all strategies in one view

REFERENCES:
  📖 O'Reilly: "AI Engineering" — Chip Huyen (ch. 9 Inference Optimisation)
       https://learning.oreilly.com/library/view/ai-engineering/9781098166298/
  📖 O'Reilly: "Developing Apps with GPT-4 and ChatGPT" — Caelen & Boney (ch. 5)
       https://learning.oreilly.com/library/view/developing-apps-with/9781098152475/
  🎬 YouTube: "Reduce LLM API Costs" — LlamaIndex
       https://youtu.be/8OI0P9y8oY8
  📖 Anthropic prompt caching guide:
       https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
  📖 LangChain caching docs:
       https://python.langchain.com/docs/modules/model_io/llms/llm_caching

THE COST PROBLEM IN PRODUCTION:
  A naive RAG implementation might use 2,000 input tokens per query.
  At 10,000 queries/day × $0.25/M tokens = $5/day = $1,825/year.
  The patterns in this module can reduce that to <$200/year.
═══════════════════════════════════════════════════════════════════════════════
"""

import sys, os, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.prompts        import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables      import RunnableLambda
import tiktoken

from utils.llm_client import get_langchain_llm
from utils.console    import section, concept, prompt_display, response_display, cost_table, console


# ─────────────────────────────────────────────────────────────────────────────
# 05a — Token Counting
# ─────────────────────────────────────────────────────────────────────────────
def demo_token_counting():
    section("05a — Token Counting", "Measure before you optimise.")
    concept("Token Counting", (
        "LLMs charge by tokens, not characters or words.\n"
        "  ~1 token  ≈  4 characters  ≈  0.75 words  (English)\n"
        "  Code and JSON are token-dense — they use more tokens per character.\n\n"
        "TOOLS:\n"
        "  tiktoken (OpenAI)  — cl100k_base encoding, also accurate for Claude\n"
        "  anthropic SDK      — count_tokens() for exact Anthropic counts\n\n"
        "MEASUREMENT CHECKLIST before shipping a prompt:\n"
        "  1. Count tokens for the LONGEST expected system prompt\n"
        "  2. Count tokens for the LONGEST expected context (RAG chunks)\n"
        "  3. Estimate average output tokens from a sample of 20+ queries\n"
        "  4. Multiply by expected daily query volume → monthly cost estimate\n\n"
        "BIGGEST TOKEN WASTES (in order):\n"
        "  1. Redundant context — re-sending static docs on every call\n"
        "  2. Verbose system prompts — 500 words of instructions = 650 tokens\n"
        "  3. Long output when short is fine — 'Answer in 1 sentence.' saves 70%"
    ))

    enc = tiktoken.get_encoding("cl100k_base")

    samples = {
        "Short question":          "What is a fault domain?",
        "Detailed system prompt":  "You are an expert OCI support engineer with 10 years of experience. You are helpful, accurate, and concise. You always cite your sources. You never make up information. If you don't know something, you say so clearly. You prefer bullet points for lists and code blocks for commands.",
        "RAG context (3 chunks)":  "Fault domains provide hardware isolation.\n\nInstance pools use configurations as templates.\n\nLive migration moves instances with zero downtime.",
        "Typical RAG prompt":      "Answer using only the provided context. Context: [3 paragraphs of OCI docs ~300 tokens]. Question: How does autoscaling work?",
        "JSON output (verbose)":   json.dumps({"event_type": "REBOOT_MIGRATION", "impact": "Instance unavailable for 5-15 minutes during migration to new hardware", "recommended_action": "Schedule the migration during a maintenance window or defer if business-critical", "urgency": "medium", "max_downtime_minutes": 15}, indent=2),
    }

    from rich.table import Table
    from rich import box
    t = Table(title="Token Count Analysis", box=box.ROUNDED)
    t.add_column("Sample", style="cyan", min_width=30)
    t.add_column("Chars", justify="right")
    t.add_column("Tokens", justify="right", style="yellow")
    t.add_column("Est. Cost @$0.25/M", justify="right", style="green")

    for name, text in samples.items():
        toks = len(enc.encode(text))
        cost = toks / 1_000_000 * 0.25
        t.add_row(name, str(len(text)), str(toks), f"${cost:.6f}")

    console.print(t)
    console.print("\n[dim]💡 The detailed system prompt alone = 64+ tokens on EVERY call. "
                  "Trim it and save money at scale.[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 05b — Prompt Caching
# ─────────────────────────────────────────────────────────────────────────────
def demo_prompt_caching():
    section("05b — Prompt Caching", "Reuse static prefix tokens — 50-90% savings on repeated context.")
    concept("Prompt Caching (Anthropic)", (
        "Anthropic's prompt caching lets you mark part of your prompt as cacheable.\n"
        "Subsequent calls reusing that prefix pay ~10% of normal input token cost.\n\n"
        "HOW IT WORKS:\n"
        "  1. First call: Claude processes and CACHES the prefix (costs 1.25× normal)\n"
        "  2. Subsequent calls within 5 min: prefix is served from cache (costs 0.1×)\n"
        "  3. Cache TTL: 5 minutes (reset on each cache hit)\n\n"
        "WHAT TO CACHE:\n"
        "  ✅ Static system prompts (instructions, persona)\n"
        "  ✅ Long RAG context that doesn't change between queries\n"
        "  ✅ Few-shot examples\n"
        "  ❌ The user's actual question (changes every call)\n\n"
        "SAVINGS EXAMPLE:\n"
        "  System prompt = 1,000 tokens.  100 users query per minute.\n"
        "  Without cache: 1,000 × 100 × $0.25/M = $0.025/min = $1,080/month\n"
        "  With cache:    1,000 × 100 × $0.025/M = $0.0025/min = $108/month\n"
        "  Savings: ~$972/month on system prompt tokens alone.\n\n"
        "📖 Anthropic docs: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching"
    ))

    # Show how to structure a cacheable prompt
    code_example = '''
# Anthropic SDK — direct prompt caching example
import anthropic

client = anthropic.Anthropic()

# Build the message with cache_control on the static prefix
messages = client.messages.create(
    model="claude-haiku-3-5-20251001",
    max_tokens=1024,
    system=[
        {
            "type": "text",
            "text": """You are an OCI expert. Here is the full OCI Networking Guide:
            [... 10,000 tokens of documentation ...]
            Always cite the section you reference.""",
            "cache_control": {"type": "ephemeral"}  # ← THIS IS THE KEY
        }
    ],
    messages=[
        {"role": "user", "content": "What is an LPG?"}  # ← Only this changes per call
    ]
)

# usage.cache_creation_input_tokens — tokens cached on this call
# usage.cache_read_input_tokens    — tokens read FROM cache (charged at 10%)
print(messages.usage)
'''

    from utils.console import code_block
    code_block(code_example, "python", "Anthropic prompt caching pattern:")

    cost_table([
        {"strategy": "No caching (10k token context, 1000 calls)",
         "tokens": 10_000_000, "cost_usd": 2.50, "savings": "baseline"},
        {"strategy": "With prompt caching (10k token context, 1000 calls)",
         "tokens": 1_010_000, "cost_usd": 0.1275, "savings": "~95%"},
    ])


# ─────────────────────────────────────────────────────────────────────────────
# 05c — Semantic Caching
# ─────────────────────────────────────────────────────────────────────────────
def demo_semantic_caching(embeddings=None):
    section("05c — Semantic Caching", "Cache responses by meaning, not exact string.")
    concept("Semantic Cache", (
        "Exact-match cache: 'What is a fault domain?' and 'Define fault domain'\n"
        "produce different cache keys — cache miss even though they're the same question.\n\n"
        "Semantic cache: embed the query → find the nearest cached query vector.\n"
        "If similarity > threshold (e.g. 0.95), return the cached response.\n\n"
        "IMPLEMENTATION:\n"
        "  1. Embed the incoming query\n"
        "  2. Search the cache vector DB for nearest query\n"
        "  3. If cosine_similarity ≥ 0.92: return cached answer\n"
        "  4. Else: call LLM, store (query_vector, answer) in cache\n\n"
        "TRADEOFF:\n"
        "  ✅ Catches paraphrase hits exact cache misses\n"
        "  ⚠️  Wrong threshold → wrong answers returned (0.92 is conservative; tune it)\n"
        "  ⚠️  Adds ~1-5ms latency for the cache lookup (cheap vs LLM call)\n\n"
        "PRODUCTION OPTIONS:\n"
        "  • LangChain + Redis (langchain-community SemanticCache)\n"
        "  • GPTCache library — drop-in semantic cache for OpenAI/Anthropic\n"
        "  • Build your own with FAISS + any key-value store"
    ))

    # Demonstrate the concept with a simple in-memory implementation
    class SimpleSemanticCache:
        def __init__(self, similarity_threshold: float = 0.92):
            self.threshold = similarity_threshold
            self.cache: list[dict] = []  # [{query, vector, response}]

        def get(self, query: str, query_vector: list) -> str | None:
            best_sim, best_resp = 0.0, None
            import numpy as np
            qv = np.array(query_vector)
            for entry in self.cache:
                cv = np.array(entry["vector"])
                sim = float(np.dot(qv, cv) / (np.linalg.norm(qv) * np.linalg.norm(cv)))
                if sim > best_sim:
                    best_sim, best_resp = sim, entry["response"]
            if best_sim >= self.threshold:
                return best_resp
            return None

        def set(self, query: str, query_vector: list, response: str):
            self.cache.append({"query": query, "vector": query_vector, "response": response})

    # Demonstrate with sample queries
    similar_query_pairs = [
        ("What is an OCI Fault Domain?", "Define fault domain in OCI"),
        ("How does live migration work?", "Explain live migration in Oracle Cloud"),
        ("What's the difference between NSG and Security List?", "Compare NSG vs Security List OCI"),
    ]

    console.print("[cyan]Semantic cache demonstration:[/cyan]")
    console.print("[dim](Using embedding similarity — no actual LLM calls in this demo)[/dim]\n")

    if embeddings:
        cache = SimpleSemanticCache(similarity_threshold=0.85)
        for original, paraphrase in similar_query_pairs:
            orig_vec  = embeddings.embed_query(original)
            para_vec  = embeddings.embed_query(paraphrase)

            # "Store" original
            cache.set(original, orig_vec, f"[Cached answer for: {original}]")

            # Check if paraphrase hits cache
            hit = cache.get(paraphrase, para_vec)
            status = "[green]✅ CACHE HIT[/green]" if hit else "[red]❌ CACHE MISS[/red]"
            console.print(f"  Original:   {original}")
            console.print(f"  Paraphrase: {paraphrase}")
            console.print(f"  Result: {status}\n")
    else:
        console.print("[dim]Run with embeddings=get_embeddings('local') to see similarity scores[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 05d — LLM Routing
# ─────────────────────────────────────────────────────────────────────────────
def demo_llm_routing():
    section("05d — LLM Routing", "Cheap model for simple, expensive model for complex.")
    concept("LLM Routing", (
        "Not all queries need your smartest model.\n\n"
        "ROUTING STRATEGIES:\n"
        "  1. Rule-based:   if len(query) < 50: use haiku else use sonnet\n"
        "  2. Classifier:   train a small model to predict 'hard' vs 'easy'\n"
        "  3. LLM-as-router: ask haiku to classify the query complexity (1-10)\n"
        "  4. Try-fallback:  try haiku first; if confidence low, retry with sonnet\n\n"
        "EXAMPLE ROUTING TABLE:\n"
        "  Simple lookup / FAQ            → Haiku    ($0.25/M input)\n"
        "  RAG question-answering         → Haiku    ($0.25/M input)\n"
        "  Code generation / debugging    → Sonnet   ($3.00/M input)\n"
        "  Multi-step reasoning           → Sonnet   ($3.00/M input)\n"
        "  Complex analysis / synthesis   → Opus     ($15.00/M input)\n\n"
        "REALISTIC DISTRIBUTION (typical SaaS):\n"
        "  70% simple queries → Haiku\n"
        "  25% medium queries → Sonnet\n"
        "  5%  complex queries → Opus\n"
        "  vs naively routing everything to Sonnet: saves ~65% on LLM spend"
    ))

    haiku  = get_langchain_llm("anthropic", smart=False)

    router_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Classify the complexity of this query for an OCI support chatbot.\n"
            "Output ONLY a JSON object: {\"complexity\": <1-10>, \"reason\": \"<one sentence>\"}\n"
            "1-3 = simple lookup, 4-6 = moderate reasoning, 7-10 = complex multi-step analysis"
        )),
        ("human", "{query}"),
    ])

    from langchain_core.output_parsers import JsonOutputParser
    router_chain = router_prompt | haiku | JsonOutputParser()

    test_queries = [
        "What is a fault domain?",
        "How do I configure autoscaling for an instance pool?",
        "Design a highly available 3-tier architecture in OCI with cross-region failover, cost optimisation, and compliance with GDPR data residency requirements.",
    ]

    console.print("[cyan]Query complexity routing:[/cyan]\n")
    for query in test_queries:
        try:
            result  = router_chain.invoke({"query": query})
            score   = result.get("complexity", 5)
            model   = "claude-haiku" if score <= 4 else ("claude-sonnet" if score <= 7 else "claude-opus")
            console.print(f"Query: [yellow]{query[:60]}...[/yellow]" if len(query) > 60 else f"Query: [yellow]{query}[/yellow]")
            console.print(f"  Complexity: {score}/10 → Route to: [green]{model}[/green]")
            console.print(f"  Reason: {result.get('reason','')}\n")
        except Exception as e:
            console.print(f"  [dim]Routing demo error: {e}[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 05e — Streaming
# ─────────────────────────────────────────────────────────────────────────────
def demo_streaming(llm):
    section("05e — Streaming", "First token fast, detect bad outputs early.")
    concept("Streaming", (
        "By default, invoke() waits for the FULL response before returning.\n"
        "With streaming, you receive tokens as they are generated.\n\n"
        "BENEFITS:\n"
        "  1. Better UX    — user sees output immediately (no loading spinner)\n"
        "  2. Fail fast    — detect irrelevant or harmful outputs after first sentence,\n"
        "                    cancel the request, saving the cost of the remaining tokens\n"
        "  3. Timeout control — set a per-token timeout, not just per-request\n\n"
        "LCEL STREAMING:\n"
        "  for chunk in chain.stream(input):\n"
        "      print(chunk, end='', flush=True)\n\n"
        "ASYNC STREAMING (for FastAPI / web servers):\n"
        "  async for chunk in chain.astream(input):\n"
        "      yield chunk"
    ))

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an OCI expert. Give a structured answer with bullet points."),
        ("human",  "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    question = "List the 5 most important things a new OCI engineer should understand about networking."
    prompt_display(question)

    console.print("[cyan]Streaming response (tokens arriving in real-time):[/cyan]")
    console.print("─" * 60)

    full_response = ""
    t0 = time.time()
    for chunk in chain.stream({"question": question}):
        print(chunk, end="", flush=True)
        full_response += chunk

    elapsed = time.time() - t0
    print()  # newline after streaming
    console.print("─" * 60)
    console.print(f"\n[dim]Streamed {len(full_response)} chars in {elapsed:.2f}s[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 05f — Cost Summary
# ─────────────────────────────────────────────────────────────────────────────
def demo_cost_summary():
    section("05f — Cost Optimisation Summary", "All strategies and their realistic impact.")

    concept("Cost Reduction Playbook", (
        "Apply these IN ORDER — earlier items have higher ROI for less effort:\n\n"
        "1. MEASURE FIRST    — Count tokens on real prompts before optimising\n"
        "2. TRIM PROMPTS     — Remove padding, be specific about output length\n"
        "3. RAG RETRIEVAL    — Never send entire knowledge base; retrieve top-3\n"
        "4. PROMPT CACHING   — Cache static system prompts and long context\n"
        "5. LLM ROUTING      — Cheap model for 70% of queries\n"
        "6. SEMANTIC CACHING — Cache by meaning for repeat-heavy workloads\n"
        "7. BATCHING         — Group non-real-time calls (e.g. nightly summaries)\n"
        "8. STREAMING        — Cancel early on bad outputs\n\n"
        "STACK THESE: a production system applying all 8 strategies can reduce\n"
        "raw API spend by 80–95% vs a naive first implementation."
    ))

    # Realistic scenario: 1,000 queries/day, naive vs optimised
    cost_table([
        {
            "strategy":  "Naive (GPT-4 / Sonnet for all, full context, no cache)",
            "tokens":    3_000_000,   # 3k tokens avg × 1k queries
            "cost_usd":  9.00,        # $3/M × 3M
            "savings":   "baseline",
        },
        {
            "strategy":  "+ Trim prompts (reduce avg context by 40%)",
            "tokens":    1_800_000,
            "cost_usd":  5.40,
            "savings":   "40%",
        },
        {
            "strategy":  "+ LLM routing (70% Haiku, 25% Sonnet, 5% Opus)",
            "tokens":    1_800_000,
            "cost_usd":  1.53,
            "savings":   "83%",
        },
        {
            "strategy":  "+ Prompt caching on system prompt (900 tokens)",
            "tokens":    1_800_000,
            "cost_usd":  0.99,
            "savings":   "89%",
        },
        {
            "strategy":  "+ Semantic cache (30% hit rate)",
            "tokens":    1_260_000,
            "cost_usd":  0.69,
            "savings":   "92%",
        },
    ])

    console.print("[bold yellow]💡 Key insight:[/bold yellow] The biggest wins come from routing and caching,")
    console.print("   not from switching providers or reducing quality.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    console.print("\n[bold magenta]══════════════════════════════════════════════[/bold magenta]")
    console.print("[bold magenta]  MODULE 05 — Advanced Patterns               [/bold magenta]")
    console.print("[bold magenta]══════════════════════════════════════════════[/bold magenta]\n")

    llm = get_langchain_llm()

    demo_token_counting()
    demo_prompt_caching()
    demo_semantic_caching()   # pass get_embeddings('local') for live similarity demo
    demo_llm_routing()
    demo_streaming(llm)
    demo_cost_summary()

    console.print("\n[bold green]✅ Module 05 complete. All modules done![/bold green]")
    console.print("[dim]Run python run_all.py to execute everything sequentially.[/dim]\n")
