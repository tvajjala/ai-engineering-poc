# 🤖 AI Engineering POC
### Prompt Engineering · LangChain · Vector DB · RAG · Cost Optimisation

A structured, runnable proof-of-concept for Java/Python engineers transitioning
into AI engineering. Every module explains the *why*, not just the *how* — with
real costs, real tradeoffs, and references to go deeper.

---

## 📦 Project Structure

```
ai-engineering-poc/
│
├── 01_prompt_engineering/
│   └── run.py          # Zero-shot, few-shot, CoT, ReAct, structured output
│
├── 02_langchain_basics/
│   └── run.py          # LCEL pipes, sequential chains, memory, tools, agents
│
├── 03_vector_db/
│   └── run.py          # Embeddings, ChromaDB, FAISS, metadata filtering
│
├── 04_rag_pipeline/
│   └── run.py          # Full RAG: ingest → chunk → embed → retrieve → generate
│
├── 05_advanced_patterns/
│   └── run.py          # Token counting, caching, routing, streaming, cost math
│
├── utils/
│   ├── llm_client.py   # Centralised LLM + embeddings factory (swap providers here)
│   └── console.py      # Rich-based display helpers
│
├── data/
│   ├── chroma_db/       # Auto-created: ChromaDB persistence
│   └── rag_db/          # Auto-created: RAG pipeline vector store
│
├── .env.example         # Copy to .env and add your API key
├── requirements.txt
└── run_all.py           # Execute all modules with summary
```

---

## ⚡ Quick Start (5 minutes)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
cp .env.example .env
# Edit .env — add ANTHROPIC_API_KEY  (get from https://console.anthropic.com)

# 4. Run a single module (recommended for first time)
python 01_prompt_engineering/run.py

# 5. Or run everything
python run_all.py
```

### Using Local Ollama (free, no API key)
```bash
# If you already have Ollama + qwen2.5-coder:7b running (from your Cline setup):
# In .env, set:
#   ANTHROPIC_API_KEY=  (leave blank)
# And in utils/llm_client.py, change the default provider to "ollama"
python 01_prompt_engineering/run.py
```

---

## 🗺️ Concept Map

```
Your Question
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│  MODULE 01 — Prompt Engineering                             │
│  Controls WHAT the LLM does                                 │
│  Zero-shot → Few-shot → CoT → ReAct → Structured Output     │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  MODULE 02 — LangChain                                      │
│  Controls HOW you orchestrate LLM calls                     │
│  LCEL pipes │ Sequential chains │ Memory │ Agents │ Tools   │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  MODULE 03 — Vector DB                                      │
│  Controls WHAT KNOWLEDGE you retrieve                       │
│  Embeddings │ ChromaDB │ FAISS │ Similarity Search          │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  MODULE 04 — RAG Pipeline                                   │
│  Combines 01 + 02 + 03 into a grounded Q&A system           │
│  Ingest → Chunk → Embed → Retrieve → Prompt → Generate      │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│  MODULE 05 — Advanced Patterns                              │
│  Makes it PRODUCTION-READY                                  │
│  Token counting │ Caching │ Routing │ Streaming │ Cost math │
└─────────────────────────────────────────────────────────────┘
```

---

## 📚 Learning Resources

### O'Reilly Books (search at https://learning.oreilly.com)

| Book | Author | Why Read It | Module |
|------|--------|-------------|--------|
| *Prompt Engineering for LLMs* | Berryman & Ziegler | Zero-shot to ReAct with real examples | 01 |
| *Building LLM Apps* | Valentina Alto | End-to-end LangChain + vector DB | 02–04 |
| *AI Engineering* | Chip Huyen | Production patterns, eval, observability | 04–05 |
| *Developing Apps with GPT-4 and ChatGPT* | Caelen & Boney | API cost patterns, prompt design | 01, 05 |
| *Hands-On Large Language Models* | Alammar & Grootendorst | Visual, intuitive ML foundations | Pre-read |

### YouTube (free)

| Video | Channel | Duration | Module |
|-------|---------|----------|--------|
| [Intro to Large Language Models](https://youtu.be/zjkBMFhNj_g) | Andrej Karpathy | 1h | Pre-read |
| [Prompt Engineering Guide](https://youtu.be/9cBVkK1bVpk) | DeepLearning.AI | 45m | 01 |
| [LangChain Crash Course](https://youtu.be/LbT1yp6quS8) | Patrick Loeber | 45m | 02 |
| [Vector Databases Explained](https://youtu.be/klTvEwg3oJ4) | Fireship | 9m | 03 |
| [RAG from Scratch (playlist)](https://youtube.com/playlist?list=PLfaIDFEXuae2LXbO1_PKyVJiQ23ZztA0x) | LangChain | 12×10m | 04 |
| [Advanced RAG Techniques](https://youtu.be/ahnGLM-RC1Y) | Weaviate | 30m | 04 |

### Key Papers

| Paper | Why Read It |
|-------|-------------|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Transformer architecture — the foundation |
| [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) | Why CoT works mechanistically |
| [ReAct: Synergizing Reasoning and Acting](https://arxiv.org/abs/2210.03629) | Foundation of LangChain agents |
| [RAG: Knowledge-Intensive NLP](https://arxiv.org/abs/2005.11401) | Original RAG paper |

---

## 💰 Cost Reduction Cheatsheet

Apply in order — earlier items have highest ROI per effort:

```
Priority  Strategy                   Typical Savings
────────  ─────────────────────────  ───────────────
  1.      Trim prompts               20–40%
  2.      RAG (vs. full context)     60–80%
  3.      Prompt caching             50–90% on cached prefix
  4.      LLM routing (cheap/smart)  50–70% on model cost
  5.      Semantic caching           20–40% on repeat queries
  6.      Streaming + early cancel   5–20% on wasted generation
```

---

## 🔌 Swapping Providers

Edit `utils/llm_client.py` — it's the only file you need to change.

| Provider | Model | Cost (input/output per M) | Best for |
|----------|-------|--------------------------|----------|
| Anthropic | claude-haiku-3-5 | $0.25 / $1.25 | Fast, cheap, dev/prod |
| Anthropic | claude-sonnet-4 | $3 / $15 | Complex reasoning |
| OpenAI | gpt-4o-mini | $0.15 / $0.60 | Cheapest quality option |
| Ollama | qwen2.5-coder | FREE | Local, air-gapped, your Cline setup |

---

## 🔗 Connection to Your Existing Work

This POC is designed to connect directly with your OCI engineering stack:

| This POC | Your Stack |
|----------|-----------|
| Module 01 ReAct pattern | aries-mcp-server tool routing |
| Module 02 AgentExecutor | Claude calling your MCP tools |
| Module 03 Vector DB | Knowledge base for Aries runbooks |
| Module 04 RAG pipeline | Natural language over OCI docs/state |
| Module 05 Cost patterns | Production aries-mcp-server efficiency |
| utils/llm_client.py | Drop into any OCI Python service |

---

## 🧪 Extending This POC

### Add Your Own Documents to RAG
```python
# In 04_rag_pipeline/run.py, add to RAW_DOCUMENTS:
{
    "text": open("your_runbook.md").read(),
    "metadata": {"source": "aries_runbooks", "domain": "operations"}
}
```

### Connect to Real OCI APIs
```python
# Replace mock tool functions in 02_langchain_basics/run.py with:
@tool
def get_instance_status(instance_id: str) -> str:
    """Returns OCI instance lifecycle state."""
    import oci
    config = oci.config.from_file()
    compute = oci.core.ComputeClient(config)
    instance = compute.get_instance(instance_id).data
    return instance.lifecycle_state
```

### Use Your Ollama Setup
```bash
# In .env:
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5-coder:7b

# In any run.py:
from utils.llm_client import get_langchain_llm
llm = get_langchain_llm("ollama")  # free, local, no API cost
```
