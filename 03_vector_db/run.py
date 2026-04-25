"""
MODULE 03 — Vector Databases: Embeddings, Storage, and Similarity Search
═══════════════════════════════════════════════════════════════════════════════

CONCEPTS COVERED:
  03a  What embeddings are (with visualisation)
  03b  Chunking strategies — how you split text before embedding
  03c  ChromaDB — local persistent vector store
  03d  FAISS    — in-memory vector store (blazing fast, no persistence)
  03e  Similarity search types: cosine, dot product, euclidean
  03f  Metadata filtering — scoping search to subsets of your data
  03g  Namespace / collection patterns — isolating data domains

REFERENCES:
  📖 O'Reilly: "Building LLM Apps" — Valentina Alto (ch. 4–6)
       https://learning.oreilly.com/library/view/building-llm-apps/9781835462317/
  📖 O'Reilly: "AI Engineering" — Chip Huyen (ch. 5)
       https://learning.oreilly.com/library/view/ai-engineering/9781098166298/
  🎬 YouTube: "Vector Databases Explained" — Fireship (9 min)
       https://youtu.be/klTvEwg3oJ4
  🎬 YouTube: "ChromaDB Full Course" — Leon van Zyl
       https://youtu.be/HlHD-CW2ULI
  📖 ChromaDB docs: https://docs.trychroma.com
  📖 FAISS wiki:    https://github.com/facebookresearch/faiss/wiki

COST INSIGHT:
  Embeddings are computed ONCE at ingest time — a one-time cost.
  Retrieval is pure math (vector distance) — essentially FREE at query time.
  The entire ROI of RAG comes from: embed once, query forever, no LLM call
  until you already know which context chunks are relevant.
═══════════════════════════════════════════════════════════════════════════════
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_text_splitters         import RecursiveCharacterTextSplitter, TokenTextSplitter
from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.documents         import Document
import numpy as np

from utils.llm_client import get_embeddings
from utils.console    import section, concept, prompt_display, response_display, similarity_table, console


# ─────────────────────────────────────────────────────────────────────────────
# Sample corpus — OCI knowledge base (simulates real documentation)
# ─────────────────────────────────────────────────────────────────────────────
OCI_DOCS = [
    Document(
        page_content="A Fault Domain is a grouping of hardware and infrastructure within an Availability Domain. "
                     "Each availability domain contains three fault domains. Fault domains let you distribute your "
                     "instances so that they are not on the same physical hardware within a single availability domain. "
                     "A hardware failure or Compute hardware maintenance that affects one fault domain does not affect "
                     "instances in other fault domains.",
        metadata={"source": "oci_compute_docs", "topic": "fault_domain", "doc_id": "fd-001"}
    ),
    Document(
        page_content="Instance pools let you create and manage multiple Compute instances as a group. "
                     "An instance pool uses an instance configuration as a template for the instances it creates. "
                     "You can scale the pool up or down manually or configure autoscaling policies. "
                     "Autoscaling policies can be based on CPU utilisation, memory utilisation, or custom metrics "
                     "defined in the OCI Monitoring service.",
        metadata={"source": "oci_compute_docs", "topic": "instance_pools", "doc_id": "ip-001"}
    ),
    Document(
        page_content="Live migration moves a running VM instance to a different physical host without rebooting the guest OS. "
                     "The instance keeps running during migration. Live migration is Oracle's preferred maintenance method "
                     "as it causes zero downtime for the customer. Not all instance shapes support live migration; "
                     "bare metal instances require a reboot migration instead.",
        metadata={"source": "oci_maintenance_docs", "topic": "live_migration", "doc_id": "maint-001"}
    ),
    Document(
        page_content="Reboot migration stops a running instance, migrates it to new hardware, and starts it again. "
                     "The instance is unavailable during migration, typically for 5–15 minutes. "
                     "You receive an advance notice of 14 days via email and the OCI console. "
                     "You can defer a reboot migration up to 3 times before it becomes mandatory.",
        metadata={"source": "oci_maintenance_docs", "topic": "reboot_migration", "doc_id": "maint-002"}
    ),
    Document(
        page_content="A VCN (Virtual Cloud Network) is a customisable private network in OCI. "
                     "Within a VCN you create subnets, route tables, security lists, and gateways. "
                     "A subnet can be regional (spanning all ADs) or AD-specific. "
                     "Regional subnets are recommended for most use cases to simplify architecture.",
        metadata={"source": "oci_networking_docs", "topic": "vcn", "doc_id": "net-001"}
    ),
    Document(
        page_content="The OCI Monitoring service lets you define alarms that fire when metrics breach thresholds. "
                     "Alarms use MQL (Monitoring Query Language) to select metrics and apply aggregation functions. "
                     "For example: CpuUtilization[1m].mean() > 80 would trigger when average CPU exceeds 80% "
                     "over a 1-minute window. Alarm notifications are delivered via OCI Notifications service topics.",
        metadata={"source": "oci_monitoring_docs", "topic": "alarms_mql", "doc_id": "mon-001"}
    ),
    Document(
        page_content="IAM (Identity and Access Management) policies control who can access OCI resources. "
                     "A policy is a human-readable statement like: Allow group Admins to manage all-resources in tenancy. "
                     "Policies are attached to compartments and can be inherited by sub-compartments. "
                     "Dynamic groups let you write policies that apply to OCI resource principals (instances, functions).",
        metadata={"source": "oci_iam_docs", "topic": "iam_policies", "doc_id": "iam-001"}
    ),
    Document(
        page_content="The ADBS (Autonomous Database Service) provides self-managing, self-securing databases. "
                     "ADBS automatically provisions, patches, upgrades, and tunes itself using machine learning. "
                     "It is available in Transaction Processing, Data Warehouse, JSON, and APEX workload types. "
                     "ADBS runs on Exadata infrastructure and supports both dedicated and serverless deployment models.",
        metadata={"source": "oci_database_docs", "topic": "adbs", "doc_id": "db-001"}
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# 03a — Embeddings Explained
# ─────────────────────────────────────────────────────────────────────────────
def demo_embeddings_explained(embeddings):
    section("03a — What Embeddings Are", "Text → float vector → semantic distance.")
    concept("Embeddings", (
        "An embedding model converts text → a dense float vector.\n"
        "  'OCI Fault Domain' → [0.12, -0.34, 0.89, 0.01, ...] (384 numbers)\n\n"
        "SEMANTIC GEOMETRY:\n"
        "  Texts with similar meaning land near each other in vector space.\n"
        "  'live migration' and 'zero-downtime maintenance' are close.\n"
        "  'live migration' and 'IAM policy' are far apart.\n\n"
        "SIMILARITY METRICS:\n"
        "  Cosine similarity   — angle between vectors (most common for text)\n"
        "    cos(θ) = (A·B) / (|A||B|),  range: -1 to 1,  higher = more similar\n"
        "  Dot product         — magnitude × alignment (good for retrieval)\n"
        "  Euclidean distance  — straight-line distance (works for normalised vectors)\n\n"
        "DIMENSIONS:\n"
        "  all-MiniLM-L6-v2  → 384 dims  (fast, free, good enough for dev)\n"
        "  text-embedding-3-small → 1536 dims  (OpenAI, better quality)\n"
        "  text-embedding-3-large → 3072 dims  (OpenAI, best quality)"
    ))

    texts = [
        "OCI Fault Domain hardware isolation",
        "Availability domain fault domain grouping",
        "Live migration zero downtime maintenance",
        "IAM policy compartment access control",
        "VCN subnet route table gateway",
    ]

    console.print("[cyan]Computing embeddings for sample texts...[/cyan]")
    vectors = embeddings.embed_documents(texts)

    console.print(f"\n[yellow]Vector dimensions:[/yellow] {len(vectors[0])}")
    console.print(f"[yellow]Sample vector (first 8 dims of text 0):[/yellow]")
    console.print(f"  {[round(v, 4) for v in vectors[0][:8]]} ...")

    # Compute cosine similarities
    def cosine_sim(a, b):
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    console.print("\n[yellow]Cosine similarities (0=unrelated, 1=identical):[/yellow]")
    from rich.table import Table
    from rich import box
    t = Table(box=box.SIMPLE)
    t.add_column("Text A", style="cyan", width=35)
    t.add_column("Text B", style="cyan", width=35)
    t.add_column("Similarity", justify="right", style="green")

    pairs = [
        (0, 1),  # both about fault domains — should be HIGH
        (0, 2),  # fault domain vs migration — MEDIUM
        (0, 3),  # fault domain vs IAM — should be LOW
        (2, 4),  # migration vs networking — LOW
    ]
    for i, j in pairs:
        sim = cosine_sim(vectors[i], vectors[j])
        t.add_row(texts[i][:33], texts[j][:33], f"{sim:.4f}")
    console.print(t)


# ─────────────────────────────────────────────────────────────────────────────
# 03b — Chunking Strategies
# ─────────────────────────────────────────────────────────────────────────────
def demo_chunking():
    section("03b — Chunking Strategies", "How you split text before embedding — critical for retrieval quality.")
    concept("Chunking", (
        "You can't embed a 100-page document as one vector — the embedding averages\n"
        "the entire content and loses specific details.\n\n"
        "CHUNKING TRADEOFFS:\n"
        "  Too small (< 100 tokens)  → chunks lose context, retrieval is noisy\n"
        "  Too large (> 1000 tokens) → chunks are unfocused, fill the LLM context window\n"
        "  Sweet spot: 256–512 tokens with 20% overlap\n\n"
        "SPLITTER TYPES:\n"
        "  RecursiveCharacterTextSplitter  — splits on '\\n\\n', '\\n', ' ', '' in order\n"
        "                                    Best default choice for prose\n"
        "  TokenTextSplitter               — exact token count (matches LLM context math)\n"
        "  MarkdownHeaderTextSplitter      — respects document structure\n"
        "  SemanticChunker                 — uses embeddings to find natural breakpoints\n"
        "                                    (best quality, slowest, requires embed call per chunk)\n\n"
        "📖 'Chunking strategies' deep dive:\n"
        "   https://www.pinecone.io/learn/chunking-strategies/"
    ))

    long_doc = " ".join([d.page_content for d in OCI_DOCS[:3]])

    # Strategy 1: Character-based
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=60,
        length_function=len,
    )
    char_chunks = char_splitter.split_text(long_doc)

    # Strategy 2: Token-based
    token_splitter = TokenTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
    )
    token_chunks = token_splitter.split_text(long_doc)

    console.print(f"[yellow]Original document:[/yellow] {len(long_doc):,} characters")
    console.print(f"\n[yellow]RecursiveCharacterTextSplitter (chunk_size=300, overlap=60):[/yellow]")
    console.print(f"  Chunks: {len(char_chunks)}")
    console.print(f"  Avg size: {sum(len(c) for c in char_chunks) // len(char_chunks)} chars")

    console.print(f"\n[yellow]TokenTextSplitter (chunk_size=100, overlap=20):[/yellow]")
    console.print(f"  Chunks: {len(token_chunks)}")
    console.print(f"  Avg size: {sum(len(c) for c in token_chunks) // len(token_chunks)} chars")

    console.print(f"\n[cyan]Sample chunk:[/cyan]")
    console.print(f"  '{char_chunks[0][:200]}...'")


# ─────────────────────────────────────────────────────────────────────────────
# 03c — ChromaDB
# ─────────────────────────────────────────────────────────────────────────────
def demo_chromadb(embeddings):
    section("03c — ChromaDB", "Local persistent vector store — best for dev and small production.")
    concept("ChromaDB", (
        "ChromaDB is a lightweight, embeddable vector database.\n"
        "  • Runs in-process (no server needed) or as a client-server\n"
        "  • Persists to disk (SQLite + Parquet)\n"
        "  • Supports metadata filtering, namespaces (collections)\n"
        "  • Good for: prototyping, <10M vectors\n\n"
        "CONNECTING:\n"
        "  In-memory:  Chroma(collection_name='x', embedding_function=ef)\n"
        "  Persistent: Chroma(persist_directory='./db', ...)\n"
        "  HTTP client: chromadb.HttpClient(host='localhost', port=8000)\n\n"
        "PRODUCTION ALTERNATIVES:\n"
        "  Pinecone   — managed, serverless, great at scale\n"
        "  Weaviate   — GraphQL API, good for multi-modal\n"
        "  Qdrant     — open source, Rust-based, very fast\n"
        "  pgvector   — Postgres extension (good if you already use Postgres)"
    ))

    persist_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "chroma_db"
    )
    os.makedirs(persist_dir, exist_ok=True)

    console.print("[cyan]Creating ChromaDB collection and ingesting documents...[/cyan]")
    t0 = time.time()

    vectorstore = Chroma.from_documents(
        documents=OCI_DOCS,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="oci_knowledge_base",
    )

    elapsed = time.time() - t0
    console.print(f"[green]✅ Ingested {len(OCI_DOCS)} documents in {elapsed:.2f}s[/green]")
    console.print(f"[dim]   Persisted to: {persist_dir}[/dim]")

    # Similarity search
    queries = [
        "What is a fault domain and why should I use it?",
        "How do I handle zero-downtime maintenance?",
        "How does autoscaling work in OCI?",
    ]

    for query in queries:
        console.print(f"\n[yellow]Query:[/yellow] {query}")
        results = vectorstore.similarity_search_with_score(query, k=2)

        rows = []
        for rank, (doc, score) in enumerate(results, 1):
            rows.append({
                "rank": rank,
                "score": score,
                "source": doc.metadata.get("topic", "—"),
                "text": doc.page_content,
            })
        similarity_table(rows)

    return vectorstore


# ─────────────────────────────────────────────────────────────────────────────
# 03d — FAISS
# ─────────────────────────────────────────────────────────────────────────────
def demo_faiss(embeddings):
    section("03d — FAISS", "In-memory vector store — fastest retrieval, no persistence.")
    concept("FAISS", (
        "FAISS (Facebook AI Similarity Search) is a C++ library for efficient\n"
        "similarity search, wrapped by LangChain.\n\n"
        "  • In-memory only (by default — can save/load index to disk)\n"
        "  • Extremely fast (<1ms for 10k vectors on CPU)\n"
        "  • No metadata filtering (pure vector search)\n"
        "  • Best for: high-throughput retrieval, caching embedding results\n\n"
        "HOW ANN (Approximate Nearest Neighbour) WORKS:\n"
        "  Exact search: compare query against ALL vectors — O(n × d)\n"
        "  ANN with HNSW index: build a graph of vector neighbourhoods,\n"
        "  traverse it at query time — O(log n × d)  [sublinear!]\n"
        "  FAISS uses IVF (Inverted File) + PQ (Product Quantisation) at scale.\n\n"
        "CHOOSING BETWEEN CHROMA AND FAISS:\n"
        "  Need metadata filtering? → ChromaDB\n"
        "  Need maximum speed?      → FAISS\n"
        "  Need cloud scale?        → Pinecone / Qdrant"
    ))

    console.print("[cyan]Building FAISS index...[/cyan]")
    t0 = time.time()
    vectorstore = FAISS.from_documents(OCI_DOCS, embeddings)
    console.print(f"[green]✅ FAISS index built in {time.time()-t0:.3f}s[/green]")

    query = "How long does a reboot migration take and how much notice do I get?"
    console.print(f"\n[yellow]Query:[/yellow] {query}")
    results = vectorstore.similarity_search_with_score(query, k=3)

    rows = []
    for rank, (doc, score) in enumerate(results, 1):
        rows.append({
            "rank": rank,
            "score": score,
            "source": doc.metadata.get("topic", "—"),
            "text": doc.page_content,
        })
    similarity_table(rows)

    return vectorstore


# ─────────────────────────────────────────────────────────────────────────────
# 03e — Metadata Filtering
# ─────────────────────────────────────────────────────────────────────────────
def demo_metadata_filtering(vectorstore):
    section("03e — Metadata Filtering", "Scope search to a subset of your knowledge base.")
    concept("Metadata Filtering", (
        "Every document can carry metadata (dict) alongside its vector.\n"
        "Filters let you restrict search to a logical subset — without creating\n"
        "separate collections.\n\n"
        "CHROMADB FILTER SYNTAX (WHERE clause):\n"
        "  {\"source\": \"oci_compute_docs\"}          # exact match\n"
        "  {\"topic\": {\"$in\": [\"fault_domain\", \"instance_pools\"]}}\n"
        "  {\"$and\": [{\"source\": \"X\"}, {\"topic\": \"Y\"}]}\n\n"
        "COST PATTERN:\n"
        "  Without filtering: your 10,000-document corpus all competes for the k=3 slots.\n"
        "  With filtering: only the 200 docs matching the filter are searched.\n"
        "  Result: higher precision → fewer irrelevant chunks in the LLM prompt\n"
        "  → fewer hallucinations → fewer retry calls."
    ))

    query = "What is the impact of maintenance events on my instances?"

    console.print("[yellow]WITHOUT metadata filter:[/yellow]")
    all_results = vectorstore.similarity_search_with_score(query, k=3)
    for doc, score in all_results:
        console.print(f"  [{score:.4f}] {doc.metadata.get('source','?')} / {doc.metadata.get('topic','?')}")

    console.print("\n[yellow]WITH filter: source=oci_maintenance_docs[/yellow]")
    filtered = vectorstore.similarity_search_with_score(
        query,
        k=3,
        filter={"source": "oci_maintenance_docs"}
    )
    for doc, score in filtered:
        console.print(f"  [{score:.4f}] {doc.metadata.get('source','?')} / {doc.metadata.get('topic','?')}")

    console.print("\n[dim]Notice how filtering keeps only the relevant domain results.[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    console.print("\n[bold magenta]══════════════════════════════════════════════[/bold magenta]")
    console.print("[bold magenta]  MODULE 03 — Vector Databases                [/bold magenta]")
    console.print("[bold magenta]══════════════════════════════════════════════[/bold magenta]\n")

    console.print("[cyan]Loading local embeddings (all-MiniLM-L6-v2)...[/cyan]")
    console.print("[dim]First run downloads ~80MB — subsequent runs are instant.[/dim]\n")

    embeddings = get_embeddings("local")

    demo_embeddings_explained(embeddings)
    demo_chunking()
    chroma_vs  = demo_chromadb(embeddings)
    faiss_vs   = demo_faiss(embeddings)
    demo_metadata_filtering(chroma_vs)

    console.print("\n[bold green]✅ Module 03 complete.[/bold green]")
    console.print("[dim]Next → python 04_rag_pipeline/run.py[/dim]\n")
