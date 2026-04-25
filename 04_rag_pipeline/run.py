"""
MODULE 04 — Full RAG Pipeline (Retrieval-Augmented Generation)
═══════════════════════════════════════════════════════════════════════════════

CONCEPTS COVERED:
  04a  Why RAG? (vs fine-tuning vs longer context)
  04b  Ingestion pipeline — load → chunk → embed → store
  04c  Retrieval chain (LCEL)
  04d  Conversational RAG with memory
  04e  RAG evaluation — precision, recall, faithfulness
  04f  Advanced retrieval: MMR, self-querying, multi-query

REFERENCES:
  📖 O'Reilly: "Building LLM Apps" — Valentina Alto (ch. 7–9)
       https://learning.oreilly.com/library/view/building-llm-apps/9781835462317/
  📖 O'Reilly: "AI Engineering" — Chip Huyen (ch. 6 RAG)
       https://learning.oreilly.com/library/view/ai-engineering/9781098166298/
  🎬 YouTube: "RAG from Scratch" — LangChain Official (12-part playlist)
       https://youtube.com/playlist?list=PLfaIDFEXuae2LXbO1_PKyVJiQ23ZztA0x
  🎬 YouTube: "Advanced RAG Techniques" — Weaviate
       https://youtu.be/ahnGLM-RC1Y
  📖 LangChain RAG Docs: https://python.langchain.com/docs/use_cases/question_answering/

COST INSIGHT (The ROI of RAG):
  ┌────────────────────┬────────────────┬──────────┬─────────────────────────┐
  │ Approach           │ Knowledge cost │ Per-query│ Update cost             │
  ├────────────────────┼────────────────┼──────────┼─────────────────────────┤
  │ Long context       │ $0             │ HIGH     │ $0 (re-send every time) │
  │ Fine-tuning        │ $500–$50,000   │ low      │ Re-train = full cost    │
  │ RAG                │ Embedding only │ LOW      │ Re-embed changed docs   │
  └────────────────────┴────────────────┴──────────┴─────────────────────────┘
  RAG reduces per-query cost because you only send RELEVANT chunks (3–5 docs)
  instead of your entire knowledge base on every call.
═══════════════════════════════════════════════════════════════════════════════
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.prompts           import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers    import StrOutputParser
from langchain_core.runnables         import RunnablePassthrough, RunnableLambda
from langchain_core.messages          import HumanMessage
from langchain_text_splitters         import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents         import Document

from utils.llm_client import get_langchain_llm, get_embeddings
from utils.console    import section, concept, prompt_display, response_display, cost_table, console


# ─────────────────────────────────────────────────────────────────────────────
# Sample documents to ingest
# ─────────────────────────────────────────────────────────────────────────────
RAW_DOCUMENTS = [
    {
        "text": """
OCI Compute Service Overview

Oracle Cloud Infrastructure (OCI) Compute provides bare metal and virtual machine
instances for running workloads. The service is designed for high availability through
the use of fault domains, availability domains, and regions.

Key concepts:
- Instances: Virtual or bare metal servers. Shapes determine CPU, memory, and network.
- Images: The OS and software configuration used to boot an instance.
- Instance Configurations: Templates used to create instances in pools.
- Instance Pools: Groups of identically configured instances managed as a unit.
- Autoscaling: Automatic adjustment of pool size based on performance metrics.

Fault domains provide hardware isolation within an availability domain. Three fault
domains exist per availability domain. Distributing instances across fault domains
protects against hardware failures.

Maintenance events are periodic operations Oracle performs to maintain infrastructure.
Types include live migration (zero downtime), reboot migration (5-15 min downtime),
and stop/start migration. Customers receive 14 days advance notice for reboot migrations.
        """,
        "metadata": {"source": "oci_compute_overview", "version": "2024", "domain": "compute"}
    },
    {
        "text": """
OCI Networking Fundamentals

A Virtual Cloud Network (VCN) is a software-defined network you create in OCI.
Each VCN is region-specific and can span multiple availability domains.

Core networking resources:
- Subnets: Subdivisions of a VCN's IP address space.
- Route Tables: Direct traffic from subnets to gateways.
- Security Lists: Stateful firewall rules applied at the subnet level.
- Network Security Groups (NSGs): Resource-level firewall rules.
- Internet Gateway (IGW): Enables public internet access.
- NAT Gateway: Outbound internet access without inbound exposure.
- Service Gateway (SGW): Private access to OCI services.
- Local Peering Gateway (LPG): Connects two VCNs in the same region.
- Dynamic Routing Gateway (DRG): Connects VCNs to on-premises networks and other regions.

Load Balancing: OCI provides Layer 7 (HTTP) and Layer 4 (TCP) load balancers.
Health checks poll backend instances; unhealthy backends are automatically removed
from the rotation.
        """,
        "metadata": {"source": "oci_networking_guide", "version": "2024", "domain": "networking"}
    },
    {
        "text": """
OCI Identity and Access Management (IAM)

IAM controls who can access OCI resources and what actions they can take.

Core concepts:
- Users: Individual people or service accounts.
- Groups: Collections of users that share permissions.
- Compartments: Logical groupings of OCI resources. All resources live in a compartment.
- Policies: Human-readable statements that grant permissions.
- Dynamic Groups: Groups whose membership is defined by matching resource attributes.

Policy syntax:
  Allow <subject> to <verb> <resource-type> in <location> [where <conditions>]

Example policies:
  Allow group Admins to manage all-resources in tenancy
  Allow group DBAdmins to manage autonomous-database-family in compartment Production
  Allow dynamic-group InstanceGroup to read secret-family in compartment Shared

Best practice: Use least-privilege policies. Grant only the permissions needed.
Regularly audit and review policies using the IAM Policy Advisor.
        """,
        "metadata": {"source": "oci_iam_guide", "version": "2024", "domain": "iam"}
    },
    {
        "text": """
OCI Monitoring and Observability

The OCI Monitoring service collects metrics from OCI resources automatically.
Metrics are stored for 90 days and queryable via the Monitoring Query Language (MQL).

MQL examples:
  CpuUtilization[1m].mean()                    -- average CPU over 1 minute
  MemoryUtilization[5m].percentile(95)         -- 95th percentile memory
  NetworksBytesIn[1m].sum()                    -- total inbound bytes

Alarms fire when metric expressions breach configured thresholds. Alarm states:
  OK → FIRING: threshold breached, notifications sent via ONS topic
  FIRING → OK: metric recovers, optional "all clear" notification

For the Aries ADBS service, key metrics to monitor include:
  - DP node health check success rates
  - Maintenance workflow completion times
  - Mutex acquisition wait times
  - AFS volume availability

Distributed tracing via OCI APM captures end-to-end request traces across
microservices. APM integrates with OpenTelemetry for standardised instrumentation.
        """,
        "metadata": {"source": "oci_monitoring_guide", "version": "2024", "domain": "monitoring"}
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# 04a — Why RAG?
# ─────────────────────────────────────────────────────────────────────────────
def demo_why_rag():
    section("04a — Why RAG?", "The problem RAG solves and why it beats the alternatives.")
    concept("RAG vs Alternatives", (
        "PROBLEM: LLMs have a knowledge cutoff and don't know your private docs.\n\n"
        "OPTION 1 — Stuff everything in context:\n"
        "  ❌ Expensive: 100-page doc × 1000 users/day = massive token cost\n"
        "  ❌ Slow: larger context = slower generation\n"
        "  ❌ Lost-in-the-middle: LLMs underperform with very long contexts\n\n"
        "OPTION 2 — Fine-tuning:\n"
        "  ❌ Expensive to train ($500–$50,000+)\n"
        "  ❌ Expensive to re-train when docs change\n"
        "  ✅ Fastest inference (knowledge is baked in)\n"
        "  ✅ Good for style/behaviour changes, NOT for factual knowledge\n\n"
        "OPTION 3 — RAG (Retrieval-Augmented Generation):\n"
        "  ✅ Embed once, retrieve forever\n"
        "  ✅ Only relevant chunks go to the LLM → low per-query token cost\n"
        "  ✅ Update knowledge by re-embedding changed docs only\n"
        "  ✅ Sources are traceable (you know WHICH doc the answer came from)\n"
        "  ⚠️  Adds infrastructure (vector DB, embedding service)\n\n"
        "RULE OF THUMB:\n"
        "  Fine-tune for behaviour/persona. Use RAG for knowledge retrieval."
    ))


# ─────────────────────────────────────────────────────────────────────────────
# 04b — Ingestion Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def build_vectorstore(embeddings):
    section("04b — Ingestion Pipeline", "Load → Chunk → Embed → Store")
    concept("Ingestion Pipeline", (
        "PIPELINE STEPS:\n"
        "  1. LOAD     — read source (PDF, web, DB, API, markdown)\n"
        "  2. CHUNK    — split into ~300-500 token pieces with overlap\n"
        "  3. EMBED    — convert each chunk to a vector (run once!)\n"
        "  4. STORE    — persist vectors + metadata in vector DB\n\n"
        "COST OPTIMISATION AT INGEST TIME:\n"
        "  • Dedup before ingesting — don't re-embed unchanged docs\n"
        "  • Store doc hash in metadata → check before re-processing\n"
        "  • Batch embed calls (e.g. 100 chunks per API call, not 100 calls)\n"
        "  • Use cheap local embeddings in dev, switch to OpenAI in prod\n\n"
        "ONE-TIME COST:\n"
        "  For 1,000 pages @ 500 tokens/page = 500,000 tokens\n"
        "  text-embedding-3-small cost = $0.02/1M × 500k = $0.01 total\n"
        "  That's the entire ingestion cost. Retrieval is free after this."
    ))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    docs = []
    total_chars = 0
    for raw in RAW_DOCUMENTS:
        chunks = splitter.split_text(raw["text"].strip())
        for i, chunk in enumerate(chunks):
            docs.append(Document(
                page_content=chunk,
                metadata={**raw["metadata"], "chunk_id": i, "chunk_count": len(chunks)}
            ))
        total_chars += len(raw["text"])

    console.print(f"[cyan]Ingestion stats:[/cyan]")
    console.print(f"  Source documents: {len(RAW_DOCUMENTS)}")
    console.print(f"  Total characters: {total_chars:,}")
    console.print(f"  Chunks after splitting: {len(docs)}")
    console.print(f"  Avg chunk size: {total_chars // len(docs)} chars")

    persist_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "rag_db"
    )
    os.makedirs(persist_dir, exist_ok=True)

    console.print(f"\n[cyan]Embedding and storing {len(docs)} chunks...[/cyan]")
    t0 = time.time()
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="oci_rag",
    )
    console.print(f"[green]✅ Stored in {time.time()-t0:.2f}s | Path: {persist_dir}[/green]")

    return vectorstore


# ─────────────────────────────────────────────────────────────────────────────
# 04c — Basic RAG Chain
# ─────────────────────────────────────────────────────────────────────────────
def demo_basic_rag(vectorstore, llm):
    section("04c — Basic RAG Chain (LCEL)", "Retrieval + Generation in a single pipe.")
    concept("RAG Chain Architecture", (
        "LCEL RAG chain:\n\n"
        "  question → retriever → context_docs\n"
        "               ↓\n"
        "  (context + question) → prompt → LLM → answer\n\n"
        "  chain = (\n"
        "    RunnablePassthrough.assign(context=retriever | format_docs)\n"
        "    | rag_prompt\n"
        "    | llm\n"
        "    | StrOutputParser()\n"
        "  )\n\n"
        "THE PROMPT IS KEY:\n"
        "  Good RAG prompt structure:\n"
        "    1. Instruction: 'Answer using ONLY the provided context'\n"
        "    2. Context:     '{context}'  (retrieved chunks injected here)\n"
        "    3. Question:    '{question}'\n"
        "    4. Constraint:  'If the context does not contain the answer, say so'\n\n"
        "WHY THE CONSTRAINT MATTERS:\n"
        "  Without it, the LLM will hallucinate from its training data.\n"
        "  The constraint forces source-grounded answers only."
    ))

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    def format_docs(docs):
        return "\n\n---\n\n".join([
            f"[Source: {d.metadata.get('source','?')}]\n{d.page_content}"
            for d in docs
        ])

    rag_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an OCI expert assistant. Answer questions based ONLY on the provided context.\n"
            "If the answer is not in the context, say 'I don't have that information in my knowledge base.'\n"
            "Always cite which source document your answer comes from."
        )),
        ("human", (
            "Context:\n{context}\n\n"
            "Question: {question}"
        )),
    ])

    rag_chain = (
        RunnablePassthrough.assign(context=retriever | format_docs)
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    questions = [
        "How does OCI protect against hardware failures in a single availability domain?",
        "What happens during a reboot migration and how long does it take?",
        "What is the difference between a Security List and a Network Security Group?",
        "How do I write an IAM policy to allow an instance to read secrets?",
    ]

    for question in questions:
        prompt_display(question)

        # Also show which chunks were retrieved
        retrieved = retriever.invoke(question)
        console.print(f"[dim]Retrieved {len(retrieved)} chunks: "
                      f"{[d.metadata.get('source','?') for d in retrieved]}[/dim]")

        answer = rag_chain.invoke({"question": question})
        response_display(answer)


# ─────────────────────────────────────────────────────────────────────────────
# 04d — Conversational RAG
# ─────────────────────────────────────────────────────────────────────────────
def demo_conversational_rag(vectorstore, llm):
    section("04d — Conversational RAG", "Multi-turn chat with retrieval-grounded memory.")
    concept("Conversational RAG", (
        "Problem: In a multi-turn conversation, the user asks a follow-up like\n"
        "'What about the networking side?' — the word 'networking' isn't in the\n"
        "follow-up question itself, so the retriever can't find relevant docs.\n\n"
        "SOLUTION — Condense + Retrieve:\n"
        "  Step 1: Use the LLM to rephrase the follow-up question using history\n"
        "          into a STANDALONE question the retriever can use.\n"
        "  Step 2: Retrieve with the standalone question.\n"
        "  Step 3: Generate the final answer with context + history.\n\n"
        "This adds 1 extra LLM call but greatly improves retrieval quality.\n"
        "Use the cheap/fast model (Haiku) for the condensation step."
    ))

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    def format_docs(docs):
        return "\n\n".join([d.page_content for d in docs])

    # Step 1: Condense follow-up questions
    condense_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given the conversation history and a follow-up question, rephrase the follow-up into a standalone question that contains all necessary context for a search engine. Output ONLY the rephrased question."),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])
    condense_chain = condense_prompt | llm | StrOutputParser()

    # Step 2: RAG answer
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question using only the provided OCI documentation context. Be concise."),
        MessagesPlaceholder("history"),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])
    answer_chain = answer_prompt | llm | StrOutputParser()

    chat_history = []

    def conversational_rag(question: str) -> str:
        # Condense if there's history
        if chat_history:
            standalone_q = condense_chain.invoke({"question": question, "history": chat_history})
            console.print(f"  [dim]Standalone query: {standalone_q}[/dim]")
        else:
            standalone_q = question

        # Retrieve with standalone question
        docs = retriever.invoke(standalone_q)
        context = format_docs(docs)

        # Generate answer
        answer = answer_chain.invoke({
            "question": question,
            "context": context,
            "history": chat_history,
        })

        # Update history
        chat_history.append(HumanMessage(content=question))
        from langchain_core.messages import AIMessage
        chat_history.append(AIMessage(content=answer))

        return answer

    exchanges = [
        "How does OCI handle hardware failures?",
        "What about at the network level?",         # requires context from previous answer
        "Can you give me a specific example of a policy for the second scenario?",  # complex follow-up
    ]

    for msg in exchanges:
        console.print(f"\n[bold blue]User:[/bold blue] {msg}")
        reply = conversational_rag(msg)
        console.print(f"[bold green]Assistant:[/bold green] {reply}")


# ─────────────────────────────────────────────────────────────────────────────
# 04e — Measuring RAG Quality
# ─────────────────────────────────────────────────────────────────────────────
def demo_rag_evaluation(vectorstore, llm):
    section("04e — RAG Evaluation", "Measure before you optimise.")
    concept("RAG Evaluation Metrics", (
        "You cannot improve what you cannot measure.\n\n"
        "KEY METRICS:\n"
        "  Retrieval Precision  — of the k chunks retrieved, how many are relevant?\n"
        "  Retrieval Recall     — of all relevant chunks, how many were retrieved?\n"
        "  Faithfulness         — does the answer only use facts from the retrieved context?\n"
        "  Answer Relevance     — does the answer address the question asked?\n\n"
        "EVALUATION FRAMEWORKS:\n"
        "  RAGAS  — automated metrics using an LLM as judge\n"
        "           https://docs.ragas.io\n"
        "  LangSmith — LangChain's observability platform\n"
        "           https://docs.smith.langchain.com\n"
        "  DeepEval — open source, integrates with pytest\n"
        "           https://docs.confident-ai.com\n\n"
        "SIMPLE APPROACH (LLM-as-judge):\n"
        "  Ask the LLM: 'Given this context, does this answer contain only facts\n"
        "  from the context? Rate 1-5.' — cheap, surprisingly accurate."
    ))

    # Simple LLM-as-judge faithfulness check
    judge_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an evaluation judge. Given a context and an answer, determine if the answer "
            "ONLY uses facts present in the context (no hallucination from outside knowledge).\n\n"
            "Output a JSON object with:\n"
            "  faithful: true/false\n"
            "  score: 1-5 (5 = completely faithful)\n"
            "  issues: list of any unsupported claims (empty if none)"
        )),
        ("human", "Context:\n{context}\n\nAnswer:\n{answer}\n\nEvaluate faithfulness:"),
    ])

    from langchain_core.output_parsers import JsonOutputParser
    judge_chain = judge_prompt | llm | JsonOutputParser()

    # Test cases: (question, answer_to_evaluate)
    test_cases = [
        (
            "How many fault domains are in an availability domain?",
            "Each availability domain in OCI contains three fault domains.",  # FAITHFUL
        ),
        (
            "How many fault domains are in an availability domain?",
            "Each availability domain contains three fault domains. Oracle introduced this feature in 2018.",  # HALLUCINATION
        ),
    ]

    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    for question, answer in test_cases:
        docs = retriever.invoke(question)
        context = "\n".join([d.page_content for d in docs])

        console.print(f"\n[yellow]Question:[/yellow] {question}")
        console.print(f"[yellow]Answer:[/yellow] {answer}")

        try:
            result = judge_chain.invoke({"context": context, "answer": answer})
            faithful = result.get("faithful", "?")
            score = result.get("score", "?")
            issues = result.get("issues", [])

            status = "[green]✅ FAITHFUL[/green]" if faithful else "[red]❌ HALLUCINATION DETECTED[/red]"
            console.print(f"  {status} | Score: {score}/5")
            if issues:
                for issue in issues:
                    console.print(f"  [red]Issue:[/red] {issue}")
        except Exception as e:
            console.print(f"  [dim]Evaluation error: {e}[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    console.print("\n[bold magenta]══════════════════════════════════════════════[/bold magenta]")
    console.print("[bold magenta]  MODULE 04 — RAG Pipeline                    [/bold magenta]")
    console.print("[bold magenta]══════════════════════════════════════════════[/bold magenta]\n")

    embeddings = get_embeddings("local")
    llm        = get_langchain_llm()

    demo_why_rag()
    vectorstore = build_vectorstore(embeddings)
    demo_basic_rag(vectorstore, llm)
    demo_conversational_rag(vectorstore, llm)
    demo_rag_evaluation(vectorstore, llm)

    console.print("\n[bold green]✅ Module 04 complete.[/bold green]")
    console.print("[dim]Next → python 05_advanced_patterns/run.py[/dim]\n")
