"""
MODULE 02 — LangChain: Chains, Memory, Agents, Tools
═══════════════════════════════════════════════════════════════════════════════

CONCEPTS COVERED:
  02a  LCEL (LangChain Expression Language) — the pipe operator
  02b  Sequential chains                    — chain outputs feed next inputs
  02c  Conversation memory                  — multi-turn chat with history
  02d  LangChain Tools                      — wrapping Python functions as tools
  02e  AgentExecutor                        — automatic ReAct loop with real tools
  02f  Retrieval chain stub                 — preview of Module 04's RAG chain

REFERENCES:
  📖 O'Reilly: "Building LLM Apps" — Valentina Alto
       https://learning.oreilly.com/library/view/building-llm-apps/9781835462317/
  📖 O'Reilly: "LangChain Cookbook" (live course)
       https://learning.oreilly.com/live-events/langchain-cookbook/0642572005653/
  🎬 YouTube: LangChain Crash Course — Patrick Loeber
       https://youtu.be/LbT1yp6quS8
  🎬 YouTube: LangChain Full Course — freeCodeCamp
       https://youtu.be/HSZ_uaif57o

COST INSIGHT:
  LangChain's LCEL pipe (|) builds lazy evaluation graphs — nothing runs until
  you call .invoke() or .stream().  This means you can build expensive chains
  and short-circuit them cheaply using .with_fallbacks() or conditional routing,
  paying only for the branches that actually execute.
═══════════════════════════════════════════════════════════════════════════════
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.prompts           import ChatPromptTemplate
from langchain_core.output_parsers    import StrOutputParser, JsonOutputParser
from langchain_core.runnables         import RunnablePassthrough, RunnableLambda
from langchain_core.messages          import HumanMessage, AIMessage
from langchain.memory                 import ConversationBufferWindowMemory
from langchain.tools                  import tool
from langchain.agents                 import create_react_agent, AgentExecutor
from langchain import hub

from utils.llm_client import get_langchain_llm
from utils.console    import section, concept, prompt_display, response_display, console


# ─────────────────────────────────────────────────────────────────────────────
# 02a — LCEL: The Pipe Operator
# ─────────────────────────────────────────────────────────────────────────────
def demo_lcel(llm):
    section("02a — LCEL (LangChain Expression Language)", "The | pipe builds execution graphs.")
    concept("LCEL Pipe Operator", (
        "LangChain objects (prompts, LLMs, parsers, retrievers) all implement the\n"
        "Runnable interface — they can be composed with the | operator:\n\n"
        "  chain = prompt | llm | output_parser\n\n"
        "This creates a lazy graph — nothing runs until .invoke() is called.\n\n"
        "WHAT THIS GIVES YOU:\n"
        "  • Streaming:    chain.stream(input)    — tokens arrive as they generate\n"
        "  • Async:        await chain.ainvoke(input)  — non-blocking I/O\n"
        "  • Batching:     chain.batch([inp1, inp2, ...]) — parallel calls\n"
        "  • Fallbacks:    chain.with_fallbacks([backup_chain])\n"
        "  • Retry:        chain.with_retry(stop_after_attempt=3)\n\n"
        "COST TIP: Use .stream() in production — lets you detect bad outputs early\n"
        "and cancel the generation, paying only for tokens produced so far."
    ))

    # Three-step chain: classify → explain → format
    classify_prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify this OCI error into one category: NETWORKING | COMPUTE | STORAGE | IAM | QUOTA. Reply with just the category."),
        ("human",  "{error}"),
    ])

    explain_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an OCI support engineer. Explain what typically causes {category} errors in one sentence."),
        ("human",  "Error: {error}"),
    ])

    # Chain 1: classify
    classify_chain = classify_prompt | llm | StrOutputParser()

    # Chain 2: uses output of chain 1
    explain_chain = (
        RunnablePassthrough.assign(category=classify_chain)
        | explain_prompt
        | llm
        | StrOutputParser()
    )

    error = "Error: 'User does not have access to provision instances in compartment X'"
    prompt_display(f"Error: {error}")
    result = explain_chain.invoke({"error": error})
    response_display(result)


# ─────────────────────────────────────────────────────────────────────────────
# 02b — Sequential Chain
# ─────────────────────────────────────────────────────────────────────────────
def demo_sequential_chain(llm):
    section("02b — Sequential Chain", "Multi-step pipeline where each step feeds the next.")
    concept("Sequential Chains", (
        "Each component in the chain receives the output of the previous one.\n"
        "RunnablePassthrough.assign() adds keys to the context dict, letting\n"
        "later steps access ALL prior outputs.\n\n"
        "PATTERN — Analysis Pipeline:\n"
        "  input → summarise → extract_risks → recommend_action\n\n"
        "COST ADVANTAGE over single mega-prompt:\n"
        "  • Smaller, focused prompts per step → less likely to hallucinate\n"
        "  • Can swap individual steps (e.g. use cheap model for summarise,\n"
        "    expensive model only for the final recommendation)\n"
        "  • Easier to cache intermediate results"
    ))

    step1 = ChatPromptTemplate.from_messages([
        ("system", "Summarise the OCI incident in ≤3 bullet points."),
        ("human",  "{incident}"),
    ]) | llm | StrOutputParser()

    step2 = ChatPromptTemplate.from_messages([
        ("system", "Given this summary, identify the top 2 risks if unresolved."),
        ("human",  "Summary:\n{summary}"),
    ]) | llm | StrOutputParser()

    step3 = ChatPromptTemplate.from_messages([
        ("system", "Given the risks, recommend the single most important immediate action in one sentence."),
        ("human",  "Risks:\n{risks}"),
    ]) | llm | StrOutputParser()

    pipeline = (
        RunnablePassthrough.assign(summary=step1)
        | RunnablePassthrough.assign(risks=step2)
        | RunnablePassthrough.assign(action=step3)
    )

    incident = """
    At 14:32 UTC, the Aries ADBS service began reporting elevated latency on
    DP node health checks in the IAD region. 12 of 48 DP nodes show UNKNOWN state.
    Maintenance events are scheduled for tomorrow. The on-call engineer is
    investigating but suspects a network partition between the control plane and
    the affected availability domain.
    """

    prompt_display(f"Incident: {incident.strip()}")
    result = pipeline.invoke({"incident": incident})

    response_display(result["summary"],  "📋 Step 1 — Summary")
    response_display(result["risks"],    "⚠️  Step 2 — Risks")
    response_display(result["action"],   "✅ Step 3 — Recommended Action")


# ─────────────────────────────────────────────────────────────────────────────
# 02c — Conversation Memory
# ─────────────────────────────────────────────────────────────────────────────
def demo_memory(llm):
    section("02c — Conversation Memory", "Maintain context across multiple turns.")
    concept("Memory", (
        "LLMs are stateless — each API call is independent.\n"
        "Memory managers maintain conversation history and inject it into prompts.\n\n"
        "MEMORY TYPES (ascending cost):\n"
        "  ConversationBufferMemory       — full history (simple, can overflow)\n"
        "  ConversationBufferWindowMemory — last N turns (bounded cost)\n"
        "  ConversationSummaryMemory      — LLM-summarised history (best for long sessions)\n"
        "  ConversationTokenBufferMemory  — truncates at token limit\n\n"
        "COST PATTERN:\n"
        "  Each message adds to input tokens on every call.\n"
        "  A 10-turn conversation with 200 tokens/turn = 2,000 extra input tokens\n"
        "  on the 10th call.  Use WindowMemory (k=5) in production to cap this.\n\n"
        "📖 LangChain memory docs: https://python.langchain.com/docs/modules/memory/"
    ))

    memory = ConversationBufferWindowMemory(
        k=4,  # keep last 4 turns
        return_messages=True,
        memory_key="history",
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful OCI assistant. You remember the conversation context."),
        ("placeholder", "{history}"),
        ("human", "{input}"),
    ])

    chain = prompt | llm | StrOutputParser()

    def chat(user_msg: str) -> str:
        history = memory.load_memory_variables({})["history"]
        response = chain.invoke({"input": user_msg, "history": history})
        memory.save_context({"input": user_msg}, {"output": response})
        return response

    exchanges = [
        "What is a fault domain in OCI?",
        "How many fault domains are in a typical availability domain?",
        "Should I spread my instances across all of them?",
        "What happens if I put everything in fault domain 1?",   # requires context
    ]

    for msg in exchanges:
        console.print(f"\n[bold blue]User:[/bold blue] {msg}")
        reply = chat(msg)
        console.print(f"[bold green]Assistant:[/bold green] {reply}")

    console.print(f"\n[dim]Memory contains {len(memory.chat_memory.messages)} messages[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 02d — Tools
# ─────────────────────────────────────────────────────────────────────────────
def demo_tools(llm):
    section("02d — LangChain Tools", "Wrap Python functions so agents can call them.")
    concept("LangChain Tools", (
        "A Tool = a Python function + a description the LLM uses to decide when to call it.\n"
        "The @tool decorator auto-generates the JSON schema from the function signature + docstring.\n\n"
        "DESIGN RULES FOR GOOD TOOLS:\n"
        "  1. One clear action per tool (do not create 'do_everything' tools)\n"
        "  2. Descriptive names — the LLM picks tools by name + description\n"
        "  3. Return strings (or JSON-serialisable dicts) — the agent reads the return value\n"
        "  4. Handle errors gracefully — a tool crash halts the agent loop\n\n"
        "This is exactly how your aries-mcp-server tools work — MCP is the same\n"
        "concept but over a network protocol rather than in-process."
    ))

    # Simulated OCI tools — replace these with real OCI SDK calls
    @tool
    def get_instance_status(instance_id: str) -> str:
        """Returns the current lifecycle state of an OCI compute instance."""
        # Simulate OCI SDK call
        mock_states = {
            "ocid1.abc": "RUNNING",
            "ocid1.xyz": "UNKNOWN",
            "ocid1.def": "STOPPED",
        }
        return mock_states.get(instance_id, "RUNNING")

    @tool
    def list_maintenance_events(compartment_id: str) -> str:
        """Lists scheduled maintenance events for a compartment. Returns JSON list."""
        return json.dumps([
            {"instance_id": "ocid1.abc", "event_type": "REBOOT_MIGRATION", "scheduled_time": "2025-08-01T02:00:00Z"},
            {"instance_id": "ocid1.xyz", "event_type": "LIVE_MIGRATION",   "scheduled_time": "2025-08-02T04:00:00Z"},
        ])

    @tool
    def get_fault_domain(instance_id: str) -> str:
        """Returns the fault domain placement of an OCI compute instance."""
        return "FAULT-DOMAIN-2"

    console.print("[cyan]Registered tools:[/cyan]")
    for t in [get_instance_status, list_maintenance_events, get_fault_domain]:
        console.print(f"  • [yellow]{t.name}[/yellow] — {t.description}")

    console.print("\n[dim]Run Module 02e (AgentExecutor) to see these tools called automatically[/dim]")
    return [get_instance_status, list_maintenance_events, get_fault_domain]


# ─────────────────────────────────────────────────────────────────────────────
# 02e — AgentExecutor
# ─────────────────────────────────────────────────────────────────────────────
def demo_agent(llm, tools):
    section("02e — AgentExecutor", "Automatic ReAct loop with real tool calls.")
    concept("AgentExecutor", (
        "AgentExecutor implements the ReAct loop you saw in Module 01e — automatically.\n\n"
        "FLOW:\n"
        "  1. LLM receives question + tool descriptions\n"
        "  2. LLM outputs: Thought + Action (tool name + input)\n"
        "  3. AgentExecutor calls the actual Python function\n"
        "  4. Result is appended as Observation\n"
        "  5. Loop repeats until LLM outputs 'Final Answer'\n\n"
        "COST CONTROLS:\n"
        "  max_iterations=5     — prevents infinite loops (each iteration = 1 API call)\n"
        "  early_stopping_method='generate' — forces final answer if max hit\n"
        "  handle_parsing_errors=True       — recovers from malformed tool calls\n\n"
        "This is the same model your aries-mcp-server exposes to Claude —\n"
        "MCP just standardises the transport layer for tool calls."
    ))

    try:
        # Pull standard ReAct prompt from LangChain Hub
        react_prompt = hub.pull("hwchase17/react")

        agent = create_react_agent(llm, tools, react_prompt)
        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            max_iterations=5,
            handle_parsing_errors=True,
        )

        question = "Check the status of instance ocid1.abc and tell me if it has any maintenance events in compartment ocid1.compartment.oc1..main123"
        prompt_display(question)
        result = executor.invoke({"input": question})
        response_display(result["output"])

    except Exception as e:
        console.print(f"[yellow]AgentExecutor demo skipped (requires LangSmith/Hub access): {e}[/yellow]")
        console.print("[dim]To run: set LANGCHAIN_API_KEY or install langchainhub separately[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    console.print("\n[bold magenta]══════════════════════════════════════════════[/bold magenta]")
    console.print("[bold magenta]  MODULE 02 — LangChain Basics                [/bold magenta]")
    console.print("[bold magenta]══════════════════════════════════════════════[/bold magenta]\n")

    llm = get_langchain_llm()

    demo_lcel(llm)
    demo_sequential_chain(llm)
    demo_memory(llm)
    tools = demo_tools(llm)
    demo_agent(llm, tools)

    console.print("\n[bold green]✅ Module 02 complete.[/bold green]")
    console.print("[dim]Next → python 03_vector_db/run.py[/dim]\n")
