"""
MODULE 01 — Prompt Engineering (Basics → Advanced)
═══════════════════════════════════════════════════════════════════════════════

CONCEPTS COVERED:
  01a  Zero-shot prompting       — just ask, no examples
  01b  Few-shot prompting        — steer format/style with examples
  01c  System prompts            — persona + constraint injection
  01d  Chain-of-Thought (CoT)    — step-by-step reasoning for accuracy
  01e  ReAct pattern             — Reason+Act loop (foundation of agents)
  01f  Prompt templates          — parameterise prompts, kill duplication
  01g  Structured output         — JSON output via Pydantic + OutputParser

REFERENCES:
  📖 O'Reilly: "Prompt Engineering for LLMs" — Berryman & Ziegler
       https://learning.oreilly.com/library/view/prompt-engineering-for/9781098153427/
  📖 O'Reilly: "Developing Apps with GPT-4 and ChatGPT" — Caelen & Boney
       https://learning.oreilly.com/library/view/developing-apps-with/9781098152475/
  🎬 YouTube: DeepLearning.AI Prompt Engineering Course
       https://youtu.be/9cBVkK1bVpk
  🎬 YouTube: Prompt Engineering Guide (Dair.ai)
       https://youtu.be/eTiKbDMTfx0

COST INSIGHT (read before coding anything):
  Prompt engineering is the CHEAPEST optimisation available.
  A well-crafted prompt typically:
    • Cuts output tokens 30-60% (be specific about length/format)
    • Eliminates retry loops from parse failures (structured output)
    • Removes follow-up calls (ask for everything you need up front)
  Do prompt engineering BEFORE touching infrastructure.
═══════════════════════════════════════════════════════════════════════════════
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    PromptTemplate,
)
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field

from utils.llm_client import get_langchain_llm
from utils.console    import (
    section, concept, prompt_display, response_display,
    code_block, cost_table, console
)


# ─────────────────────────────────────────────────────────────────────────────
# 01a — Zero-Shot
# ─────────────────────────────────────────────────────────────────────────────
def demo_zero_shot(llm):
    section("01a — Zero-Shot Prompting", "Ask directly — no examples provided.")
    concept("Zero-Shot", (
        "The model answers using only its pre-trained knowledge.\n"
        "Output format is unpredictable — the model chooses its own structure.\n\n"
        "✅ Best for: simple, well-defined tasks in the model's training distribution\n"
        "⚠️  Risk: inconsistent output format → downstream parsing failures"
    ))

    prompt = "Explain what an OCI Fault Domain is in 2 sentences, for a new cloud engineer."
    prompt_display(prompt)
    result = llm.invoke(prompt)
    response_display(result.content)


# ─────────────────────────────────────────────────────────────────────────────
# 01b — Few-Shot
# ─────────────────────────────────────────────────────────────────────────────
def demo_few_shot(llm):
    section("01b — Few-Shot Prompting", "Show examples to steer format and style.")
    concept("Few-Shot", (
        "Embed 2–5 input/output pairs before your real question.\n"
        "The model pattern-matches your examples — you control format without code.\n\n"
        "COST REDUCTION:\n"
        "  • Precise format → shorter outputs, no post-processing surprises\n"
        "  • Eliminates correction round-trips (~2× API calls saved per task)\n"
        "  • 3 good examples beat a 300-word instruction paragraph\n\n"
        "📖 Rule of thumb: if you catch yourself writing >2 sentences of output\n"
        "   format instructions, replace them with 3 examples instead."
    ))

    examples = [
        {"input": "LPG",  "output": "Local Peering Gateway — connects two VCNs in the same region/tenancy without leaving Oracle's network."},
        {"input": "DRG",  "output": "Dynamic Routing Gateway — hub router enabling VCN-to-on-premises and cross-region connectivity."},
        {"input": "NSG",  "output": "Network Security Group — stateful rules scoped to specific VNICs, not entire subnets."},
    ]

    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "{input}"),
        ("ai",    "{output}"),
    ])

    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples,
    )

    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an OCI networking expert. Define the given term in one concise sentence."),
        few_shot_prompt,
        ("human", "{input}"),
    ])

    chain = final_prompt | llm | StrOutputParser()

    for term in ["CPG", "IGW", "SGW"]:
        prompt_display(f"Term: {term}")
        result = chain.invoke({"input": term})
        response_display(result)


# ─────────────────────────────────────────────────────────────────────────────
# 01c — System Prompts
# ─────────────────────────────────────────────────────────────────────────────
def demo_system_prompts(llm):
    section("01c — System Prompts", "Inject persona, scope, and constraints at the top level.")
    concept("System Prompts", (
        "System messages set the 'operating context' before any user interaction.\n"
        "They persist across the conversation and are weighted higher than user turns.\n\n"
        "COMPONENTS OF AN EFFECTIVE SYSTEM PROMPT:\n"
        "  1. Role/Persona    — 'You are a senior OCI SRE'\n"
        "  2. Scope           — 'Only answer OCI operational questions'\n"
        "  3. Output format   — 'Always respond in bullet points'\n"
        "  4. Constraints     — 'Do not suggest console workarounds; use CLI only'\n"
        "  5. Tone            — 'Be terse; assume the user is an expert'\n\n"
        "COST TIP: Put static context (docs, policy) in the system prompt when using\n"
        "prompt caching — cached prefix tokens cost ~10% of normal input pricing."
    ))

    # Same question, three different system prompts → very different responses
    question = "How should I respond if an OCI instance goes into an UNKNOWN state?"

    for persona, system_msg in [
        ("Junior-Friendly", "You are a patient OCI support engineer. Explain clearly with numbered steps. Assume the user is new to cloud."),
        ("Expert SRE",      "You are a senior OCI SRE. Be terse. Use CLI commands. Skip obvious steps."),
        ("Risk-Focused",    "You are an OCI risk officer. Respond only with business impact and escalation criteria. No technical steps."),
    ]:
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            ("human",  "{q}"),
        ])
        chain = prompt | llm | StrOutputParser()
        console.print(f"\n[bold magenta]Persona: {persona}[/bold magenta]")
        prompt_display(f"System: {system_msg}\n\nQuestion: {question}")
        result = chain.invoke({"q": question})
        response_display(result, label=f"🤖 {persona} Response")


# ─────────────────────────────────────────────────────────────────────────────
# 01d — Chain-of-Thought
# ─────────────────────────────────────────────────────────────────────────────
def demo_chain_of_thought(llm):
    section("01d — Chain-of-Thought (CoT)", "Force step-by-step reasoning for accuracy.")
    concept("Chain-of-Thought", (
        "Adding 'think step by step' dramatically improves accuracy on multi-step problems.\n\n"
        "WHY IT WORKS (mechanistically):\n"
        "  Transformers are autoregressive — each token is conditioned on all previous tokens.\n"
        "  By generating intermediate reasoning steps, the model 'remembers' sub-results\n"
        "  in the context window rather than trying to compute everything in one forward pass.\n\n"
        "TRADEOFF:\n"
        "  ✅ Accuracy: +10–40% on math, logic, multi-step diagnosis\n"
        "  ⚠️  Cost:    +2–4× output tokens (only use when correctness > cost)\n\n"
        "📖 Paper: 'Chain-of-Thought Prompting Elicits Reasoning in LLMs' — Wei et al. 2022\n"
        "   https://arxiv.org/abs/2201.11903"
    ))

    question = (
        "An OCI instance pool starts with 3 instances. "
        "A scale-out policy fires at 80% CPU and adds 2 instances. "
        "A scale-in policy fires at 20% CPU and removes 1 instance. "
        "Scale-out fires twice, then scale-in fires once. "
        "How many instances are in the pool?"
    )

    basic = ChatPromptTemplate.from_messages([
        ("system", "Answer in one sentence."),
        ("human",  "{q}"),
    ])

    cot = ChatPromptTemplate.from_messages([
        ("system", "Think through this step by step, writing out each calculation, then state your final answer."),
        ("human",  "{q}"),
    ])

    console.print("[yellow]WITHOUT Chain-of-Thought:[/yellow]")
    r1 = (basic | llm | StrOutputParser()).invoke({"q": question})
    response_display(r1, "Without CoT")

    console.print("[yellow]WITH Chain-of-Thought:[/yellow]")
    r2 = (cot | llm | StrOutputParser()).invoke({"q": question})
    response_display(r2, "With CoT")


# ─────────────────────────────────────────────────────────────────────────────
# 01e — Structured Output
# ─────────────────────────────────────────────────────────────────────────────
def demo_structured_output(llm):
    section("01e — Structured Output (Pydantic + JsonOutputParser)",
            "Get parseable data, not free text.")
    concept("Output Parsers", (
        "Problem: LLM returns free text → your downstream code breaks.\n\n"
        "Solution:\n"
        "  1. Define a Pydantic model for the expected structure\n"
        "  2. JsonOutputParser injects format instructions into the prompt\n"
        "  3. LLM outputs JSON matching your schema\n"
        "  4. Parser converts JSON → Python dict automatically\n\n"
        "COST REDUCTION:\n"
        "  • No retry loops from parse failures (each retry = full API call)\n"
        "  • No post-processing LLM call ('reformat that as JSON')\n"
        "  • Predictable output length → easier to estimate cost per call\n\n"
        "PRODUCTION TIP: Add retry logic with langchain's OutputFixingParser\n"
        "as a fallback — it auto-corrects malformed JSON with a second call."
    ))

    class OCIMaintenanceEvent(BaseModel):
        event_type:  str = Field(description="Type of OCI maintenance event")
        impact:      str = Field(description="Impact on running workloads: one sentence")
        action:      str = Field(description="Recommended operator action")
        urgency:     str = Field(description="Urgency level: low | medium | high | critical")
        max_downtime_minutes: int = Field(description="Typical maximum downtime in minutes, 0 if live migration")

    parser = JsonOutputParser(pydantic_object=OCIMaintenanceEvent)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an OCI operations expert. Output valid JSON only, no preamble."),
        ("human",  "Describe this OCI maintenance event type: {event_type}\n\n{format_instructions}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser

    for event in ["Live Migration", "Reboot Migration", "Stop/Start Migration"]:
        prompt_display(f"Event: {event}")
        result = chain.invoke({"event_type": event})
        response_display(json.dumps(result, indent=2))


# ─────────────────────────────────────────────────────────────────────────────
# 01f — ReAct Pattern
# ─────────────────────────────────────────────────────────────────────────────
def demo_react_pattern(llm):
    section("01f — ReAct Pattern (Reasoning + Acting)",
            "The conceptual foundation of all LangChain agents.")
    concept("ReAct", (
        "ReAct = Reason → Act → Observe → Reason → Act → ... → Final Answer\n\n"
        "The model interleaves:\n"
        "  THOUGHT     — reasoning about what to do next\n"
        "  ACTION      — calling a tool with specific inputs\n"
        "  OBSERVATION — the tool's return value\n\n"
        "This loop continues until the model has enough info to answer.\n\n"
        "WHY IT REDUCES COST vs. brute force:\n"
        "  • Agent stops calling tools (and the LLM) once it has the answer\n"
        "  • A fixed chain always runs ALL steps regardless of necessity\n"
        "  • ReAct agents skip expensive steps when simple ones suffice\n\n"
        "📖 Paper: 'ReAct: Synergizing Reasoning and Acting in LLMs' — Yao et al.\n"
        "   https://arxiv.org/abs/2210.03629\n"
        "⚙️  Module 02 shows how LangChain's AgentExecutor implements this automatically."
    ))

    system = """You are an OCI operations assistant using the ReAct pattern.
For each question, follow this EXACT format:

Thought: <reason about what you need to find out>
Action: <tool_name(param=value)>
Observation: <I will simulate the tool result here>
... (repeat as needed)
Thought: I now have enough information to answer.
Final Answer: <your clear, concise answer>

Available tools:
  check_instance_health(instance_id)     → returns: RUNNING | STOPPED | UNKNOWN
  list_maintenance_events(instance_id)   → returns scheduled maintenance list
  get_fault_domain(instance_id)          → returns: FAULT-DOMAIN-1 | 2 | 3
  check_vnic_status(instance_id)         → returns VNIC attachment state
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human",  "{question}"),
    ])

    question = "Diagnose why instance ocid1.instance.oc1.iad.abc123 might be unreachable over SSH."
    prompt_display(question)
    result = (prompt | llm | StrOutputParser()).invoke({"question": question})
    response_display(result)

    console.print("[dim]👆 Notice the Thought/Action/Observation loop above.\n"
                  "   Module 02 shows AgentExecutor wiring REAL tools into this pattern.[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    console.print("\n[bold magenta]══════════════════════════════════════════════[/bold magenta]")
    console.print("[bold magenta]  MODULE 01 — Prompt Engineering              [/bold magenta]")
    console.print("[bold magenta]══════════════════════════════════════════════[/bold magenta]\n")

    llm = get_langchain_llm()  # Anthropic Haiku by default

    demo_zero_shot(llm)
    demo_few_shot(llm)
    demo_system_prompts(llm)
    demo_chain_of_thought(llm)
    demo_structured_output(llm)
    demo_react_pattern(llm)

    console.print("\n[bold green]✅ Module 01 complete.[/bold green]")
    console.print("[dim]Next → python 02_langchain_basics/run.py[/dim]\n")
