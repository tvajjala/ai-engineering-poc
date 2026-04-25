"""
utils/console.py
────────────────
Rich-based pretty printer shared by all demo modules.
Keeps module code clean — all display logic lives here.
"""

import json
from rich.console import Console
from rich.panel   import Panel
from rich.syntax  import Syntax
from rich.table   import Table
from rich         import box

console = Console(highlight=True)


def section(title: str, subtitle: str = ""):
    console.print()
    console.rule(f"[bold cyan]{title}[/bold cyan]")
    if subtitle:
        console.print(f"  [dim italic]{subtitle}[/dim italic]")
    console.print()


def concept(title: str, body: str):
    console.print(Panel(
        body.strip(),
        title=f"[bold yellow]💡 CONCEPT: {title}[/bold yellow]",
        border_style="yellow",
        padding=(1, 2),
    ))
    console.print()


def prompt_display(prompt: str):
    console.print(Panel(
        prompt.strip(),
        title="[bold blue]📝 Prompt[/bold blue]",
        border_style="blue",
    ))


def response_display(response: str, label: str = "🤖 Response"):
    # Pretty-print if JSON
    try:
        parsed = json.loads(response) if isinstance(response, str) else response
        body = json.dumps(parsed, indent=2)
    except Exception:
        body = str(response)
    console.print(Panel(
        body.strip(),
        title=f"[bold green]{label}[/bold green]",
        border_style="green",
    ))
    console.print()


def code_block(code: str, language: str = "python", title: str = ""):
    if title:
        console.print(f"[dim]{title}[/dim]")
    console.print(Syntax(code, language, theme="monokai", line_numbers=True))
    console.print()


def step(number: int, text: str):
    console.print(f"  [bold cyan]Step {number}:[/bold cyan] {text}")


def cost_table(rows: list):
    """
    rows: list of dicts with keys:
        strategy, tokens, cost_usd, savings (optional)
    """
    t = Table(title="💰 Cost Comparison", box=box.ROUNDED, show_lines=True)
    t.add_column("Strategy",  style="cyan",   min_width=30)
    t.add_column("Tokens",    justify="right", style="white")
    t.add_column("Est. Cost", justify="right", style="yellow")
    t.add_column("Savings",   style="green")
    for r in rows:
        t.add_row(
            r["strategy"],
            f"{r['tokens']:,}",
            f"${r['cost_usd']:.5f}",
            r.get("savings", "—"),
        )
    console.print(t)
    console.print()


def similarity_table(results: list):
    """
    results: list of dicts with keys: rank, score, text, source
    """
    t = Table(title="🔍 Similarity Search Results", box=box.SIMPLE_HEAVY)
    t.add_column("Rank",   width=6)
    t.add_column("Score",  justify="right", style="yellow", width=8)
    t.add_column("Source", style="cyan",    width=20)
    t.add_column("Text",   style="white")
    for r in results:
        t.add_row(
            str(r.get("rank", "?")),
            f"{r.get('score', 0):.4f}",
            r.get("source", "—"),
            r.get("text", "")[:120] + ("..." if len(r.get("text","")) > 120 else ""),
        )
    console.print(t)
    console.print()
