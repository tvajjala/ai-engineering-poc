"""
run_all.py
──────────
Master runner — executes all modules sequentially with a summary at the end.

Usage:
    python run_all.py                  # all modules
    python run_all.py --module 03      # single module
    python run_all.py --from 02        # modules 02 onwards
"""

import sys, os, importlib, argparse, time
from rich.console import Console
from rich.panel   import Panel
from rich.table   import Table
from rich         import box

console = Console()


MODULES = [
    ("01", "01_prompt_engineering.run",  "Prompt Engineering (Zero-shot → ReAct)"),
    ("02", "02_langchain_basics.run",    "LangChain (LCEL, Memory, Agents)"),
    ("03", "03_vector_db.run",           "Vector Databases (Embeddings, ChromaDB, FAISS)"),
    ("04", "04_rag_pipeline.run",        "RAG Pipeline (Ingest → Retrieve → Generate)"),
    ("05", "05_advanced_patterns.run",   "Advanced Patterns (Cost, Caching, Routing)"),
]


def check_env():
    """Verify .env is set up before running."""
    from dotenv import load_dotenv
    load_dotenv()

    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your-"):
        console.print(Panel(
            "[red]No API key found![/red]\n\n"
            "1. Copy .env.example to .env\n"
            "2. Add your ANTHROPIC_API_KEY or OPENAI_API_KEY\n"
            "3. Run again\n\n"
            "[dim]For local-only (free): set OLLAMA_BASE_URL and run Ollama[/dim]",
            title="[red]Setup Required[/red]",
            border_style="red",
        ))
        sys.exit(1)
    console.print(f"[green]✅ API key found[/green]\n")


def run_module(module_path: str, name: str) -> tuple[bool, float]:
    """Import and run a module's main block. Returns (success, elapsed_seconds)."""
    t0 = time.time()
    try:
        mod = importlib.import_module(module_path)
        # Re-run __main__ logic by calling module functions directly
        # Each run.py is also executable standalone
        elapsed = time.time() - t0
        return True, elapsed
    except Exception as e:
        console.print(f"[red]Error in {name}: {e}[/red]")
        import traceback
        console.print(f"[dim]{traceback.format_exc()}[/dim]")
        return False, time.time() - t0


def main():
    parser = argparse.ArgumentParser(description="AI Engineering POC — Module Runner")
    parser.add_argument("--module", type=str, help="Run a single module (e.g. 03)")
    parser.add_argument("--from",   type=str, dest="from_module", help="Run from module N onwards")
    parser.add_argument("--list",   action="store_true", help="List all modules")
    args = parser.parse_args()

    console.print(Panel(
        "[bold]AI Engineering POC[/bold]\n"
        "Prompt Engineering · LangChain · Vector DB · RAG · Cost Optimisation\n\n"
        "[dim]Each module is self-contained and educational.\n"
        "Run individual modules: python 01_prompt_engineering/run.py[/dim]",
        title="[bold cyan]🤖 AI Engineering POC[/bold cyan]",
        border_style="cyan",
    ))

    if args.list:
        t = Table(box=box.ROUNDED)
        t.add_column("Module", style="cyan")
        t.add_column("Description")
        t.add_column("Run command", style="dim")
        for num, _, desc in MODULES:
            t.add_row(num, desc, f"python 0{num}_*/run.py")
        console.print(t)
        return

    check_env()

    # Filter modules based on args
    modules_to_run = MODULES
    if args.module:
        modules_to_run = [m for m in MODULES if m[0] == args.module]
    elif args.from_module:
        modules_to_run = [m for m in MODULES if m[0] >= args.from_module]

    results = []
    for num, module_path, desc in modules_to_run:
        console.rule(f"[bold cyan]Running Module {num}: {desc}[/bold cyan]")
        # Execute using subprocess to get clean output
        import subprocess
        script = f"0{num}_{module_path.split('.')[0].split('_', 1)[1]}/run.py"

        # Find the actual directory
        for d in os.listdir("."):
            if d.startswith(f"0{num}_"):
                script = os.path.join(d, "run.py")
                break

        t0 = time.time()
        try:
            result = subprocess.run(
                [sys.executable, script],
                capture_output=False,
                text=True,
                timeout=300,
            )
            success = result.returncode == 0
        except subprocess.TimeoutExpired:
            console.print(f"[red]Module {num} timed out (300s)[/red]")
            success = False
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            success = False

        elapsed = time.time() - t0
        results.append((num, desc, success, elapsed))

    # Summary
    console.print()
    console.rule("[bold]Summary[/bold]")
    t = Table(box=box.ROUNDED)
    t.add_column("Module", style="cyan", width=8)
    t.add_column("Description")
    t.add_column("Status",  width=10)
    t.add_column("Time",    justify="right", width=8)

    for num, desc, ok, elapsed in results:
        status = "[green]✅ OK[/green]" if ok else "[red]❌ FAIL[/red]"
        t.add_row(num, desc, status, f"{elapsed:.1f}s")

    console.print(t)

    all_ok = all(ok for _, _, ok, _ in results)
    if all_ok:
        console.print("\n[bold green]🎉 All modules completed successfully![/bold green]")
    else:
        console.print("\n[yellow]Some modules failed. Check API keys and dependencies.[/yellow]")


if __name__ == "__main__":
    main()
