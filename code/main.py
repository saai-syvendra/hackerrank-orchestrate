"""Entry point for the support triage agent.

Usage:
    python code/main.py --build-index           # build LanceDB index from data/
    python code/main.py --run                   # run pipeline on support_tickets.csv (headless, default)
    python code/main.py --tui                   # interactive TUI (chat-style; no CSV)
    python code/main.py --run --sample          # run on sample_support_tickets.csv (10 rows)
    python code/main.py --run --row 5           # run a single row (1-indexed) for debugging
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Make sibling subpackages importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

# .env MUST be loaded before any of our modules import, otherwise config.py
# captures defaults at import time and your overrides don't take effect.
from dotenv import load_dotenv  # noqa: E402
_REPO_ROOT_FOR_ENV = Path(__file__).resolve().parent.parent
_REPO_ENV = _REPO_ROOT_FOR_ENV / ".env"
if _REPO_ENV.exists():
    load_dotenv(_REPO_ENV, override=True)

import click  # noqa: E402

import config  # noqa: E402


def _load_env() -> None:
    """Already loaded at module import; kept as a no-op for backward compatibility."""
    return None


def _check_keys(need_anthropic: bool = True, need_openai: bool = True, need_cohere: bool = True) -> None:
    missing: list[str] = []
    if need_anthropic and not os.getenv("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY")
    if need_openai and not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if need_cohere and not os.getenv("COHERE_API_KEY"):
        missing.append("COHERE_API_KEY")
    if missing:
        sys.stderr.write(
            "Missing env var(s): " + ", ".join(missing) + ".\n"
            "Copy .env.example -> .env at repo root and fill in your keys.\n"
        )
        sys.exit(2)


@click.command()
@click.option("--build-index", "build_index", is_flag=True, help="Build the LanceDB index from data/.")
@click.option("--run", "run_pipeline", is_flag=True, help="Run the agent pipeline on support_tickets.csv.")
@click.option("--sample", "use_sample", is_flag=True, help="Use sample_support_tickets.csv instead of support_tickets.csv.")
@click.option("--tui", is_flag=True, help="Launch the interactive Textual TUI (chat-style; no CSV).")
@click.option("--row", type=int, default=None, help="Run a single 1-indexed row only (debug).")
@click.option("--rebuild", is_flag=True, help="Force rebuild the index even if it already exists.")
def cli(build_index: bool, run_pipeline: bool, use_sample: bool, tui: bool, row: int | None, rebuild: bool) -> None:
    _load_env()
    config.ensure_dirs()

    if build_index or rebuild:
        _check_keys(need_anthropic=False, need_cohere=False)
        from ingest.builder import build_index as do_build
        do_build(force=rebuild)
        click.echo("Index built.")
        if not (run_pipeline or tui):
            return

    if tui:
        # Build index lazily if missing.
        if not config.LANCE_DIR.exists() or not any(config.LANCE_DIR.iterdir()):
            click.echo("Index not found - building it now...")
            _check_keys(need_anthropic=False, need_cohere=False)
            from ingest.builder import build_index as do_build
            do_build(force=False)
        _check_keys()
        if run_pipeline or use_sample or row is not None:
            click.echo(
                "Note: --tui is now an interactive REPL; --run/--sample/--row are ignored. "
                "For batch CSV processing, use `--run` without `--tui`."
            )
        from tui.app import run_tui
        run_tui()
        return

    if run_pipeline:
        # Build index lazily if missing.
        if not config.LANCE_DIR.exists() or not any(config.LANCE_DIR.iterdir()):
            click.echo("Index not found - building it now...")
            _check_keys(need_anthropic=False, need_cohere=False)
            from ingest.builder import build_index as do_build
            do_build(force=False)
        _check_keys()
        input_csv = config.SAMPLE_CSV if use_sample else config.INPUT_CSV
        from runner.pipeline import run_headless
        run_headless(input_csv=input_csv, only_row=row)
        return

    if not (build_index or run_pipeline or tui):
        click.echo(cli.get_help(click.Context(cli)))


if __name__ == "__main__":
    cli()
