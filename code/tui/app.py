"""Interactive TUI: chat-style REPL for the support triage agent.

Layout:
  +---------------------------------------------------+
  | RichLog: scrolling conversation (queries + traces |
  |          + decisions)                             |
  +---------------------------------------------------+
  | Input: type a ticket, Enter to send               |
  +---------------------------------------------------+

Optional company prefix (case-insensitive) for routing the retrieval filter:
  hackerrank: <text>   claude: <text>   visa: <text>

CSV batch processing lives on the headless `--run` path; this TUI does not
read or write the output CSV.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Footer, Header, Input, RichLog, Static

import config
from runner.csv_io import Ticket
from runner.pipeline import process_ticket


_COMPANY_PREFIXES: dict[str, str] = {
    "hackerrank": "HackerRank",
    "claude": "Claude",
    "visa": "Visa",
}


def _parse_input(raw: str) -> tuple[str, str]:
    """Return (company, issue). Empty company means "Unknown / cross-domain"."""
    s = raw.strip()
    head, sep, rest = s.partition(":")
    if sep and head.strip().lower() in _COMPANY_PREFIXES:
        return _COMPANY_PREFIXES[head.strip().lower()], rest.strip()
    return "", s


def _trim_args(args: Any, max_len: int = 90) -> str:
    text = repr(args)
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


class TriageApp(App):
    CSS = """
    Screen { layout: vertical; }
    #history { height: 1fr; border: round $accent; }
    #input_row { height: 3; padding: 0 1; }
    #status_bar { height: 1; dock: bottom; padding: 0 1; background: $primary 10%; }
    Input { margin: 0; }
    """

    BINDINGS = [
        Binding("ctrl+c", "quit", "quit", show=False),
        Binding("q", "maybe_quit", "quit"),
        Binding("ctrl+l", "clear_history", "clear"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._msg_counter: int = 0
        self._busy: bool = False
        self._run_dir: Path = config.RUNS_DIR / f"tui_{time.strftime('%Y%m%dT%H%M%S')}"

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield RichLog(id="history", wrap=True, highlight=True, markup=True)
        with Vertical(id="input_row"):
            yield Input(
                placeholder='Type a ticket. Optional prefix "hackerrank:" / "claude:" / "visa:". Enter to send.',
                id="issue",
            )
        yield Static("Ready. Type a ticket and press Enter. Ctrl+L clears, q quits.", id="status_bar")
        yield Footer()

    def on_mount(self) -> None:
        self._run_dir.mkdir(parents=True, exist_ok=True)
        log = self.query_one("#history", RichLog)
        log.write(Text("Support Triage Agent — interactive mode", style="bold cyan"))
        log.write(Text(f"Per-message traces will be written under {self._run_dir}", style="dim"))
        log.write(Text("─" * 60, style="dim"))
        self.query_one("#issue", Input).focus()

    # -- actions ---------------------------------------------------------- #

    def action_clear_history(self) -> None:
        self.query_one("#history", RichLog).clear()
        self._set_status("Cleared. Ready for the next ticket.")

    def action_maybe_quit(self) -> None:
        # Don't quit if the user is mid-typing a 'q' inside the Input.
        focused = self.focused
        if isinstance(focused, Input):
            return
        self.exit()

    # -- input submission ------------------------------------------------- #

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "issue":
            return
        if self._busy:
            self.bell()
            return
        raw = event.value
        event.input.value = ""
        if not raw or not raw.strip():
            return

        company, issue = _parse_input(raw)
        self._msg_counter += 1
        ticket = Ticket(
            row_index=self._msg_counter,
            issue=issue,
            subject="",
            company=company,
        )

        log = self.query_one("#history", RichLog)
        label = company if company else "—"
        log.write(Text(f"> [{label}] {issue}", style="bold magenta"))

        self._busy = True
        event.input.disabled = True
        self._set_status(f"Thinking… (msg #{self._msg_counter})")

        self._run_one(ticket)

    # -- worker ----------------------------------------------------------- #

    @work(thread=True, exclusive=True)
    def _run_one(self, ticket: Ticket) -> None:
        local_trace: list[dict] = []

        def cb(kind: str, payload: dict) -> None:
            if kind == "start":
                return
            if kind == "rule":
                self.call_from_thread(self._on_rule, payload.get("reason", ""))
            elif kind == "tool":
                local_trace.append(payload)
                self.call_from_thread(self._on_tool, payload)
            elif kind == "done":
                self.call_from_thread(
                    self._on_done,
                    payload["decision"],
                    payload["elapsed_s"],
                    payload["tool_calls"],
                )
            elif kind == "error":
                self.call_from_thread(self._on_error, payload.get("message", ""))

        try:
            process_ticket(ticket, on_event=cb, run_dir=self._run_dir)
        except Exception as e:  # noqa: BLE001
            self.call_from_thread(self._on_error, f"{type(e).__name__}: {e}")
        finally:
            self.call_from_thread(self._on_finish)

    # -- UI handlers (main thread) --------------------------------------- #

    def _on_rule(self, reason: str) -> None:
        log = self.query_one("#history", RichLog)
        log.write(Text(f"[rule:{reason}]", style="yellow"))

    def _on_tool(self, entry: dict) -> None:
        log = self.query_one("#history", RichLog)
        mode = entry.get("mode", "?")
        args = _trim_args(entry.get("args"))
        summary = entry.get("result_summary", "")
        log.write(Text(f"[tool] {mode}({args}) -> {summary}", style="dim"))

    def _on_done(self, decision: dict, elapsed_s: float, tool_calls: int) -> None:
        log = self.query_one("#history", RichLog)
        header = (
            f"── Decision ({decision.get('status')} / "
            f"{decision.get('request_type')} / "
            f"{decision.get('product_area')}, "
            f"{tool_calls} tool calls, {elapsed_s:.1f}s) ──"
        )
        log.write(Text(header, style="bold green"))
        response = decision.get("response", "")
        if response:
            log.write(response)
        justification = decision.get("justification", "")
        if justification:
            log.write(Text("Justification: ", style="bold") + Text(justification))
        cited = decision.get("cited_paths") or []
        if cited:
            log.write(Text("Cited:", style="bold"))
            for p in cited:
                log.write(f"  {p}")
        log.write(Text("─" * 60, style="dim"))

    def _on_error(self, message: str) -> None:
        log = self.query_one("#history", RichLog)
        log.write(Text(f"[ERROR] {message}", style="bold red"))
        log.write(Text("─" * 60, style="dim"))

    def _on_finish(self) -> None:
        self._busy = False
        inp = self.query_one("#issue", Input)
        inp.disabled = False
        inp.focus()
        self._set_status("Ready. Type a ticket and press Enter. Ctrl+L clears, q quits.")

    def _set_status(self, text: str) -> None:
        self.query_one("#status_bar", Static).update(text)


def run_tui() -> None:
    TriageApp().run()
