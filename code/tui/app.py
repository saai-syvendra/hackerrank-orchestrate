"""Textual TUI: live ticket-processing dashboard.

Layout:
  +---------------------------+----------------------+
  | DataTable: tickets        | RichLog: trace panel |
  |  status / area / type     | tool calls per row   |
  +---------------------------+----------------------+

Use --tui at run time. Headless mode is the default.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, RichLog, Static

import config
from runner.csv_io import Ticket, append_output_row, init_output_csv, read_tickets
from runner.pipeline import process_ticket


_COLS = ("#", "Company", "Subject", "Status", "Type", "Area", "Tools", "Time")


class TriageApp(App):
    CSS = """
    Screen { layout: vertical; }
    #main { height: 1fr; }
    #table_pane { width: 65%; }
    #trace_pane { width: 35%; }
    DataTable { height: 1fr; }
    RichLog { height: 1fr; border: round $accent; }
    #status_bar { height: 1; dock: bottom; padding: 0 1; background: $primary 10%; }
    """

    BINDINGS = [
        Binding("q", "quit", "quit"),
        Binding("enter", "inspect", "inspect row"),
        Binding("space", "start", "start run"),
    ]

    def __init__(self, input_csv: Path, only_row: int | None = None) -> None:
        super().__init__()
        self.input_csv = input_csv
        self.only_row = only_row
        self.tickets: list[Ticket] = []
        self._traces: dict[int, list[dict]] = {}
        self._decisions: dict[int, dict] = {}
        self._row_keys: dict[int, str] = {}
        self._started = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main"):
            with Vertical(id="table_pane"):
                yield DataTable(id="tickets")
            with Vertical(id="trace_pane"):
                yield RichLog(id="trace", wrap=True, highlight=True, markup=True)
        yield Static("Press SPACE to start, ENTER to inspect, q to quit.", id="status_bar")
        yield Footer()

    def on_mount(self) -> None:
        self.tickets = read_tickets(self.input_csv)
        if self.only_row:
            self.tickets = [t for t in self.tickets if t.row_index == self.only_row]
        table = self.query_one("#tickets", DataTable)
        table.cursor_type = "row"
        for c in _COLS:
            table.add_column(c, key=c)
        for t in self.tickets:
            key = f"r{t.row_index}"
            self._row_keys[t.row_index] = key
            table.add_row(
                str(t.row_index),
                t.company or "None",
                (t.subject or t.issue.split("\n", 1)[0])[:48],
                "queued",
                "",
                "",
                "0",
                "",
                key=key,
            )
        self.query_one("#status_bar", Static).update(
            f"Loaded {len(self.tickets)} ticket(s) from {self.input_csv.name}. SPACE to start."
        )

    def action_start(self) -> None:
        if self._started:
            return
        self._started = True
        init_output_csv(config.OUTPUT_CSV)
        self._run_dir = config.RUNS_DIR / "tui_" + __import__("time").strftime("%Y%m%dT%H%M%S")
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self.process_all()

    def action_inspect(self) -> None:
        table = self.query_one("#tickets", DataTable)
        try:
            cursor = table.cursor_row
            if cursor < 0 or cursor >= len(self.tickets):
                return
            t = self.tickets[cursor]
        except Exception:
            return
        self._render_trace(t.row_index)

    def _render_trace(self, row_idx: int) -> None:
        log = self.query_one("#trace", RichLog)
        log.clear()
        decision = self._decisions.get(row_idx)
        trace = self._traces.get(row_idx, [])
        log.write(Text(f"Row {row_idx}", style="bold magenta"))
        if not decision:
            log.write("(not yet processed)")
            return
        log.write(Text("Decision:", style="bold"))
        for k in ("status", "request_type", "product_area"):
            log.write(f"  {k}: {decision.get(k)}")
        log.write(Text("Response:", style="bold"))
        log.write(decision.get("response", ""))
        log.write(Text("Justification:", style="bold"))
        log.write(decision.get("justification", ""))
        log.write(Text("Cited paths:", style="bold"))
        for p in decision.get("cited_paths", []) or ["(none)"]:
            log.write(f"  {p}")
        log.write(Text("Tool trace:", style="bold"))
        for i, e in enumerate(trace, 1):
            log.write(f"  [{i}] {e['mode']}({e.get('args')}) -> {e['result_summary']}")

    @work(thread=True, exclusive=True)
    def process_all(self) -> None:
        for t in self.tickets:
            local_trace: list[dict] = []
            current_decision: dict[str, Any] = {}

            def cb(kind: str, payload: dict, _t=t, _local=local_trace, _decision=current_decision) -> None:
                if kind == "start":
                    self.call_from_thread(self._set_status, _t.row_index, "running")
                elif kind == "rule":
                    self.call_from_thread(self._set_status, _t.row_index, f"rule:{payload['reason']}")
                elif kind == "tool":
                    _local.append(payload)
                    self.call_from_thread(self._bump_tools, _t.row_index, len(_local))
                elif kind == "done":
                    _decision.update(payload["decision"])
                    self.call_from_thread(self._set_done, _t.row_index, payload["decision"], len(_local), payload["elapsed_s"])
                elif kind == "error":
                    self.call_from_thread(self._set_status, _t.row_index, "error")

            decision = process_ticket(t, on_event=cb, run_dir=self._run_dir)
            self._traces[t.row_index] = local_trace
            self._decisions[t.row_index] = decision
            self.call_from_thread(append_output_row, config.OUTPUT_CSV, t, decision)

        self.call_from_thread(self._update_status_bar, "All rows processed.")

    def _set_status(self, row_idx: int, status: str) -> None:
        table = self.query_one("#tickets", DataTable)
        table.update_cell(self._row_keys[row_idx], "Status", status)

    def _bump_tools(self, row_idx: int, n: int) -> None:
        table = self.query_one("#tickets", DataTable)
        table.update_cell(self._row_keys[row_idx], "Tools", str(n))

    def _set_done(self, row_idx: int, decision: dict, n_tools: int, elapsed_s: float) -> None:
        table = self.query_one("#tickets", DataTable)
        key = self._row_keys[row_idx]
        table.update_cell(key, "Status", decision.get("status", ""))
        table.update_cell(key, "Type", decision.get("request_type", ""))
        table.update_cell(key, "Area", decision.get("product_area", ""))
        table.update_cell(key, "Tools", str(n_tools))
        table.update_cell(key, "Time", f"{elapsed_s:.1f}s")

    def _update_status_bar(self, text: str) -> None:
        self.query_one("#status_bar", Static).update(text)


def run_tui(input_csv: Path, only_row: int | None = None) -> None:
    app = TriageApp(input_csv=input_csv, only_row=only_row)
    app.run()
