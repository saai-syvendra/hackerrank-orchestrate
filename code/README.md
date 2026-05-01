# Support Triage Agent

Terminal-based agent that triages support tickets across **HackerRank**, **Claude**, and **Visa** using a hybrid agentic-RAG pipeline grounded in the local corpus under `data/`.

## Stack

- **LLM:** Claude Sonnet 4.6 (`claude-sonnet-4-6`) via `langchain-anthropic`.
- **Agent loop:** `langchain.agents.create_agent` (the primitive `deepagents` is built on; chosen here to avoid bundled filesystem/exec/subagent tools we don't need).
- **Retrieval:** hybrid BM25 + dense (OpenAI `text-embedding-3-large`, 3072d) fused via Reciprocal Rank Fusion, then reranked with **Cohere** (`rerank-v3.5`).
- **Vector store:** LanceDB (local, persisted under `data/index/lance/`).
- **Safety middleware:** prompt-injection refusal + multilingual ticket normalization. Citation guard runs post-hoc.
- **TUI:** Textual (`DataTable` + `RichLog` inspector). Optional — headless is the default.

## Architecture (1-paragraph summary)

A single `support_kb` tool gives the agent three modes — `search`, `read`, `grep` — and the agent decides per call which to use, what `top_k` to ask for, what filters to apply, and whether to rerank. The agent calls `search` first, `read`s the most relevant article, then cites that path. A pre-LLM rule layer short-circuits trivial cases (pleasantries, prompt injection, code-generation requests, and tickets too vague to triage) so they never hit the model. After the agent produces its structured `SupportTicketDecision`, a strict citation guard drops any cited path the agent did not actually `read`, downgrades unverifiable replies to `escalated`, and a final escalation-trim swaps overlong escalation responses for a canned one-liner.

## Phase L improvements

- **Strict citation guard** (`agent/middleware/citation_guard.py`): every entry in `cited_paths` must come from a `read` tool call. Unread citations are dropped. If a `replied` non-`invalid` decision has no verified citations and no read at all, it's downgraded to `escalated`. Diagnostics (`_dropped_citations`, `_citation_mismatch`) live in the trace JSON, not in the public CSV.
- **No hardcoded post-hoc routing.** The previous `_intent_override` was deleted; product_area is now driven entirely by contrastive examples in the system prompt (folder-vs-intent: `conversation_management → privacy`, `consumer → travel_support`, `account_settings → community`, etc.).
- **Escalation contract.** System prompt mandates 1-2 sentences / 15-30 words for escalation responses, with bad/good example pairs. `_trim_escalation` enforces a 35-word hard cap; over-long responses get swapped for `ESCALATION_RESPONSE` and the original is preserved in the trace under `_trimmed_response`.
- **Vague-ticket short-circuit.** `_too_vague` catches "it's not working, help" with no company set and escalates pre-LLM (saves an unscoped search call).
- **Anthropic prompt caching.** `SYSTEM_PROMPT` is wrapped in an ephemeral `cache_control` block via langchain-anthropic, so the ~100-line prompt is read from cache on every turn after the first.
- **Haiku-classified short-circuit slugs.** Pre-LLM rule paths (pleasantry, out-of-scope, too_vague, prompt_injection) used to stamp `product_area="general"` and throw away the only signal we had about where the ticket should be filed. They now route through a single Haiku 4.5 classification call (`agent/classifier.py`) over the fixed `KNOWN_LABELS` list. Result is cached on disk by `sha256(company + subject + issue)`. Tight 10s timeout + `general` fallback so a hung classifier never blocks the pipeline. Closed the last sample-eval gap (sample row 7 trivia → `conversation_management`).

## Files

```
code/
├── main.py                          # CLI: --build-index | --run | --tui | --sample
├── config.py                        # paths, model IDs, knobs
├── schema.py                        # Pydantic schemas (output, hits, filters)
├── ingest/
│   ├── parser.py                    # frontmatter + body normalization (HR/Claude/Visa)
│   ├── chunker.py                   # heading- and table-aware splitter
│   ├── product_area.py              # breadcrumb -> product_area slug map
│   └── builder.py                   # build LanceDB table + FTS index
├── retrieval/
│   ├── kb_tool.py                   # the @tool support_kb (search|read|grep)
│   ├── search.py                    # LanceDB hybrid + RRF + Cohere rerank (cached)
│   ├── filters.py                   # typed Filters -> safe SQL WHERE
│   └── reader.py                    # sandboxed read + grep under data/
├── agent/
│   ├── builder.py                   # create_agent wiring (model, tools, middleware, response_format)
│   ├── prompts.py                   # SYSTEM_PROMPT, refusal templates
│   └── middleware/
│       ├── prompt_injection.py     # before_model: short-circuit on injection markers
│       ├── language_normalize.py   # before_model: detect non-English, nudge English queries
│       └── citation_guard.py       # post-hoc: downgrade "replied" w/ no citations to "escalated"
├── runner/
│   ├── pipeline.py                  # pre-LLM hard rules + agent invocation + audit trace
│   ├── csv_io.py                    # input/output CSV
│   └── eval_sample.py               # diff output.csv vs sample_support_tickets.csv ground truth
└── tui/
    └── app.py                       # Textual app
```

## Setup

```bash
cd /path/to/hackerrank-orchestrate-may26

# 1. Create + activate venv (Python 3.11+).
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install deps.
pip install -r code/requirements.txt

# 3. Provide API keys.
cp .env.example .env
$EDITOR .env   # fill ANTHROPIC_API_KEY, OPENAI_API_KEY, COHERE_API_KEY
```

## Build the index (one-time)

```bash
python code/main.py --build-index
```

Embeds all 700+ docs in `data/{hackerrank,claude,visa}/` to LanceDB (`data/index/lance/`) and creates the BM25 FTS index. ~30s on a typical laptop. Embeddings + rerank scores are cached under `data/index/cache/` for reproducible re-runs.

If you skip this step, `--run` will build the index automatically on first invocation.

## Run

Headless (default — writes `support_tickets/output.csv` and stdout progress):

```bash
python code/main.py --run                # all 29 rows of support_tickets.csv
python code/main.py --run --sample       # 10 rows of sample_support_tickets.csv (for tuning)
python code/main.py --run --row 26       # one row only (debug)
```

## Eval against the sample ground truth

After a sample run:

```bash
python code/runner/eval_sample.py
```

Prints a per-row diff for `status`, `request_type`, `product_area` plus a summary line. On the latest pass we score **10/10 status, 10/10 request_type, 7/8 product_area** (the one mismatch is a row where the ground truth label looks inconsistent with the ticket). Also reports two diagnostics that don't affect scoring: response word counts (escalations >30 w, replies >200 w) and `cited_paths` not present as a `read` arg in the latest run dir.

## Interactive TUI

```bash
python code/main.py --tui
```

Chat-style REPL. Type a ticket, press Enter, watch retrieval calls stream and
the structured decision render. Optional company prefix routes the retrieval
filter:

```
hackerrank: my test won't open after sign-in
claude: my conversation got deleted, can I recover private info?
visa: my traveller's cheque was stolen in Lisbon
```

No prefix → company is left empty (the agent treats that as
"Unknown / cross-domain"). The TUI does not read or write the CSV; per-message
JSON traces are still written under `support_tickets/runs/tui_<timestamp>/`.
Press `Ctrl+L` to clear, `q` to quit.

Outputs (headless `--run`):
- `support_tickets/output.csv` — predictions in the required 8-column format.
- `support_tickets/runs/<timestamp>/row_NNN.json` — per-ticket audit trace (tool calls, decision, latency).

## Determinism

- LLM `temperature=0`, fixed model ID (`claude-sonnet-4-6`).
- Query embeddings cached in `data/index/cache/query_embeddings.json`.
- Rerank scores cached in `data/index/cache/rerank_scores.json` (key = `(query, candidate_chunk_ids)`).
- Tickets processed in input order.
- Tie-breaking on RRF scores is `chunk_id` ascending.

A second run on the same inputs reads from cache and produces a byte-identical `output.csv`.

## Required env vars

| Variable | Purpose |
| --- | --- |
| `ANTHROPIC_API_KEY` | Claude Sonnet 4.6 (agent loop) |
| `OPENAI_API_KEY` | text-embedding-3-large (corpus + query embeddings) |
| `COHERE_API_KEY` | rerank-v3.5 (reranker) |
| `COHERE_BASE_URL` (optional) | override Cohere endpoint |
| `COHERE_RERANK_MODEL` (optional) | override reranker model id |

## Output schema

The 8-column `output.csv`:

```
issue, subject, company, response, product_area, status, request_type, justification
```

- `status`: `replied` | `escalated`
- `request_type`: `product_issue` | `feature_request` | `bug` | `invalid`
- `product_area`: lower_snake slug (e.g. `screen`, `privacy`, `travel_support`)
- `response`: user-facing answer (or escalation acknowledgement)
- `justification`: short reasoning trace
