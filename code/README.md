# Support Triage Agent

Terminal-based agent that triages support tickets across **HackerRank**, **Claude**, and **Visa** using a hybrid agentic-RAG pipeline grounded in the local corpus under `data/`.

## Approach

**Stack**

- **LLM:** Claude Sonnet 4.6 (`claude-sonnet-4-6`) via `langchain-anthropic`, with Anthropic prompt caching on the system prompt.
- **Agent loop:** `langchain.agents.create_agent` (the primitive `deepagents` is built on; chosen here to avoid bundled filesystem/exec/subagent tools we don't need).
- **Retrieval:** hybrid BM25 + dense (OpenAI `text-embedding-3-large`, 3072d) fused via Reciprocal Rank Fusion, then reranked with Cohere `rerank-v3.5`.
- **Vector store:** LanceDB (local, persisted under `data/index/lance/`).
- **Classifier:** Claude Haiku 4.5 for the short-circuit `product_area` label, cached on disk.
- **Safety middleware:** prompt-injection refusal + multilingual ticket normalization. Strict citation guard runs post-hoc.
- **TUI:** Textual (`DataTable` + `RichLog` inspector). Optional — headless is the default.

**Architecture**

A single `support_kb` tool gives the agent three modes — `search`, `read`, `grep` — and the agent decides per call which to use, what `top_k` to ask for, what filters to apply, and whether to rerank. The agent calls `search` first, `read`s the most relevant article, then cites that path. A pre-LLM rule layer short-circuits trivial cases (pleasantries, prompt injection, code-generation requests, and tickets too vague to triage) so they never hit the model; their `product_area` is filled in by a Haiku classification call over the fixed label set. After the agent produces its structured `SupportTicketDecision`, a citation guard drops any cited path the agent did not actually `read`, downgrades unverifiable replies to `escalated`, and an escalation-trim swaps overlong escalation responses for a canned one-liner.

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

### Required env vars

| Variable | Purpose |
| --- | --- |
| `ANTHROPIC_API_KEY` | Claude Sonnet 4.6 (agent) + Haiku 4.5 (classifier) |
| `OPENAI_API_KEY` | text-embedding-3-large (corpus + query embeddings) |
| `COHERE_API_KEY` | rerank-v3.5 (reranker) |
| `COHERE_BASE_URL` (optional) | override Cohere endpoint |
| `COHERE_RERANK_MODEL` (optional) | override reranker model id |

### Build the index (one-time)

```bash
python code/main.py --build-index
```

Embeds all 700+ docs in `data/{hackerrank,claude,visa}/` to LanceDB (`data/index/lance/`) and creates the BM25 FTS index. ~30s on a typical laptop. If you skip this step, `--run` will build the index automatically on first invocation.

## Run

Headless (writes `support_tickets/output.csv` and stdout progress):

```bash
python code/main.py --run                # all 29 rows of support_tickets.csv
python code/main.py --run --sample       # 10 rows of sample_support_tickets.csv
python code/main.py --run --row 26       # one row only (debug)
```

Interactive TUI:

```bash
python code/main.py --tui
```

Optional company prefix (`hackerrank:`, `claude:`, `visa:`) routes the retrieval filter; no prefix leaves company empty.

Eval a sample run against ground truth:

```bash
python code/runner/eval_sample.py
```
