# Multi-Agent AI Research Assistant

A local assistant that answers questions from your own documents, cites its sources and reviews its answer before showing it.

## Architecture

```
Streamlit UI -> FastAPI -> LangGraph -> Supervisor -> Researcher / Writer / Critic
```

| Agent | Job |
|---|---|
| Supervisor | Chooses the next step, within rules set in code |
| Researcher | Calls tools to gather evidence |
| Writer | Drafts an answer from that evidence, with file citations |
| Critic | Approves the draft or returns feedback |

The agents share one `State` object. Researcher tools: `search_documents`, `list_documents`, `read_document`.

## Tech stack

Python 3.12, Ollama (`qwen3.5:4b`, `nomic-embed-text`), ChromaDB, LangGraph, FastAPI, Streamlit

## Project structure

| File | Purpose |
|---|---|
| `llm.py` | Model calls |
| `tools.py` | Ingestion and tools |
| `agents.py` | State and agents |
| `main.py` | Plain Python orchestration (terminal) |
| `graph_app.py` | LangGraph orchestration (terminal and API) |
| `api.py` | HTTP API |
| `ui.py` | Web page |
| `eval.py` | Evaluation |
| `docs/` | Your `.txt` and `.md` files |

## Setup (macOS)

Install [Ollama](https://ollama.com/download) and open it. Then, from the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
mkdir -p docs
```

Add documents to `docs/`, then index them:

```bash
python3 main.py ingest   # run again after adding or editing documents
```

## Run the web app

Use two terminals, both with `.venv` active:

```bash
python3 -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
streamlit run ui.py --server.address 127.0.0.1
```

- UI: http://localhost:8501
- API docs: http://127.0.0.1:8000/docs

| Endpoint | Description |
|---|---|
| `GET /health` | Status and number of stored chunks |
| `POST /ask` | Body `{"question": "..."}`. Returns `answer`, `approved`, `tools_used`, `seconds` |

## Run in the terminal

```bash
python3 main.py        # plain Python version
python3 graph_app.py   # LangGraph version
```

## Evaluation

Create `questions.json`:

```json
[{"question": "...", "expected": "..."}]
```

Then run `python3 eval.py`. Results are saved to `results_<model>.csv`, and a later run with the same model overwrites it. `eval.py` imports `run` from `main` or `graph_app`; change that line to choose which version to test. Set `MODEL` to change the agents' model. Check the scores by hand, as the judge is a small model.

## Limitations

- Reads only `.txt` and `.md` files directly inside `docs/`.
- `read_document` returns only the first 4,000 characters.
- Deleted or renamed files stay in the index. Delete `chroma_db/` and ingest again.
- No web search and no memory between questions.
- The API has no authentication. Keep it on `127.0.0.1`.
- The critic uses the same model as the writer, so it can miss mistakes.

## Troubleshooting

- `BaseSettings has been moved`: seen with Python 3.15. Recreate `.venv` with Python 3.12.
- UI cannot reach the API: check that uvicorn is running.

## Do not commit

`.venv/`, `chroma_db/`, `__pycache__/`, `.env`, `docs/`, `questions.json`, `results_*.csv`

## Roadmap

- [x] Multi-agent system with tool calling
- [x] Evaluation script
- [x] LangGraph, FastAPI and Streamlit
- [ ] Web search
- [ ] MCP server