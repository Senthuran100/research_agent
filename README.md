# Multi-Agent AI Research Assistant

A local assistant that answers questions from your own documents, cites its sources and reviews its answer before showing it. Written in plain Python to learn how multi-agent systems work.

## How it works

```
Question -> Supervisor -> Researcher / Writer / Critic -> Answer
```

| Agent | Job |
|---|---|
| Supervisor | Chooses the next step, within rules set in code |
| Researcher | Calls tools to gather evidence |
| Writer | Drafts an answer from that evidence, with file citations |
| Critic | Approves the draft or returns feedback |

The agents share one `State` object and do not call each other directly.

Researcher tools: `search_documents`, `list_documents`, `read_document`.

## Tech stack

- Python 3.12
- Ollama: `qwen3.5:4b` (chat) and `nomic-embed-text` (embeddings)
- ChromaDB (vector store)

## Project structure

```
research_agents/
├── docs/            # your .txt and .md files
├── llm.py           # model calls
├── tools.py         # ingestion and tools
├── agents.py        # state and agents
├── main.py          # orchestration loop
└── requirements.txt
```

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

## Usage

Add documents to `docs/`, then:

```bash
python3 main.py ingest   # run again after adding or editing documents
python3 main.py          # ask questions; press Enter on an empty line to quit
```

To try a different model:

```bash
ollama pull qwen3.5:9b
MODEL=qwen3.5:9b python3 main.py
```

## Limitations

- Reads only `.txt` and `.md` files directly inside `docs/`.
- `read_document` returns only the first 4,000 characters of a file.
- Deleted or renamed files stay in the index. Delete `chroma_db/` and ingest again.
- No web search and no memory between questions.
- The critic uses the same model as the writer, so it can miss mistakes.

## Troubleshooting

`BaseSettings has been moved` when importing ChromaDB: seen with Python 3.15. Recreate `.venv` with Python 3.12.

## Roadmap

- [x] Core multi-agent system with tool calling
- [ ] Evaluation
- [ ] LangGraph version
- [ ] Streamlit interface