"""Document ingestion and the tools the researcher can call."""
from pathlib import Path

import chromadb
import ollama

DOCS = Path("docs")
EMBED_MODEL = "nomic-embed-text"
collection = chromadb.PersistentClient(path="chroma_db").get_or_create_collection("research")


def embed(texts: list[str]) -> list[list[float]]:
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]


def files() -> dict[str, Path]:
    return {p.name: p for p in DOCS.glob("*") if p.suffix.lower() in {".txt", ".md"}}


def ingest(size: int = 1000, overlap: int = 150) -> int:
    total = 0
    for name, path in files().items():
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks = [text[i:i + size] for i in range(0, len(text), size - overlap)]
        if not chunks:
            continue
        collection.delete(where={"source": name})  # remove old chunks first
        collection.add(
            ids=[f"{name}:{n}" for n in range(len(chunks))],
            documents=chunks,
            embeddings=embed(chunks),
            metadatas=[{"source": name}] * len(chunks),
        )
        total += len(chunks)
    return total


def search_documents(query: str) -> str:
    """Search the documents for passages relevant to a query.

    Args:
        query: What to look for.
    """
    result = collection.query(query_embeddings=embed([query]), n_results=4)
    pairs = zip(result["documents"][0], result["metadatas"][0])
    return "\n\n".join(f"[{m['source']}] {d}" for d, m in pairs) or "No results."


def list_documents() -> str:
    """List the names of all available documents."""
    return "\n".join(files()) or "No documents."


def read_document(name: str) -> str:
    """Read the start of one document.

    Args:
        name: Exact file name, as returned by list_documents.
    """
    path = files().get(name)
    if path is None:
        return f"No document called {name}."
    return f"[{name}] " + path.read_text(encoding="utf-8", errors="ignore")[:4000]


TOOLS = {f.__name__: f for f in (search_documents, list_documents, read_document)}