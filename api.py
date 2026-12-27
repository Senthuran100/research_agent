"""HTTP API for the research assistant."""
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graph_app import run
from tools import collection

app = FastAPI(title="Research Assistant")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Answer(BaseModel):
    answer: str
    approved: bool
    tools_used: list[str]
    seconds: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": collection.count()}


@app.post("/ask", response_model=Answer)
def ask(body: Question) -> Answer:
    if not collection.count():
        raise HTTPException(409, "No documents stored. Run: python3 main.py ingest")
    start = time.time()
    try:
        state = run(body.question)
    except Exception as error:
        print(f"Agent run failed: {error!r}")
        raise HTTPException(500, "The assistant failed. Check the server log.")
    return Answer(
        answer=state.draft or "No answer produced.",
        approved=state.approved,
        tools_used=state.calls,
        seconds=round(time.time() - start, 1),
    )