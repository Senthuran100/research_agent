"""Run the research assistant."""
import sys

from agents import State, critic, researcher, supervisor, writer
from tools import collection, ingest

WORKERS = {"research": researcher, "write": writer, "critique": critic}


def run(question: str, max_steps: int = 10) -> State:
    state = State(question)
    for step in range(1, max_steps + 1):
        action = supervisor(state)
        if action == "finish":
            break
        print(f"  step {step}: {action}")
        seen = len(state.calls)
        WORKERS[action](state)
        for call in state.calls[seen:]:
            print(f"    tool: {call}")
        if action == "critique":
            print(f"    approved={state.approved}: {state.feedback}")
    return state


if __name__ == "__main__":
    if sys.argv[1:] == ["ingest"]:
        print(f"Stored {ingest()} chunks")
    elif not collection.count():
        print("No documents stored. Run: python3 main.py ingest")
    else:
        while question := input("\nQuestion (Enter to quit): ").strip():
            state = run(question)
            if not state.approved:
                print("\nWARNING: this answer did not pass review.")
            print("\n" + (state.draft or "No answer produced."))