"""The same assistant, orchestrated by LangGraph."""
from copy import deepcopy

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from agents import State, critic, researcher, supervisor, writer


def as_node(agent):
    """Adapt our agents: LangGraph nodes return updates to the state."""
    def node(state: State) -> dict:
        updated = deepcopy(state)
        agent(updated)
        return vars(updated)
    return node


ROUTES = {"research": "research", "write": "write",
          "critique": "critique", "finish": END}

builder = StateGraph(State)
builder.add_node("research", as_node(researcher))
builder.add_node("write", as_node(writer))
builder.add_node("critique", as_node(critic))

# The supervisor picks the path at the start and after every node
for source in (START, "research", "write", "critique"):
    builder.add_conditional_edges(source, supervisor, ROUTES)

graph = builder.compile()


def run(question: str, max_steps: int = 10) -> State:
    state = State(question)
    try:
        for values in graph.stream(state, {"recursion_limit": max_steps + 1},
                                   stream_mode="values"):
            state = State(**values)
            print(f"  calls={len(state.calls)} draft={bool(state.draft)} "
                  f"approved={state.approved}")
    except GraphRecursionError:
        print("  Step limit reached.")
    return state


if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        state = run(question)
        if not state.approved:
            print("\nWARNING: this answer did not pass review.")
        print("\n" + (state.draft or "No answer produced."))