"""LangGraph StateGraph wiring and CLI entrypoint for the Talent Market Scout Agent."""

import sys
from typing import Any, Literal, Optional
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.nodes import (
    analyse_node,
    brief_node,
    clarify_node,
    intake_node,
    search_node,
)
from src.state import AgentState

MIN_POSTINGS_THRESHOLD = 10
MAX_SEARCH_RETRIES = 2


def route_after_intake(state: AgentState) -> Literal["clarify", "search"]:
    """Route to ``search`` if the request is clear, otherwise pause in ``clarify``."""
    if state.get("is_clear"):
        return "search"
    return "clarify"


def route_after_search(state: AgentState) -> Literal["search", "analyse"]:
    """Broaden and retry search if postings are scarce and retries remain."""
    postings_count = len(state.get("postings") or [])
    retry_count = int(state.get("retry_count") or 0)
    if postings_count < MIN_POSTINGS_THRESHOLD and retry_count < MAX_SEARCH_RETRIES:
        return "search"
    return "analyse"


def build_graph(checkpointer: Optional[BaseCheckpointSaver] = None):
    """Build and compile the Talent Market Scout ``StateGraph``.

    Args:
        checkpointer: Optional LangGraph checkpointer for persisting paused runs.
            Defaults to an in-memory ``MemorySaver``.

    Returns:
        Compiled LangGraph runnable supporting ``interrupt()`` and ``Command(resume=...)``.
    """
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("search", search_node)
    builder.add_node("analyse", analyse_node)
    builder.add_node("brief", brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "search": "search"},
    )
    builder.add_edge("clarify", "search")
    builder.add_conditional_edges(
        "search",
        route_after_search,
        {"search": "search", "analyse": "analyse"},
    )
    builder.add_edge("analyse", "brief")
    builder.add_edge("brief", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


graph = build_graph()


def run_cli(raw_request: str) -> dict[str, Any]:
    """Run the compiled Talent Market Scout graph interactively from the CLI."""
    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: dict[str, Any] = {
        "raw_request": raw_request,
        "retry_count": 0,
        "postings": [],
        "batch_analyses": [],
        "clarifying_questions": [],
        "user_answers": [],
        "error_log": [],
    }

    result = graph.invoke(initial_state, config=config)

    while "__interrupt__" in result and result["__interrupt__"]:
        interrupt_obj = result["__interrupt__"][0]
        payload = getattr(interrupt_obj, "value", interrupt_obj)
        if isinstance(payload, dict):
            print("\n" + payload.get("message", "Please clarify:"))
            for idx, question in enumerate(payload.get("questions", []), start=1):
                print(f"  {idx}. {question}")
        else:
            print(f"\nClarification needed: {payload}")

        answer = input("\nYour answer: ").strip()
        result = graph.invoke(Command(resume=answer or "anything is fine"), config=config)

    return result


if __name__ == "__main__":
    request_arg = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else ""
    if not request_arg:
        request_arg = input("Enter hiring request (e.g., 'Data Analyst, Bangalore'): ").strip()

    final_state = run_cli(request_arg)
    print("\n" + (final_state.get("final_brief_markdown") or "No brief generated."))
