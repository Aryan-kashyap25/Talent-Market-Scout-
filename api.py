"""FastAPI REST backend for the LangGraph Talent Market Scout Agent."""

from typing import Any, Literal, Optional
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.graph import build_graph
from src.state import MarketBrief

app = FastAPI(
    title="Talent Market Scout API",
    version="1.0.0",
    description=(
        "REST API exposing the human-in-the-loop LangGraph Talent Market Scout Agent "
        "with start, resume, and thread status endpoints."
    ),
)

# Shared compiled graph backed by MemorySaver so thread_id state persists across requests.
graph = build_graph()


class StartScoutRequest(BaseModel):
    """Request payload for initiating a new talent market scout run."""

    request: str = Field(
        ...,
        min_length=1,
        description="Unstructured hiring request including role and location.",
        json_schema_extra={"example": "Engineer, Texas"},
    )


class ResumeScoutRequest(BaseModel):
    """Request payload for resuming a paused HITL scout thread."""

    thread_id: str = Field(
        ...,
        min_length=1,
        description="Thread identifier returned by POST /scout/start.",
    )
    answer: str = Field(
        ...,
        min_length=1,
        description="User's response to the clarifying questions.",
        json_schema_extra={
            "example": "Senior Backend Software Engineer in Austin, Texas, hybrid, USD"
        },
    )


class ScoutResponse(BaseModel):
    """Unified response schema for start, resume, and status endpoints."""

    thread_id: str = Field(..., description="Unique LangGraph thread identifier.")
    status: Literal["paused", "completed"] = Field(
        ...,
        description="Execution status: 'paused' when awaiting clarification, 'completed' when finished.",
    )
    questions: list[str] = Field(
        default_factory=list,
        description="Clarifying questions emitted when status is 'paused'.",
    )
    brief: Optional[dict[str, Any]] = Field(
        default=None,
        description="Structured MarketBrief dictionary when status is 'completed'.",
    )
    brief_markdown: Optional[str] = Field(
        default=None,
        description="Rendered Markdown market brief when status is 'completed'.",
    )


def _serialize_brief(raw_brief: Any) -> Optional[dict[str, Any]]:
    """Convert a ``MarketBrief`` instance or dict to a JSON-serializable dict."""
    if raw_brief is None:
        return None
    if isinstance(raw_brief, MarketBrief):
        return raw_brief.model_dump()
    if isinstance(raw_brief, dict):
        return raw_brief
    return None


def _extract_questions_from_interrupt(interrupt_obj: Any) -> list[str]:
    """Extract clarifying question strings from a LangGraph Interrupt payload."""
    payload = getattr(interrupt_obj, "value", interrupt_obj)
    if isinstance(payload, dict):
        questions = payload.get("questions") or []
        return [str(q) for q in questions if str(q).strip()]
    if payload:
        return [str(payload)]
    return []


def _build_response_from_result(thread_id: str, result: dict[str, Any]) -> ScoutResponse:
    """Convert a ``graph.invoke`` result dictionary into a ``ScoutResponse``."""
    interrupts = result.get("__interrupt__")
    if interrupts:
        questions = _extract_questions_from_interrupt(interrupts[0])
        if not questions:
            questions = [
                str(q) for q in (result.get("clarifying_questions") or []) if str(q).strip()
            ]
        return ScoutResponse(
            thread_id=thread_id,
            status="paused",
            questions=questions,
        )

    return ScoutResponse(
        thread_id=thread_id,
        status="completed",
        questions=[],
        brief=_serialize_brief(result.get("final_brief")),
        brief_markdown=result.get("final_brief_markdown"),
    )


def _get_existing_snapshot(thread_id: str):
    """Fetch LangGraph state snapshot for ``thread_id`` or raise HTTP 404."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    if not snapshot or (not snapshot.values and not snapshot.next):
        raise HTTPException(
            status_code=404,
            detail=f"Scout thread '{thread_id}' not found.",
        )
    return config, snapshot


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.post("/scout/start", response_model=ScoutResponse)
def start_scout(payload: StartScoutRequest) -> ScoutResponse:
    """Start a new Talent Market Scout run on a fresh ``thread_id``."""
    cleaned_request = payload.request.strip()
    if not cleaned_request:
        raise HTTPException(status_code=400, detail="Hiring request must not be empty.")

    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: dict[str, Any] = {
        "raw_request": cleaned_request,
        "retry_count": 0,
        "postings": [],
        "batch_analyses": [],
        "clarifying_questions": [],
        "user_answers": [],
        "error_log": [],
    }

    result = graph.invoke(initial_state, config=config)
    return _build_response_from_result(thread_id, result)


@app.post("/scout/resume", response_model=ScoutResponse)
def resume_scout(payload: ResumeScoutRequest) -> ScoutResponse:
    """Resume a paused Talent Market Scout thread with the user's answer."""
    thread_id = payload.thread_id.strip()
    config, snapshot = _get_existing_snapshot(thread_id)

    if not snapshot.next:
        raise HTTPException(
            status_code=409,
            detail=f"Scout thread '{thread_id}' is already completed and cannot be resumed.",
        )

    answer = payload.answer.strip() or "anything is fine"
    result = graph.invoke(Command(resume=answer), config=config)
    return _build_response_from_result(thread_id, result)


@app.get("/scout/{thread_id}", response_model=ScoutResponse)
def get_scout_status(thread_id: str) -> ScoutResponse:
    """Inspect the current state (paused or completed) for ``thread_id``."""
    _, snapshot = _get_existing_snapshot(thread_id.strip())
    values = snapshot.values or {}

    if snapshot.next:
        questions: list[str] = []
        for task in getattr(snapshot, "tasks", ()) or ():
            task_interrupts = getattr(task, "interrupts", None) or ()
            if task_interrupts:
                questions = _extract_questions_from_interrupt(task_interrupts[0])
                break
        if not questions:
            questions = [
                str(q) for q in (values.get("clarifying_questions") or []) if str(q).strip()
            ]
        return ScoutResponse(
            thread_id=thread_id,
            status="paused",
            questions=questions,
        )

    return ScoutResponse(
        thread_id=thread_id,
        status="completed",
        questions=[],
        brief=_serialize_brief(values.get("final_brief")),
        brief_markdown=values.get("final_brief_markdown"),
    )


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
