"""LangGraph nodes for intake parsing and human-in-the-loop clarification.

This module implements Part 1 of the Talent Market Scout Agent workflow:
- ``intake_node``: Extracts structured hiring criteria and decides whether the
  request is clear enough to proceed or needs user clarification.
- ``clarify_node``: Pauses execution via LangGraph ``interrupt()`` to collect
  user answers, then refines the search parameters with sensible defaults.
"""

import json
from typing import Any, Optional, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.prompts import (
    FALLBACK_GROQ_MODELS,
    INTAKE_SYSTEM_PROMPT,
    REFINE_REQUEST_PROMPT,
    get_groq_llm,
)
from src.state import AgentState

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_GENERIC_ROLE_DEFAULTS: dict[str, str] = {
    "engineer": "Software Engineer",
    "developer": "Software Developer",
    "manager": "Project Manager",
}


class IntakeExtraction(BaseModel):
    """Structured output schema for initial hiring request parsing and clarity check."""

    role: Optional[str] = Field(
        default=None,
        description="Extracted job title or role function (e.g., 'Data Analyst').",
    )
    """Extracted job role or title, if identifiable."""

    location: Optional[str] = Field(
        default=None,
        description="Extracted target city, state, country, or remote region.",
    )
    """Extracted target location, if specified."""

    seniority: Optional[str] = Field(
        default=None,
        description="Optional seniority level (e.g., 'Junior', 'Mid', 'Senior', 'Lead').",
    )
    """Optional seniority level."""

    work_mode: Optional[str] = Field(
        default=None,
        description="Optional work arrangement ('Remote', 'Hybrid', or 'On-site').",
    )
    """Optional work mode."""

    currency: Optional[str] = Field(
        default=None,
        description="Optional preferred currency code (e.g., 'INR', 'USD', 'GBP').",
    )
    """Optional preferred currency code."""

    is_clear: bool = Field(
        ...,
        description=(
            "True only if both a specific role and a targeted location are clear; "
            "False if the request is ambiguous or missing critical details."
        ),
    )
    """Whether the request is sufficiently clear to proceed without asking questions."""

    clarifying_questions: list[str] = Field(
        default_factory=list,
        description=(
            "1 to 3 targeted clarifying questions when is_clear is False; "
            "empty list when is_clear is True."
        ),
    )
    """Targeted clarifying questions for the user when the request is ambiguous."""


class RefinedExtraction(BaseModel):
    """Structured output schema after merging user answers to clarifying questions."""

    role: str = Field(
        ...,
        description="Finalized, non-empty job role/title for market search.",
    )
    """Finalized job role or title."""

    location: str = Field(
        ...,
        description="Finalized, non-empty geographic location or remote region.",
    )
    """Finalized target location."""

    seniority: Optional[str] = Field(
        default=None,
        description="Finalized seniority level if provided, else null.",
    )
    """Finalized seniority level, if any."""

    work_mode: Optional[str] = Field(
        default=None,
        description="Finalized work mode ('Remote', 'Hybrid', 'On-site') if provided, else null.",
    )
    """Finalized work mode, if any."""

    currency: Optional[str] = Field(
        default=None,
        description="Finalized preferred currency code (e.g., 'INR', 'USD') if known, else null.",
    )
    """Finalized preferred currency code, if any."""

    assumptions: list[str] = Field(
        default_factory=list,
        description=(
            "Explicit list of any default assumptions made when the user gave "
            "a vague, partial, or open-ended answer."
        ),
    )
    """Assumptions made during clarification refinement."""


def _clean_optional_str(value: Optional[str]) -> Optional[str]:
    """Strip whitespace and convert empty strings to ``None``."""
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _invoke_single_model(
    llm: Any,
    schema_cls: type[SchemaT],
    system_prompt: str,
    user_prompt: str,
) -> tuple[SchemaT, Optional[str]]:
    """Invoke a single LLM instance with function-calling then JSON-mode fallback."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    try:
        structured_llm = llm.with_structured_output(schema_cls)
        result = structured_llm.invoke(messages)
        if isinstance(result, schema_cls):
            return result, None
        if isinstance(result, dict):
            return schema_cls.model_validate(result), None
    except Exception as primary_exc:
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
        fallback_messages = [
            SystemMessage(
                content=(
                    f"{system_prompt}\n\n"
                    "Respond strictly with a valid JSON object matching this schema:\n"
                    f"{schema_json}"
                )
            ),
            HumanMessage(content=f"{user_prompt}\n\nReturn JSON only."),
        ]
        try:
            json_llm = llm.with_structured_output(schema_cls, method="json_mode")
            fallback_result = json_llm.invoke(fallback_messages)
            if isinstance(fallback_result, schema_cls):
                return fallback_result, (
                    f"Structured output for {schema_cls.__name__} recovered via json_mode "
                    f"after primary attempt error: {primary_exc}"
                )
            if isinstance(fallback_result, dict):
                return schema_cls.model_validate(fallback_result), (
                    f"Structured output for {schema_cls.__name__} recovered via json_mode."
                )
        except Exception:
            raise primary_exc

    raise RuntimeError(f"LLM returned an unexpected empty result for {schema_cls.__name__}.")


def _invoke_structured(
    schema_cls: type[SchemaT],
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
) -> tuple[SchemaT, Optional[str]]:
    """Invoke Groq LLM with structured output, JSON-mode recovery, and fallback models.

    Args:
        schema_cls: Target Pydantic model class for validation.
        system_prompt: System instruction string.
        user_prompt: User message payload.
        temperature: Sampling temperature passed to ``get_groq_llm``.

    Returns:
        Tuple of ``(validated_model, warning_message_or_none)``.
    """
    primary_llm = get_groq_llm(temperature=temperature)
    primary_model = getattr(primary_llm, "model_name", "primary")
    last_exc: Optional[Exception] = None

    try:
        return _invoke_single_model(primary_llm, schema_cls, system_prompt, user_prompt)
    except Exception as exc:
        last_exc = exc

    for fallback_model in FALLBACK_GROQ_MODELS:
        if fallback_model == primary_model:
            continue
        try:
            fallback_llm = get_groq_llm(temperature=temperature, model=fallback_model)
            result, _ = _invoke_single_model(
                fallback_llm, schema_cls, system_prompt, user_prompt
            )
            return result, (
                f"Primary model '{primary_model}' failed ({last_exc}); "
                f"recovered using fallback model '{fallback_model}'."
            )
        except Exception as fallback_exc:
            last_exc = fallback_exc

    assert last_exc is not None
    raise last_exc


def _build_missing_questions(role: Optional[str], location: Optional[str]) -> list[str]:
    """Generate fallback clarifying questions when role or location is missing/vague."""
    questions: list[str] = []
    if not role or role.strip().lower() in _GENERIC_ROLE_DEFAULTS:
        questions.append(
            "What specific role or specialization are you hiring for "
            "(e.g., Software Engineer, Mechanical Engineer, Data Analyst)?"
        )
    if not location:
        questions.append(
            "Which target city, metro area, or remote region should we search in?"
        )
    if not questions:
        questions.append(
            "Could you narrow down the specific job title focus and target city/remote scope?"
        )
    return questions[:3]


def _normalize_user_answers(reply: Any) -> list[str]:
    """Normalize diverse ``Command(resume=...)`` payload shapes into ``list[str]``."""
    if reply is None:
        return ["No additional details provided."]

    if isinstance(reply, list):
        cleaned = [str(item).strip() for item in reply if str(item).strip()]
        return cleaned or ["No additional details provided."]

    if isinstance(reply, dict):
        if "answers" in reply and isinstance(reply["answers"], list):
            cleaned = [str(item).strip() for item in reply["answers"] if str(item).strip()]
            return cleaned or ["No additional details provided."]
        pairs = [
            f"{str(k).strip()}: {str(v).strip()}"
            for k, v in reply.items()
            if str(v).strip()
        ]
        return pairs or ["No additional details provided."]

    text = str(reply).strip()
    return [text] if text else ["No additional details provided."]


def intake_node(state: AgentState) -> dict[str, Any]:
    """Parse the raw hiring request and assess whether clarification is needed.

    Uses ``get_groq_llm().with_structured_output(IntakeExtraction)`` with a
    JSON-mode fallback. When the request is ambiguous or incomplete, sets
    ``is_clear=False`` and populates 1–3 targeted ``clarifying_questions``.

    Args:
        state: Current ``AgentState`` containing ``raw_request``.

    Returns:
        Partial state update with extracted fields, clarity flag, questions,
        initialized ``retry_count=0``, and updated ``error_log``.
    """
    raw_request = (state.get("raw_request") or "").strip()
    error_log = list(state.get("error_log") or [])

    if not raw_request:
        error_log.append("Empty hiring request received; requesting role and location.")
        return {
            "role": None,
            "location": None,
            "seniority": None,
            "work_mode": None,
            "currency": None,
            "is_clear": False,
            "clarifying_questions": _build_missing_questions(None, None),
            "retry_count": 0,
            "error_log": error_log,
        }

    try:
        extraction, warning = _invoke_structured(
            IntakeExtraction,
            INTAKE_SYSTEM_PROMPT,
            f"Hiring request: {raw_request}",
        )
        if warning:
            error_log.append(warning)
    except Exception as exc:
        error_log.append(
            f"Intake structured extraction failed ({exc}); falling back to clarifying pause."
        )
        return {
            "role": _clean_optional_str(state.get("role")),
            "location": _clean_optional_str(state.get("location")),
            "seniority": _clean_optional_str(state.get("seniority")),
            "work_mode": _clean_optional_str(state.get("work_mode")),
            "currency": _clean_optional_str(state.get("currency")),
            "is_clear": False,
            "clarifying_questions": _build_missing_questions(None, None),
            "retry_count": 0,
            "error_log": error_log,
        }

    role = _clean_optional_str(extraction.role)
    location = _clean_optional_str(extraction.location)
    seniority = _clean_optional_str(extraction.seniority)
    work_mode = _clean_optional_str(extraction.work_mode)
    currency = _clean_optional_str(extraction.currency)
    is_clear = bool(extraction.is_clear)
    questions = [q.strip() for q in extraction.clarifying_questions if q and q.strip()][:3]

    # Guard: cannot proceed directly if core search dimensions are missing
    if is_clear and (not role or not location):
        is_clear = False
        questions = _build_missing_questions(role, location)
    elif not is_clear and not questions:
        questions = _build_missing_questions(role, location)
    elif is_clear:
        questions = []

    return {
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
        "is_clear": is_clear,
        "clarifying_questions": questions,
        "retry_count": 0,
        "error_log": error_log,
    }


def clarify_node(state: AgentState) -> dict[str, Any]:
    """Pause for human-in-the-loop clarification and finalize search criteria.

    Calls LangGraph ``interrupt()`` with the generated clarifying questions,
    resumes with the user's answer(s), and refines the extracted search fields.
    Vague or partial answers are resolved with explicit default assumptions so
    the workflow never loops back into a second pause.

    Args:
        state: Current ``AgentState`` containing ``raw_request`` and
            ``clarifying_questions``.

    Returns:
        Partial state update with finalized ``role``, ``location``, optional
        details, ``user_answers``, ``is_clear=True``, and assumptions logged in
        ``error_log``.
    """
    questions = list(state.get("clarifying_questions") or [])
    raw_request = (state.get("raw_request") or "").strip()
    error_log = list(state.get("error_log") or [])

    user_reply = interrupt(
        {
            "questions": questions,
            "message": "Please clarify a few details so I can pull accurate job market data:",
        }
    )

    user_answers = _normalize_user_answers(user_reply)
    formatted_questions = "\n".join(f"- {q}" for q in questions) or "- (none)"
    formatted_answers = "\n".join(f"- {a}" for a in user_answers)

    refine_prompt = (
        f"Original hiring request: {raw_request}\n"
        f"Initial extracted fields: role={state.get('role')!r}, "
        f"location={state.get('location')!r}, seniority={state.get('seniority')!r}, "
        f"work_mode={state.get('work_mode')!r}, currency={state.get('currency')!r}\n\n"
        f"Clarifying questions asked:\n{formatted_questions}\n\n"
        f"User's reply:\n{formatted_answers}"
    )

    assumptions: list[str] = []
    try:
        refined, warning = _invoke_structured(
            RefinedExtraction,
            REFINE_REQUEST_PROMPT,
            refine_prompt,
        )
        if warning:
            error_log.append(warning)

        final_role = _clean_optional_str(refined.role) or _clean_optional_str(state.get("role"))
        final_location = _clean_optional_str(refined.location) or _clean_optional_str(
            state.get("location")
        )
        final_seniority = _clean_optional_str(refined.seniority) or _clean_optional_str(
            state.get("seniority")
        )
        final_work_mode = _clean_optional_str(refined.work_mode) or _clean_optional_str(
            state.get("work_mode")
        )
        final_currency = _clean_optional_str(refined.currency) or _clean_optional_str(
            state.get("currency")
        )
        assumptions = [a.strip() for a in refined.assumptions if a and a.strip()]
    except Exception as exc:
        error_log.append(
            f"Clarification refinement failed ({exc}); applying default fallbacks."
        )
        final_role = _clean_optional_str(state.get("role"))
        final_location = _clean_optional_str(state.get("location"))
        final_seniority = _clean_optional_str(state.get("seniority"))
        final_work_mode = _clean_optional_str(state.get("work_mode"))
        final_currency = _clean_optional_str(state.get("currency"))

    # Deterministic fallback guards for vague replies (never loop a second time)
    if not final_role:
        final_role = "Software Engineer"
        assumptions.append(
            "Assumed 'Software Engineer' because no specific role was provided."
        )
    elif final_role.lower() in _GENERIC_ROLE_DEFAULTS:
        defaulted = _GENERIC_ROLE_DEFAULTS[final_role.lower()]
        assumptions.append(
            f"Assumed '{defaulted}' as the default specialization for '{final_role}'."
        )
        final_role = defaulted

    if not final_location:
        final_location = "United States"
        assumptions.append(
            "Assumed 'United States' as the target location because none was specified."
        )

    for assumption in assumptions:
        note = assumption if assumption.lower().startswith("assumption:") else f"Assumption: {assumption}"
        if note not in error_log:
            error_log.append(note)

    return {
        "role": final_role,
        "location": final_location,
        "seniority": final_seniority,
        "work_mode": final_work_mode,
        "currency": final_currency,
        "user_answers": user_answers,
        "is_clear": True,
        "error_log": error_log,
    }
