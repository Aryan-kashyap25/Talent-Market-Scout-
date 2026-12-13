"""LangGraph nodes for intake parsing and human-in-the-loop clarification.

This module implements Part 1 of the Talent Market Scout Agent workflow:
- ``intake_node``: Extracts structured hiring criteria and decides whether the
  request is clear enough to proceed or needs user clarification.
- ``clarify_node``: Pauses execution via LangGraph ``interrupt()`` to collect
  user answers, then refines the search parameters with sensible defaults.
"""

import json
import math
import re
import statistics
from collections import Counter
from typing import Any, Literal, Optional, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.prompts import (
    BATCH_ANALYSIS_PROMPT,
    BRIEF_GENERATION_PROMPT,
    FALLBACK_GROQ_MODELS,
    INTAKE_SYSTEM_PROMPT,
    REFINE_REQUEST_PROMPT,
    SEARCH_PLAN_PROMPT,
    get_groq_llm,
)
from src.state import (
    AgentState,
    BatchAnalysisResult,
    InsightItem,
    JobPosting,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from src.tools import (
    COUNTRY_CURRENCY_MAP,
    deduplicate_postings,
    infer_country_code,
    search_adzuna_jobs,
)

BATCH_SIZE = 40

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


def _short_error(exc: Exception, max_len: int = 140) -> str:
    """Format an exception cleanly on one line without multi-line parser dumps."""
    first_line = str(exc).splitlines()[0].strip() if str(exc) else type(exc).__name__
    if len(first_line) > max_len:
        first_line = first_line[: max_len - 3].rstrip() + "..."
    return f"{type(exc).__name__}: {first_line}"


def _example_value_for_annotation(annotation: Any) -> Any:
    """Build a concise placeholder value for a Pydantic field type annotation."""
    from typing import Union, get_args, get_origin

    origin = get_origin(annotation)
    if origin is Literal:
        args = get_args(annotation)
        return args[0] if args else "value"
    if origin is Union:
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        return _example_value_for_annotation(non_none[0]) if non_none else None
    if origin is list:
        args = get_args(annotation)
        inner = _example_value_for_annotation(args[0]) if args else "item"
        return [inner]
    if origin is dict:
        args = get_args(annotation)
        val_ex = _example_value_for_annotation(args[1]) if len(args) > 1 else 1
        return {"key": val_ex}
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _build_json_example_dict(annotation)
    if annotation is int:
        return 0
    if annotation is float:
        return 0.0
    if annotation is bool:
        return True
    return "string"


def _build_json_example_dict(schema_cls: type[BaseModel]) -> dict[str, Any]:
    """Build a flat/nested JSON example object from ``schema_cls.model_fields``."""
    return {
        name: _example_value_for_annotation(field.annotation)
        for name, field in schema_cls.model_fields.items()
    }


def _invoke_single_model(
    llm: Any,
    schema_cls: type[SchemaT],
    system_prompt: str,
    user_prompt: str,
    prefer_json_mode: bool = False,
) -> tuple[SchemaT, Optional[str]]:
    """Invoke a single LLM instance with function-calling and JSON-mode recovery."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    example_json = json.dumps(_build_json_example_dict(schema_cls), indent=2)
    json_mode_messages = [
        SystemMessage(
            content=(
                f"{system_prompt}\n\n"
                "Output ONLY a single JSON object (do NOT return a JSON Schema with "
                "'properties' or 'required') following this exact key layout:\n"
                f"{example_json}"
            )
        ),
        HumanMessage(content=f"{user_prompt}\n\nReturn JSON only."),
    ]

    if prefer_json_mode:
        json_llm = llm.with_structured_output(schema_cls, method="json_mode")
        result = json_llm.invoke(json_mode_messages)
        if isinstance(result, schema_cls):
            return result, None
        if isinstance(result, dict):
            return schema_cls.model_validate(result), None
        raise RuntimeError(f"LLM returned empty json_mode result for {schema_cls.__name__}.")

    try:
        structured_llm = llm.with_structured_output(schema_cls)
        result = structured_llm.invoke(messages)
        if isinstance(result, schema_cls):
            return result, None
        if isinstance(result, dict):
            return schema_cls.model_validate(result), None
    except Exception as primary_exc:
        try:
            json_llm = llm.with_structured_output(schema_cls, method="json_mode")
            fallback_result = json_llm.invoke(json_mode_messages)
            if isinstance(fallback_result, schema_cls):
                return fallback_result, (
                    f"Structured output for {schema_cls.__name__} recovered via json_mode "
                    f"after primary attempt error ({type(primary_exc).__name__})."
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
    prefer_json_mode: bool = False,
) -> tuple[SchemaT, Optional[str]]:
    """Invoke Groq LLM with structured output, JSON-mode recovery, and fallback models.

    Args:
        schema_cls: Target Pydantic model class for validation.
        system_prompt: System instruction string.
        user_prompt: User message payload.
        temperature: Sampling temperature passed to ``get_groq_llm``.
        prefer_json_mode: If True, invoke ``json_mode`` directly (ideal for schemas
            with dynamic ``dict`` fields such as ``BatchAnalysisResult``).

    Returns:
        Tuple of ``(validated_model, warning_message_or_none)``.
    """
    primary_llm = get_groq_llm(temperature=temperature)
    primary_model = getattr(primary_llm, "model_name", "primary")
    last_exc: Optional[Exception] = None

    try:
        return _invoke_single_model(
            primary_llm,
            schema_cls,
            system_prompt,
            user_prompt,
            prefer_json_mode=prefer_json_mode,
        )
    except Exception as exc:
        last_exc = exc

    for fallback_model in FALLBACK_GROQ_MODELS:
        if fallback_model == primary_model:
            continue
        try:
            fallback_llm = get_groq_llm(temperature=temperature, model=fallback_model)
            result, _ = _invoke_single_model(
                fallback_llm,
                schema_cls,
                system_prompt,
                user_prompt,
                prefer_json_mode=prefer_json_mode,
            )
            return result, (
                f"Primary model '{primary_model}' failed ({_short_error(last_exc)}); "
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
            f"Intake structured extraction failed ({_short_error(exc)}); falling back to clarifying pause."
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
            f"Clarification refinement failed ({_short_error(exc)}); applying default fallbacks."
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


_SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "sql": "SQL",
    "tableau": "Tableau",
    "excel": "Excel",
    "docker": "Docker",
    "terraform": "Terraform",
    "azure": "Azure",
    "snowflake": "Snowflake",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "pandas": "Pandas",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "git": "Git",
    "ci/cd": "CI/CD",
}

_FALLBACK_SKILL_KEYWORDS: tuple[str, ...] = (
    "SQL",
    "Python",
    "Excel",
    "Tableau",
    "Power BI",
    "AWS",
    "Azure",
    "GCP",
    "PostgreSQL",
    "Postgres",
    "MySQL",
    "React",
    "TypeScript",
    "JavaScript",
    "Node.js",
    "Docker",
    "Kubernetes",
    "Snowflake",
    "Spark",
    "PySpark",
    "Pandas",
    "Git",
    "Looker",
    "BigQuery",
    "Databricks",
    "Airflow",
    "dbt",
    "ETL",
    "SAS",
    "SPSS",
    "Java",
    "Scala",
)


def _skill_in_text(skill: str, text: str) -> bool:
    """Match a skill keyword cleanly on token boundaries without substring false positives."""
    if skill == "R":
        return bool(re.search(r"(?<![A-Za-z0-9_])R(?![A-Za-z0-9_])", text))
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(skill)}(?![A-Za-z0-9_])"
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def _canonicalize_skill_name(skill: str) -> str:
    """Normalize common skill spelling variants into canonical display names."""
    cleaned = skill.strip()
    if not cleaned:
        return ""
    return _SKILL_ALIASES.get(cleaned.lower(), cleaned)


def _confidence_for_count(count: int) -> Literal["High", "Medium", "Low"]:
    """Map supporting posting count to consistent confidence tags."""
    if count >= 25:
        return "High"
    if count >= 8:
        return "Medium"
    return "Low"


def _build_default_search_plan(
    role: str,
    location: str,
    seniority: Optional[str],
    work_mode: Optional[str],
    prev_plan: Optional[SearchPlan],
    next_retry_count: int,
) -> SearchPlan:
    """Deterministic fallback SearchPlan when structured LLM planning fails."""
    country_code = (
        prev_plan.country_code if prev_plan else infer_country_code(location)
    )
    if next_retry_count == 0:
        title = f"{seniority} {role}".strip() if seniority else role
        clean_loc = location
        if work_mode and work_mode.lower() == "remote" and location.lower().startswith("remote"):
            clean_loc = location[6:].strip(" ,-") or (
                "India" if country_code == "in" else "United States"
            )
        return SearchPlan(
            title_variants=[title, role] if title != role else [role],
            location=clean_loc,
            country_code=country_code,
            days_old=30,
            target_count=50,
        )

    # Broaden deterministically on retries
    base_role = role
    for prefix in ("senior ", "sr. ", "sr ", "lead ", "staff ", "junior ", "jr. ", "jr "):
        if base_role.lower().startswith(prefix):
            base_role = base_role[len(prefix) :].strip()
            break

    broad_loc = (
        "India"
        if country_code == "in"
        else "United Kingdom"
        if country_code == "gb"
        else "United States"
    )
    return SearchPlan(
        title_variants=list(dict.fromkeys([base_role, role])),
        location=broad_loc if next_retry_count >= 2 else (prev_plan.location if prev_plan else location),
        country_code=country_code,
        days_old=60 if next_retry_count == 1 else 90,
        target_count=80,
    )


def _invoke_tool_bound_search(
    plan: SearchPlan,
    error_log: list[str],
) -> list[dict[str, Any]]:
    """Ask Groq with bound ``search_adzuna_jobs`` tool to decide search calls.

    Falls back cleanly to direct ``search_adzuna_jobs.invoke(...)`` calls if
    tool binding fails or the LLM emits no valid tool calls.
    """
    system_prompt = (
        "You are a Talent Market Scout search execution assistant. "
        "Call the `search_adzuna_jobs` tool to fetch job postings for the given search plan. "
        "You may call the tool 1 to 2 times to cover the primary title variants."
    )
    user_prompt = (
        f"Execute this search plan using `search_adzuna_jobs`:\n"
        f"- title_variants: {plan.title_variants}\n"
        f"- where: {plan.location}\n"
        f"- country_code: {plan.country_code}\n"
        f"- max_days_old: {plan.days_old}\n"
        f"- target_results: {plan.target_count}"
    )
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    primary_llm = get_groq_llm(temperature=0.0)
    candidate_models: list[str] = [getattr(primary_llm, "model_name", "primary")]
    for m in FALLBACK_GROQ_MODELS:
        if m not in candidate_models:
            candidate_models.append(m)

    ai_msg = None
    last_exc: Optional[Exception] = None
    for idx, model_name in enumerate(candidate_models):
        try:
            llm = primary_llm if idx == 0 else get_groq_llm(temperature=0.0, model=model_name)
            bound = llm.bind_tools([search_adzuna_jobs])
            ai_msg = bound.invoke(messages)
            if idx > 0 and last_exc is not None:
                error_log.append(
                    f"Search tool-calling recovered via fallback model '{model_name}'."
                )
            break
        except Exception as exc:
            last_exc = exc

    tool_outputs: list[dict[str, Any]] = []
    tool_calls = getattr(ai_msg, "tool_calls", None) if ai_msg is not None else None

    if isinstance(tool_calls, list) and tool_calls:
        for tc in tool_calls[:3]:
            if tc.get("name") != "search_adzuna_jobs":
                continue
            raw_args = tc.get("args") or {}
            args = {
                "what": str(raw_args.get("what") or plan.title_variants[0]),
                "where": str(raw_args.get("where") or plan.location),
                "country_code": str(raw_args.get("country_code") or plan.country_code),
                "max_days_old": int(raw_args.get("max_days_old") or plan.days_old),
                "target_results": int(raw_args.get("target_results") or plan.target_count),
            }
            tool_outputs.append(search_adzuna_jobs.invoke(args))

    if not tool_outputs:
        if last_exc is not None:
            error_log.append(
                f"LLM tool-calling failed ({_short_error(last_exc)}); used direct Adzuna tool fallback."
            )
        for variant in plan.title_variants[:2]:
            tool_outputs.append(
                search_adzuna_jobs.invoke(
                    {
                        "what": variant,
                        "where": plan.location,
                        "country_code": plan.country_code,
                        "max_days_old": plan.days_old,
                        "target_results": plan.target_count,
                    }
                )
            )

    return tool_outputs


def search_node(state: AgentState) -> dict[str, Any]:
    """Draft or broaden a search plan, fetch job postings via tool calling, and dedupe.

    On initial entry (``retry_count == 0`` and ``search_plan is None``), drafts a
    focused ``SearchPlan`` and keeps ``retry_count = 0``. On subsequent entries
    (retry loop), increments ``retry_count`` and broadens the query parameters.

    Args:
        state: Current ``AgentState``.

    Returns:
        Partial state update containing ``search_plan``, deduplicated ``postings``,
        ``retry_count``, inferred ``currency`` (if unset), and ``error_log``.
    """
    role = _clean_optional_str(state.get("role")) or "Software Engineer"
    location = _clean_optional_str(state.get("location")) or "United States"
    seniority = _clean_optional_str(state.get("seniority"))
    work_mode = _clean_optional_str(state.get("work_mode"))
    currency = _clean_optional_str(state.get("currency"))
    prev_plan = state.get("search_plan")
    current_retry = int(state.get("retry_count") or 0)
    existing_postings = list(state.get("postings") or [])
    error_log = list(state.get("error_log") or [])

    is_retry = (prev_plan is not None) or (current_retry > 0)
    next_retry_count = current_retry + 1 if is_retry else 0

    plan_prompt_parts = [
        f"Role: {role}",
        f"Location: {location}",
        f"Seniority: {seniority or 'Not specified'}",
        f"Work mode: {work_mode or 'Not specified'}",
        f"Current retry_count: {next_retry_count}",
        f"Existing postings collected so far: {len(existing_postings)}",
    ]
    if prev_plan is not None:
        plan_prompt_parts.append(f"Previous SearchPlan: {prev_plan.model_dump_json()}")

    try:
        plan, warning = _invoke_structured(
            SearchPlan,
            SEARCH_PLAN_PROMPT,
            "\n".join(plan_prompt_parts),
        )
        if warning:
            error_log.append(warning)
    except Exception as exc:
        error_log.append(
            f"SearchPlan generation failed ({_short_error(exc)}); using deterministic search plan fallback."
        )
        plan = _build_default_search_plan(
            role=role,
            location=location,
            seniority=seniority,
            work_mode=work_mode,
            prev_plan=prev_plan,
            next_retry_count=next_retry_count,
        )

    if not plan.title_variants:
        plan.title_variants = [role]
    if not plan.country_code:
        plan.country_code = infer_country_code(plan.location or location)

    tool_results = _invoke_tool_bound_search(plan, error_log)

    newly_fetched: list[JobPosting] = []
    country_used = plan.country_code
    for res in tool_results:
        if res.get("country_used"):
            country_used = str(res["country_used"])
        if res.get("error"):
            err_text = f"Jobs API warning: {res['error']}"
            if err_text not in error_log:
                error_log.append(err_text)
        for raw_posting in res.get("postings") or []:
            try:
                newly_fetched.append(JobPosting.model_validate(raw_posting))
            except Exception as exc:
                error_log.append(f"Skipped malformed job posting payload: {exc}")

    merged_postings = deduplicate_postings(existing_postings + newly_fetched)
    resolved_currency = currency or COUNTRY_CURRENCY_MAP.get(country_used.lower())

    return {
        "search_plan": plan,
        "postings": merged_postings,
        "retry_count": next_retry_count,
        "currency": resolved_currency,
        "error_log": error_log,
    }


def _deterministic_batch_fallback(batch: list[JobPosting]) -> BatchAnalysisResult:
    """Compute a deterministic ``BatchAnalysisResult`` if LLM batch extraction fails."""
    employer_counts: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    salaries: list[float] = []
    disclosed = 0
    dates: list[str] = []

    for posting in batch:
        if posting.company and posting.company.strip().lower() != "unknown":
            employer_counts[posting.company.strip()] += 1

        if posting.salary_min is not None or posting.salary_max is not None:
            disclosed += 1
            low = posting.salary_min if posting.salary_min is not None else posting.salary_max
            high = posting.salary_max if posting.salary_max is not None else posting.salary_min
            if low is not None and high is not None:
                mid = (float(low) + float(high)) / 2.0
                if mid > 0:
                    if mid < 500:
                        mid *= 2080.0
                    elif mid < 15000 and (posting.salary_currency or "").upper() in {"USD", "GBP", "EUR", "CAD", "AUD"}:
                        mid *= 12.0
                    salaries.append(round(mid, 2))

        raw_text = f"{posting.title} {posting.description}"
        matched_canon: set[str] = set()
        for kw in (*_FALLBACK_SKILL_KEYWORDS, "R"):
            if _skill_in_text(kw, raw_text):
                canon = _canonicalize_skill_name(kw)
                if canon:
                    matched_canon.add(canon)
        for canon in matched_canon:
            skill_counts[canon] += 1

        if posting.created:
            dates.append(posting.created[:10])

    top_employers = [
        {"company": comp, "count": cnt}
        for comp, cnt in employer_counts.most_common(10)
    ]
    if dates:
        recency = f"Postings span {min(dates)} to {max(dates)} ({len(dates)} dated)."
    else:
        recency = "Posting creation dates were not provided in this batch."

    return BatchAnalysisResult(
        total_analyzed=len(batch),
        top_employers=top_employers,
        disclosed_salary_count=disclosed,
        salaries_annual_normalized=salaries,
        normalized_skill_counts=dict(skill_counts),
        recency_summary=recency,
    )


def _format_batch_for_llm(batch: list[JobPosting], target_currency: str) -> str:
    """Serialize a batch of postings compactly so 40 postings stay well within TPM limits."""
    lines: list[str] = [
        f"Target currency for annual salary normalization: {target_currency}",
        f"Batch size: {len(batch)} postings",
        "Postings:",
    ]
    for idx, p in enumerate(batch, start=1):
        sal_parts: list[str] = []
        if p.salary_min is not None or p.salary_max is not None:
            cur = p.salary_currency or target_currency
            sal_parts.append(f"sal={p.salary_min}-{p.salary_max} {cur}")
        if p.created:
            sal_parts.append(f"dt={p.created[:10]}")
        meta = f" | {' | '.join(sal_parts)}" if sal_parts else ""
        desc = " ".join((p.description or "").split())[:150]
        lines.append(
            f"[{idx}] {p.title} | {p.company} | {p.location}{meta} | desc: {desc}"
        )
    return "\n".join(lines)


def _compute_aggregated_stats(
    postings: list[JobPosting],
    batch_analyses: list[BatchAnalysisResult],
    target_currency: str,
) -> dict[str, Any]:
    """Compute exact deterministic summary metrics across all postings and batches."""
    total_postings = len(postings)
    employer_counter: Counter[str] = Counter()
    skill_counter: Counter[str] = Counter()
    all_salaries: list[float] = []
    dates: list[str] = []
    recency_summaries: list[str] = []

    if postings:
        for p in postings:
            if p.company and p.company.strip().lower() != "unknown":
                employer_counter[p.company.strip()] += 1
            if p.created:
                dates.append(p.created[:10])
        raw_disclosed_count = sum(
            1 for p in postings if p.salary_min is not None or p.salary_max is not None
        )
    else:
        raw_disclosed_count = sum(b.disclosed_salary_count for b in batch_analyses)

    for batch in batch_analyses:
        if not postings:
            for emp in batch.top_employers:
                name = str(emp.get("company") or "").strip()
                cnt = int(emp.get("count") or 0)
                if name and name.lower() != "unknown" and cnt > 0:
                    employer_counter[name] += cnt

        for sal in batch.salaries_annual_normalized:
            try:
                val = float(sal)
                if math.isfinite(val) and val > 0:
                    all_salaries.append(val)
            except (TypeError, ValueError):
                continue

        for skill, cnt in batch.normalized_skill_counts.items():
            canon = _canonicalize_skill_name(str(skill))
            if canon and int(cnt) > 0:
                skill_counter[canon] += int(cnt)

        if batch.recency_summary and batch.recency_summary.strip():
            recency_summaries.append(batch.recency_summary.strip())

    # Clamp counts against total_postings when postings list is available
    effective_total = total_postings or sum(b.total_analyzed for b in batch_analyses)
    if effective_total > 0:
        for skill in list(skill_counter.keys()):
            skill_counter[skill] = min(skill_counter[skill], effective_total)

    disclosed_count = (
        raw_disclosed_count
        if postings
        else min(sum(b.disclosed_salary_count for b in batch_analyses), effective_total)
    )
    disclosure_pct = (
        round((disclosed_count / effective_total) * 100.0, 1)
        if effective_total > 0
        else 0.0
    )

    sorted_salaries = sorted(all_salaries)
    median_salary: Optional[float] = None
    p25_salary: Optional[float] = None
    p75_salary: Optional[float] = None
    min_salary: Optional[float] = None
    max_salary: Optional[float] = None

    if sorted_salaries:
        min_salary = round(sorted_salaries[0], 2)
        max_salary = round(sorted_salaries[-1], 2)
        median_salary = round(statistics.median(sorted_salaries), 2)
        if len(sorted_salaries) >= 2:
            quartiles = statistics.quantiles(sorted_salaries, n=4)
            p25_salary = round(quartiles[0], 2)
            p75_salary = round(quartiles[2], 2)
        else:
            p25_salary = median_salary
            p75_salary = median_salary

    top_employers = [
        {"company": comp, "count": cnt} for comp, cnt in employer_counter.most_common(10)
    ]
    top_skills = [
        {"skill": sk, "count": cnt} for sk, cnt in skill_counter.most_common(15)
    ]

    date_range_note = (
        f"Dated postings range from {min(dates)} to {max(dates)}."
        if dates
        else "No posting timestamps available."
    )

    return {
        "total_postings": effective_total,
        "currency": target_currency,
        "disclosed_salary_count": disclosed_count,
        "salary_disclosure_pct": disclosure_pct,
        "normalized_salary_sample_count": len(sorted_salaries),
        "median_annual_salary": median_salary,
        "p25_annual_salary": p25_salary,
        "p75_annual_salary": p75_salary,
        "min_annual_salary": min_salary,
        "max_annual_salary": max_salary,
        "top_employers": top_employers,
        "top_skills": top_skills,
        "date_range_note": date_range_note,
        "batch_recency_summaries": recency_summaries,
    }


def analyse_node(state: AgentState) -> dict[str, Any]:
    """Analyze collected job postings in batches of ``BATCH_SIZE = 40``.

    Splits large posting sets (> 200 postings) into fixed-size chunks so each
    LLM call stays well within context limits, runs structured extraction per
    batch with deterministic fallback, and validates aggregated summary metrics.

    Args:
        state: Current ``AgentState`` containing ``postings``.

    Returns:
        Partial state update with ``batch_analyses`` and updated ``error_log``.
    """
    postings = list(state.get("postings") or [])
    error_log = list(state.get("error_log") or [])
    target_currency = _clean_optional_str(state.get("currency")) or "USD"

    if not postings:
        msg = "No postings found to analyse; market brief will reflect zero-result search."
        if msg not in error_log:
            error_log.append(msg)
        return {
            "batch_analyses": [],
            "error_log": error_log,
        }

    batches = [
        postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)
    ]
    batch_analyses: list[BatchAnalysisResult] = []

    for batch_idx, batch in enumerate(batches, start=1):
        prompt = _format_batch_for_llm(batch, target_currency)
        try:
            batch_result, warning = _invoke_structured(
                BatchAnalysisResult,
                BATCH_ANALYSIS_PROMPT,
                prompt,
                prefer_json_mode=True,
            )
            if warning:
                error_log.append(f"Batch {batch_idx}: {warning}")
            batch_result.total_analyzed = len(batch)
        except Exception as exc:
            error_log.append(
                f"Batch {batch_idx} LLM analysis failed ({_short_error(exc)}); used deterministic fallback."
            )
            batch_result = _deterministic_batch_fallback(batch)

        batch_analyses.append(batch_result)

    # Run deterministic aggregation check so any batch edge cases are verified
    _compute_aggregated_stats(postings, batch_analyses, target_currency)

    return {
        "batch_analyses": batch_analyses,
        "error_log": error_log,
    }


def _build_fallback_brief(
    state: AgentState,
    stats: dict[str, Any],
    error_log: list[str],
) -> MarketBrief:
    """Build a deterministic ``MarketBrief`` when LLM synthesis fails or 0 postings exist."""
    role = _clean_optional_str(state.get("role")) or "Target Role"
    location = _clean_optional_str(state.get("location")) or "Target Location"
    total = int(stats["total_postings"])
    currency = stats["currency"]
    questions = list(state.get("clarifying_questions") or [])
    answers = list(state.get("user_answers") or [])
    retries = int(state.get("retry_count") or 0)

    if total == 0:
        summary = (
            f"No active job postings matched '{role}' in '{location}' even after "
            f"{retries} search-broadening retries. Market demand appears either very niche "
            "or outside the current jobs API coverage for this location."
        )
        insights = [
            InsightItem(
                finding=(
                    f"Zero matching postings were returned for '{role}' in '{location}' "
                    "across the search window."
                ),
                confidence="Low",
                supporting_postings_count=0,
            )
        ]
        salary_band = f"Not disclosed (0 postings available in {currency})"
        top_skills = ["Core domain skills (verify internally — 0 postings found)"]
        outlook: Literal["Favourable", "Competitive", "Hard to fill"] = "Hard to fill"
        outlook_reason = "No matching public postings found; expect sourcing difficulty or title mismatch."
    else:
        disclosed = int(stats["disclosed_salary_count"])
        pct = stats["salary_disclosure_pct"]
        median_sal = stats["median_annual_salary"]
        p25 = stats["p25_annual_salary"]
        p75 = stats["p75_annual_salary"]
        top_skills_list = [item["skill"] for item in stats["top_skills"][:6]]
        top_emp = stats["top_employers"][0] if stats["top_employers"] else None

        if median_sal is not None and p25 is not None and p75 is not None:
            salary_band = f"{currency} {p25:,.0f} - {p75:,.0f} / year (median {currency} {median_sal:,.0f})"
        else:
            salary_band = f"Not disclosed ({disclosed}/{total} postings listed pay)"

        summary = (
            f"Analysis of {total} deduplicated postings for {role} in {location} shows "
            f"{pct}% salary disclosure. "
            + (
                f"In-demand skills are led by {', '.join(top_skills_list[:3])}."
                if top_skills_list
                else "Skill signals were limited across retrieved snippets."
            )
        )
        insights = [
            InsightItem(
                finding=f"Collected {total} active deduplicated postings for {role} in {location}.",
                confidence=_confidence_for_count(total),
                supporting_postings_count=total,
            ),
            InsightItem(
                finding=(
                    f"{disclosed} of {total} postings ({pct}%) disclosed compensation"
                    + (f", with a median of {currency} {median_sal:,.0f}/year." if median_sal else ".")
                ),
                confidence=_confidence_for_count(disclosed),
                supporting_postings_count=disclosed,
            ),
        ]
        if top_emp:
            insights.append(
                InsightItem(
                    finding=f"Top hiring employer in the sample is {top_emp['company']} ({top_emp['count']} postings).",
                    confidence=_confidence_for_count(int(top_emp["count"])),
                    supporting_postings_count=int(top_emp["count"]),
                )
            )
        top_skills = top_skills_list or ["Domain expertise"]
        outlook = "Competitive" if total >= 15 else "Hard to fill"
        outlook_reason = (
            "Steady multi-employer demand across the sampled market."
            if total >= 15
            else "Low posting volume suggests limited active market liquidity."
        )

    return MarketBrief(
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            suggested_title=role,
            salary_band=salary_band,
            top_skills_for_jd=top_skills,
        ),
        hiring_outlook=outlook,
        hiring_outlook_reason=outlook_reason,
        run_notes=RunNotes(
            questions_asked=questions,
            answers_given=answers,
            total_postings_analyzed=total,
            search_retries_used=retries,
            assumptions_and_caveats=list(dict.fromkeys(error_log)),
        ),
    )


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a validated ``MarketBrief`` into clean, client-ready Markdown."""
    lines: list[str] = [
        "# Talent Market Brief",
        "",
        "## Executive Summary",
        brief.summary.strip(),
        "",
        "## Hiring Outlook",
        f"**{brief.hiring_outlook}** — {brief.hiring_outlook_reason.strip()}",
        "",
        "## Key Market Insights",
    ]

    for item in brief.insights:
        lines.append(
            f"- **[{item.confidence} Confidence · {item.supporting_postings_count} postings]** "
            f"{item.finding.strip()}"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
            "- **Top Skills to Lead the JD With:** "
            + (", ".join(brief.recommendations.top_skills_for_jd) or "None identified"),
            "",
            "## Run Notes & Methodology",
            f"- **Total Postings Analyzed:** {brief.run_notes.total_postings_analyzed}",
            f"- **Search Retries Used:** {brief.run_notes.search_retries_used}",
        ]
    )

    if brief.run_notes.questions_asked:
        lines.append("- **Clarifying Questions Asked:**")
        for q in brief.run_notes.questions_asked:
            lines.append(f"  - {q}")
    else:
        lines.append("- **Clarifying Questions Asked:** None (request was clear)")

    if brief.run_notes.answers_given:
        lines.append("- **User Answers:**")
        for ans in brief.run_notes.answers_given:
            lines.append(f"  - {ans}")

    if brief.run_notes.assumptions_and_caveats:
        lines.append("- **Assumptions & Caveats:**")
        for caveat in brief.run_notes.assumptions_and_caveats:
            lines.append(f"  - {caveat}")
    else:
        lines.append("- **Assumptions & Caveats:** None")

    return "\n".join(lines)


def brief_node(state: AgentState) -> dict[str, Any]:
    """Synthesize the final structured ``MarketBrief`` and Markdown report.

    Aggregates deterministic statistics from ``postings`` and ``batch_analyses``,
    generates a Pydantic-validated ``MarketBrief``, enforces uniform confidence
    thresholds, aligns ``run_notes`` with ground-truth state, and renders
    ``final_brief_markdown``.

    Args:
        state: Current ``AgentState`` after ``analyse_node``.

    Returns:
        Partial state update with ``final_brief``, ``final_brief_markdown``,
        and ``error_log``.
    """
    postings = list(state.get("postings") or [])
    batch_analyses = list(state.get("batch_analyses") or [])
    error_log = list(state.get("error_log") or [])
    target_currency = _clean_optional_str(state.get("currency")) or "USD"
    questions = list(state.get("clarifying_questions") or [])
    answers = list(state.get("user_answers") or [])
    retries = int(state.get("retry_count") or 0)

    stats = _compute_aggregated_stats(postings, batch_analyses, target_currency)
    total_postings = int(stats["total_postings"])

    if total_postings == 0:
        brief = _build_fallback_brief(state, stats, error_log)
        return {
            "final_brief": brief,
            "final_brief_markdown": render_brief_markdown(brief),
            "error_log": error_log,
        }

    brief_input = (
        f"Hiring Target:\n"
        f"- Role: {state.get('role')}\n"
        f"- Location: {state.get('location')}\n"
        f"- Seniority: {state.get('seniority') or 'Not specified'}\n"
        f"- Work mode: {state.get('work_mode') or 'Not specified'}\n"
        f"- Target currency: {target_currency}\n\n"
        f"Deterministic Aggregated Market Metrics:\n"
        f"{json.dumps(stats, indent=2)}\n\n"
        f"Run Metadata:\n"
        f"- Clarifying questions asked: {questions}\n"
        f"- User answers given: {answers}\n"
        f"- Search retries used: {retries}\n"
        f"- Existing assumptions/caveats/errors: {error_log}"
    )

    try:
        brief, warning = _invoke_structured(
            MarketBrief,
            BRIEF_GENERATION_PROMPT,
            brief_input,
        )
        if warning:
            error_log.append(warning)
    except Exception as exc:
        error_log.append(
            f"MarketBrief LLM synthesis failed ({_short_error(exc)}); built deterministic fallback brief."
        )
        brief = _build_fallback_brief(state, stats, error_log)

    # Enforce ground-truth confidence thresholds and run_notes invariants
    normalized_insights: list[InsightItem] = []
    for item in brief.insights:
        bounded_count = max(0, min(int(item.supporting_postings_count), total_postings))
        normalized_insights.append(
            InsightItem(
                finding=item.finding,
                confidence=_confidence_for_count(bounded_count),
                supporting_postings_count=bounded_count,
            )
        )

    merged_caveats = list(
        dict.fromkeys(
            [c.strip() for c in brief.run_notes.assumptions_and_caveats if c and c.strip()]
            + [e.strip() for e in error_log if e and e.strip()]
        )
    )
    if retries >= 2 and total_postings < 15:
        exhausted_note = (
            f"Search-broadening retries were exhausted (2/2) with {total_postings} postings found."
        )
        if exhausted_note not in merged_caveats:
            merged_caveats.append(exhausted_note)

    brief = MarketBrief(
        summary=brief.summary,
        insights=normalized_insights,
        recommendations=brief.recommendations,
        hiring_outlook=brief.hiring_outlook,
        hiring_outlook_reason=brief.hiring_outlook_reason,
        run_notes=RunNotes(
            questions_asked=questions,
            answers_given=answers,
            total_postings_analyzed=total_postings,
            search_retries_used=retries,
            assumptions_and_caveats=merged_caveats,
        ),
    )

    return {
        "final_brief": brief,
        "final_brief_markdown": render_brief_markdown(brief),
        "error_log": error_log,
    }
