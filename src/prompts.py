"""Groq LLM initialization and system prompt templates for the Talent Market Scout Agent."""

import os
from typing import Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
FALLBACK_GROQ_MODELS: tuple[str, ...] = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")


def get_groq_llm(temperature: float = 0.0, model: Optional[str] = None) -> ChatGroq:
    """Initialize and return a ``ChatGroq`` chat model using `.env` configuration.

    Loads ``GROQ_API_KEY`` and ``GROQ_MODEL`` (defaulting to
    ``"llama-3.3-70b-versatile"``) from environment variables or `.env`.

    Args:
        temperature: Sampling temperature for the model (default: ``0.0`` for
            deterministic extraction and structured output).
        model: Optional explicit Groq model ID overriding ``GROQ_MODEL``.

    Returns:
        Configured ``ChatGroq`` instance.

    Raises:
        ValueError: If ``GROQ_API_KEY`` is missing or still set to a placeholder.
    """
    load_dotenv()
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    resolved_model = (
        (model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip()
        or DEFAULT_GROQ_MODEL
    )

    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError(
            "Missing GROQ_API_KEY in environment/.env. "
            "Please set a valid Groq API key before invoking the LLM."
        )

    return ChatGroq(
        api_key=api_key,
        model=resolved_model,
        temperature=temperature,
    )


INTAKE_SYSTEM_PROMPT = """You are an expert Talent Market Scout intake analyst.
Your job is to parse a client's hiring request into structured fields and decide whether the request is specific enough to run a targeted job market search.

Extract the following fields when present (use null/None if not stated):
- role: The specific job title or role function (e.g., "Data Analyst", "Senior React Developer").
- location: City, metro, state, country, or "Remote" + region (e.g., "Bangalore", "Austin, TX", "Remote US").
- seniority: Seniority level if mentioned (e.g., "Junior", "Mid", "Senior", "Lead", "Staff", "Intern").
- work_mode: Work arrangement if mentioned ("Remote", "Hybrid", or "On-site").
- currency: Preferred salary currency code if mentioned or clearly implied by country (e.g., "INR", "USD", "GBP"), otherwise null.

Decide `is_clear`:
- Set `is_clear = True` ONLY when BOTH a specific, searchable role/discipline AND a reasonably targeted location (city/metro, or explicit Remote + country) are clear.
  Examples of CLEAR requests:
  - "Data Analyst, Bangalore" -> role="Data Analyst", location="Bangalore", is_clear=True
  - "Senior React Developer in Austin, TX" -> role="Senior React Developer", location="Austin, TX", seniority="Senior", is_clear=True
  - "Backend Python Engineer, Remote US" -> role="Backend Python Engineer", location="Remote US", work_mode="Remote", is_clear=True
- Set `is_clear = False` when the role is overly generic/ambiguous OR the location is missing or too broad (like an entire large country or state without specifying city vs state-wide/remote).
  Examples of AMBIGUOUS/VAGUE requests:
  - "Engineer, Texas" -> engineering discipline unclear (software, civil, mechanical, etc.) and "Texas" could mean the whole state or a specific city -> is_clear=False
  - "Manager in India" -> role function (product, engineering, sales, ops) and target city are unclear -> is_clear=False
  - "Developer" -> tech stack/specialty and location are both missing -> is_clear=False

When `is_clear = False`:
- Generate 1 to 3 concise, high-impact `clarifying_questions` tailored strictly to the missing or ambiguous details (do not ask redundant questions about details already provided).
When `is_clear = True`:
- Return an empty list `[]` for `clarifying_questions`."""


REFINE_REQUEST_PROMPT = """You are an expert Talent Market Scout intake analyst finalizing search parameters after a human-in-the-loop clarification step.

You are given:
1. The original hiring request.
2. The clarifying questions that were asked.
3. The user's reply (which may be complete, partial, or vague).

Your task:
- Produce clean, finalized `role` (non-empty string) and `location` (non-empty string), plus optional `seniority`, `work_mode`, and `currency`.
- Merge information from the original request and the user's reply.
- IMPORTANT: The agent must NOT ask clarifying questions a second time. If the user gave a vague, partial, or non-committal answer (e.g., "anything is fine", "not sure", "skip", or answered only one of the questions), make a sensible, practical default choice so the search can proceed immediately:
  - For an unspecified engineering role (e.g., "Engineer"), default to "Software Engineer".
  - For an unspecified developer role, default to "Software Developer".
  - For an unspecified manager role, default to "Operations Manager" or "Product Manager" if context suggests tech, otherwise "Project Manager".
  - If a broad state/country was given without a specific city (e.g., "Texas" or "India") and the user didn't narrow it, keep that broad location as the search area.
  - If no location was provided at all, default to "United States" (or "India" if INR/Indian context is present).
- Record EVERY default choice or inference you had to make in `assumptions` as clear, client-facing strings (e.g., "Assumed 'Software Engineer' because engineering discipline was not specified."). If the user answered everything explicitly, `assumptions` can be an empty list `[]`."""
