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


SEARCH_PLAN_PROMPT = """You are a Talent Market Scout search strategist drafting parameters for the Adzuna Jobs API.

Given the target role, location, optional seniority, optional work mode, and retry status:
- `title_variants`: Provide 2 to 3 realistic job title search strings.
  - On initial search (`retry_count == 0`), use the exact role and close equivalents (e.g., for "Data Analyst", use ["Data Analyst", "Business Data Analyst"]).
  - On retry (`retry_count > 0`), BROADEN the titles by dropping strict seniority words (e.g., "Senior", "Staff", "Junior") or expanding niche titles to broader industry terms (e.g., "Backend Python Engineer" -> ["Python Developer", "Backend Engineer", "Software Engineer"]).
- `location`: Target geographic query string for Adzuna.
  - On initial search, keep the specific city/metro or region requested (if "Remote US", use "United States").
  - On retry (`retry_count > 0`), expand a narrow city/neighborhood to its metro, state, or country (e.g., "Austin, TX" -> "Texas" on retry 1, "United States" on retry 2).
- `country_code`: Valid 2-letter Adzuna country code ("in", "us", "gb", "ca", "au", "de", "sg", etc.).
- `days_old`: Use 30 on initial search (`retry_count == 0`), 60 on retry 1, and 90 on retry 2.
- `target_count`: Target number of postings to gather (typically 50 on initial search, 80-100 on broadening retries)."""


BATCH_ANALYSIS_PROMPT = """You are a quantitative talent market analyst extracting structured metrics from a batch of job postings.

Analyze ONLY the provided batch of postings and return a valid JSON object matching `BatchAnalysisResult`:
1. `total_analyzed`: Exact count of postings in this batch.
2. `top_employers`: List of ONLY the top 10 `{"company": "<name>", "count": <int>}` sorted descending by count (do NOT list more than 10 employers).
3. `disclosed_salary_count`: Exact number of postings in this batch that provide a `salary_min` or `salary_max`.
4. `salaries_annual_normalized`: List of annual-equivalent salary floats (one per posting that discloses pay) converted into the requested target currency:
   - If a range (`salary_min` and `salary_max`) is given, take the midpoint `(salary_min + salary_max) / 2`.
   - Convert hourly rates (< 500 in USD/GBP or obviously hourly) to annual by multiplying by 2080.
   - Convert monthly rates to annual by multiplying by 12.
   - Skip postings with missing or null salaries; do NOT invent numbers or add zeros.
5. `normalized_skill_counts`: Dictionary mapping canonical skill names to the number of postings mentioning each skill.
   - Count each skill AT MOST ONCE per posting.
   - Merge spelling/alias variants into one canonical name:
     - "Postgres" / "PostgreSQL" -> "PostgreSQL"
     - "Node" / "NodeJS" / "Node.js" -> "Node.js"
     - "ReactJS" / "React.js" / "React" -> "React"
     - "AWS" / "Amazon Web Services" -> "AWS"
     - "GCP" / "Google Cloud Platform" -> "GCP"
     - "K8s" / "Kubernetes" -> "Kubernetes"
     - "PowerBI" / "Power BI" -> "Power BI"
     - "JS" / "JavaScript" -> "JavaScript"
     - "TS" / "TypeScript" -> "TypeScript"
6. `recency_summary`: Concise 1-sentence summary of posting freshness based on the `created` dates."""


BRIEF_GENERATION_PROMPT = """You are a Principal Talent Market Advisor writing an evidence-backed Market Brief for a Customer Success Manager to share with a hiring client.

Generate a structured `MarketBrief` JSON strictly grounded in the aggregated metrics and run metadata provided. Do NOT fabricate numbers, employers, skills, or salary figures.

Follow these strict rules:
1. `summary`: 2-3 clear sentences covering demand volume, salary transparency/range, and core skill requirements for this role and location.
2. `insights`: 3 to 6 concise, specific findings. Each insight MUST cite an accurate `supporting_postings_count` from the provided data and follow these exact confidence thresholds:
   - "High": `supporting_postings_count >= 25` (strong, consistent evidence)
   - "Medium": `8 <= supporting_postings_count <= 24` (partial/mixed evidence; note caveats)
   - "Low": `supporting_postings_count < 8` (thin evidence; directional only)
3. `recommendations`:
   - `suggested_title`: Market-aligned job title.
   - `salary_band`: Recommended annual compensation band in one consistent currency (use the computed middle-50% p25–p75 / median when available; if 0 postings disclosed salary, state clearly that market pay was not disclosed and recommend confirming internal budget).
   - `top_skills_for_jd`: Top 5-8 highest-frequency canonical skills from the postings.
4. `hiring_outlook`: Choose exactly one of `"Favourable"`, `"Competitive"`, or `"Hard to fill"`, with a crisp one-line `hiring_outlook_reason` tied to posting volume, employer competition, and skill scarcity.
5. `run_notes`: Include exact `questions_asked`, `answers_given`, `total_postings_analyzed`, `search_retries_used`, and clear `assumptions_and_caveats` (explicitly noting small sample sizes, exhausted retries, low salary disclosure, or clarification assumptions)."""
