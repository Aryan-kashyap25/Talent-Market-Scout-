"""Typed LangGraph state and Pydantic schemas for the Talent Market Scout Agent.

This module defines:
1. Pydantic models representing intermediate artifacts (search plans, normalized
   job postings, batch analysis outputs) and the final structured market brief.
2. ``AgentState``, the central ``TypedDict`` passed between LangGraph nodes.
"""

from typing import Any, Literal, Optional, TypedDict
from pydantic import BaseModel, Field


class SearchPlan(BaseModel):
    """Structured plan for querying a jobs API."""

    title_variants: list[str] = Field(
        ...,
        description=(
            "List of job title query variants to cover common naming differences "
            "(e.g., ['Data Analyst', 'Business Data Analyst'])."
        ),
    )
    """Job title query variants to search for."""

    location: str = Field(
        ...,
        description="Target geographic location string (city, state, or country).",
    )
    """Target geographic location string."""

    country_code: str = Field(
        ...,
        description="Two-letter ISO country code for the jobs API (e.g., 'in', 'us', 'gb').",
    )
    """Two-letter ISO country code for API routing (e.g., 'in' or 'us')."""

    days_old: int = Field(
        ...,
        description="Maximum age of job postings to fetch, in days.",
    )
    """Maximum posting age window in days."""

    target_count: int = Field(
        ...,
        description="Desired number of deduplicated job postings to collect.",
    )
    """Target number of job postings to gather."""


class JobPosting(BaseModel):
    """Normalized representation of a single job posting returned by a jobs API."""

    id: str = Field(
        ...,
        description="Unique identifier of the job posting from the source API.",
    )
    """Unique posting identifier."""

    title: str = Field(
        ...,
        description="Job title as listed in the posting.",
    )
    """Job title."""

    company: str = Field(
        ...,
        description="Hiring employer or staffing agency name.",
    )
    """Employer or company name."""

    location: str = Field(
        ...,
        description="Formatted location string for the job posting.",
    )
    """Job location string."""

    description: str = Field(
        ...,
        description="Full or snippet job description text.",
    )
    """Job description text."""

    salary_min: Optional[float] = Field(
        default=None,
        description="Minimum disclosed salary figure, if available.",
    )
    """Minimum disclosed salary, if provided."""

    salary_max: Optional[float] = Field(
        default=None,
        description="Maximum disclosed salary figure, if available.",
    )
    """Maximum disclosed salary, if provided."""

    salary_currency: Optional[str] = Field(
        default=None,
        description="Currency code or symbol for the disclosed salary (e.g., 'INR', 'USD').",
    )
    """Currency of the disclosed salary, if known."""

    created: Optional[str] = Field(
        default=None,
        description="ISO-8601 timestamp or date string indicating when the posting was created.",
    )
    """Posting creation timestamp/date string, if provided."""

    redirect_url: Optional[str] = Field(
        default=None,
        description="Direct URL to view the original job posting.",
    )
    """URL linking to the original job posting, if available."""


class BatchAnalysisResult(BaseModel):
    """Aggregated market metrics extracted from a single batch of job postings."""

    total_analyzed: int = Field(
        ...,
        description="Total number of postings analyzed in this batch.",
    )
    """Number of job postings analyzed in the batch."""

    top_employers: list[dict[str, Any]] = Field(
        ...,
        description=(
            "List of top hiring employers and their posting counts in this batch "
            "(e.g., [{'company': 'Acme Corp', 'count': 5}])."
        ),
    )
    """Top hiring employers with counts for this batch."""

    disclosed_salary_count: int = Field(
        ...,
        description="Count of postings in this batch that disclose compensation.",
    )
    """Number of postings disclosing salary information."""

    salaries_annual_normalized: list[float] = Field(
        ...,
        description=(
            "List of annual-equivalent salary figures normalized into the target "
            "currency (e.g., midpoints of disclosed ranges)."
        ),
    )
    """Annualized salary figures normalized to a single currency and period."""

    normalized_skill_counts: dict[str, int] = Field(
        ...,
        description=(
            "Mapping of canonical skill names (merging variants such as 'Postgres' "
            "and 'PostgreSQL') to the number of postings mentioning each skill."
        ),
    )
    """Normalized skill frequencies counted at most once per posting."""

    recency_summary: str = Field(
        ...,
        description="Brief summary of posting freshness and date distribution in this batch.",
    )
    """Summary of how recent the postings in this batch are."""


class InsightItem(BaseModel):
    """Single evidence-backed finding included in the final market brief."""

    finding: str = Field(
        ...,
        description="Concise, specific market finding grounded in the analyzed postings.",
    )
    """Evidence-backed market finding statement."""

    confidence: Literal["High", "Medium", "Low"] = Field(
        ...,
        description=(
            "Confidence level based on sample size and consistency: 'High' for strong "
            "consistent evidence, 'Medium' for partial/mixed evidence, 'Low' for thin evidence."
        ),
    )
    """Confidence tag indicating strength of supporting evidence."""

    supporting_postings_count: int = Field(
        ...,
        description="Exact number of analyzed postings supporting this finding.",
    )
    """Number of postings backing this insight."""


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the client's job campaign."""

    suggested_title: str = Field(
        ...,
        description="Recommended job title aligned with market search and candidate terminology.",
    )
    """Recommended job title for the campaign."""

    salary_band: str = Field(
        ...,
        description="Recommended target compensation band in a single currency and period.",
    )
    """Recommended compensation range."""

    top_skills_for_jd: list[str] = Field(
        ...,
        description="Prioritized list of top market-demanded skills to lead the job description with.",
    )
    """Top skills recommended to highlight in the job description."""


class RunNotes(BaseModel):
    """Audit trail and methodology notes for a completed agent run."""

    questions_asked: list[str] = Field(
        ...,
        description="Clarifying questions posed to the user during intake, if any.",
    )
    """Clarifying questions asked during the run."""

    answers_given: list[str] = Field(
        ...,
        description="Answers provided by the user in response to clarifying questions.",
    )
    """User answers received upon resuming from interrupt."""

    total_postings_analyzed: int = Field(
        ...,
        description="Total number of deduplicated postings included in the final analysis.",
    )
    """Total count of deduplicated postings analyzed."""

    search_retries_used: int = Field(
        ...,
        description="Number of search-broadening retries executed (0 to 2).",
    )
    """Count of search-broadening retries performed."""

    assumptions_and_caveats: list[str] = Field(
        ...,
        description=(
            "Explicit assumptions, currency/period conversions, data gaps, or "
            "low-sample caveats relevant to interpreting the brief."
        ),
    )
    """Assumptions, data caveats, and limitations noted during the run."""


class MarketBrief(BaseModel):
    """Structured talent market brief ready for a Customer Success Manager and client."""

    summary: str = Field(
        ...,
        description="2-3 sentence executive summary of the talent market for this role and location.",
    )
    """Executive summary of the market (2-3 sentences)."""

    insights: list[InsightItem] = Field(
        ...,
        description="List of evidence-backed findings with confidence tags and posting counts.",
    )
    """Evidence-backed market insights."""

    recommendations: Recommendations = Field(
        ...,
        description="Recommended job title, salary band, and priority skills for the job description.",
    )
    """Actionable campaign recommendations."""

    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"] = Field(
        ...,
        description="Overall hiring difficulty assessment for the role and location.",
    )
    """Overall hiring outlook classification."""

    hiring_outlook_reason: str = Field(
        ...,
        description="One-line justification for the selected hiring outlook.",
    )
    """One-line rationale for the hiring outlook."""

    run_notes: RunNotes = Field(
        ...,
        description="Transparent trace of clarifications, sample size, retries, and caveats.",
    )
    """Audit trail and caveats for the run."""


class AgentState(TypedDict):
    """Typed LangGraph state shared across all nodes of the Talent Market Scout Agent.

    Fields:
        raw_request: Original unstructured hiring request submitted by the user.
        role: Extracted or clarified target job role/title.
        location: Extracted or clarified target geographic location.
        seniority: Optional seniority level (e.g., 'Junior', 'Mid', 'Senior').
        work_mode: Optional work arrangement (e.g., 'Remote', 'Hybrid', 'On-site').
        currency: Optional preferred currency code for salary reporting (e.g., 'INR', 'USD').
        is_clear: Whether the hiring request has sufficient specificity to plan a search.
        clarifying_questions: 1-3 targeted questions generated when ``is_clear`` is False.
        user_answers: Responses supplied by the user when resuming after ``interrupt()``.
        search_plan: Structured search parameters generated for fetching job postings.
        postings: Deduplicated list of normalized job postings collected from the jobs API.
        retry_count: Number of search-broadening retries attempted so far (max 2).
        batch_analyses: Intermediate market analyses produced for each batch of postings.
        final_brief: Validated Pydantic ``MarketBrief`` produced at the end of the run.
        final_brief_markdown: Human-readable Markdown rendering of ``final_brief``.
        error_log: Non-fatal warnings and handled error messages encountered during execution.
    """

    raw_request: str
    role: Optional[str]
    location: Optional[str]
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]
    is_clear: bool
    clarifying_questions: list[str]
    user_answers: list[str]
    search_plan: Optional[SearchPlan]
    postings: list[JobPosting]
    retry_count: int
    batch_analyses: list[BatchAnalysisResult]
    final_brief: Optional[MarketBrief]
    final_brief_markdown: Optional[str]
    error_log: list[str]
