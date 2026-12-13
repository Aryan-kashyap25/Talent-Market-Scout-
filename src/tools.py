"""Jobs API tool, location-to-country mapping, and deduplication helpers.

This module exposes the ``search_adzuna_jobs`` LangChain tool backed by the
Adzuna Jobs API along with deterministic country inference and posting
deduplication utilities.
"""

import os
import re
from typing import Any, Optional

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

from src.state import JobPosting

load_dotenv()

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
MAX_RESULTS_PER_PAGE = 50
MAX_PAGES = 5
MAX_TOTAL_RESULTS = MAX_RESULTS_PER_PAGE * MAX_PAGES  # 250 jobs max
REQUEST_TIMEOUT_SECONDS = 15

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
}

_COUNTRY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "in",
        (
            "india",
            "bangalore",
            "bengaluru",
            "mumbai",
            "delhi",
            "new delhi",
            "ncr",
            "noida",
            "gurgaon",
            "gurugram",
            "hyderabad",
            "pune",
            "chennai",
            "kolkata",
            "ahmedabad",
            "jaipur",
            "kochi",
            "karnataka",
            "maharashtra",
            "telangana",
            "tamil nadu",
        ),
    ),
    (
        "gb",
        (
            "uk",
            "u.k.",
            "united kingdom",
            "great britain",
            "britain",
            "england",
            "scotland",
            "wales",
            "london",
            "manchester",
            "birmingham",
            "edinburgh",
            "bristol",
            "leeds",
            "glasgow",
        ),
    ),
    (
        "us",
        (
            "usa",
            "u.s.",
            "u.s.a.",
            "united states",
            "us",
            "texas",
            "austin",
            "dallas",
            "houston",
            "san antonio",
            "new york",
            "nyc",
            "san francisco",
            "bay area",
            "california",
            "seattle",
            "chicago",
            "boston",
            "los angeles",
            "atlanta",
            "denver",
            "miami",
            "washington",
            "florida",
            "illinois",
            "massachusetts",
        ),
    ),
    ("ca", ("canada", "toronto", "vancouver", "montreal", "ottawa", "calgary")),
    ("au", ("australia", "sydney", "melbourne", "brisbane", "perth")),
    ("de", ("germany", "berlin", "munich", "frankfurt", "hamburg")),
    ("sg", ("singapore",)),
]


def infer_country_code(location: str) -> str:
    """Infer a valid 2-letter Adzuna country code from a free-text location string.

    Args:
        location: City, state, or country name (e.g., ``"Bangalore"``, ``"Texas"``).

    Returns:
        A 2-letter Adzuna country code such as ``"in"``, ``"us"``, or ``"gb"``.
        Defaults to ``"us"`` when no specific location keyword matches.
    """
    if not location or not location.strip():
        return "us"

    normalized = location.strip().lower()

    for code, keywords in _COUNTRY_KEYWORDS:
        for keyword in keywords:
            pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)"
            if re.search(pattern, normalized):
                return code

    return "us"


def _normalize_country_code(country_code: str, where: str) -> str:
    """Normalize an explicit country code or infer one from ``where``."""
    cleaned = (country_code or "").strip().lower()
    if not cleaned:
        return infer_country_code(where)
    if cleaned == "uk":
        return "gb"
    if cleaned == "usa":
        return "us"
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned
    return infer_country_code(where or cleaned)


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate job postings while preserving the first occurrence.

    Duplicates are detected using normalized ``(title, company)`` pairs and
    non-empty posting ``id`` values.

    Args:
        postings: List of normalized ``JobPosting`` objects.

    Returns:
        Deduplicated list of ``JobPosting`` objects in original encounter order.
    """
    unique: list[JobPosting] = []
    seen_pairs: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()

    for posting in postings:
        norm_title = posting.title.strip().lower()
        norm_company = posting.company.strip().lower()
        pair = (norm_title, norm_company)
        posting_id = posting.id.strip()

        if posting_id and posting_id in seen_ids:
            continue
        if pair in seen_pairs:
            continue

        if posting_id:
            seen_ids.add(posting_id)
        seen_pairs.add(pair)
        unique.append(posting)

    return unique


def _sanitize_error_text(text: str, app_id: str, app_key: str) -> str:
    """Redact API credentials from exception messages before returning or logging."""
    sanitized = text
    if app_id:
        sanitized = sanitized.replace(app_id, "***")
    if app_key:
        sanitized = sanitized.replace(app_key, "***")
    return sanitized


def _safe_float(value: Any) -> Optional[float]:
    """Convert a raw salary value to ``float`` when present and valid."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_adzuna_posting(
    raw: dict[str, Any],
    fallback_location: str,
    currency: Optional[str],
) -> JobPosting:
    """Parse a single raw Adzuna JSON result into a validated ``JobPosting``."""
    company_obj = raw.get("company")
    if isinstance(company_obj, dict):
        company_name = str(company_obj.get("display_name") or "Unknown").strip() or "Unknown"
    else:
        company_name = "Unknown"

    location_obj = raw.get("location")
    if isinstance(location_obj, dict):
        location_name = (
            str(location_obj.get("display_name") or fallback_location or "Unknown").strip()
            or "Unknown"
        )
    else:
        location_name = (fallback_location or "Unknown").strip() or "Unknown"

    created_val = raw.get("created")
    redirect_val = raw.get("redirect_url")

    return JobPosting(
        id=str(raw.get("id") or "").strip(),
        title=str(raw.get("title") or "").strip() or "Untitled Role",
        company=company_name,
        location=location_name,
        description=str(raw.get("description") or "").strip(),
        salary_min=_safe_float(raw.get("salary_min")),
        salary_max=_safe_float(raw.get("salary_max")),
        salary_currency=currency,
        created=str(created_val).strip() if created_val else None,
        redirect_url=str(redirect_val).strip() if redirect_val else None,
    )


@tool
def search_adzuna_jobs(
    what: str,
    where: str,
    country_code: str = "",
    max_days_old: int = 30,
    target_results: int = 50,
) -> dict[str, Any]:
    """Search real job postings via the Adzuna Jobs API and return deduplicated results.

    Use this tool to fetch active job listings for a specific role and location.
    It automatically infers the Adzuna country code if omitted, paginates up to
    5 pages (maximum 250 jobs), deduplicates results, and handles API errors
    or rate limits gracefully.

    Args:
        what: Job title or keyword query (e.g., ``"Data Analyst"``).
        where: Target city, state, or country (e.g., ``"Bangalore"`` or ``"Texas"``).
        country_code: Optional 2-letter Adzuna country code such as ``"in"``,
            ``"us"``, or ``"gb"``. Leave empty to infer automatically from ``where``.
        max_days_old: Maximum age of postings in days (default: 30).
        target_results: Maximum number of deduplicated postings to collect,
            capped at 250 (default: 50).

    Returns:
        A dictionary containing:
            - ``postings``: List of serialized ``JobPosting`` dictionaries.
            - ``total_fetched``: Count of unique postings returned.
            - ``country_used``: The 2-letter Adzuna country code queried.
            - ``error``: Error message string if an issue occurred, else ``None``.
    """
    load_dotenv()
    app_id = (os.getenv("ADZUNA_APP_ID") or "").strip()
    app_key = (os.getenv("ADZUNA_APP_KEY") or "").strip()
    country = _normalize_country_code(country_code, where)

    if (
        not app_id
        or not app_key
        or app_id == "your_adzuna_app_id_here"
        or app_key == "your_adzuna_app_key_here"
    ):
        return {
            "postings": [],
            "total_fetched": 0,
            "country_used": country,
            "error": (
                "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment/.env. "
                "Please configure valid Adzuna API credentials."
            ),
        }

    clamped_target = max(1, min(int(target_results), MAX_TOTAL_RESULTS))
    currency = COUNTRY_CURRENCY_MAP.get(country)
    collected: list[JobPosting] = []
    error_msg: Optional[str] = None

    for page in range(1, MAX_PAGES + 1):

        url = f"{ADZUNA_BASE_URL}/{country}/search/{page}"
        params: dict[str, Any] = {
            "app_id": app_id,
            "app_key": app_key,
            "what": what,
            "results_per_page": MAX_RESULTS_PER_PAGE,
            "max_days_old": max(1, int(max_days_old)),
            "content-type": "application/json",
        }
        if where and where.strip():
            params["where"] = where.strip()

        try:
            response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            payload = response.json()
        except requests.exceptions.Timeout:
            error_msg = (
                f"Adzuna API request timed out after {REQUEST_TIMEOUT_SECONDS}s "
                f"on page {page} (country='{country}')."
            )
            break
        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code == 429:
                error_msg = (
                    f"Adzuna API rate limit exceeded (HTTP 429) on page {page}. "
                    "Returning postings collected before throttling."
                )
            else:
                reason = exc.response.reason if exc.response is not None else "HTTP error"
                error_msg = (
                    f"Adzuna API HTTP error ({status_code or 'unknown'}: {reason}) "
                    f"on page {page} (country='{country}')."
                )
            break
        except requests.exceptions.RequestException as exc:
            error_msg = (
                f"Adzuna API request failed on page {page}: "
                f"{_sanitize_error_text(str(exc), app_id, app_key)}"
            )
            break
        except ValueError as exc:
            error_msg = f"Failed to decode JSON response from Adzuna on page {page}: {exc}"
            break

        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list) or not results:
            break

        for raw_job in results:
            if isinstance(raw_job, dict):
                collected.append(_parse_adzuna_posting(raw_job, where, currency))

        unique_so_far = deduplicate_postings(collected)
        if len(unique_so_far) >= clamped_target:
            break
        if len(results) < MAX_RESULTS_PER_PAGE:
            break

    unique_postings = deduplicate_postings(collected)[:clamped_target]

    return {
        "postings": [posting.model_dump() for posting in unique_postings],
        "total_fetched": len(unique_postings),
        "country_used": country,
        "error": error_msg,
    }


if __name__ == "__main__":
    # 1. Country inference checks
    assert infer_country_code("Bangalore") == "in"
    assert infer_country_code("Bengaluru, Karnataka") == "in"
    assert infer_country_code("Austin, Texas") == "us"
    assert infer_country_code("London, UK") == "gb"
    assert infer_country_code("Remote") == "us"

    # 2. Deduplication unit checks
    sample_postings = [
        JobPosting(
            id="1",
            title=" Data Analyst ",
            company="Acme Corp",
            location="Bangalore",
            description="SQL and Python",
        ),
        JobPosting(
            id="2",
            title="data analyst",
            company=" acme corp ",
            location="Bengaluru",
            description="Duplicate by title+company",
        ),
        JobPosting(
            id="1",
            title="Senior Data Analyst",
            company="Acme Corp",
            location="Bangalore",
            description="Duplicate by id",
        ),
        JobPosting(
            id="3",
            title="Data Analyst",
            company="Beta Inc",
            location="Bangalore",
            description="Unique posting",
        ),
    ]
    deduped = deduplicate_postings(sample_postings)
    assert len(deduped) == 2
    assert [p.id for p in deduped] == ["1", "3"]
    print("UNIT_CHECKS_OK: country mapping and deduplication passed.")

    # 3. Optional live API smoke test if non-placeholder credentials are present
    load_dotenv()
    _app_id = (os.getenv("ADZUNA_APP_ID") or "").strip()
    _app_key = (os.getenv("ADZUNA_APP_KEY") or "").strip()
    has_real_keys = (
        bool(_app_id)
        and bool(_app_key)
        and "your_adzuna" not in _app_id.lower()
        and "your_adzuna" not in _app_key.lower()
    )

    if has_real_keys:
        result = search_adzuna_jobs.invoke(
            {
                "what": "Data Analyst",
                "where": "Bangalore",
                "max_days_old": 30,
                "target_results": 5,
            }
        )
        print(
            f"LIVE_SMOKE_OK: country_used={result['country_used']}, "
            f"total_fetched={result['total_fetched']}, error={result['error']}"
        )
        if result["postings"]:
            first = result["postings"][0]
            print(f"SAMPLE_POSTING: title={first['title']!r}, company={first['company']!r}")
    else:
        print("LIVE_SMOKE_SKIPPED: Adzuna credentials missing or placeholder in .env.")
