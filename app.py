"""Executive Talent Market Intelligence Dashboard powered by LangGraph, Groq, and Adzuna."""

import html
from typing import Any, Optional
from uuid import uuid4

import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command

from src.graph import build_graph
from src.nodes import _compute_aggregated_stats
from src.state import BatchAnalysisResult, JobPosting, MarketBrief

st.set_page_config(
    page_title="Joveo Talent Market Scout",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEMO_PRESETS: list[tuple[str, str]] = [
    ("Data Analyst, Bangalore", "Clear flow · skips HITL pause"),
    ("Engineer, Texas", "Ambiguous · triggers HITL pause"),
    ("Senior Backend Python Engineer, Remote US", "Clear flow · remote US"),
]

PIPELINE_STAGES: list[tuple[str, str]] = [
    ("intake", "1. Intake"),
    ("clarify", "2. HITL Clarify"),
    ("search", "3. Search & Dedupe"),
    ("analyse", "4. Batch Analysis"),
    ("brief", "5. Market Brief"),
]

CUSTOM_CSS = """
<style>
/* Global layout tightening */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

/* Sleek Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 65%, #172554 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 14px;
    padding: 1.5rem 1.85rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.25);
}
.hero-kicker {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.6rem;
}
.hero-title {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 750;
    color: #F8FAFC;
    line-height: 1.2;
}
.hero-subtitle {
    margin: 0.45rem 0 0 0;
    font-size: 0.96rem;
    color: #CBD5E1;
}

/* KPI & Content Cards */
.kpi-card {
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 1rem 1.1rem;
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.4rem;
}
.kpi-value {
    font-size: 1.15rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.3;
    word-break: break-word;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #94A3B8;
    margin-top: 0.35rem;
}

/* Executive Summary Callout */
.summary-callout {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.94));
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-left: 4px solid #38BDF8;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin: 1rem 0 1.25rem 0;
}
.summary-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #38BDF8;
    margin-bottom: 0.35rem;
}
.summary-text {
    font-size: 0.98rem;
    line-height: 1.55;
    color: #F1F5F9;
    margin: 0;
}
.summary-reason {
    margin-top: 0.65rem;
    padding-top: 0.55rem;
    border-top: 1px solid rgba(148, 163, 184, 0.18);
    font-size: 0.86rem;
    color: #CBD5E1;
}

/* Insight Cards */
.insight-card {
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.7rem;
}
.insight-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}
.insight-count {
    font-size: 0.78rem;
    color: #94A3B8;
    font-weight: 500;
}
.insight-body {
    font-size: 0.92rem;
    color: #E2E8F0;
    line-height: 1.45;
    margin: 0;
}

/* Pill Badges */
.pill {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
}
.pill-emerald {
    background: rgba(16, 185, 129, 0.16);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.42);
}
.pill-amber {
    background: rgba(245, 158, 11, 0.16);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.42);
}
.pill-rose {
    background: rgba(244, 63, 94, 0.16);
    color: #FB7185;
    border: 1px solid rgba(244, 63, 94, 0.42);
}
.pill-slate {
    background: rgba(148, 163, 184, 0.16);
    color: #CBD5E1;
    border: 1px solid rgba(148, 163, 184, 0.35);
}
.skill-pill {
    display: inline-block;
    font-size: 0.8rem;
    font-weight: 600;
    color: #E0F2FE;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.34);
    border-radius: 999px;
    padding: 0.25rem 0.7rem;
    margin: 0.2rem 0.25rem 0.2rem 0;
}

/* HITL Clarification Card */
.hitl-card {
    background: linear-gradient(135deg, rgba(30, 27, 75, 0.92), rgba(15, 23, 42, 0.95));
    border: 1px solid rgba(99, 102, 241, 0.55);
    border-left: 4px solid #6366F1;
    border-radius: 12px;
    padding: 1.15rem 1.35rem;
    margin: 0.85rem 0 1rem 0;
}
.hitl-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 0.35rem 0;
}
.hitl-subtitle {
    font-size: 0.88rem;
    color: #CBD5E1;
    margin: 0;
}

/* Sidebar Pipeline Tracker */
.stage-row {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.42rem 0.6rem;
    border-radius: 8px;
    margin-bottom: 0.35rem;
    font-size: 0.84rem;
    border: 1px solid transparent;
}
.stage-done {
    background: rgba(16, 185, 129, 0.12);
    border-color: rgba(16, 185, 129, 0.3);
    color: #6EE7B7;
}
.stage-active {
    background: rgba(56, 189, 248, 0.16);
    border-color: rgba(56, 189, 248, 0.45);
    color: #7DD3FC;
    font-weight: 700;
}
.stage-skipped {
    background: rgba(148, 163, 184, 0.08);
    color: #64748B;
}
.stage-pending {
    background: rgba(15, 23, 42, 0.45);
    color: #94A3B8;
}

/* Button refinement */
div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
}
</style>
"""


@st.cache_resource
def get_graph():
    """Cache a single compiled LangGraph instance with MemorySaver across reruns."""
    return build_graph()


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "thread_id": str(uuid4()),
        "query_input": "Data Analyst, Bangalore",
        "paused_payload": None,
        "result_state": None,
        "pipeline_status": "idle",
        "used_clarify": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(preset_query: str) -> None:
    """Callback for sidebar demo preset buttons."""
    st.session_state["query_input"] = preset_query
    st.session_state["paused_payload"] = None
    st.session_state["result_state"] = None
    st.session_state["pipeline_status"] = "idle"
    st.session_state["used_clarify"] = False


def _extract_interrupt_payload(
    result: dict[str, Any],
    scout_graph: Any,
    config: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Return interrupt payload dict if the graph paused for user input."""
    interrupts = result.get("__interrupt__")
    if interrupts:
        raw_val = getattr(interrupts[0], "value", interrupts[0])
        if isinstance(raw_val, dict):
            return raw_val
        return {"message": str(raw_val), "questions": []}

    snapshot = scout_graph.get_state(config)
    if getattr(snapshot, "next", None):
        return {
            "message": "Please clarify a few details so I can pull accurate job market data:",
            "questions": result.get("clarifying_questions") or [],
        }
    return None


def _coerce_market_brief(raw_brief: Any) -> Optional[MarketBrief]:
    """Validate and return a ``MarketBrief`` model when present."""
    if isinstance(raw_brief, MarketBrief):
        return raw_brief
    if isinstance(raw_brief, dict):
        return MarketBrief.model_validate(raw_brief)
    return None


def _outlook_pill_class(outlook: str) -> str:
    """Map hiring outlook to badge CSS class."""
    if outlook == "Favourable":
        return "pill-emerald"
    if outlook == "Competitive":
        return "pill-amber"
    return "pill-rose"


def _confidence_pill_class(confidence: str) -> str:
    """Map insight confidence level to badge CSS class."""
    if confidence == "High":
        return "pill-emerald"
    if confidence == "Medium":
        return "pill-amber"
    return "pill-slate"


def _compute_skill_chart_df(
    result_state: dict[str, Any],
    brief: MarketBrief,
) -> tuple[pd.DataFrame, bool]:
    """Build DataFrame of top requested skills for the horizontal bar chart.

    Returns ``(df, is_exact_counts)`` where ``is_exact_counts`` indicates whether
    values come directly from aggregated posting counts or priority fallback.
    """
    raw_postings = result_state.get("postings") or []
    postings = [
        p if isinstance(p, JobPosting) else JobPosting.model_validate(p)
        for p in raw_postings
    ]
    raw_batches = result_state.get("batch_analyses") or []
    batches = [
        b if isinstance(b, BatchAnalysisResult) else BatchAnalysisResult.model_validate(b)
        for b in raw_batches
    ]
    currency = result_state.get("currency") or "USD"

    if postings or batches:
        stats = _compute_aggregated_stats(postings, batches, currency)
        top_skills = stats.get("top_skills") or []
        if top_skills:
            rows = [
                {"Skill": str(item["skill"]), "Postings": int(item["count"])}
                for item in top_skills[:10]
                if int(item.get("count") or 0) > 0
            ]
            if rows:
                return pd.DataFrame(rows), True

    # Fallback: rank recommended JD skills cleanly when batch counts are unavailable
    jd_skills = brief.recommendations.top_skills_for_jd[:10]
    if jd_skills:
        rows = [
            {"Skill": sk, "Postings": len(jd_skills) - idx}
            for idx, sk in enumerate(jd_skills)
        ]
        return pd.DataFrame(rows), False

    return pd.DataFrame(columns=["Skill", "Postings"]), False


def _render_sidebar(brief: Optional[MarketBrief]) -> None:
    """Render sidebar demo presets, live pipeline tracker, and run metadata."""
    with st.sidebar:
        st.markdown("### ⚡ Quick Demo Presets")
        st.caption("Pre-fill the hiring request box for instant demos.")
        for preset_text, helper in DEMO_PRESETS:
            st.button(
                preset_text,
                key=f"preset_{preset_text}",
                help=helper,
                width="stretch",
                on_click=_apply_preset,
                args=(preset_text,),
            )

        st.divider()
        st.markdown("### 🧭 Agent Pipeline")
        status = st.session_state.get("pipeline_status", "idle")
        used_clarify = bool(st.session_state.get("used_clarify", False))

        for stage_id, label in PIPELINE_STAGES:
            if status == "idle":
                css_cls, icon = "stage-pending", "○"
            elif status == "paused":
                if stage_id == "intake":
                    css_cls, icon = "stage-done", "✓"
                elif stage_id == "clarify":
                    css_cls, icon = "stage-active", "●"
                else:
                    css_cls, icon = "stage-pending", "○"
            else:  # completed
                if stage_id == "clarify" and not used_clarify:
                    css_cls, icon = "stage-skipped", "—"
                else:
                    css_cls, icon = "stage-done", "✓"

            st.markdown(
                f'<div class="stage-row {css_cls}"><span>{icon}</span><span>{html.escape(label)}</span></div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("### 📊 Run Metadata")
        tid = str(st.session_state.get("thread_id", ""))
        st.caption(f"**Thread ID:** `{tid[:12]}…`")
        if brief is not None:
            st.metric("Postings Analysed", brief.run_notes.total_postings_analyzed)
            st.metric("Search Retries Used", f"{brief.run_notes.search_retries_used} / 2")
        elif status == "paused":
            st.info("Paused in `clarify_node` — awaiting user input.")
        else:
            st.caption("Run a search to inspect live posting counts and retries.")


def _render_hitl_card(scout_graph: Any, paused_payload: dict[str, Any]) -> None:
    """Render the interactive Human-in-the-Loop clarification card."""
    questions: list[str] = [
        str(q).strip() for q in (paused_payload.get("questions") or []) if str(q).strip()
    ]
    message = str(
        paused_payload.get(
            "message",
            "Please clarify a few details so I can pull accurate job market data:",
        )
    )

    st.markdown(
        f"""
        <div class="hitl-card">
            <div class="hitl-title">⏸️ Clarification Needed (Human-in-the-Loop Pause)</div>
            <p class="hitl-subtitle">{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("clarify_resume_form"):
        individual_answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            st.markdown(f"**{idx}. {question}**")
            ans = st.text_input(
                f"Answer {idx}",
                key=f"clarify_q_{st.session_state['thread_id']}_{idx}",
                placeholder="Enter your answer (optional if using combined box below)",
                label_visibility="collapsed",
            )
            individual_answers.append(ans.strip())

        combined_note = st.text_area(
            "Or provide a single combined reply / additional context",
            key=f"clarify_combined_{st.session_state['thread_id']}",
            placeholder="e.g., Senior Backend Software Engineer in Austin, Texas, hybrid, USD (leave blank for smart defaults)",
            height=80,
        )

        resumed = st.form_submit_button(
            "Resume Market Scout →",
            type="primary",
            width="stretch",
        )

    if resumed:
        parts: list[str] = []
        for idx, (q, ans) in enumerate(zip(questions, individual_answers), start=1):
            if ans:
                parts.append(f"Q{idx} ({q}): {ans}")
        if combined_note and combined_note.strip():
            parts.append(combined_note.strip())

        reply_payload = "\n".join(parts) if parts else "anything is fine"
        config = {"configurable": {"thread_id": st.session_state["thread_id"]}}

        try:
            with st.spinner("Resuming scout, fetching live postings, and generating market brief..."):
                result = scout_graph.invoke(Command(resume=reply_payload), config=config)

            next_pause = _extract_interrupt_payload(result, scout_graph, config)
            if next_pause is not None:
                st.session_state["paused_payload"] = next_pause
                st.session_state["pipeline_status"] = "paused"
            else:
                st.session_state["paused_payload"] = None
                st.session_state["result_state"] = result
                st.session_state["pipeline_status"] = "completed"
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to resume scout: {exc}")


def _render_dashboard(result_state: dict[str, Any], brief: MarketBrief) -> None:
    """Render the executive KPI row, summary callout, and 3 organized tabs."""
    outlook = brief.hiring_outlook
    outlook_cls = _outlook_pill_class(outlook)
    total_postings = brief.run_notes.total_postings_analyzed
    retries_used = brief.run_notes.search_retries_used
    salary_band = brief.recommendations.salary_band
    suggested_title = brief.recommendations.suggested_title

    # Top KPI Row (4 columns)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Hiring Outlook</div>
                <div><span class="pill {outlook_cls}">{html.escape(outlook)}</span></div>
                <div class="kpi-sub">Market difficulty assessment</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Postings Analysed</div>
                <div class="kpi-value">{total_postings}</div>
                <div class="kpi-sub">{retries_used} of 2 search retries used</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Recommended Salary Band</div>
                <div class="kpi-value">{html.escape(salary_band)}</div>
                <div class="kpi-sub">Normalized target compensation</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Suggested JD Title</div>
                <div class="kpi-value">{html.escape(suggested_title)}</div>
                <div class="kpi-sub">Aligned with search demand</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Executive Summary Callout
    st.markdown(
        f"""
        <div class="summary-callout">
            <div class="summary-title">Executive Market Summary</div>
            <p class="summary-text">{html.escape(brief.summary)}</p>
            <div class="summary-reason">
                <strong>Outlook Rationale:</strong> {html.escape(brief.hiring_outlook_reason)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Three Organized Tabs
    tab_insights, tab_markdown, tab_json = st.tabs(
        [
            "📈 Visual Insights & Skills",
            "📄 Full Client Brief (Markdown)",
            "🧾 Structured JSON & Export",
        ]
    )

    with tab_insights:
        col_left, col_right = st.columns([1.25, 1.0], gap="large")

        with col_left:
            st.markdown("#### Key Market Insights")
            for item in brief.insights:
                conf_cls = _confidence_pill_class(item.confidence)
                st.markdown(
                    f"""
                    <div class="insight-card">
                        <div class="insight-header">
                            <span class="pill {conf_cls}">{html.escape(item.confidence)} Confidence</span>
                            <span class="insight-count">{item.supporting_postings_count} postings</span>
                        </div>
                        <p class="insight-body">{html.escape(item.finding)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_right:
            st.markdown("#### Top Requested Skills")
            skills_df, is_exact = _compute_skill_chart_df(result_state, brief)
            if not skills_df.empty:
                x_title = "Supporting Postings" if is_exact else "Priority Rank Score"
                chart = (
                    alt.Chart(skills_df)
                    .mark_bar(cornerRadiusEnd=6, color="#38BDF8")
                    .encode(
                        x=alt.X("Postings:Q", title=x_title),
                        y=alt.Y("Skill:N", sort="-x", title=None),
                        tooltip=["Skill", "Postings"],
                    )
                    .properties(height=max(200, len(skills_df) * 34))
                    .configure_view(strokeWidth=0)
                    .configure_axis(
                        labelColor="#CBD5E1",
                        titleColor="#94A3B8",
                        gridColor="rgba(148, 163, 184, 0.14)",
                    )
                )
                st.altair_chart(chart, width="stretch")
            else:
                st.info("No explicit skill counts were extracted from this sample.")

            st.markdown("#### JD Lead-In Skills")
            jd_skills = brief.recommendations.top_skills_for_jd
            if jd_skills:
                pills_html = "".join(
                    f'<span class="skill-pill">{html.escape(sk)}</span>' for sk in jd_skills
                )
                st.markdown(pills_html, unsafe_allow_html=True)
                st.caption("Copyable skill list:")
                st.code(", ".join(jd_skills), language=None)
            else:
                st.caption("No priority JD skills identified.")

    with tab_markdown:
        final_md = result_state.get("final_brief_markdown") or ""
        if final_md:
            st.markdown(final_md)
        else:
            st.info("Markdown rendering unavailable.")

        with st.expander("Run Notes & Methodology Details", expanded=False):
            st.markdown(
                f"- **Total Postings Analyzed:** `{brief.run_notes.total_postings_analyzed}`\n"
                f"- **Search Retries Used:** `{brief.run_notes.search_retries_used}`"
            )
            if brief.run_notes.questions_asked:
                st.markdown("**Clarifying Questions Asked:**")
                for q in brief.run_notes.questions_asked:
                    st.markdown(f"- {q}")
            if brief.run_notes.answers_given:
                st.markdown("**User Answers Provided:**")
                for a in brief.run_notes.answers_given:
                    st.markdown(f"- {a}")
            unique_caveats = list(dict.fromkeys(brief.run_notes.assumptions_and_caveats))
            if unique_caveats:
                st.markdown("**Assumptions & Caveats:**")
                for caveat in unique_caveats:
                    st.markdown(f"- {caveat}")

    with tab_json:
        json_dict = brief.model_dump()
        json_str = brief.model_dump_json(indent=2)
        final_md = result_state.get("final_brief_markdown") or ""

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="⬇️ Download Markdown (.md)",
                data=final_md,
                file_name="market_brief.md",
                mime="text/markdown",
                type="primary",
                width="stretch",
            )
        with dl2:
            st.download_button(
                label="⬇️ Download JSON (.json)",
                data=json_str,
                file_name="market_brief.json",
                mime="application/json",
                width="stretch",
            )

        st.markdown("#### Validated `MarketBrief` JSON")
        st.json(json_dict)


def main() -> None:
    """Render the Talent Market Intelligence Dashboard."""
    _init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    scout_graph = get_graph()

    # Hero Header Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-kicker">LangGraph · Groq · Adzuna Live Intelligence</div>
            <h1 class="hero-title">🎯 Joveo Talent Market Scout</h1>
            <p class="hero-subtitle">
                Turn any hiring request into an evidence-backed market brief with human-in-the-loop
                clarification, bounded search retries, and traceable compensation &amp; skill metrics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Coerce existing brief early so sidebar metadata stays in sync
    result_state = st.session_state.get("result_state")
    active_brief = (
        _coerce_market_brief(result_state.get("final_brief"))
        if isinstance(result_state, dict)
        else None
    )
    _render_sidebar(active_brief)

    # Search Intake Form
    with st.form("scout_request_form"):
        col_input, col_btn = st.columns([4.2, 1.0], vertical_alignment="bottom")
        with col_input:
            query = st.text_input(
                "Hiring Request",
                key="query_input",
                placeholder="e.g., Data Analyst, Bangalore  or  Engineer, Texas",
                help="Specify a job role, target city/country, and optional seniority, work mode, or currency.",
            )
        with col_btn:
            submitted = st.form_submit_button(
                "Run Scout 🚀",
                type="primary",
                width="stretch",
            )

    if submitted:
        cleaned = (query or "").strip()
        if not cleaned:
            st.warning("Please enter a hiring request before running the scout.")
        else:
            thread_id = str(uuid4())
            st.session_state["thread_id"] = thread_id
            st.session_state["paused_payload"] = None
            st.session_state["result_state"] = None
            st.session_state["used_clarify"] = False

            config = {"configurable": {"thread_id": thread_id}}
            initial_state = {
                "raw_request": cleaned,
                "retry_count": 0,
                "postings": [],
                "batch_analyses": [],
                "clarifying_questions": [],
                "user_answers": [],
                "error_log": [],
            }
            try:
                with st.spinner("Evaluating hiring request and scouting live job market..."):
                    result = scout_graph.invoke(initial_state, config=config)

                paused = _extract_interrupt_payload(result, scout_graph, config)
                if paused is not None:
                    st.session_state["paused_payload"] = paused
                    st.session_state["pipeline_status"] = "paused"
                    st.session_state["used_clarify"] = True
                else:
                    st.session_state["result_state"] = result
                    st.session_state["pipeline_status"] = "completed"
                st.rerun()
            except Exception as exc:
                st.error(f"Scout run failed: {exc}")

    # HITL Pause Card
    paused_payload = st.session_state.get("paused_payload")
    if paused_payload is not None:
        _render_hitl_card(scout_graph, paused_payload)

    # Executive Dashboard
    result_state = st.session_state.get("result_state")
    if isinstance(result_state, dict):
        brief = _coerce_market_brief(result_state.get("final_brief"))
        if brief is not None:
            _render_dashboard(result_state, brief)
        elif result_state.get("final_brief_markdown"):
            st.markdown(result_state["final_brief_markdown"])
        else:
            st.warning("Run completed, but no market brief was generated.")


if __name__ == "__main__":
    main()
