"""Minimal Streamlit UI for the Talent Market Scout Agent."""

from typing import Any, Optional
from uuid import uuid4

import streamlit as st
from langgraph.types import Command

from src.graph import build_graph
from src.state import MarketBrief

st.set_page_config(
    page_title="Talent Market Scout Agent",
    page_icon="🔎",
    layout="centered",
)


@st.cache_resource
def get_graph():
    """Cache a single compiled LangGraph instance with MemorySaver across reruns."""
    return build_graph()


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "thread_id" not in st.session_state:
        st.session_state["thread_id"] = str(uuid4())
    if "paused_payload" not in st.session_state:
        st.session_state["paused_payload"] = None
    if "result_state" not in st.session_state:
        st.session_state["result_state"] = None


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


def _render_outlook_badge(brief: MarketBrief) -> None:
    """Display the Hiring Outlook badge and one-line rationale."""
    outlook = brief.hiring_outlook
    reason = brief.hiring_outlook_reason
    if outlook == "Favourable":
        st.success(f"**Hiring Outlook: {outlook}** — {reason}")
    elif outlook == "Competitive":
        st.warning(f"**Hiring Outlook: {outlook}** — {reason}")
    else:
        st.error(f"**Hiring Outlook: {outlook}** — {reason}")


def main() -> None:
    """Render the Streamlit interface for scouting, HITL clarification, and brief export."""
    _init_session_state()
    scout_graph = get_graph()

    st.title("Talent Market Scout Agent")
    st.caption(
        "Turn a hiring request into an evidence-backed talent market brief powered by "
        "LangGraph, Groq, and the Adzuna Jobs API."
    )

    # Step 1: Hiring Request Input Form
    with st.form("scout_request_form"):
        query = st.text_input(
            "Hiring Request",
            placeholder="e.g., Data Analyst, Bangalore  or  Engineer, Texas",
            help="Include the job role, target location, and optional seniority, work mode, or currency.",
        )
        submitted = st.form_submit_button("Run Scout", type="primary")

    if submitted:
        if not query or not query.strip():
            st.warning("Please enter a hiring request before running the scout.")
        else:
            thread_id = str(uuid4())
            st.session_state["thread_id"] = thread_id
            st.session_state["paused_payload"] = None
            st.session_state["result_state"] = None

            config = {"configurable": {"thread_id": thread_id}}
            initial_state = {
                "raw_request": query.strip(),
                "retry_count": 0,
                "postings": [],
                "batch_analyses": [],
                "clarifying_questions": [],
                "user_answers": [],
                "error_log": [],
            }
            try:
                with st.spinner("Evaluating request and scouting job market..."):
                    result = scout_graph.invoke(initial_state, config=config)
                paused = _extract_interrupt_payload(result, scout_graph, config)
                if paused is not None:
                    st.session_state["paused_payload"] = paused
                else:
                    st.session_state["result_state"] = result
            except Exception as exc:
                st.error(f"Scout run failed: {exc}")

    # Step 2: Human-in-the-Loop Clarification Pause Card
    paused_payload = st.session_state.get("paused_payload")
    if paused_payload is not None:
        st.divider()
        st.subheader("Clarification Needed")
        questions = paused_payload.get("questions") or []
        message = paused_payload.get(
            "message",
            "Please clarify a few details so I can pull accurate job market data:",
        )
        lines = [f"**{message}**", ""]
        for idx, q in enumerate(questions, start=1):
            lines.append(f"{idx}. {q}")
        st.info("\n".join(lines))

        with st.form("clarify_resume_form"):
            user_reply = st.text_area(
                "Your Answer(s)",
                placeholder="e.g., Software Engineer in Austin, Texas (or type 'anything is fine')",
                height=100,
            )
            resumed = st.form_submit_button("Resume Scout", type="primary")

        if resumed:
            config = {"configurable": {"thread_id": st.session_state["thread_id"]}}
            reply_text = (user_reply or "").strip() or "anything is fine"
            try:
                with st.spinner("Resuming scout, fetching postings, and generating brief..."):
                    result = scout_graph.invoke(Command(resume=reply_text), config=config)
                next_pause = _extract_interrupt_payload(result, scout_graph, config)
                if next_pause is not None:
                    st.session_state["paused_payload"] = next_pause
                else:
                    st.session_state["paused_payload"] = None
                    st.session_state["result_state"] = result
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to resume scout: {exc}")

    # Step 3: Final Market Brief Display & Downloads
    result_state = st.session_state.get("result_state")
    if result_state is not None:
        st.divider()
        final_brief = result_state.get("final_brief")
        final_md = result_state.get("final_brief_markdown") or ""

        if isinstance(final_brief, dict):
            final_brief = MarketBrief.model_validate(final_brief)

        if isinstance(final_brief, MarketBrief):
            _render_outlook_badge(final_brief)
            st.markdown(final_md)

            json_payload = final_brief.model_dump_json(indent=2)
            with st.expander("View Structured JSON"):
                st.code(json_payload, language="json")

            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="Download Markdown (.md)",
                    data=final_md,
                    file_name="market_brief.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with col2:
                st.download_button(
                    label="Download JSON (.json)",
                    data=json_payload,
                    file_name="market_brief.json",
                    mime="application/json",
                    use_container_width=True,
                )
        elif final_md:
            st.markdown(final_md)
        else:
            st.warning("Run completed, but no market brief was generated.")


if __name__ == "__main__":
    main()
