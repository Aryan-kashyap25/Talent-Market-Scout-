# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, **Groq**, **Pydantic**, and the **Adzuna Jobs API**. Given an unstructured hiring request (such as `"Data Analyst, Bangalore"` or `"Engineer, Texas"`), the agent evaluates clarity, pauses for targeted clarification when needed, fetches and deduplicates live job postings with bounded retry broadening, analyzes compensation/demand/skills in batches, and delivers a structured market brief in both JSON and Markdown.

## Graph Architecture

```mermaid
flowchart TD
    S([START]) --> intake[intake_node<br/>Parse request &amp; check clarity]
    intake -->|is_clear == False| clarify[clarify_node<br/>interrupt&#40;&#41; for 1-3 questions]
    intake -->|is_clear == True| search[search_node<br/>Plan query &amp; call Adzuna tool]
    clarify -->|Command&#40;resume=...&#41;| search
    search -->|postings &lt; 10 and retry_count &lt; 2| search
    search -->|postings &gt;= 10 or retry_count &gt;= 2| analyse[analyse_node<br/>Batch extraction &#40;40/batch&#41; &amp; math]
    analyse --> brief[brief_node<br/>Synthesize MarketBrief JSON + MD]
    brief --> E([END])
```

## Setup

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your API credentials:

```bash
cp .env.example .env
```

Required variables in `.env`:
- `GROQ_API_KEY`: Your Groq API key
- `GROQ_MODEL`: Groq model ID (defaults to `llama-3.3-70b-versatile` in code; falls back automatically to `openai/gpt-oss-120b` / `openai/gpt-oss-20b` if unavailable on your key)
- `ADZUNA_APP_ID`: Your Adzuna Application ID
- `ADZUNA_APP_KEY`: Your Adzuna Application Key

> **Note:** Never commit `.env` to version control. It is excluded via `.gitignore`.

## How to Run

### Streamlit Web UI (Recommended)

```bash
streamlit run app.py
```

Enter a hiring request, answer any clarifying questions if the graph pauses, and inspect or download the generated `market_brief.md` and `market_brief.json`.

### Command-Line Interface (CLI)

```bash
python -m src.graph "Data Analyst, Bangalore"
```

Or run without arguments for an interactive prompt supporting the clarifying pause:

```bash
python -m src.graph
```

### FastAPI REST Backend

Start the REST API server:

```bash
uvicorn api:app --reload
```

Interactive Swagger UI is available at `http://localhost:8000/docs`.

Example HITL workflow via `curl`:

```bash
# 1. Start a new scout run (pauses when ambiguous)
curl -X POST http://localhost:8000/scout/start \
  -H "Content-Type: application/json" \
  -d '{"request": "Engineer, Texas"}'

# 2. Resume the paused thread using the returned thread_id
curl -X POST http://localhost:8000/scout/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "<THREAD_ID>", "answer": "Senior Backend Software Engineer in Austin, Texas, hybrid, USD"}'

# 3. Inspect thread status or completed brief anytime
curl http://localhost:8000/scout/<THREAD_ID>
```

## Project Structure

```text
.
├── api.py                     # FastAPI REST backend (/scout/start, /scout/resume, /scout/{thread_id})
├── app.py                     # Minimal Streamlit UI with HITL pause/resume & downloads
├── requirements.txt           # Project dependencies
├── .env.example               # Template for required environment variables
├── README.md                  # Project overview, setup, and usage
├── WRITEUP.md                 # 1-page architecture and engineering write-up
├── samples/
│   ├── clear_data_analyst_bangalore/
│   │   ├── brief.json         # Structured MarketBrief output
│   │   └── brief.md           # Rendered Markdown brief
│   └── ambiguous_engineer_texas/
│       ├── interaction.md     # Initial prompt, interrupt questions, and user reply
│       ├── brief.json         # Structured MarketBrief output
│       └── brief.md           # Rendered Markdown brief
└── src/
    ├── __init__.py
    ├── state.py               # Typed AgentState & Pydantic output schemas
    ├── tools.py               # Adzuna @tool, country inference, deduplication
    ├── prompts.py             # Groq LLM initialization & system prompts
    ├── nodes.py               # intake, clarify, search, analyse, and brief nodes
    └── graph.py               # LangGraph StateGraph wiring, routers, and CLI
```

## Sample Runs

- **Clear request (`Data Analyst, Bangalore`)**: See `samples/clear_data_analyst_bangalore/brief.md` and `brief.json`.
- **Ambiguous request (`Engineer, Texas`)**: See `samples/ambiguous_engineer_texas/interaction.md`, `brief.md`, and `brief.json`.

## Known Limitations

- **Adzuna snippet truncation & salary sparsity**: Adzuna search responses return truncated description snippets rather than full job posts, and many listings omit compensation—limiting salary sample sizes in some markets.
- **Heuristic skill canonicalization**: Common variants (e.g., `Postgres` / `PostgreSQL`, `ReactJS` / `React`, `AWS` / `Amazon Web Services`) are merged via prompt instructions and alias dictionaries rather than a full external skills taxonomy.
- **TPM & rate-limit constraints**: To stay within Groq free-tier tokens-per-minute limits during 40-posting batch analysis, descriptions are compacted and failed JSON batches fall back to deterministic boundary-safe regex extraction.
- **Regional coverage**: Adzuna coverage varies by country (`in`, `us`, `gb`, etc.), so niche roles in smaller locations may yield thin samples even after two broadening retries.
