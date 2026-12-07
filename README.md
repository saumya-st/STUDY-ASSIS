# AI Study Coach

A Streamlit app that turns a list of subjects and a study window into a time-blocked plan, then tracks focus and streaks over time.

[![CI](https://img.shields.io/github/actions/workflow/status/saumya-st/STUDY-ASSIS/ci.yml?branch=main&label=CI)](https://github.com/saumya-st/STUDY-ASSIS/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## What it is

AI Study Coach is a single-page study planner. Enter subjects, set a priority for each, pick a start and end time, and the app asks a Groq-hosted LLM for a schedule that fits the window, followed by short feedback on the plan. Logged sessions are stored in SQLite and drive a streak counter, summary metrics and a focus trend chart.

## Live demo

https://stae-study.streamlit.app

<!-- TODO: make the app public in Streamlit Cloud settings -->

### Screenshots

Captured from a local run with nine sample sessions and no `GROQ_API_KEY`, so the plan shown is the local fallback planner.

**Metrics and planner input**

![Header with streak, sessions, average focus and hours tiles above the subject, time window and priority inputs](docs/screenshots/overview.png)

**Generated plan and time distribution**

![Time-blocked plan for Math, Physics and DSA from 9:00 AM to 12:00 PM with breaks and a review block, followed by a bar chart of hours per subject](docs/screenshots/plan.png)

**Session history and focus trend**

![Session history table with date, subjects, hours, focus score and streak columns, above a focus score trend line chart](docs/screenshots/history.png)

## Key features

- Time-blocked schedule generated from subjects, per-subject priority (1 to 5) and a start/end time, returned as JSON and validated against the window before it is shown
- Local fallback planner (priority-weighted blocks, 5-minute breaks every 45 minutes, 15-minute review) when the model output is invalid or no API key is set
- AI feedback on the generated plan: one strength, one improvement, one tip
- Session logging with a 1 to 10 focus score
- Metric tiles for current streak, sessions logged, average focus and total hours
- Streak counted as consecutive days with a logged session, ending today
- Time distribution bar chart showing the study hours per subject in the validated plan
- Session history table with CSV export
- Focus score trend line chart (daily average)

## Tech stack

| Layer | Choice |
| --- | --- |
| UI | Streamlit (custom CSS, light pink theme) |
| LLM | Groq chat completions API via `requests` (default model `openai/gpt-oss-120b`) |
| Validation | pydantic models for the schedule JSON |
| Data | SQLite through the standard library `sqlite3`, pandas for aggregation |
| Config | `python-dotenv` for `.env`, Streamlit secrets as fallback |
| Quality | pytest, ruff, GitHub Actions (tests on 3.11/3.12, Docker build and smoke test) |

## Architecture

```mermaid
flowchart LR
    entry[smart_study.py] --> app[study_coach.app<br/>Streamlit page]
    app --> ui[study_coach.ui<br/>CSS and tiles]
    app --> analytics[study_coach.analytics<br/>streak, summary, time split, CSV]
    app --> db[study_coach.db<br/>SQLite sessions]
    app --> ai[study_coach.ai<br/>Groq chat completions]
    ai --> schedule[study_coach.schedule<br/>JSON schema, validation, fallback]
    db --> sqlite[(study_coach.db)]
    ai --> groq[(Groq API)]
```

`smart_study.py` stays at the repository root because Streamlit Community Cloud runs that file. Everything else lives in the `study_coach` package: `analytics` holds pure functions that are unit tested without Streamlit, `db` and `ai` are the two side-effecting layers, and `app` wires them into the page. `ai` raises `GroqError` rather than rendering errors itself, so the UI decides how to show failures. `schedule` defines the JSON contract for plans, checks that the blocks tile the study window exactly, and builds the local fallback plan.

## Getting started

Requirements: Python 3.11 or newer and a Groq API key from [console.groq.com](https://console.groq.com).

```bash
git clone https://github.com/saumya-st/STUDY-ASSIS.git
cd STUDY-ASSIS
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then paste your key into GROQ_API_KEY
streamlit run smart_study.py
```

The app opens at http://localhost:8501. The SQLite file is created on first run.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | (none) | Groq API key. Read from the environment first, then `st.secrets`. Without it the app uses the local planner and skips feedback. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model id used for both plan generation and feedback. |
| `STUDY_DB_PATH` | `study_coach.db` | Path to the SQLite database file. |

On Streamlit Cloud, set `GROQ_API_KEY` (and optionally `GROQ_MODEL`) in the app's Secrets panel; see `.streamlit/secrets.toml.example`.

## Testing and CI

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
pytest
```

The suite covers streak edge cases, the metrics summary, the proportional time split, CSV export, a SQLite round-trip against a temporary database, schedule parsing and validation (gaps, wrong totals, unknown subjects, windows past midnight), the fallback planner, Groq error handling and the retry/fallback path with `requests` mocked, and headless renders of the full page using Streamlit's `AppTest`. The GitHub Actions workflow runs the same commands on Python 3.11 and 3.12 for every push and pull request.

## Docker

```bash
docker build -t study-coach .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key -v study-data:/data study-coach
```

The image uses `python:3.12-slim`, runs as an unprivileged user, stores the database on a `/data` volume and has a `HEALTHCHECK` against Streamlit's `/_stcore/health` endpoint. Without `-e GROQ_API_KEY` the container still runs and uses the local planner.

The `docker` job in CI builds the image on every push and pull request, starts it with a named volume, waits for the health endpoint to return `ok` and the container to report healthy, writes a session from inside the container, and then checks that a fresh container on the same volume reads it back.

## Design decisions and trade-offs

- **SQLite.** Zero configuration and a single file, which suits a one-person local tool. On Streamlit Cloud the filesystem is ephemeral, so data resets on redeploy, and because there is no authentication every visitor shares the same table.
- **Structured, validated schedules.** The model is asked for a JSON object (Groq JSON mode) with `start`/`end`/`kind`/`subject` blocks. The reply is parsed with pydantic, then checked so the first block starts at the window start, blocks are contiguous, the total matches the window (including windows that cross midnight) and study blocks only use the entered subjects. An invalid reply is retried once with the validation error in the prompt; if that also fails, the app shows a deterministic local plan and says why.
- **Groq.** Chosen for low-latency inference on open-weight models with an OpenAI-compatible API, which keeps the integration to a single `requests.post`.
- **Streak from distinct dates.** The streak shown in the UI is recomputed from the distinct session dates each time. The `streak` column written on save is kept for backward compatibility with existing databases but is not used for display.

## Future work

- Per-user authentication so histories are not shared
- Persistent database (Postgres or Supabase) for the hosted version
- Calendar export (ICS)
- Pomodoro timer tied to the generated blocks

## License

MIT. See [LICENSE](LICENSE).

## Author

Saumya Tiwari ([GitHub](https://github.com/saumya-st), [Portfolio](https://saumya-tiwari.vercel.app), [LinkedIn](https://www.linkedin.com/in/saumya-tiwari-22909a330))
