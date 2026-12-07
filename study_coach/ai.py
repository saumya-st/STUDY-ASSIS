"""Groq chat-completion helpers.

This module never touches Streamlit widgets. Failures are raised as :class:`GroqError`
so the UI layer decides how to display them.
"""

from __future__ import annotations

import datetime
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import requests

from .schedule import (
    Schedule,
    ScheduleError,
    build_fallback_schedule,
    json_instructions,
    parse_schedule,
)

logger = logging.getLogger("study_coach")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
REQUEST_TIMEOUT = 30
PLAN_ATTEMPTS = 2


class GroqError(Exception):
    """Raised when a Groq request cannot be made or fails."""


def _secret(name: str) -> str:
    """Read a value from Streamlit secrets, returning "" when unavailable."""
    try:
        import streamlit as st

        return str(st.secrets[name])
    except Exception:
        return ""


def resolve_api_key() -> str:
    """Environment variable first, then Streamlit secrets."""
    return os.environ.get("GROQ_API_KEY", "") or _secret("GROQ_API_KEY")


def resolve_model() -> str:
    """Environment variable first, then Streamlit secrets, then the default model."""
    return os.environ.get("GROQ_MODEL", "") or _secret("GROQ_MODEL") or DEFAULT_MODEL


def chat(prompt: str, system: str = "", json_mode: bool = False) -> str:
    """Send a single-turn chat completion to Groq and return the reply text.

    With ``json_mode`` the request asks Groq for a JSON object response.
    """
    api_key = resolve_api_key()
    if not api_key:
        raise GroqError("GROQ_API_KEY not found. Add it to your .env file or Streamlit secrets.")
    payload = {
        "model": resolve_model(),
        "messages": [
            {"role": "system", "content": system or "You are a helpful academic assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 2048 if json_mode else 1024,
        "temperature": 0.3 if json_mode else 0.7,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        resp = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except requests.exceptions.Timeout as e:
        raise GroqError("Request timed out. Please try again.") from e
    except requests.exceptions.HTTPError as e:
        status = getattr(e.response, "status_code", "?")
        body = getattr(e.response, "text", "")
        raise GroqError(f"Groq API error: {status} - {body}") from e
    except Exception as e:
        logger.error("Groq error: %s", e)
        raise GroqError(f"Error: {e}") from e


@dataclass
class PlanResult:
    """A validated schedule plus where it came from.

    ``source`` is ``"groq"`` when the model produced a valid schedule and ``"fallback"`` when
    it was computed locally; ``note`` explains why the fallback was used.
    """

    schedule: Schedule
    source: Literal["groq", "fallback"]
    note: str = ""


def _plan_prompt(
    priorities: dict[str, int],
    hours: float,
    start_time: datetime.time,
    end_time: datetime.time,
) -> str:
    priority_str = ", ".join(f"{s} (priority {p}/5)" for s, p in priorities.items())
    start = start_time.strftime("%I:%M %p")
    end = end_time.strftime("%I:%M %p")
    return f"""
Create a detailed, time-blocked study schedule.

Subjects with priorities: {priority_str}
Study window: {start} to {end} ({hours} hours total)

Rules:
- Start the schedule exactly at {start}
- End the schedule exactly at {end}
- Allocate more time to higher-priority subjects
- Include 5-minute breaks every 45 minutes (Pomodoro-style)
- Add one 15-minute review block before end time
- Put a short motivational sentence in "motivation"
{json_instructions(start_time, end_time)}"""


def generate_study_plan(
    subjects: Sequence[str],
    hours: float,
    priorities: dict[str, int],
    start_time: datetime.time = datetime.time(9, 0),
    end_time: datetime.time = datetime.time(12, 0),
) -> PlanResult:
    """Ask the model for a JSON schedule, validate it, retry once, then fall back locally.

    Raises :class:`GroqError` only when no API key is configured, so the UI can tell the
    user; every other failure ends in the local fallback schedule.
    """
    subjects = list(subjects) or list(priorities)
    priorities = {s: priorities.get(s, 3) for s in subjects}
    base_prompt = _plan_prompt(priorities, hours, start_time, end_time)
    system = "You are a concise, encouraging academic coach. You reply with JSON only."

    prompt = base_prompt
    reason = ""
    for attempt in range(1, PLAN_ATTEMPTS + 1):
        try:
            raw = chat(prompt, system=system, json_mode=True)
        except GroqError as e:
            if not resolve_api_key():
                raise
            reason = str(e)
            logger.warning("Plan attempt %d failed: %s", attempt, reason)
            continue
        try:
            schedule = parse_schedule(raw, start_time, end_time, subjects)
            return PlanResult(schedule=schedule, source="groq")
        except ScheduleError as e:
            reason = f"invalid schedule: {e}"
            logger.warning("Plan attempt %d rejected: %s", attempt, e)
            prompt = (
                f"{base_prompt}\nYour previous reply was rejected because {e}. "
                "Reply again with a corrected JSON object only."
            )

    return PlanResult(
        schedule=build_fallback_schedule(subjects, priorities, start_time, end_time),
        source="fallback",
        note=f"The model did not return a usable schedule ({reason}).",
    )


def get_ai_feedback(plan: str, focus_history: list[int]) -> str:
    avg = sum(focus_history) / len(focus_history) if focus_history else None
    avg_note = f"The student's average recent focus score is {avg:.1f}/10." if avg else ""
    prompt = f"""
Study plan:
{plan}

{avg_note}

Give exactly 3 bullet points of feedback:
- One strength
- One improvement
- One quick tip
Keep it warm, human, under 120 words.
"""
    return chat(prompt, system="You are a supportive but honest study buddy.")
