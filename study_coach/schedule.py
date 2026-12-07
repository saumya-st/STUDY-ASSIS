"""Structured study schedules: the JSON contract with the model, validation and a fallback.

The model is asked for JSON matching :class:`Schedule`. :func:`parse_schedule` turns the raw
reply into a validated schedule or raises :class:`ScheduleError`, and
:func:`build_fallback_schedule` computes a deterministic plan locally when the model is
unavailable or keeps returning invalid output.
"""

from __future__ import annotations

import datetime
import json
import re
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

MINUTES_PER_DAY = 24 * 60
POMODORO_MINUTES = 45
BREAK_MINUTES = 5
REVIEW_MINUTES = 15
MIN_WINDOW_FOR_REVIEW = 30

_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


class ScheduleError(Exception):
    """Raised when a schedule cannot be parsed or does not fit the requested window."""


class Block(BaseModel):
    start: str = Field(description="24-hour clock time, HH:MM")
    end: str = Field(description="24-hour clock time, HH:MM")
    kind: Literal["study", "break", "review"]
    subject: str = ""

    @field_validator("start", "end")
    @classmethod
    def _check_hhmm(cls, value: str) -> str:
        value = value.strip()
        if not _HHMM.match(value):
            raise ValueError(f"{value!r} is not a HH:MM 24-hour time")
        return value

    @property
    def minutes(self) -> int:
        return (_to_minutes(self.end) - _to_minutes(self.start)) % MINUTES_PER_DAY

    @property
    def label(self) -> str:
        if self.kind == "break":
            return "Break"
        if self.kind == "review":
            return f"Review: {self.subject}" if self.subject else "Review"
        return self.subject


class Schedule(BaseModel):
    blocks: list[Block] = Field(min_length=1)
    motivation: str = ""

    def study_minutes(self) -> dict[str, int]:
        """Minutes of study per subject, in order of first appearance."""
        totals: dict[str, int] = {}
        for block in self.blocks:
            if block.kind == "study":
                totals[block.subject] = totals.get(block.subject, 0) + block.minutes
        return totals

    def to_text(self) -> str:
        """Plain-text rendering, used as the feedback prompt input."""
        lines = [
            f"{i}. {_fmt(b.start)} - {_fmt(b.end)}: {b.label}"
            for i, b in enumerate(self.blocks, start=1)
        ]
        if self.motivation:
            lines.append("")
            lines.append(self.motivation)
        return "\n".join(lines)


def _to_minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _hhmm(t: datetime.time) -> str:
    return t.strftime("%H:%M")


def _fmt(hhmm: str) -> str:
    """'13:05' -> '01:05 PM'."""
    return datetime.datetime.strptime(hhmm, "%H:%M").strftime("%I:%M %p")


def window_minutes(start: datetime.time, end: datetime.time) -> int:
    """Length of the study window; an end at or before the start wraps to the next day."""
    diff = (_to_minutes(_hhmm(end)) - _to_minutes(_hhmm(start))) % MINUTES_PER_DAY
    return diff or MINUTES_PER_DAY


def json_instructions(start: datetime.time, end: datetime.time) -> str:
    """The output contract appended to the planning prompt."""
    return f"""
Reply with ONLY a JSON object, no prose and no code fences, shaped like:
{{"blocks": [{{"start": "HH:MM", "end": "HH:MM", "kind": "study", "subject": "<subject>"}}],
 "motivation": "<one short sentence>"}}

Constraints:
- Times are 24-hour HH:MM.
- "kind" is one of "study", "break", "review".
- "subject" must be one of the listed subjects for study blocks; use "" for breaks.
- The first block starts at {_hhmm(start)}, the last block ends at {_hhmm(end)}.
- Blocks are contiguous: each block starts exactly when the previous one ends.
"""


def _extract_json(raw: str) -> str:
    text = raw.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        return text[first : last + 1]
    return text


def validate_schedule(
    schedule: Schedule,
    start: datetime.time,
    end: datetime.time,
    subjects: Sequence[str],
) -> Schedule:
    """Check that the blocks tile the window exactly and only use known subjects.

    Subject names are normalised to the user's spelling. Returns the schedule on success.
    """
    known = {s.strip().lower(): s for s in subjects}
    cursor = 0
    start_min = _to_minutes(_hhmm(start))
    for i, block in enumerate(schedule.blocks, start=1):
        offset = (_to_minutes(block.start) - start_min) % MINUTES_PER_DAY
        if offset != cursor % MINUTES_PER_DAY:
            expected = (start_min + cursor) % MINUTES_PER_DAY
            raise ScheduleError(
                f"block {i} starts at {block.start} but should start at "
                f"{expected // 60:02d}:{expected % 60:02d}"
            )
        if block.minutes <= 0:
            raise ScheduleError(f"block {i} ({block.start}-{block.end}) has no duration")
        if block.kind == "study":
            name = known.get(block.subject.strip().lower())
            if name is None:
                raise ScheduleError(f"block {i} uses unknown subject {block.subject!r}")
            block.subject = name
        cursor += block.minutes

    total = window_minutes(start, end)
    if cursor != total:
        raise ScheduleError(f"blocks cover {cursor} minutes but the window is {total} minutes")
    return schedule


def parse_schedule(
    raw: str,
    start: datetime.time,
    end: datetime.time,
    subjects: Sequence[str],
) -> Schedule:
    """Parse a model reply into a validated :class:`Schedule` or raise :class:`ScheduleError`."""
    try:
        data = json.loads(_extract_json(raw))
    except json.JSONDecodeError as e:
        raise ScheduleError(f"reply is not valid JSON ({e.msg})") from e
    try:
        schedule = Schedule.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise ScheduleError(f"reply does not match the schema at {where}: {first['msg']}") from e
    return validate_schedule(schedule, start, end, subjects)


def _split_minutes(total: int, weights: Mapping[str, int]) -> dict[str, int]:
    """Split ``total`` whole minutes by weight with the largest-remainder method."""
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        weights = {s: 1 for s in weights}
        weight_sum = len(weights)
    exact = {s: total * w / weight_sum for s, w in weights.items()}
    result = {s: int(v) for s, v in exact.items()}
    leftover = total - sum(result.values())
    for s in sorted(exact, key=lambda k: exact[k] - result[k], reverse=True)[:leftover]:
        result[s] += 1
    return result


def build_fallback_schedule(
    subjects: Sequence[str],
    priorities: Mapping[str, int],
    start: datetime.time,
    end: datetime.time,
    default_priority: int = 3,
) -> Schedule:
    """Deterministic schedule: priority-weighted study, a break every 45 minutes, a review.

    Always satisfies :func:`validate_schedule` for the same arguments.
    """
    if not subjects:
        raise ScheduleError("at least one subject is required")
    total = window_minutes(start, end)
    review = REVIEW_MINUTES if total >= MIN_WINDOW_FOR_REVIEW else 0
    available = total - review

    # Lay out study slots and breaks across the time before the review.
    segments: list[tuple[str, int]] = []
    used = 0
    while used < available:
        chunk = min(POMODORO_MINUTES, available - used)
        segments.append(("study", chunk))
        used += chunk
        remaining = available - used
        if remaining > BREAK_MINUTES:
            segments.append(("break", BREAK_MINUTES))
            used += BREAK_MINUTES
        elif remaining > 0:
            kind, minutes = segments[-1]
            segments[-1] = (kind, minutes + remaining)
            used += remaining

    study_total = sum(m for k, m in segments if k == "study")
    ordered = sorted(subjects, key=lambda s: -priorities.get(s, default_priority))
    allocation = _split_minutes(
        study_total, {s: priorities.get(s, default_priority) for s in ordered}
    )
    queue = [[s, allocation[s]] for s in ordered if allocation[s] > 0]

    blocks: list[Block] = []
    clock = _to_minutes(_hhmm(start))

    def add(kind: str, minutes: int, subject: str = "") -> None:
        nonlocal clock
        s = f"{clock // 60 % 24:02d}:{clock % 60:02d}"
        clock += minutes
        e = f"{clock // 60 % 24:02d}:{clock % 60:02d}"
        if blocks and blocks[-1].kind == kind == "study" and blocks[-1].subject == subject:
            blocks[-1].end = e
        else:
            blocks.append(Block(start=s, end=e, kind=kind, subject=subject))

    for kind, minutes in segments:
        if kind == "break":
            add("break", minutes)
            continue
        while minutes > 0:
            subject, left = queue[0]
            take = min(left, minutes)
            add("study", take, subject)
            minutes -= take
            queue[0][1] -= take
            if queue[0][1] == 0:
                queue.pop(0)
    if review:
        add("review", review, "All subjects")

    return Schedule(blocks=blocks, motivation="Start with the first block and keep it simple.")
