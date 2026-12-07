import datetime
import json

import pytest

from study_coach.schedule import (
    Schedule,
    ScheduleError,
    build_fallback_schedule,
    parse_schedule,
    validate_schedule,
    window_minutes,
)

T = datetime.time
SUBJECTS = ["Math", "Physics"]


def _reply(blocks, motivation="Go!") -> str:
    return json.dumps(
        {
            "blocks": [
                {"start": s, "end": e, "kind": k, "subject": subj} for s, e, k, subj in blocks
            ],
            "motivation": motivation,
        }
    )


VALID = [
    ("09:00", "09:45", "study", "Math"),
    ("09:45", "09:50", "break", ""),
    ("09:50", "10:35", "study", "Physics"),
    ("10:35", "10:45", "review", "All subjects"),
]


def test_parse_valid_reply():
    schedule = parse_schedule(_reply(VALID), T(9, 0), T(10, 45), SUBJECTS)
    assert len(schedule.blocks) == 4
    assert schedule.study_minutes() == {"Math": 45, "Physics": 45}
    assert schedule.motivation == "Go!"


def test_parse_accepts_code_fences_and_normalises_subject_case():
    raw = "```json\n" + _reply([("09:00", "10:00", "study", "  math ")]) + "\n```"
    schedule = parse_schedule(raw, T(9, 0), T(10, 0), SUBJECTS)
    assert schedule.blocks[0].subject == "Math"


def test_parse_rejects_non_json():
    with pytest.raises(ScheduleError, match="not valid JSON"):
        parse_schedule("1. 9:00 AM - 9:45 AM Math", T(9, 0), T(10, 0), SUBJECTS)


def test_parse_rejects_schema_mismatch():
    raw = json.dumps({"blocks": [{"start": "9am", "end": "10:00", "kind": "study"}]})
    with pytest.raises(ScheduleError, match="schema"):
        parse_schedule(raw, T(9, 0), T(10, 0), SUBJECTS)


def test_parse_rejects_unknown_kind():
    raw = _reply([("09:00", "10:00", "nap", "")])
    with pytest.raises(ScheduleError, match="schema"):
        parse_schedule(raw, T(9, 0), T(10, 0), SUBJECTS)


def test_rejects_wrong_start():
    with pytest.raises(ScheduleError, match="block 1 starts at 09:15"):
        parse_schedule(_reply([("09:15", "10:00", "study", "Math")]), T(9, 0), T(10, 0), SUBJECTS)


def test_rejects_gap_between_blocks():
    blocks = [("09:00", "09:30", "study", "Math"), ("09:40", "10:00", "study", "Physics")]
    with pytest.raises(ScheduleError, match="block 2 starts at 09:40 but should start at 09:30"):
        parse_schedule(_reply(blocks), T(9, 0), T(10, 0), SUBJECTS)


def test_rejects_short_total():
    with pytest.raises(ScheduleError, match="cover 45 minutes but the window is 60"):
        parse_schedule(_reply([("09:00", "09:45", "study", "Math")]), T(9, 0), T(10, 0), SUBJECTS)


def test_rejects_zero_length_block():
    blocks = [("09:00", "09:00", "break", ""), ("09:00", "10:00", "study", "Math")]
    with pytest.raises(ScheduleError, match="no duration"):
        parse_schedule(_reply(blocks), T(9, 0), T(10, 0), SUBJECTS)


def test_rejects_unknown_subject():
    with pytest.raises(ScheduleError, match="unknown subject 'Chemistry'"):
        parse_schedule(
            _reply([("09:00", "10:00", "study", "Chemistry")]), T(9, 0), T(10, 0), SUBJECTS
        )


def test_window_crossing_midnight():
    blocks = [("23:00", "23:45", "study", "Math"), ("23:45", "00:30", "study", "Physics")]
    schedule = parse_schedule(_reply(blocks), T(23, 0), T(0, 30), SUBJECTS)
    assert schedule.study_minutes() == {"Math": 45, "Physics": 45}


def test_window_minutes():
    assert window_minutes(T(9, 0), T(12, 0)) == 180
    assert window_minutes(T(22, 0), T(1, 0)) == 180
    assert window_minutes(T(9, 0), T(9, 0)) == 24 * 60


def test_to_text_lists_blocks_in_order():
    schedule = parse_schedule(_reply(VALID), T(9, 0), T(10, 45), SUBJECTS)
    text = schedule.to_text().splitlines()
    assert text[0] == "1. 09:00 AM - 09:45 AM: Math"
    assert text[1] == "2. 09:45 AM - 09:50 AM: Break"
    assert text[-1] == "Go!"


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (T(9, 0), T(12, 0)),
        (T(9, 0), T(9, 20)),
        (T(9, 0), T(9, 50)),
        (T(18, 30), T(21, 7)),
        (T(23, 0), T(2, 0)),
        (T(8, 0), T(16, 0)),
    ],
)
def test_fallback_always_validates(start, end):
    subjects = ["Math", "Physics", "DSA"]
    priorities = {"Math": 5, "Physics": 3, "DSA": 1}
    schedule = build_fallback_schedule(subjects, priorities, start, end)
    validate_schedule(Schedule.model_validate(schedule.model_dump()), start, end, subjects)
    assert all(b.minutes <= 45 or b.kind != "study" for b in schedule.blocks)


def test_fallback_respects_priorities_and_adds_review():
    schedule = build_fallback_schedule(
        ["Math", "Physics"], {"Math": 4, "Physics": 2}, T(9, 0), T(12, 0)
    )
    study = schedule.study_minutes()
    assert study["Math"] == 2 * study["Physics"]
    assert schedule.blocks[-1].kind == "review"
    assert schedule.blocks[-1].minutes == 15
    assert any(b.kind == "break" for b in schedule.blocks)


def test_fallback_requires_subjects():
    with pytest.raises(ScheduleError):
        build_fallback_schedule([], {}, T(9, 0), T(10, 0))
