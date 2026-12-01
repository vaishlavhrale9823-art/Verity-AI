"""Deterministic context checks used before comparing factual claims."""
from __future__ import annotations
import re
from typing import Any
from collections.abc import Mapping

_DAY_ALIASES = {
    "mon": "monday", "tue": "tuesday", "tues": "tuesday",
    "wed": "wednesday", "thu": "thursday", "thur": "thursday",
    "thurs": "thursday", "fri": "friday", "sat": "saturday", "sun": "sunday",
}
_WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday"}
_WEEKEND = {"saturday", "sunday"}
_DAY_NAMES = _WEEKDAYS | _WEEKEND


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, str):
        return obj if name == "claim" else None
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def schedule_days(claim: Any) -> set[str]:
    """Return explicit day scope, expanding weekday/weekend and day ranges."""
    fields = (_field(claim, "claim"), _field(claim, "topic"),
              _field(claim, "date"), _field(claim, "condition"))
    text = " ".join(str(value or "").casefold() for value in fields)
    words = re.findall(r"[a-z]+", text)
    normalized_words = {word[:-1] if word.endswith("s") and word[:-1] in _DAY_NAMES else word for word in words}
    days = {word for word in normalized_words if word in _DAY_NAMES}
    days.update(_DAY_ALIASES[word] for word in normalized_words if word in _DAY_ALIASES)
    if re.search(r"\bweekdays?\b", text):
        days.update(_WEEKDAYS)
    if re.search(r"\bweekends?\b", text):
        days.update(_WEEKEND)
    range_patterns = (
        r"\bmon(?:day)?\s*(?:-|to|through|–|—)\s*fri(?:day)?\b",
        r"\bmonday\s+through\s+friday\b",
    )
    if any(re.search(pattern, text) for pattern in range_patterns):
        days.update(_WEEKDAYS)
    return days


def schedule_context_compatible(left: Any, right: Any) -> bool:
    """Different explicit day scopes are related, but not directly comparable."""
    a, b = schedule_days(left), schedule_days(right)
    return not (a and b and a.isdisjoint(b))


def _time_values(text: str) -> set[str]:
    """Extract normalized explicit clock times (e.g. 10 AM, 10:30 a.m.)."""
    pattern = r"\b(\d{1,2})(?::([0-5]\d))?\s*(a\.?m\.?|p\.?m\.?)\b"
    found = set()
    for hour, minute, meridiem in re.findall(pattern, text.casefold()):
        found.add(f"{int(hour)}:{minute or '00'}:{'am' if meridiem.startswith('a') else 'pm'}")
    return found


def same_explicit_schedule(left_text: str, right_text: str) -> bool:
    """True when both claims express the same day-scoped clock-time schedule."""
    a, b = _time_values(left_text), _time_values(right_text)
    days_a, days_b = schedule_days(left_text), schedule_days(right_text)
    schedule_terms = ("open", "opening", "operate", "operating", "hours")
    both_are_schedules = any(term in left_text.casefold() for term in schedule_terms) and any(
        term in right_text.casefold() for term in schedule_terms
    )
    return bool(a and b and a == b and days_a and days_b and not days_a.isdisjoint(days_b) and both_are_schedules)


def both_explicitly_closed(left_text: str, right_text: str) -> bool:
    markers = ("closed", "not open", "remain closed")
    return any(m in left_text.casefold() for m in markers) and any(
        m in right_text.casefold() for m in markers
    )
