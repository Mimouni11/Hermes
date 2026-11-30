"""Parse and validate French booking preferences using the centre's local clock."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from hermes.book.agenda import period_bounds, strip_accents
from hermes.config import CENTRE_OPENING_HOURS

_WEEKDAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")
_MONTHS = (
    "janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
    "septembre", "octobre", "novembre", "decembre",
)
_RELATIVE_DAYS = {
    "avant-hier": -2,
    "hier": -1,
    "aujourd'hui": 0,
    "aujourd’hui": 0,
    "demain": 1,
    "apres-demain": 2,
    "apres demain": 2,
}
_DATE = re.compile(
    r"\b(?:(?P<iso>\d{4}-\d{2}-\d{2})"
    r"|(?P<next_week>la semaine prochaine)"
    r"|(?P<relative>" + "|".join(_RELATIVE_DAYS) + r")"
    r"|(?P<weekday>" + "|".join(_WEEKDAYS) + r")(?: (?P<following>prochain))?"
    r"|(?P<day>\d{1,2})(?:er)? (?P<month>" + "|".join(_MONTHS) + r")(?: (?P<year>\d{4}))?"
    r"|le (?P<day_only>\d{1,2})(?:er)?(?![\w:/.-]| h\b))\b"
)
_PERIOD = re.compile(r"\b(?:(?P<today>ce |cet ))?(?P<period>matin|apres[- ]midi)\b")
_NEGATION = re.compile(r"\b(?:pas|sauf) (?:le |la )?$")
_WORK_CONSTRAINT = re.compile(r"(?:^|(?<=[,;.!?]))\s*je travaille\b[^,;.!?]*(?=[,;.!]\s+\w)")


class DatePreferenceError(ValueError):
    """The caller needs to clarify an invalid or conflicting preference."""


@dataclass(frozen=True)
class DatePreference:
    """Inclusive date range and optional period. A day has identical bounds."""

    start: date | None = None
    end: date | None = None
    period: str | None = None


def _calendar_date(year: int, month: int, day: int) -> date:
    try:
        return date(year, month, day)
    except ValueError as exc:
        raise DatePreferenceError("invalid calendar date") from exc


def _iso_day(value: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise DatePreferenceError("expected an ISO date")
    return _calendar_date(*(int(part) for part in value.split("-")))


def _single_day(match: re.Match[str], today: date, next_week: date | None) -> date:
    if match["iso"]:
        return _iso_day(match["iso"])
    if match["relative"]:
        return today + timedelta(days=_RELATIVE_DAYS[match["relative"]])
    if match["weekday"]:
        weekday = _WEEKDAYS.index(match["weekday"])
        if next_week:
            return next_week + timedelta(days=weekday)
        days_ahead = (weekday - today.weekday()) % 7
        if match["following"] and days_ahead == 0:
            days_ahead = 7
        return today + timedelta(days=days_ahead)
    if match["month"]:
        day = int(match["day"])
        month = _MONTHS.index(match["month"]) + 1
        if match["year"]:
            return _calendar_date(int(match["year"]), month, day)
        year = today.year + ((month, day) < (today.month, today.day))
        return _calendar_date(year, month, day)
    day = int(match["day_only"])
    month_offset = today.month - 1 + (day < today.day)
    return _calendar_date(today.year + month_offset // 12, month_offset % 12 + 1, day)


def parse_preference(text: str, *, today: date) -> DatePreference | None:
    """Read common French dates, including preferences embedded in an utterance."""
    normalized = " ".join(strip_accents(text.casefold()).split())
    normalized = _WORK_CONSTRAINT.sub("", normalized)
    matches = list(_DATE.finditer(normalized))
    periods = list(_PERIOD.finditer(normalized))
    if any(_NEGATION.search(normalized[:match.start()]) for match in (*matches, *periods)):
        raise DatePreferenceError("negated date or period requires clarification")
    next_week = None
    if any(match["next_week"] for match in matches):
        next_week = today + timedelta(days=7 - today.weekday())

    days = {_single_day(match, today, next_week) for match in matches if not match["next_week"]}
    if any(match["today"] for match in periods):
        days.add(today)
    period_names = {"matin" if match["period"] == "matin" else "après-midi" for match in periods}
    if len(days) > 1 or len(period_names) > 1:
        raise DatePreferenceError("conflicting dates or periods")
    period = next(iter(period_names), None)
    day = next(iter(days), None)
    if next_week:
        end = next_week + timedelta(days=6)
        if day and not next_week <= day <= end:
            raise DatePreferenceError("date outside the stated week")
        return DatePreference(day or next_week, day or end, period)
    return DatePreference(day, day, period) if day or period else None


def is_date_reply(text: str) -> bool:
    """Return whether a short utterance consists only of date or period terms."""
    normalized = " ".join(strip_accents(text.casefold()).split())
    if not (_DATE.search(normalized) or _PERIOD.search(normalized)):
        return False
    remaining = _PERIOD.sub("", _DATE.sub("", normalized))
    return not remaining.strip(" ,.!?")


def validate_preference(
    text: str,
    *,
    now: datetime,
    last_day: date,
    model_day: str | None = None,
    model_period: str | None = None,
) -> DatePreference | None:
    """Check a preference before slot search. The caller supplies the horizon and local time."""
    parsed = parse_preference(text, today=now.date())
    start = parsed.start if parsed else None
    end = parsed.end if parsed else None
    period = parsed.period if parsed else None
    # The model's day and period fill in what the caller's words did not
    # say. They never override them, and a disagreement drops the model's
    # value rather than failing the turn.
    #
    # Measured. The caller said "jeudi matin" while three slots for another
    # day were on the table. `parse_preference` read it correctly as
    # 2026-12-03 matin; the model returned a different ISO day; the conflict
    # raised, and a turn the rules had got right came back as "Quel jour et
    # quel moment vous conviendraient ?" — asking for the day just given.
    #
    # Raising was meant to stop a search on a date the caller never asked
    # for. Ignoring the model's value does that too, and keeps the turn. The
    # horizon and opening-hours checks below still run on whatever survives,
    # so a date outside them is still refused.
    if model_period is not None and period is None and model_period in ("matin", "après-midi"):
        period = model_period
    if model_day is not None and start is None:
        start = end = _iso_day(model_day)
    if start is None or end is None:
        return DatePreference(period=period) if period else None
    if start < now.date() or end > last_day:
        raise DatePreferenceError("date outside the booking horizon")
    if not any(_is_open(start + timedelta(days=offset), period, now)
               for offset in range((end - start).days + 1)):
        raise DatePreferenceError("centre is closed for the requested date or period")
    return DatePreference(start, end, period)


def _is_open(day: date, period: str | None, now: datetime) -> bool:
    hours = CENTRE_OPENING_HOURS.get(day.weekday())
    if hours is None:
        return False
    first_hour, last_hour = period_bounds(period)
    midnight = datetime.combine(day, datetime.min.time(), tzinfo=now.tzinfo)
    opening, closing = (datetime.combine(day, hour, tzinfo=now.tzinfo) for hour in hours)
    return max(opening, midnight + timedelta(hours=first_hour), now) < min(
        closing, midnight + timedelta(hours=last_hour)
    )
