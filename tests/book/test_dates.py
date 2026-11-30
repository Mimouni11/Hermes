"""Booking dates are interpreted and checked against a frozen local clock."""

from datetime import date, datetime

import pytest

from hermes.book.dates import DatePreference, DatePreferenceError, parse_preference, validate_preference

NOW = datetime(2026, 11, 28, 10)
LAST_DAY = date(2026, 12, 13)
THURSDAY = date(2026, 12, 3)


@pytest.mark.parametrize(("text", "expected"), [
    ("Une IRM du genou droit jeudi matin si possible", DatePreference(THURSDAY, THURSDAY, "matin")),
    ("Je travaille l’après-midi, vous auriez un créneau mardi matin ?",
     DatePreference(date(2026, 12, 1), date(2026, 12, 1), "matin")),
    ("demain", DatePreference(date(2026, 11, 29), date(2026, 11, 29))),
    ("après-demain", DatePreference(date(2026, 11, 30), date(2026, 11, 30))),
    ("la semaine prochaine", DatePreference(date(2026, 11, 30), date(2026, 12, 6))),
    ("jeudi de la semaine prochaine", DatePreference(THURSDAY, THURSDAY)),
    ("cet après-midi", DatePreference(NOW.date(), NOW.date(), "après-midi")),
    ("ce matin", DatePreference(NOW.date(), NOW.date(), "matin")),
    ("le 3", DatePreference(THURSDAY, THURSDAY)),
    ("le 3 décembre", DatePreference(THURSDAY, THURSDAY)),
    ("2026-12-03", DatePreference(THURSDAY, THURSDAY)),
    ("de préférence le matin", DatePreference(period="matin")),
    ("oui, le deuxième", None),
    ("le 3 h ne me convient pas", None),
])
def test_parses_preference(text: str, expected: DatePreference | None) -> None:
    assert parse_preference(text, today=NOW.date()) == expected


@pytest.mark.parametrize(("text", "model_day", "model_period"), [
    ("hier", None, None),
    ("31 février", None, None),
    ("le 0", None, None),
    ("dimanche", None, None),
    ("2028-12-03", None, None),
    ("demain ou jeudi", None, None),
    ("pas jeudi", "2026-12-03", None),
    ("demain", NOW.date().isoformat(), None),
    ("quand vous pouvez", "2026-02-31", None),
    ("quand vous pouvez", "20261203", None),
])
def test_rejects_invalid_or_conflicting_preferences(
    text: str, model_day: str | None, model_period: str | None,
) -> None:
    with pytest.raises(DatePreferenceError):
        validate_preference(text, now=NOW, last_day=LAST_DAY,
                            model_day=model_day, model_period=model_period)


@pytest.mark.parametrize(("text", "model_day", "model_period", "expected"), [
    # The model disagrees about the period; the caller said "matin".
    ("jeudi matin", "2026-12-03", "après-midi", DatePreference(THURSDAY, THURSDAY, "matin")),
    # The model's period is not a period at all; the caller gave none.
    ("jeudi", "2026-12-03", "soir", DatePreference(THURSDAY, THURSDAY)),
    # The model's day is outside the horizon; the caller's range is not.
    ("la semaine prochaine", "2026-12-06", None,
     DatePreference(date(2026, 11, 30), date(2026, 12, 6))),
])
def test_the_caller_outranks_the_model_without_losing_the_turn(
    text: str, model_day: str | None, model_period: str | None, expected: DatePreference,
) -> None:
    """A disagreement drops the model's value; it does not fail the turn.

    These three raised until a measured call showed what that cost: the
    caller said "jeudi matin", `parse_preference` read it correctly, the
    model answered with a different day, and the caller was asked for the
    day they had just given. The model's value is a fallback for what the
    caller did not say — never an override of what they did.
    """
    assert validate_preference(text, now=NOW, last_day=LAST_DAY,
                               model_day=model_day, model_period=model_period) == expected


def test_checks_remaining_hours_today() -> None:
    expected = DatePreference(NOW.date(), NOW.date(), "après-midi")
    assert validate_preference("cet après-midi", now=NOW, last_day=LAST_DAY) == expected
    with pytest.raises(DatePreferenceError):
        validate_preference("cet après-midi", now=NOW.replace(hour=13), last_day=LAST_DAY)
    with pytest.raises(DatePreferenceError):
        validate_preference("ce matin", now=NOW.replace(hour=12), last_day=LAST_DAY)


def test_preserves_week_range_when_model_returns_one_day() -> None:
    result = validate_preference("la semaine prochaine", now=NOW, last_day=LAST_DAY,
                                 model_day="2026-12-03")
    assert result == DatePreference(date(2026, 11, 30), date(2026, 12, 6))


def test_validates_model_date_for_irregular_wording() -> None:
    result = validate_preference("quatre jours ouvrés après ce rendez-vous", now=NOW,
                                 last_day=LAST_DAY, model_day="2026-12-03",
                                 model_period="matin")
    assert result == DatePreference(THURSDAY, THURSDAY, "matin")


def test_last_bookable_day_is_inclusive() -> None:
    assert validate_preference("le 3", now=NOW, last_day=THURSDAY) == DatePreference(
        THURSDAY, THURSDAY
    )
    with pytest.raises(DatePreferenceError):
        validate_preference("le 4", now=NOW, last_day=THURSDAY)
