"""Input checks: empty, wrong-type or out-of-range input gives a clear message, never a crash."""
from datetime import date

import pytest

from canteen.validation import check_day_entry, parse_forecast_date

TODAY = date(2026, 12, 8)


@pytest.mark.parametrize("text,message", [
    ("", "please enter a number"),
    ("abc", "is not a number"),
    ("-3", "cannot be negative"),
    ("2.5", "whole number"),
    ("5000", "more than the limit"),
])
def test_bad_quantity_gives_message(text, message):
    _, errors, _ = check_day_entry("Burger", text, "", "", False, usual=40)
    assert len(errors) == 1 and message in errors[0]


def test_good_entry_and_auto_waste():
    values, errors, warnings = check_day_entry("Burger", "45", "50", "", False, usual=40)
    assert errors == [] and warnings == [] and values["waste"] == 5


def test_sold_more_than_prepared_is_an_error():
    _, errors, _ = check_day_entry("Burger", "60", "50", "", False, usual=40)
    assert "more than prepared" in errors[0]


def test_tenfold_jump_is_a_warning_not_an_error():
    _, errors, warnings = check_day_entry("Burger", "400", "", "", False, usual=40)
    assert errors == [] and "10x" in warnings[0]


def test_forecast_date_checks():
    assert parse_forecast_date(None, TODAY) == (date(2026, 12, 9), None)
    assert parse_forecast_date("2026-12-10", TODAY)[0] == date(2026, 12, 10)
    assert "not a date" in parse_forecast_date("tomorrow", TODAY)[1]
    assert "available from" in parse_forecast_date("2027-01-30", TODAY)[1]
    assert "available from" in parse_forecast_date("2026-01-01", TODAY)[1]


def test_api_rejects_bad_date(monkeypatch, tmp_path):
    monkeypatch.setenv("WEATHER_OFFLINE", "1")
    from fastapi.testclient import TestClient

    from app.main import app
    r = TestClient(app).get("/api/forecast?date=yesterday")
    assert r.status_code == 400 and "not a date" in r.json()["error"]
