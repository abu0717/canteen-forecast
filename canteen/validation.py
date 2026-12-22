"""Input checks. Bad input gets a clear message, never a crash."""
from datetime import date, timedelta

from . import config


def parse_int(text, field: str, errors: list, required=True):
    """'12' -> 12. Empty, non-numbers and negatives become error messages."""
    text = (text or "").strip()
    if text == "":
        if required:
            errors.append(f"{field}: please enter a number")
        return None
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        errors.append(f"{field}: '{text}' is not a number")
        return None
    if value != int(value):
        errors.append(f"{field}: portions must be a whole number")
        return None
    if value < 0:
        errors.append(f"{field}: cannot be negative")
        return None
    if value > config.MAX_PORTIONS:
        errors.append(f"{field}: {int(value)} is more than the limit of {config.MAX_PORTIONS}")
        return None
    return int(value)


def check_day_entry(dish: str, quantity, prepared, waste, sold_out: bool, usual: float | None):
    """Check one dish's numbers for one day. Returns (values, errors, warnings).
    Errors block saving. Warnings (like a tenfold jump) need the manager to confirm."""
    errors, warnings = [], []
    q = parse_int(quantity, f"{dish} sold", errors)
    p = parse_int(prepared, f"{dish} prepared", errors, required=False)
    w = parse_int(waste, f"{dish} waste", errors, required=False)
    if q is not None and p is not None and q > p:
        errors.append(f"{dish}: sold ({q}) is more than prepared ({p})")
    if q is not None and p is not None and w is None:
        w = p - q                                        # waste is what was cooked but not sold
    if q is not None and usual and usual > 0:
        if q >= config.JUMP_FACTOR * usual or (q > 0 and q * config.JUMP_FACTOR <= usual):
            warnings.append(f"{dish}: {q} is about 10x different from the usual ~{usual:.0f}. "
                            "Is it a typo? Tick 'confirm' to save anyway.")
    if sold_out and q is not None and p is not None and q < p:
        warnings.append(f"{dish}: marked sold out, but sold ({q}) < prepared ({p})")
    return {"quantity": q, "prepared": p, "waste": w, "sold_out": bool(sold_out)}, errors, warnings


def parse_forecast_date(text: str | None, today: date) -> tuple[date | None, str | None]:
    """Forecasts can be asked for tomorrow up to 6 days ahead (the lag features
    need last week's sales, which only exist up to today)."""
    if not text:
        return today + timedelta(days=1), None
    try:
        d = date.fromisoformat(text.strip())
    except ValueError:
        return None, f"'{text}' is not a date. Use YYYY-MM-DD, e.g. {today + timedelta(days=1)}"
    if not (today <= d <= today + timedelta(days=6)):
        return None, f"Forecasts are available from {today} to {today + timedelta(days=6)}"
    return d, None
