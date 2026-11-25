"""Current-date tool."""

from datetime import date


def current_date() -> str:
    return date.today().isoformat()
