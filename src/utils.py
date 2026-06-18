"""Small utility helpers used by the dashboard."""

import re


def validate_ticker(ticker: str) -> bool:
    """Check that a ticker has a reasonable symbol format."""
    if not ticker:
        return False
    return bool(re.fullmatch(r"[A-Z0-9.\-]{1,10}", ticker))


def format_currency(value: float) -> str:
    """Format a number as a US dollar amount."""
    return f"${value:,.2f}"
