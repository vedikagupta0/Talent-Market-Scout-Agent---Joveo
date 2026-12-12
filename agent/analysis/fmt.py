"""Number formatting shared by insights and the brief."""

from __future__ import annotations

_SYMBOL = {"INR": "₹", "USD": "$", "GBP": "£", "EUR": "€"}


def money(amount: float, currency: str) -> str:
    symbol = _SYMBOL.get(currency.upper(), f"{currency.upper()} ")
    if currency.upper() == "INR":
        if amount >= 10_000_000:
            return f"{symbol}{amount / 10_000_000:.2f} crore"
        if amount >= 100_000:
            return f"{symbol}{amount / 100_000:.1f} lakh"
        return f"{symbol}{amount:,.0f}"
    if amount >= 1_000:
        return f"{symbol}{amount / 1_000:,.0f}k"
    return f"{symbol}{amount:,.0f}"


def pct(share: float) -> str:
    return f"{share * 100:.0f}%"
