"""Shared sign-aware color conventions for manuscript figures."""

CHERN_NEGATIVE = "#3c93c2"
CHERN_POSITIVE = "#c40f5b"
CHERN_ZERO = "#202020"
CHERN_ZERO_BACKGROUND = "#FFFFFF"
CHERN_INTERFACE = "#8d4ebe"


def chern_color(value: int | float) -> str:
    """Return the manuscript color associated with the sign of a Chern number."""
    if value > 0:
        return CHERN_POSITIVE
    if value < 0:
        return CHERN_NEGATIVE
    return CHERN_ZERO
