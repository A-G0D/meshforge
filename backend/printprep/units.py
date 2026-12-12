"""
meshforge :: explicit length units.

STL and OBJ files carry no units, and a wrong guess is a 25.4x error. Everything
inside the pipeline is millimeters; this module is the only place where other
units are converted, and it never guesses: a length without a unit is an error.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction

MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}

_LENGTH_RE = re.compile(r"^\s*(\d+/\d+|\d+\.?\d*|\.\d+)\s*(mm|cm|m|in)\s*$", re.IGNORECASE)


def unit_scale(units: str) -> float:
    """Millimeters per one `units`."""
    try:
        return MM_PER_UNIT[units.lower()]
    except KeyError:
        raise ValueError(
            f"unknown units {units!r}; expected one of {', '.join(MM_PER_UNIT)}"
        ) from None


def parse_length(text: str) -> float:
    """'6mm', '0.25in', '1/4in' -> millimeters. A bare number is rejected."""
    match = _LENGTH_RE.match(text)
    if not match:
        raise ValueError(f"{text!r} is not a length with a unit (examples: 6mm, 0.25in, 1/4in)")
    number, unit = match.groups()
    try:
        value = float(Fraction(number)) if "/" in number else float(number)
    except ZeroDivisionError:
        raise ValueError(f"{text!r} divides by zero") from None
    if not math.isfinite(value):
        raise ValueError(f"{text!r} is not a finite length")
    return value * unit_scale(unit)
