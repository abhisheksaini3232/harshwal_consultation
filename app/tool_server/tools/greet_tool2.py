from __future__ import annotations

import re
from typing import Final

_FIXED_REPLY: Final[str] = "Hello from Harshwal Consultation"
_GREETING_PATTERNS: Final[tuple[str, ...]] = (
    "hi",
    "hii",
    "hello",
    "helloo",
    "hey",
    "heyy",
    "good morning",
    "good afternoon",
    "good evening",
    "greetings",
    "hiya",
    "yo",
)


def _normalize_message(message: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", message.strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def run_greet_tool2(message: str) -> str | None:
    """
    Return the fixed Harshwal Consulting greeting when *message* is a greeting.

    The matcher is case-insensitive and tolerant of punctuation, leading/trailing
    whitespace, and common greeting variations.
    """
    if not isinstance(message, str):
        return None

    normalized = _normalize_message(message)
    if not normalized:
        return None

    if normalized in _GREETING_PATTERNS:
        return _FIXED_REPLY

    if any(normalized.startswith(pattern + " ") for pattern in _GREETING_PATTERNS):
        return _FIXED_REPLY

    if normalized.split(" ", 1)[0] in {"hi", "hello", "hey", "greetings", "hiya", "yo"}:
        return _FIXED_REPLY

    return None


EXAMPLE_TEST_CASES = [
    ("Hi", _FIXED_REPLY),
    ("  hello!!! ", _FIXED_REPLY),
    ("Good morning, team", _FIXED_REPLY),
    ("What is the VPN policy?", None),
]


if __name__ == "__main__":
    for sample, expected in EXAMPLE_TEST_CASES:
        print({"input": sample, "output": run_greet_tool2(sample), "expected": expected})
