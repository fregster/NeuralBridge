"""Decide whether an agent's response passes a benchmark probe's criteria.

Pure functions, no I/O.  Agent responses are untrusted free text, so matching is
deliberately tolerant of harmless formatting ("Yes." for "yes") and strict about
meaning (a contains-probe for "391" does not accept "3910").
"""

from __future__ import annotations

import re
from typing import Any

# Punctuation a model commonly appends to a one-word answer ("Yes.", "42!").
_TRAILING_PUNCTUATION = ".!?,;:"
_WHOLE_NUMBER = re.compile(r"\d+")


def _normalise_exact(text: str) -> str:
    """Lower-case *text* and strip surrounding whitespace and trailing punctuation."""
    return text.strip().rstrip(_TRAILING_PUNCTUATION).strip().lower()


def _contains(expected: str, lower: str) -> bool:
    """Return True when *expected* appears in the lower-cased response *lower*.

    A purely numeric expectation must match a whole number: it may not be part of
    a longer number, a decimal or a digit-grouped number ("391" is not found in
    "3910", "0.391", "391.5" or "1,391").
    """
    needle = expected.lower()
    if not _WHOLE_NUMBER.fullmatch(needle):
        return needle in lower
    pattern = rf"(?<!\d)(?<!\d[.,]){needle}(?![.,]?\d)"
    return re.search(pattern, lower) is not None


def _evaluate_probe(probe: Any, response_text: str) -> bool:
    """Evaluate whether an agent response satisfies a probe's pass criteria.

    Applies the six optional criteria in order:

    1. ``expected_exact`` — the response must equal the target once both are
       lower-cased and stripped of whitespace and trailing punctuation.
    2. ``expected_contains`` — every item must appear in the lower-cased
       response; a purely numeric item must appear as a whole number.
    3. ``word_count_check`` — the stripped response must be a single word.
    4. ``min_word_count`` — the stripped response must have at least this many
       whitespace-delimited words.
    5. ``max_word_count`` — the stripped response must have no more than this
       many whitespace-delimited words.
    6. ``starts_with`` — the stripped (lowercased) response must begin with
       this string (case-insensitive).

    All active criteria must pass simultaneously.

    Args:
        probe:         The :class:`~.benchmark_probes.BenchmarkProbe` definition.
        response_text: Raw text returned by the agent for this probe.

    Returns:
        ``True`` if all active criteria pass, ``False`` otherwise.
    """
    text = response_text.strip()
    lower = text.lower()
    word_count = len(text.split())

    if probe.expected_exact is not None and _normalise_exact(text) != _normalise_exact(
        probe.expected_exact
    ):
        return False

    if probe.expected_contains is not None and not all(
        _contains(item, lower) for item in probe.expected_contains
    ):
        return False

    if probe.word_count_check and word_count != 1:
        return False

    if probe.min_word_count is not None and word_count < probe.min_word_count:
        return False

    if probe.max_word_count is not None and word_count > probe.max_word_count:
        return False

    return probe.starts_with is None or lower.startswith(probe.starts_with.lower())
