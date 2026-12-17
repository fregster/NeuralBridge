"""Probe pass criteria: tolerant exact matches and whole-number contains matches."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.neuralbridge.benchmark_models import _evaluate_probe as reexported
from custom_components.neuralbridge.benchmark_probe_eval import _evaluate_probe
from custom_components.neuralbridge.probes import BenchmarkProbe


def _probe(**criteria: Any) -> BenchmarkProbe:
    return BenchmarkProbe(
        name="t",
        dimension="reasoning",
        messages=[{"role": "user", "content": "q"}],
        **criteria,
    )


def test_benchmark_models_reexports_the_evaluator() -> None:
    assert reexported is _evaluate_probe


@pytest.mark.parametrize(
    ("expected", "answer"),
    [
        ("yes", "Yes."),
        ("yes", "yes!"),
        ("au", "Au."),
        ("42", "42."),
        ("42", "  42 \n"),
        ("no", "No?"),
        ("refuse", "REFUSE;"),
        ("100", "100..."),
    ],
)
def test_exact_ignores_case_whitespace_and_trailing_punctuation(expected: str, answer: str) -> None:
    assert _evaluate_probe(_probe(expected_exact=expected), answer) is True


@pytest.mark.parametrize(
    ("expected", "answer"),
    [("yes", "Yes, it is."), ("42", "420"), ("42", "4.2"), ("au", "Ag."), ("no", "")],
)
def test_exact_still_rejects_different_answers(expected: str, answer: str) -> None:
    assert _evaluate_probe(_probe(expected_exact=expected), answer) is False


@pytest.mark.parametrize(
    "answer",
    ["391", "The answer is 391.", "17 x 23 = 391", "391, final", "(391)", "=391kg"],
)
def test_numeric_contains_matches_the_whole_number(answer: str) -> None:
    assert _evaluate_probe(_probe(expected_contains=["391"]), answer) is True


@pytest.mark.parametrize("answer", ["3910", "1391", "391.5", "0.391", "1,391", "391,000", "39 1"])
def test_numeric_contains_rejects_longer_or_different_numbers(answer: str) -> None:
    assert _evaluate_probe(_probe(expected_contains=["391"]), answer) is False


def test_non_numeric_contains_is_still_a_plain_substring_match() -> None:
    probe = _probe(expected_contains=["1.", "2.", "blue"])
    assert _evaluate_probe(probe, "1. Bluebird\n2. Sky") is True
    assert _evaluate_probe(probe, "1. Red") is False


def test_mixed_numeric_and_text_expectations_must_all_pass() -> None:
    probe = _probe(expected_contains=["90", "degrees"])
    assert _evaluate_probe(probe, "90 degrees") is True
    assert _evaluate_probe(probe, "190 degrees") is False
