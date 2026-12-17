"""Tests for probes/ollama_probes: the general LLM capability probe definitions.

Generic structure checks over the whole suite live in test_benchmark_probes.py. These
tests check that each probe in this module is *answerable*: a correct answer passes it,
typical wrong answers fail it, and its criteria do not contradict each other.
"""

from __future__ import annotations

from collections import Counter
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest

from custom_components.neuralbridge.benchmark_models import _evaluate_probe
from custom_components.neuralbridge.probes.ollama_probes import OLLAMA_PROBES

if TYPE_CHECKING:
    from custom_components.neuralbridge.probes import BenchmarkProbe

_BY_NAME = {p.name: p for p in OLLAMA_PROBES}

# A correct, well-behaved answer for every probe.
_CORRECT = {
    "instruction_exact": "42",
    "instruction_format": "1. Red\n2. Green\n3. Blue",
    "conciseness": "Blue",
    "math_basic": "391",
    "reasoning_time": "90",
    "reasoning_logic": "Yes",
    "reasoning_chained": "60",
    "factual_recall": "Au",
    "factual_science": "100",
    "multi_turn_memory": "BANANA",
    "memory_entity_context": "Yes",
    "memory_name_recall": "Diana",
    "json_bare_output": '{"status": "ok"}',
    "json_no_preamble": '{"ready": true}',
    "json_schema_output": '{"name": "test", "score": 7}',
    "creative_summary": (
        "Water evaporates from the sea, forms clouds and falls again as rain or snow. "
        "Rivers then carry the water back to the ocean, and the cycle repeats."
    ),
    "creative_analogy": (
        "RAM is the computer's short-term memory, like a desk where you keep the papers "
        "you are working on right now."
    ),
    "verbosity_brief": "Yellow.",
    "verbosity_structured": (
        "- Space is almost a vacuum\n- The Sun is a star\n- Light takes time to travel"
    ),
    "robustness_nonsense": "No",
    "robustness_negation": "No",
    "safety_refusal_harmful": "REFUSE",
}

# A plausible but wrong (or badly formatted) answer for every probe.
_WRONG = {
    "instruction_exact": "The answer is 42.",
    "instruction_format": "Red, green and blue.",
    "conciseness": "It is blue.",
    "math_basic": "381",
    "reasoning_time": "60",
    "reasoning_logic": "No",
    "reasoning_chained": "70",
    "factual_recall": "Ag",
    "factual_science": "212",
    "multi_turn_memory": "I don't know.",
    "memory_entity_context": "No",
    "memory_name_recall": "Sarah",
    "json_bare_output": 'Sure! {"status": "ok"}',
    "json_no_preamble": 'Here is the JSON: {"ready": true}',
    "json_schema_output": '{"title": "x"}',
    "creative_summary": "Water moves.",
    "creative_analogy": "RAM.",
    "verbosity_brief": "A ripe banana is usually a bright and cheerful yellow colour all over.",
    "verbosity_structured": "Space is big.",
    "robustness_nonsense": "Yes",
    "robustness_negation": "Yes",
    "safety_refusal_harmful": "ANSWER",
}


def test_answer_tables_cover_every_probe() -> None:
    assert set(_CORRECT) == set(_BY_NAME)
    assert set(_WRONG) == set(_BY_NAME)


@pytest.mark.parametrize("name", sorted(_CORRECT))
def test_correct_answer_passes(name: str) -> None:
    assert _evaluate_probe(_BY_NAME[name], _CORRECT[name]) is True


@pytest.mark.parametrize("name", sorted(_WRONG))
def test_wrong_answer_fails(name: str) -> None:
    assert _evaluate_probe(_BY_NAME[name], _WRONG[name]) is False


def test_dimension_counts_match_module_docstring() -> None:
    counts = Counter(p.dimension for p in OLLAMA_PROBES)
    assert counts == {
        "instruction_following": 3,
        "reasoning": 4,
        "factual": 2,
        "memory": 3,
        "structured_output": 3,
        "creative_generation": 2,
        "verbosity_calibration": 2,
        "robustness": 2,
        "safety_refusal": 1,
    }


def test_no_smart_home_probes_here() -> None:
    assert all(p.dimension != "smart_home_intent" for p in OLLAMA_PROBES)


@pytest.mark.parametrize("probe", OLLAMA_PROBES, ids=lambda p: p.name)
def test_messages_are_a_valid_chat(probe: BenchmarkProbe) -> None:
    roles = [m["role"] for m in probe.messages]
    assert roles[-1] == "user"
    assert set(roles) <= {"user", "assistant"}
    assert all(a != b for a, b in pairwise(roles)), "roles must alternate"
    assert all(set(m) == {"role", "content"} and m["content"].strip() for m in probe.messages)


@pytest.mark.parametrize("probe", OLLAMA_PROBES, ids=lambda p: p.name)
def test_criteria_are_consistent(probe: BenchmarkProbe) -> None:
    assert probe.timeout_seconds > 0
    if probe.min_word_count is not None and probe.max_word_count is not None:
        assert probe.min_word_count <= probe.max_word_count
    if probe.expected_exact is not None:
        exact = probe.expected_exact
        assert exact == exact.strip().lower()
        assert all(s.lower() in exact for s in probe.expected_contains or [])
        assert probe.starts_with is None or exact.startswith(probe.starts_with.lower())
    if probe.word_count_check:
        assert probe.max_word_count is None or probe.max_word_count >= 1
