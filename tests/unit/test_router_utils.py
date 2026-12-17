"""Unit tests for router_utils: the router pipeline's pure helper functions."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from custom_components.neuralbridge.benchmark_models import BenchmarkProfile, BenchmarkStatus
from custom_components.neuralbridge.benchmark_probes import BENCHMARK_PROBES, PROBES_BY_DIMENSION
from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    CANNOT_ANSWER_SENTINEL,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    MAX_COMPOUND_FRAGMENTS,
    ROUTER_CONFIDENCE_HIGH,
    ROUTING_STRATEGY_DEFAULT,
)
from custom_components.neuralbridge.router_utils import (
    _REFUSAL_MAX_LEN,
    _build_capability_block,
    _build_strategy_block,
    _deterministic_classify,
    _dimension_max,
    _extract_announce_text,
    _format_score,
    _is_unhelpful_response,
    _split_compound_input,
)


class _FakeBenchmarker:
    """Minimal stand-in for AgentBenchmarker.get_profile."""

    def __init__(self, profiles: dict[str, BenchmarkProfile]) -> None:
        self._profiles = profiles

    def get_profile(self, agent_id: str) -> BenchmarkProfile | None:
        return self._profiles.get(agent_id)


def _complete_profile(**scores: Any) -> BenchmarkProfile:
    profile = BenchmarkProfile(agent_id="a1", agent_name="Gemini", agent_type="x")
    profile.status = BenchmarkStatus.COMPLETE
    for key, value in scores.items():
        setattr(profile, key, value)
    return profile


# ---------------------------------------------------------------------------
# _is_unhelpful_response
# ---------------------------------------------------------------------------


class TestIsUnhelpfulResponse:
    @pytest.mark.parametrize(
        "text",
        [
            CANNOT_ANSWER_SENTINEL,
            "cannot_answer",
            "  CANNOT_ANSWER.  ",
            "CANNOT_ANSWER...",
            "I'm sorry, I cannot answer that.",
            "I am unable to browse the internet.",
            "I don't have access to real-time data.",
            "My capabilities are limited to controlling devices.",
            "That is beyond my capabilities.",
            "I can't search the web.",
            "I'm not designed to answer that.",
        ],
    )
    def test_detects_refusals(self, text: str) -> None:
        assert _is_unhelpful_response(text) is True

    @pytest.mark.parametrize(
        "text",
        ["", "   ", "The kitchen light is on.", "CANNOT_ANSWER_LATER", "Paris is the capital."],
    )
    def test_accepts_answers(self, text: str) -> None:
        assert _is_unhelpful_response(text) is False

    def test_long_answer_mentioning_limitations_is_not_a_refusal(self) -> None:
        text = "I cannot answer every detail, but " + "here is a long answer. " * 30
        assert len(text) > _REFUSAL_MAX_LEN
        assert _is_unhelpful_response(text) is False

    def test_refusal_at_exact_length_limit_is_detected(self) -> None:
        text = "I cannot answer that." + "x" * (_REFUSAL_MAX_LEN - len("I cannot answer that."))
        assert len(text) == _REFUSAL_MAX_LEN
        assert _is_unhelpful_response(text) is True


# ---------------------------------------------------------------------------
# _deterministic_classify
# ---------------------------------------------------------------------------


class TestDeterministicClassify:
    @pytest.mark.parametrize(
        "text",
        [
            "What are the headlines?",
            "latest news please",
            "BBC news",
            "weather in Paris",
            "forecast for Leeds",
            "how far is it to London",
            "directions to the station",
            "who won the match",
            "live scores",
            "bitcoin price",
            "price of gold",
            "exchange rate for euros",
        ],
    )
    def test_web_search_patterns(self, text: str) -> None:
        decision = _deterministic_classify(text)
        assert decision is not None
        assert decision.web_search is True
        assert decision.local_ha is False
        assert decision.confidence == ROUTER_CONFIDENCE_HIGH
        assert 1 <= decision.complexity <= 100

    @pytest.mark.parametrize(
        "text", ["", "turn on the lights", "what's the weather", "set a timer", "temperature"]
    )
    def test_non_matching_returns_none(self, text: str) -> None:
        assert _deterministic_classify(text) is None


# ---------------------------------------------------------------------------
# _extract_announce_text
# ---------------------------------------------------------------------------


class TestExtractAnnounceText:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("announce dinner is ready", "dinner is ready"),
            ("Announce: dinner is ready", "dinner is ready"),
            ("broadcast time for bed", "time for bed"),
            ("tell everyone that we leave soon", "we leave soon"),
            ("say on all the speakers hello", "hello"),
            ("  BROADCAST   hi  ", "hi"),
        ],
    )
    def test_trigger_phrases(self, text: str, expected: str) -> None:
        assert _extract_announce_text(text) == expected

    # Regression: a bare trigger with the announce hint used to broadcast the trigger word.
    @pytest.mark.parametrize(
        "text", ["", "   ", "announce ", "broadcast    ", "Announce:", "tell everyone that"]
    )
    def test_empty_or_trigger_only_returns_none(self, text: str) -> None:
        assert _extract_announce_text(text) is None
        assert _extract_announce_text(text, "announce") is None

    def test_intent_hint_without_trigger_returns_stripped_text(self) -> None:
        assert _extract_announce_text("  dinner is ready ", "announce") == "dinner is ready"

    def test_no_trigger_and_other_hint_returns_none(self) -> None:
        assert _extract_announce_text("dinner is ready", "timer") is None
        assert _extract_announce_text("dinner is ready") is None

    def test_trigger_must_be_at_start(self) -> None:
        assert _extract_announce_text("please announce dinner") is None


# ---------------------------------------------------------------------------
# _split_compound_input
# ---------------------------------------------------------------------------


class TestSplitCompoundInput:
    def test_single_command_returned_stripped(self) -> None:
        assert _split_compound_input("  turn on the light  ") == ["turn on the light"]

    @pytest.mark.parametrize("conjunction", ["and", "then", "also", "and then", "after that"])
    def test_splits_on_conjunctions(self, conjunction: str) -> None:
        assert _split_compound_input(f"lights on {conjunction} blinds down") == [
            "lights on",
            "blinds down",
        ]

    def test_conjunction_inside_word_does_not_split(self) -> None:
        assert _split_compound_input("open the sandbox") == ["open the sandbox"]

    def test_leading_conjunction_yields_single_fragment(self) -> None:
        assert _split_compound_input("and   ") == ["and"]

    def test_splitter_returns_every_fragment(self) -> None:
        """The cap is applied (and reported) by FragmentProcessor, not by the splitter."""
        text = " and ".join(f"cmd{i}" for i in range(MAX_COMPOUND_FRAGMENTS + 2))
        result = _split_compound_input(text)
        assert result == [f"cmd{i}" for i in range(MAX_COMPOUND_FRAGMENTS + 2)]


# ---------------------------------------------------------------------------
# Prompt-block builders
# ---------------------------------------------------------------------------


class TestScoreFormatting:
    def test_dimension_max_counts_probes(self) -> None:
        for dimension, names in PROBES_BY_DIMENSION.items():
            assert _dimension_max(dimension) == len(names)

    def test_dimension_max_unknown_dimension_is_zero(self) -> None:
        assert _dimension_max("no_such_dimension") == 0

    def test_format_score(self) -> None:
        assert _format_score(3, 4) == "3/4"
        assert _format_score(0, 4) == "0/4"
        assert _format_score(None, 4) == "n/a"


class TestBuildCapabilityBlock:
    _AGENTS: ClassVar[list[dict[str, Any]]] = [
        {CONF_AGENT_NAME: "Gemini", CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED, "id": "a1"}
    ]

    def test_none_benchmarker_or_no_agents_returns_empty(self) -> None:
        assert _build_capability_block(self._AGENTS, None) == ""
        assert _build_capability_block([], _FakeBenchmarker({})) == ""

    def test_denominators_match_probe_suite(self) -> None:
        """Regression: the block used to claim stale maxima (/8, /2, /1, /1)."""
        profile = _complete_profile(
            capability_score=20,
            score_reasoning=4,
            score_instruction_following=3,
            score_factual=2,
            score_memory=3,
            median_latency_ms=812.7,
        )
        block = _build_capability_block(self._AGENTS, _FakeBenchmarker({"a1": profile}))
        row = block.splitlines()[2]
        cells = [c.strip() for c in row.split("|")]
        assert cells == [
            "Gemini",
            AGENT_TYPE_INTEGRATED,
            f"20/{len(BENCHMARK_PROBES)}",
            f"4/{len(PROBES_BY_DIMENSION['reasoning'])}",
            f"3/{len(PROBES_BY_DIMENSION['instruction_following'])}",
            f"2/{len(PROBES_BY_DIMENSION['factual'])}",
            f"3/{len(PROBES_BY_DIMENSION['memory'])}",
            "812",
        ]

    def test_score_never_exceeds_its_stated_maximum(self) -> None:
        """A perfect profile must read as full marks, never e.g. '27/8'."""
        profile = _complete_profile(
            capability_score=len(BENCHMARK_PROBES),
            score_reasoning=len(PROBES_BY_DIMENSION["reasoning"]),
            score_instruction_following=len(PROBES_BY_DIMENSION["instruction_following"]),
            score_factual=len(PROBES_BY_DIMENSION["factual"]),
            score_memory=len(PROBES_BY_DIMENSION["memory"]),
        )
        block = _build_capability_block(self._AGENTS, _FakeBenchmarker({"a1": profile}))
        for cell in block.splitlines()[2].split("|")[2:7]:
            score, maximum = cell.strip().split("/")
            assert score == maximum

    def test_complete_profile_with_missing_scores_shows_na(self) -> None:
        profile = _complete_profile()
        block = _build_capability_block(self._AGENTS, _FakeBenchmarker({"a1": profile}))
        cells = [c.strip() for c in block.splitlines()[2].split("|")]
        assert cells[2:] == ["n/a"] * 6

    @pytest.mark.parametrize(
        "status", [s for s in BenchmarkStatus if s != BenchmarkStatus.COMPLETE]
    )
    def test_incomplete_profile_shows_na(self, status: BenchmarkStatus) -> None:
        profile = _complete_profile(capability_score=5)
        profile.status = status
        block = _build_capability_block(self._AGENTS, _FakeBenchmarker({"a1": profile}))
        assert block.splitlines()[2].count("n/a") == 6

    def test_agent_without_name_type_or_id_still_listed(self) -> None:
        block = _build_capability_block([{}], _FakeBenchmarker({}))
        assert block.startswith("[Agent capabilities:]\n")
        assert block.splitlines()[2].startswith("?")


class TestBuildStrategyBlock:
    def test_empty_and_all_default_return_empty(self) -> None:
        assert _build_strategy_block({}) == ""
        assert _build_strategy_block({"reasoning": ROUTING_STRATEGY_DEFAULT}) == ""

    def test_lists_every_dimension_when_any_is_non_default(self) -> None:
        block = _build_strategy_block(
            {"factual": ROUTING_STRATEGY_DEFAULT, "reasoning": "prefer_capable"}
        )
        assert block == (
            f"[Routing preferences:]\nfactual: {ROUTING_STRATEGY_DEFAULT}\n"
            "reasoning: prefer_capable"
        )
