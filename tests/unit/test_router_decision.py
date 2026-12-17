"""Unit tests for router_decision: RouterDecision and the router JSON parser.

Focused, direct tests of the module. Broader routing scenarios (through the
conversation entity) live in test_conversation.py; this file covers the parser's
malformed-input paths, the value-object contract, and the agent reordering edge cases.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    AGENT_TYPE_LOCAL_HA,
    AGENT_TYPE_WEB_SEARCH,
    CONF_AGENT_MAX_COMPLEXITY,
    CONF_AGENT_MIN_COMPLEXITY,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    ROUTER_CONFIDENCE_HIGH,
    ROUTER_CONFIDENCE_LOW,
    ROUTER_SKIP_ROUTING_COMPLEXITY,
    SUGGESTED_ORDER_NAME_MAX_LEN,
)
from custom_components.neuralbridge.router_decision import (
    RouterDecision,
    _apply_router_decision,
    _is_valid_complexity,
    _parse_router_response,
)


def _agent(name: str, agent_type: str = AGENT_TYPE_INTEGRATED, **extra: Any) -> dict[str, Any]:
    return {CONF_AGENT_NAME: name, CONF_AGENT_TYPE: agent_type, **extra}


def _names(agents: list[dict[str, Any]]) -> list[str]:
    return [a[CONF_AGENT_NAME] for a in agents]


# ---------------------------------------------------------------------------
# RouterDecision value object
# ---------------------------------------------------------------------------


class TestRouterDecision:
    """The value-object contract: immutability, equality, hashing, repr."""

    def test_defaults(self) -> None:
        d = RouterDecision(local_ha=True, complexity=10)
        assert d.web_search is False
        assert d.intent_hint is None
        assert d.confidence == ROUTER_CONFIDENCE_HIGH
        assert d.relevant_sensors == ()
        assert d.dimension is None
        assert d.suggested_agent_order == ()
        assert d.is_fallback is False

    def test_is_immutable(self) -> None:
        d = RouterDecision(local_ha=True, complexity=10)
        with pytest.raises(AttributeError, match="immutable"):
            d.complexity = 5
        with pytest.raises(AttributeError):
            d.new_attribute = 1

    def test_equal_decisions_hash_equal(self) -> None:
        a = RouterDecision(False, 50, web_search=True, suggested_agent_order=("x",))
        b = RouterDecision(False, 50, web_search=True, suggested_agent_order=("x",))
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1

    def test_is_fallback_ignored_by_equality(self) -> None:
        """is_fallback describes provenance, not classification, so it is not compared."""
        a = RouterDecision(True, 10)
        b = RouterDecision(True, 10, is_fallback=True)
        assert a == b
        assert hash(a) == hash(b)

    @pytest.mark.parametrize(
        "other",
        [
            RouterDecision(False, 10),
            RouterDecision(True, 11),
            RouterDecision(True, 10, web_search=True),
            RouterDecision(True, 10, intent_hint="timer"),
            RouterDecision(True, 10, confidence=ROUTER_CONFIDENCE_LOW),
            RouterDecision(True, 10, relevant_sensors=("sensor.a",)),
            RouterDecision(True, 10, dimension="factual"),
            RouterDecision(True, 10, suggested_agent_order=("a",)),
        ],
    )
    def test_each_field_participates_in_equality(self, other: RouterDecision) -> None:
        assert RouterDecision(True, 10) != other

    def test_comparison_with_other_type_is_not_implemented(self) -> None:
        d = RouterDecision(True, 10)
        assert d.__eq__("not a decision") is NotImplemented
        assert d != "not a decision"

    def test_repr_names_every_field(self) -> None:
        text = repr(RouterDecision(True, 10, is_fallback=True))
        for field_name in RouterDecision.__slots__:
            assert f"{field_name}=" in text


# ---------------------------------------------------------------------------
# _is_valid_complexity
# ---------------------------------------------------------------------------


class TestIsValidComplexity:
    """Type gate for the complexity field."""

    @pytest.mark.parametrize("value", [0, 1, 50, 100, -5, 10**30, 0.5, 99.9])
    def test_accepts_finite_numbers(self, value: float) -> None:
        assert _is_valid_complexity(value) is True

    @pytest.mark.parametrize(
        "value",
        [True, False, None, "50", [50], {"v": 50}, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_non_numbers_booleans_and_non_finite(self, value: object) -> None:
        assert _is_valid_complexity(value) is False


# ---------------------------------------------------------------------------
# _parse_router_response
# ---------------------------------------------------------------------------


class TestParseRouterResponseFences:
    """Markdown code-fence stripping."""

    def test_fenced_with_closing_fence(self) -> None:
        raw = '```json\n{"local_ha": true, "complexity": 10}\n```'
        assert _parse_router_response(raw) == RouterDecision(True, 10)

    @pytest.mark.parametrize("separator", ["\x85", "\u2028", "\u2029", "\x0b", "\x1c"])
    def test_fenced_reply_with_unicode_line_separator_in_a_string(self, separator: str) -> None:
        """Regression: splitlines() broke these inside JSON strings, so parsing failed."""
        body = json.dumps(
            {"local_ha": False, "complexity": 1, "relevant_sensors": [f"a{separator}b"]},
            ensure_ascii=False,
        )
        decision = _parse_router_response(f"```json\n{body}\n```")
        assert decision is not None
        assert decision.relevant_sensors == (f"a{separator}b",)

    def test_fenced_with_crlf_line_endings(self) -> None:
        raw = '```json\r\n{"local_ha": true, "complexity": 10}\r\n```\r\n'
        assert _parse_router_response(raw) == RouterDecision(True, 10)

    def test_fenced_without_closing_fence(self) -> None:
        """A truncated reply (no closing fence) is still parsed."""
        raw = '```json\n{"local_ha": false, "complexity": 30}'
        assert _parse_router_response(raw) == RouterDecision(False, 30)

    def test_bare_opening_fence_only_returns_none(self) -> None:
        assert _parse_router_response("```") is None

    def test_json_embedded_in_prose(self) -> None:
        raw = 'Sure! Here you go: {"local_ha": true, "complexity": 5} Hope that helps.'
        assert _parse_router_response(raw) == RouterDecision(True, 5)


class TestParseRouterResponseMalformed:
    """Malformed or hostile replies return None (never raise)."""

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "no json here",
            "}{",
            "{",
            '{"local_ha": true, "complexity": }',
            '{"complexity": 10}',
            '{"local_ha": true}',
            '{"local_ha": true, "complexity": "10"}',
            '{"local_ha": true, "complexity": null}',
            '{"local_ha": true, "complexity": [10]}',
        ],
    )
    def test_returns_none(self, raw: str) -> None:
        assert _parse_router_response(raw) is None

    # Regression: each of these raised ValueError / OverflowError / TypeError before the
    # fix, escaping into RouterEngine instead of triggering the fallback path.
    @pytest.mark.parametrize(
        "raw",
        [
            '{"complexity": NaN, "local_ha": true}',
            '{"complexity": Infinity, "local_ha": true}',
            '{"complexity": -Infinity, "local_ha": true}',
            '{"complexity": 1e400, "local_ha": true}',
        ],
    )
    def test_non_finite_complexity_returns_none(self, raw: str) -> None:
        assert _parse_router_response(raw) is None

    @pytest.mark.parametrize("value", ["true", "false"])
    def test_boolean_complexity_returns_none(self, value: str) -> None:
        """``false`` must not be read as the block signal 0."""
        raw = f'{{"complexity": {value}, "local_ha": true}}'
        assert _parse_router_response(raw) is None

    @pytest.mark.parametrize("hint", ["[]", '["timer"]', "{}", '{"a": 1}'])
    def test_unhashable_intent_hint_is_ignored(self, hint: str) -> None:
        raw = f'{{"complexity": 5, "local_ha": true, "intent_hint": {hint}}}'
        decision = _parse_router_response(raw)
        assert decision is not None
        assert decision.intent_hint is None

    @pytest.mark.parametrize("confidence", ["[]", '["low"]', "{}", "1", "null"])
    def test_wrong_type_confidence_defaults_high(self, confidence: str) -> None:
        raw = f'{{"complexity": 5, "local_ha": true, "confidence": {confidence}}}'
        decision = _parse_router_response(raw)
        assert decision is not None
        assert decision.confidence == ROUTER_CONFIDENCE_HIGH


class TestParseRouterResponseFields:
    """Field extraction, validation and clamping."""

    def test_zero_complexity_is_block_signal(self) -> None:
        decision = _parse_router_response('{"local_ha": true, "complexity": 0, "web_search": 1}')
        assert decision == RouterDecision(False, 0)

    @pytest.mark.parametrize(("raw", "expected"), [(-7, 1), (101, 100), (10**30, 100), (42.9, 42)])
    def test_complexity_clamped_and_truncated(self, raw: float, expected: int) -> None:
        decision = _parse_router_response(json.dumps({"local_ha": False, "complexity": raw}))
        assert decision is not None
        assert decision.complexity == expected

    def test_truthy_flags_coerced_to_bool(self) -> None:
        decision = _parse_router_response('{"local_ha": "yes", "complexity": 5, "web_search": 1}')
        assert decision is not None
        assert decision.local_ha is True
        assert decision.web_search is True

    def test_unknown_intent_hint_and_dimension_dropped(self) -> None:
        raw = '{"local_ha": true, "complexity": 5, "intent_hint": "hack", "dimension": "x"}'
        decision = _parse_router_response(raw)
        assert decision is not None
        assert decision.intent_hint is None
        assert decision.dimension is None

    def test_non_string_dimension_dropped(self) -> None:
        decision = _parse_router_response('{"local_ha": 1, "complexity": 5, "dimension": 3}')
        assert decision is not None
        assert decision.dimension is None

    def test_relevant_sensors_keeps_only_strings(self) -> None:
        raw = json.dumps(
            {"local_ha": True, "complexity": 5, "relevant_sensors": ["sensor.a", 3, None, "b"]}
        )
        decision = _parse_router_response(raw)
        assert decision is not None
        assert decision.relevant_sensors == ("sensor.a", "b")

    def test_relevant_sensors_not_a_list_ignored(self) -> None:
        raw = '{"local_ha": true, "complexity": 5, "relevant_sensors": "sensor.a"}'
        decision = _parse_router_response(raw)
        assert decision is not None
        assert decision.relevant_sensors == ()

    def test_suggested_order_deduplicated_stripped_and_capped(self) -> None:
        long_name = "n" * (SUGGESTED_ORDER_NAME_MAX_LEN + 50)
        raw = json.dumps(
            {
                "local_ha": False,
                "complexity": 5,
                "suggested_agent_order": [" A ", "A", "", "   ", 7, None, "B", long_name],
            }
        )
        decision = _parse_router_response(raw)
        assert decision is not None
        assert decision.suggested_agent_order == ("A", "B", "n" * SUGGESTED_ORDER_NAME_MAX_LEN)

    def test_suggested_order_not_a_list_ignored(self) -> None:
        raw = '{"local_ha": false, "complexity": 5, "suggested_agent_order": "A,B"}'
        decision = _parse_router_response(raw)
        assert decision is not None
        assert decision.suggested_agent_order == ()


# ---------------------------------------------------------------------------
# _apply_router_decision
# ---------------------------------------------------------------------------


class TestApplyRouterDecision:
    """Filtering and reordering of processing agents."""

    def test_skip_routing_sentinel_returns_copy_unchanged(self) -> None:
        agents = [_agent("ha", AGENT_TYPE_LOCAL_HA), _agent("llm")]
        result = _apply_router_decision(
            RouterDecision(True, ROUTER_SKIP_ROUTING_COMPLEXITY), agents
        )
        assert result == agents
        assert result is not agents

    def test_empty_agent_list(self) -> None:
        assert _apply_router_decision(RouterDecision(False, 50), []) == []

    def test_complexity_thresholds_filter(self) -> None:
        agents = [
            _agent("small", **{CONF_AGENT_MAX_COMPLEXITY: 30}),
            _agent("big", **{CONF_AGENT_MIN_COMPLEXITY: 31}),
        ]
        assert _names(_apply_router_decision(RouterDecision(False, 30), agents)) == ["small"]
        assert _names(_apply_router_decision(RouterDecision(False, 31), agents)) == ["big"]

    def test_all_filtered_falls_back_to_full_list(self) -> None:
        agents = [_agent("a", **{CONF_AGENT_MAX_COMPLEXITY: 10})]
        assert _names(_apply_router_decision(RouterDecision(False, 90), agents)) == ["a"]

    def test_low_confidence_keeps_priority_order(self) -> None:
        agents = [_agent("llm"), _agent("web", AGENT_TYPE_WEB_SEARCH)]
        decision = RouterDecision(False, 20, web_search=True, confidence=ROUTER_CONFIDENCE_LOW)
        assert _names(_apply_router_decision(decision, agents)) == ["llm", "web"]

    @pytest.mark.parametrize("hint", ["timer", "reminder", "todo", "shopping_list"])
    def test_intent_hint_promotes_local_ha(self, hint: str) -> None:
        agents = [_agent("llm"), _agent("ha", AGENT_TYPE_LOCAL_HA)]
        decision = RouterDecision(False, 20, web_search=True, intent_hint=hint)
        assert _names(_apply_router_decision(decision, agents)) == ["ha", "llm"]

    def test_announce_hint_does_not_force_local_ha(self) -> None:
        agents = [_agent("llm"), _agent("ha", AGENT_TYPE_LOCAL_HA)]
        decision = RouterDecision(False, 20, intent_hint="announce")
        assert _names(_apply_router_decision(decision, agents)) == ["llm"]

    def test_general_query_without_general_agents_keeps_web_search(self) -> None:
        agents = [_agent("ha", AGENT_TYPE_LOCAL_HA), _agent("web", AGENT_TYPE_WEB_SEARCH)]
        assert _names(_apply_router_decision(RouterDecision(False, 20), agents)) == ["web"]

    def test_general_query_with_only_local_ha_agents_keeps_them(self) -> None:
        """Regression: this used to return [], leaving the pipeline empty."""
        agents = [_agent("ha", AGENT_TYPE_LOCAL_HA), _agent("ha2", AGENT_TYPE_LOCAL_HA)]
        assert _names(_apply_router_decision(RouterDecision(False, 20), agents)) == ["ha", "ha2"]

    def test_suggested_order_reorders_and_keeps_unlisted(self) -> None:
        agents = [_agent("a"), _agent("b"), _agent("c")]
        decision = RouterDecision(False, 20, suggested_agent_order=("c", "a", "c"))
        assert _names(_apply_router_decision(decision, agents)) == ["c", "a", "b"]

    def test_suggested_order_with_no_known_names_keeps_order(self) -> None:
        agents = [_agent("a"), _agent("b")]
        decision = RouterDecision(False, 20, suggested_agent_order=("ghost", "phantom"))
        assert _names(_apply_router_decision(decision, agents)) == ["a", "b"]

    def test_suggested_order_cannot_readmit_excluded_agent(self) -> None:
        """A router naming a LOCAL_HA agent for a general query must not bring it back."""
        agents = [_agent("ha", AGENT_TYPE_LOCAL_HA), _agent("llm")]
        decision = RouterDecision(False, 20, suggested_agent_order=("ha", "llm"))
        assert _names(_apply_router_decision(decision, agents)) == ["llm"]

    def test_input_list_not_mutated(self) -> None:
        agents = [_agent("web", AGENT_TYPE_WEB_SEARCH), _agent("llm")]
        snapshot = list(agents)
        _apply_router_decision(RouterDecision(False, 20, web_search=True), agents)
        assert agents == snapshot
