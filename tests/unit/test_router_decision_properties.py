"""Property-based tests (Hypothesis) for the router JSON parser and agent reordering.

The router reply is untrusted LLM output: the parser must never raise, must return
``None`` (fallback) or a decision whose every field is within its documented domain,
and a valid decision serialised as the router would send it must parse back equal.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    AGENT_TYPE_LOCAL_HA,
    AGENT_TYPE_OLLAMA,
    AGENT_TYPE_WEB_SEARCH,
    CONF_AGENT_MAX_COMPLEXITY,
    CONF_AGENT_MIN_COMPLEXITY,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    ROUTER_CONFIDENCE_HIGH,
    SUGGESTED_ORDER_NAME_MAX_LEN,
    VALID_INTENT_HINTS,
    VALID_ROUTER_CONFIDENCE_VALUES,
    VALID_ROUTER_DIMENSIONS,
)
from custom_components.neuralbridge.router_decision import (
    RouterDecision,
    _apply_router_decision,
    _parse_router_response,
)

pytestmark = pytest.mark.hypothesis

_KEYS = [
    "local_ha",
    "complexity",
    "web_search",
    "intent_hint",
    "confidence",
    "relevant_sensors",
    "dimension",
    "suggested_agent_order",
]

# Any JSON value, including the non-standard NaN/Infinity that json.loads accepts.
_json_scalars = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-(10**40), max_value=10**40)
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text(max_size=30)
)
_json_values = st.recursive(
    _json_scalars,
    lambda children: (
        st.lists(children, max_size=5) | st.dictionaries(st.text(max_size=10), children, max_size=5)
    ),
    max_leaves=15,
)
# Values a router might plausibly send for one of the known keys.
_plausible = (
    _json_values
    | st.sampled_from(sorted(VALID_INTENT_HINTS | VALID_ROUTER_CONFIDENCE_VALUES))
    | st.sampled_from(sorted(VALID_ROUTER_DIMENSIONS))
    | st.lists(st.text(max_size=SUGGESTED_ORDER_NAME_MAX_LEN + 20), max_size=6)
)
_router_objects = st.dictionaries(
    st.sampled_from(_KEYS) | st.text(max_size=10), _plausible, max_size=len(_KEYS) + 2
)


def _assert_decision_invariants(decision: RouterDecision) -> None:
    """Every field of a parsed decision lies in its documented domain."""
    assert isinstance(decision.local_ha, bool)
    assert isinstance(decision.web_search, bool)
    assert isinstance(decision.complexity, int)
    assert not isinstance(decision.complexity, bool)
    if decision.complexity == 0:
        assert decision == RouterDecision(local_ha=False, complexity=0)
        return
    assert 1 <= decision.complexity <= 100
    assert decision.intent_hint is None or decision.intent_hint in VALID_INTENT_HINTS
    assert decision.confidence in VALID_ROUTER_CONFIDENCE_VALUES
    assert decision.dimension is None or decision.dimension in VALID_ROUTER_DIMENSIONS
    assert all(isinstance(s, str) for s in decision.relevant_sensors)
    names = decision.suggested_agent_order
    assert len(names) == len(set(names))
    for name in names:
        assert name
        assert name == name.strip() or len(name) == SUGGESTED_ORDER_NAME_MAX_LEN
        assert len(name) <= SUGGESTED_ORDER_NAME_MAX_LEN
    assert decision.is_fallback is False


@given(st.text())
@example("```")
@example("{")
@example("}{")
@example('{"complexity": NaN, "local_ha": true}')
@example('{"complexity": 1e999, "local_ha": true}')
@example('{"complexity": 5, "local_ha": true, "intent_hint": []}')
@example('{"complexity": 5, "local_ha": true, "confidence": {}}')
def test_arbitrary_text_never_raises(raw: str) -> None:
    decision = _parse_router_response(raw)
    if decision is not None:
        _assert_decision_invariants(decision)


@given(_router_objects, st.text(max_size=20), st.text(max_size=20), st.booleans())
def test_arbitrary_json_objects_never_raise(
    data: dict[str, Any], prefix: str, suffix: str, fenced: bool
) -> None:
    body = json.dumps(data, allow_nan=True)
    raw = f"```json\n{body}\n```" if fenced else f"{prefix}{body}{suffix}"
    decision = _parse_router_response(raw)
    if decision is not None:
        _assert_decision_invariants(decision)


@given(st.lists(st.sampled_from(["{", "}", "[", "]", '"', ":", ",", "`", "\n", "a", "1"])))
def test_json_fragments_never_raise(parts: list[str]) -> None:
    decision = _parse_router_response("".join(parts))
    if decision is not None:
        _assert_decision_invariants(decision)


@given(st.integers(min_value=1, max_value=1000))
def test_deeply_nested_json_never_raises(depth: int) -> None:
    raw = '{"local_ha": true, "complexity": 5, "x": ' + "[" * depth + "]" * depth + "}"
    decision = _parse_router_response(raw)
    assert decision is not None


_names_strategy = st.text(
    st.characters(codec="utf-8", exclude_categories=("Cs", "Zs", "Cc", "Zl", "Zp")),
    min_size=1,
    max_size=SUGGESTED_ORDER_NAME_MAX_LEN,
)
_valid_decisions = st.builds(
    RouterDecision,
    local_ha=st.booleans(),
    complexity=st.integers(min_value=1, max_value=100),
    web_search=st.booleans(),
    intent_hint=st.none() | st.sampled_from(sorted(VALID_INTENT_HINTS)),
    confidence=st.sampled_from(sorted(VALID_ROUTER_CONFIDENCE_VALUES)),
    relevant_sensors=st.lists(st.text(max_size=40), max_size=5).map(tuple),
    dimension=st.none() | st.sampled_from(sorted(VALID_ROUTER_DIMENSIONS)),
    suggested_agent_order=st.lists(_names_strategy, max_size=5, unique=True).map(tuple),
)


def _to_router_json(decision: RouterDecision) -> str:
    return json.dumps(
        {
            "local_ha": decision.local_ha,
            "complexity": decision.complexity,
            "web_search": decision.web_search,
            "intent_hint": decision.intent_hint,
            "confidence": decision.confidence,
            "relevant_sensors": list(decision.relevant_sensors),
            "dimension": decision.dimension,
            "suggested_agent_order": list(decision.suggested_agent_order),
        },
        ensure_ascii=False,
    )


@given(_valid_decisions, st.sampled_from(["plain", "fenced", "prose"]))
@example(RouterDecision(local_ha=False, complexity=1, relevant_sensors=("\x85",)), "fenced")
def test_valid_decision_round_trips(decision: RouterDecision, wrapping: str) -> None:
    body = _to_router_json(decision)
    raw = {
        "plain": body,
        "fenced": f"```json\n{body}\n```",
        "prose": f"Classification: {body} (done)",
    }[wrapping]
    assert _parse_router_response(raw) == decision


@given(st.dictionaries(st.sampled_from(_KEYS[2:]), _json_values), st.booleans())
def test_optional_fields_never_block_a_valid_core(extra: dict[str, Any], local_ha: bool) -> None:
    """Junk in optional fields degrades to defaults; it never turns into a fallback."""
    data = {**extra, "local_ha": local_ha, "complexity": 42}
    decision = _parse_router_response(json.dumps(data, allow_nan=True))
    assert decision is not None
    assert decision.complexity == 42
    assert decision.local_ha is local_ha
    if "confidence" not in extra:
        assert decision.confidence == ROUTER_CONFIDENCE_HIGH


# ---------------------------------------------------------------------------
# _apply_router_decision
# ---------------------------------------------------------------------------

_agent_types = st.sampled_from(
    [AGENT_TYPE_LOCAL_HA, AGENT_TYPE_INTEGRATED, AGENT_TYPE_OLLAMA, AGENT_TYPE_WEB_SEARCH]
)


@st.composite
def _agent_lists(draw: st.DrawFn) -> list[dict[str, Any]]:
    count = draw(st.integers(min_value=0, max_value=6))
    agents = []
    for index in range(count):
        agent: dict[str, Any] = {
            CONF_AGENT_NAME: f"agent{index}",
            CONF_AGENT_TYPE: draw(_agent_types),
        }
        if draw(st.booleans()):
            low = draw(st.integers(min_value=1, max_value=100))
            agent[CONF_AGENT_MIN_COMPLEXITY] = low
            agent[CONF_AGENT_MAX_COMPLEXITY] = draw(st.integers(min_value=low, max_value=100))
        agents.append(agent)
    return agents


_routing_decisions = st.builds(
    RouterDecision,
    local_ha=st.booleans(),
    complexity=st.integers(min_value=-1, max_value=100),
    web_search=st.booleans(),
    intent_hint=st.none() | st.sampled_from(sorted(VALID_INTENT_HINTS)),
    confidence=st.sampled_from(sorted(VALID_ROUTER_CONFIDENCE_VALUES)),
    suggested_agent_order=st.lists(
        st.sampled_from([f"agent{i}" for i in range(8)]), max_size=8
    ).map(tuple),
)


@given(_routing_decisions, _agent_lists())
def test_apply_never_invents_or_duplicates_agents(
    decision: RouterDecision, agents: list[dict[str, Any]]
) -> None:
    assume(decision.complexity != 0)
    result = _apply_router_decision(decision, agents)
    ids = [id(a) for a in result]
    assert len(ids) == len(set(ids))
    assert set(ids) <= {id(a) for a in agents}


@given(_routing_decisions, _agent_lists())
@example(
    RouterDecision(local_ha=False, complexity=20),
    [{CONF_AGENT_NAME: "agent0", CONF_AGENT_TYPE: AGENT_TYPE_LOCAL_HA}],
)
def test_apply_never_empties_a_non_empty_pipeline(
    decision: RouterDecision, agents: list[dict[str, Any]]
) -> None:
    """The documented safety net: routing must never leave the pipeline empty."""
    assume(decision.complexity != 0)
    assume(agents)
    assert _apply_router_decision(decision, agents)
