"""Property-based tests (Hypothesis) for the router text helpers in router_utils.

Each helper takes raw user or agent text: none may raise, and each result must stay
within its documented shape whatever the input.
"""

from __future__ import annotations

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from custom_components.neuralbridge.const import CANNOT_ANSWER_SENTINEL, MAX_COMPOUND_FRAGMENTS
from custom_components.neuralbridge.router_utils import (
    _REFUSAL_MAX_LEN,
    _deterministic_classify,
    _extract_announce_text,
    _is_unhelpful_response,
    _split_compound_input,
)

pytestmark = pytest.mark.hypothesis

_words = st.sampled_from(
    [
        "and",
        "then",
        "also",
        "after",
        "that",
        "announce",
        "broadcast",
        "tell",
        "everyone",
        "lights",
        "on",
        "news",
        "weather",
        "in",
        " ",
        "  ",
        "\t",
        "\n",
        ":",
    ]
)
_command_like = st.lists(_words, max_size=12).map(" ".join) | st.text()


@given(_command_like)
@example("lights on and and and blinds down")
@example(" and ")
def test_split_compound_input_shape(text: str) -> None:
    fragments = _split_compound_input(text)
    assert 1 <= len(fragments) <= MAX_COMPOUND_FRAGMENTS
    if len(fragments) == 1:
        assert fragments == [text.strip()]
    else:
        for fragment in fragments:
            assert fragment
            assert fragment == fragment.strip()
            assert fragment in text


@given(_command_like, st.none() | st.sampled_from(["announce", "timer", ""]))
@example("broadcast", "announce")
@example("announce:", "announce")
def test_extract_announce_text_shape(text: str, hint: str | None) -> None:
    result = _extract_announce_text(text, hint)
    if result is not None:
        assert result
        assert result == result.strip()
        assert result in text
        if hint != "announce":
            assert len(result) < len(text.strip())


@given(st.text())
@example(CANNOT_ANSWER_SENTINEL.lower() + "...")
def test_is_unhelpful_response_is_total(text: str) -> None:
    assert isinstance(_is_unhelpful_response(text), bool)


@given(st.text(min_size=_REFUSAL_MAX_LEN + 1, max_size=_REFUSAL_MAX_LEN + 200))
def test_long_responses_only_match_the_sentinel(text: str) -> None:
    assert _is_unhelpful_response(text) is False or text.strip().rstrip(".").upper() == (
        CANNOT_ANSWER_SENTINEL
    )


@given(_command_like)
def test_deterministic_classify_only_returns_web_search(text: str) -> None:
    decision = _deterministic_classify(text)
    if decision is not None:
        assert decision.web_search is True
        assert decision.local_ha is False
