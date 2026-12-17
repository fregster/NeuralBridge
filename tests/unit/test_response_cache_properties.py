"""Property-based tests (Hypothesis) for response_cache key derivation.

Cache keys are derived from raw user text. Keying must never raise, must treat case
and surrounding whitespace as insignificant (exact mode) or collapse paraphrase noise
(semantic mode), and the two key spaces must not leak into each other.
"""

from __future__ import annotations

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from custom_components.neuralbridge.response_cache import (
    _MAX_KEY_CHARS,
    ResponseCache,
    _normalise_cache_key,
    _normalise_number_words,
)

pytestmark = pytest.mark.hypothesis

_LONE_SURROGATE = "\ud800"

_query_words = st.sampled_from(
    [
        "what's",
        "the",
        "weather",
        "please",
        "today",
        "twenty",
        "two",
        "lights",
        "running",
        "turned",
        "can",
        "you",
        "now",
        "?",
        "!",
        "Kitchen",
        "TEMPERATURE",
        "ninety",
        "nine",
    ]
)
_queries = st.lists(_query_words, max_size=10).map(" ".join) | st.text(max_size=200)
_ws = st.text(alphabet=" \t\n\r\x0b\x0c", max_size=5)


@given(st.text(max_size=_MAX_KEY_CHARS + 50))
@example(_LONE_SURROGATE)
def test_normalise_never_raises_and_is_clean(text: str) -> None:
    norm = _normalise_cache_key(text)
    assert norm == norm.strip()
    assert "  " not in norm
    assert norm == norm.lower() or norm.lower() != norm.upper().lower()


@given(_queries)
@example("ß")
def test_normalise_is_case_insensitive(text: str) -> None:
    """Case folding is str.lower(): text and its lower-case form always share a key.

    Upper-casing is only compared where it round-trips ("ß".upper() is "SS").
    """
    assert _normalise_cache_key(text) == _normalise_cache_key(text.lower())
    if text.upper().lower() == text.lower():
        assert _normalise_cache_key(text.upper()) == _normalise_cache_key(text.lower())


@given(_queries, _ws, _ws)
def test_normalise_ignores_surrounding_and_repeated_whitespace(
    text: str, before: str, after: str
) -> None:
    padded = before + "  ".join(text.split(" ")) + after
    assert _normalise_cache_key(padded) == _normalise_cache_key(text)


@given(st.text(min_size=_MAX_KEY_CHARS + 1, max_size=_MAX_KEY_CHARS + 100))
def test_normalise_only_reads_the_key_prefix(text: str) -> None:
    assert _normalise_cache_key(text) == _normalise_cache_key(text[:_MAX_KEY_CHARS])


@given(st.lists(st.sampled_from(["one", "twenty", "nine", "ninety", "zero", "x"]), max_size=8))
def test_number_words_never_lengthen_the_list(words: list[str]) -> None:
    result = _normalise_number_words(words)
    assert len(result) <= len(words)
    assert all(w == "x" or w.isdigit() for w in result)


@given(st.text(max_size=300), _ws, _ws, st.booleans())
@example(_LONE_SURROGATE, "", "", False)
@example(_LONE_SURROGATE, "", "", True)
def test_cache_lookup_never_raises_and_hits_case_whitespace_variants(
    text: str, before: str, after: str, normalise: bool
) -> None:
    cache = ResponseCache()
    cache.store(text, "answer", "agent", normalise=normalise)
    variant = before + text.upper() + after
    if text.upper().lower() == text.lower():
        assert cache.get(variant, normalise=normalise) == "answer"
    else:  # Unicode case folding is not round-trip safe (e.g. "ß" -> "SS"); just never raise.
        cache.get(variant, normalise=normalise)


@given(_queries, st.text(max_size=50))
@example("What's the weather now?", "")
@example("please", "")
def test_semantic_entries_never_answer_exact_lookups_for_other_text(
    stored: str, other: str
) -> None:
    """An exact lookup only hits an entry stored for the same text (case/space-folded)."""
    cache = ResponseCache()
    cache.store(stored, "semantic answer", "agent", normalise=True)
    for probe in (other, _normalise_cache_key(stored)):
        if probe.lower().strip() != stored.lower().strip():
            assert cache.get(probe) is None


@given(_queries, st.text(max_size=50))
@example("", "please")
def test_exact_entries_never_answer_semantic_lookups_for_other_text(
    stored: str, other: str
) -> None:
    cache = ResponseCache()
    cache.store(stored, "exact answer", "agent")
    assert cache.get(other, normalise=True) is None
