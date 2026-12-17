"""Regression tests for response_cache key derivation (found by property tests)."""

from __future__ import annotations

import hashlib

from custom_components.neuralbridge.response_cache import (
    ResponseCache,
    _digest,
    _normalise_cache_key,
    _semantic_key,
)


def test_digest_is_plain_sha256_for_valid_text() -> None:
    assert _digest("hello") == hashlib.sha256(b"hello").hexdigest()


def test_digest_accepts_lone_surrogates() -> None:
    """Regression: '\\ud800' raised UnicodeEncodeError from get() and store()."""
    assert len(_digest("\ud800")) == 64


def test_cache_round_trips_text_with_lone_surrogate() -> None:
    cache = ResponseCache()
    for normalise in (False, True):
        cache.store("hi \ud800", "answer", "agent", normalise=normalise)
        assert cache.get("HI \ud800", normalise=normalise) == "answer"


def test_semantic_key_differs_from_exact_key_of_same_text() -> None:
    assert _semantic_key("the weather") != _digest("the weather")


def test_exact_lookup_does_not_hit_semantic_entry() -> None:
    """Regression: an exact get() for the normalised form returned the semantic entry."""
    cache = ResponseCache()
    cache.store("What's the weather now?", "sunny", "agent", normalise=True)
    assert _normalise_cache_key("What's the weather now?") == "the weather"
    assert cache.get("the weather") is None
    assert cache.get("how is the weather today", normalise=True) == "sunny"


def test_exact_lookup_of_empty_text_does_not_hit_semantic_filler_entry() -> None:
    cache = ResponseCache()
    cache.store("please", "semantic", "agent", normalise=True)
    assert cache.get("") is None
