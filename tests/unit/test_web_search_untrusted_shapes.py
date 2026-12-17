"""Web search parsing and formatting with odd but valid provider payloads."""

from __future__ import annotations

from custom_components.neuralbridge.providers import SearchResult
from custom_components.neuralbridge.providers.brave_answers import _parse_brave_answers_response
from custom_components.neuralbridge.web_search_client import _format_results


def test_non_object_choice_falls_back_to_native_answer() -> None:
    """A choices list of strings is not the OpenAI shape; the Brave answer block is used."""
    data = {"choices": ["not an object"], "answer": {"text": "  Native answer  "}}
    assert _parse_brave_answers_response(data) == [
        SearchResult(title="", url="", snippet="Native answer")
    ]


def test_non_object_choice_without_native_answer_yields_nothing() -> None:
    assert _parse_brave_answers_response({"choices": [42]}) == []


def test_result_with_neither_title_nor_snippet_is_skipped_but_numbering_kept() -> None:
    """An empty result adds no line; the numbers still match the provider's order."""
    results = [
        SearchResult(title="First", url="https://a.example", snippet="one"),
        SearchResult(title="", url="https://b.example", snippet=""),
        SearchResult(title="Third", url="https://c.example", snippet="three"),
    ]
    lines = _format_results(results, max_snippet_len=50).split("\n")
    assert lines == ["Here is what I found:", "1. First: one", "3. Third: three"]
