"""Unit tests for languages_loader lookups: code validation and the default-language path."""

from __future__ import annotations

from unittest.mock import patch

import pytest

import custom_components.neuralbridge.languages_loader as ll
from custom_components.neuralbridge.languages_loader import (
    _load_language_file,
    get_language_data,
    get_string,
)


@pytest.mark.parametrize(
    "code",
    [
        "",
        ".",
        "..",
        "../prompts/router_classification",
        "../../../../../../etc/hosts",
        "/etc/passwd",
        "en_gb/../de",
        "en gb",
        "x" * 33,
        "fr\x00",
    ],
)
def test_invalid_language_code_never_touches_the_filesystem(code: str) -> None:
    """Regression: a code like '../../etc/hosts' resolved to a file outside languages/."""
    with patch.object(ll, "_LANGUAGES_DIR") as languages_dir:
        assert _load_language_file(code) == {}
    languages_dir.__truediv__.assert_not_called()


@pytest.mark.parametrize("code", ["../../../../../../etc/hosts", "/etc/passwd", "EN_GB/../DE"])
def test_invalid_language_code_falls_back_to_en_gb(code: str) -> None:
    with patch.dict(ll._cache, clear=True):
        assert get_language_data(code) == get_language_data("en_gb")


@pytest.mark.parametrize("code", ["en_gb", "de", "en_us", "es", "fr", "zz-yy_1"])
def test_valid_codes_pass_validation(code: str) -> None:
    assert ll._LANGUAGE_CODE_RE.fullmatch(code)


def test_default_language_missing_key_returns_default() -> None:
    """en_gb has no second language to fall back to, so the default is returned directly."""
    assert get_string("en_gb", "no", "such", "key", default="dflt") == "dflt"
    assert get_string("EN_GB", "no_such_key") == ""


def test_other_language_missing_everywhere_returns_default() -> None:
    assert get_string("de", "no", "such", "key", default="dflt") == "dflt"


def test_key_path_through_a_string_returns_default() -> None:
    """Descending past a string leaf is a miss, not an error."""
    with patch.dict(ll._cache, {"xx": {"a": "leaf"}, "en_gb": {"a": "leaf"}}):
        assert get_string("xx", "a", "deeper", default="dflt") == "dflt"
