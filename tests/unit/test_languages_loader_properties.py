"""Property-based tests (Hypothesis) for languages_loader lookups.

Language codes come from configuration and key paths from code; neither may make a
lookup raise, a missing key must always degrade to the en_gb value or the default,
and no language code may read a file outside the ``languages/`` directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import custom_components.neuralbridge.languages_loader as ll
from custom_components.neuralbridge.languages_loader import (
    _resolve_keys,
    get_language_data,
    get_string,
)

pytestmark = pytest.mark.hypothesis

_REAL_LANGUAGES = sorted(p.stem for p in ll._LANGUAGES_DIR.glob("*.yaml"))


def _leaf_paths(node: Any, prefix: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], str]]:
    if isinstance(node, dict):
        paths: list[tuple[tuple[str, ...], str]] = []
        for key, value in node.items():
            paths.extend(_leaf_paths(value, (*prefix, str(key))))
        return paths
    return [(prefix, node)] if isinstance(node, str) else []


_EN_GB_PATHS = _leaf_paths(get_language_data("en_gb"))

_yaml_like = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=10),
    lambda children: (
        st.lists(children, max_size=3) | st.dictionaries(st.text(max_size=5), children, max_size=4)
    ),
    max_leaves=12,
)
_key_paths = st.lists(st.text(max_size=12), max_size=5).map(tuple)
_codes = (
    st.text(max_size=20)
    | st.sampled_from(_REAL_LANGUAGES)
    | st.sampled_from(["EN_GB", "De", "../languages/de", "../prompts/x", "/etc/passwd", "."])
)


@given(_yaml_like, _key_paths)
def test_resolve_keys_never_raises(data: Any, keys: tuple[str, ...]) -> None:
    result = _resolve_keys(data if isinstance(data, dict) else {"k": data}, keys)
    assert result is None or isinstance(result, str)


@given(st.sampled_from(_REAL_LANGUAGES), _key_paths, st.text(max_size=10))
def test_missing_keys_return_default_or_en_gb(
    code: str, keys: tuple[str, ...], default: str
) -> None:
    result = get_string(code, *keys, default=default)
    own = _resolve_keys(get_language_data(code), keys)
    fallback = _resolve_keys(get_language_data("en_gb"), keys)
    assert result == (own if own is not None else fallback if fallback is not None else default)


@given(st.sampled_from(_EN_GB_PATHS), _codes)
def test_every_en_gb_string_resolves_in_any_language(
    path_and_value: tuple[tuple[str, ...], str], code: str
) -> None:
    keys, en_value = path_and_value
    with patch.dict(ll._cache):
        result = get_string(code, *keys, default="\x00missing")
    assert result != "\x00missing"
    if code.lower() == "en_gb":
        assert result == en_value


@given(_codes)
@example("../prompts/router_classification")
@example("../../../../../../etc/hosts")
@example("en_gb/../de")
def test_language_codes_never_leave_the_languages_directory(code: str) -> None:
    languages_dir = ll._LANGUAGES_DIR.resolve()
    checked: list[Path] = []
    real_is_file = Path.is_file

    def _recording_is_file(path: Path) -> bool:
        checked.append(path)
        return real_is_file(path)

    with patch.dict(ll._cache, clear=True), patch.object(Path, "is_file", _recording_is_file):
        data = get_language_data(code)
    assert isinstance(data, dict)
    for path in checked:
        assert path.resolve().parent == languages_dir
