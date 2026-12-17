"""Sanity tests for the const package: exports, Final annotations and value consistency.

Constants are spread over domain modules and re-exported from ``const/__init__.py``;
these tests catch a constant that is defined but not exported (or the reverse), a
missing ``Final``, and values that disagree with each other.
"""

from __future__ import annotations

import importlib
import inspect
from typing import TYPE_CHECKING, Any

import pytest

from custom_components.neuralbridge import const

if TYPE_CHECKING:
    from types import ModuleType

_DOMAIN_MODULES = [
    "agent",
    "benchmark",
    "core",
    "features",
    "guard_rail",
    "preference",
    "router",
    "web_search",
]


def _module(name: str) -> ModuleType:
    return importlib.import_module(f"custom_components.neuralbridge.const.{name}")


def _own_constants(module: ModuleType) -> dict[str, str]:
    """Names annotated in *module* itself (not imported), mapped to their annotation."""
    return {
        name: str(annotation)
        for name, annotation in inspect.get_annotations(module).items()
        if name.isupper()
    }


def _exported(prefix: str) -> dict[str, Any]:
    return {n: getattr(const, n) for n in const.__all__ if n.startswith(prefix)}


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------


def test_all_is_sorted_unique_and_resolvable() -> None:
    assert const.__all__ == sorted(set(const.__all__))
    missing = [name for name in const.__all__ if not hasattr(const, name)]
    assert missing == []


def test_package_defines_no_constants_of_its_own() -> None:
    """AGENTS.md: never add constants to const/__init__.py."""
    assert _own_constants(const) == {}


@pytest.mark.parametrize("module_name", _DOMAIN_MODULES)
def test_domain_constants_are_final(module_name: str) -> None:
    constants = _own_constants(_module(module_name))
    assert constants, f"const.{module_name} defines no annotated constants"
    not_final = [name for name, annotation in constants.items() if "Final" not in annotation]
    assert not_final == []


@pytest.mark.parametrize("module_name", _DOMAIN_MODULES)
def test_domain_constants_are_re_exported_identically(module_name: str) -> None:
    module = _module(module_name)
    for name in _own_constants(module):
        assert name in const.__all__, f"{module_name}.{name} is not in const.__all__"
        assert getattr(const, name) is getattr(module, name)


def test_every_export_comes_from_exactly_one_domain_module() -> None:
    owners: dict[str, list[str]] = {}
    for module_name in _DOMAIN_MODULES:
        for name in _own_constants(_module(module_name)):
            owners.setdefault(name, []).append(module_name)
    assert {n: m for n, m in owners.items() if len(m) > 1} == {}
    assert set(const.__all__) == set(owners)


def test_no_public_unannotated_constants_in_domain_modules() -> None:
    """An UPPER_CASE name assigned without annotation escapes the Final rule."""
    for module_name in _DOMAIN_MODULES:
        module = _module(module_name)
        own = _own_constants(module)
        for name, value in vars(module).items():
            if not name.isupper() or name.startswith("_") or name in own:
                continue
            # Only re-imports from another const module are allowed here.
            assert any(
                getattr(_module(other), name, object()) is value
                for other in _DOMAIN_MODULES
                if other != module_name
            ), f"const.{module_name}.{name} has no Final annotation"


# ---------------------------------------------------------------------------
# Value types and consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefix", ["CONF_", "DATA_", "EVENT_", "SERVICE_", "SIGNAL_"])
def test_keys_are_non_empty_strings(prefix: str) -> None:
    for name, value in _exported(prefix).items():
        if name == "CONF_STRATEGY_MAP":
            continue
        assert isinstance(value, str), name
        assert value.strip() == value != "", name


def test_config_keys_are_unique() -> None:
    """Two CONF_ names with one value would silently share a config entry key."""
    values = [v for n, v in _exported("CONF_").items() if isinstance(v, str)]
    duplicates = sorted({v for v in values if values.count(v) > 1})
    assert duplicates == []


def test_events_and_signals_are_namespaced_by_domain() -> None:
    for name, value in {**_exported("EVENT_"), **_exported("SIGNAL_")}.items():
        assert value.startswith(f"{const.DOMAIN}_"), name


def test_agent_types_are_distinct() -> None:
    types = list(_exported("AGENT_TYPE_").values())
    assert len(types) == len(set(types)) == 4


@pytest.mark.parametrize(
    "name", [n for n in const.__all__ if n.startswith("VALID_")] + ["PREFERENCE_CONFIRM_WORDS"]
)
def test_valid_sets_are_non_empty_frozensets_of_strings(name: str) -> None:
    value = getattr(const, name)
    assert isinstance(value, frozenset)
    assert value
    assert all(isinstance(item, str) and item for item in value)


@pytest.mark.parametrize(
    ("prefix", "valid_set"),
    [
        ("ROUTER_CONFIDENCE_", const.VALID_ROUTER_CONFIDENCE_VALUES),
        ("ROUTING_STRATEGY_", const.VALID_ROUTING_STRATEGIES),
        ("ROUTER_FAILOVER_", const.VALID_ROUTER_FAILOVER_MODES),
        ("SEARCH_PROVIDER_", frozenset(const.SEARCH_PROVIDERS)),
    ],
)
def test_named_values_are_members_of_their_valid_set(
    prefix: str, valid_set: frozenset[str]
) -> None:
    named = {v for n, v in _exported(prefix).items() if n != "SEARCH_PROVIDERS"}
    assert named == set(valid_set)


def test_strategy_map_covers_known_dimensions() -> None:
    assert set(const.CONF_STRATEGY_MAP) <= const.VALID_ROUTER_DIMENSIONS
    assert len(set(const.CONF_STRATEGY_MAP.values())) == len(const.CONF_STRATEGY_MAP)


def test_priorities_are_ordered() -> None:
    assert (
        const.PRIORITY_MIN
        <= const.PRIORITY_ROUTER
        < const.PRIORITY_MIN_PROCESSING
        <= const.PRIORITY_MAX
    )


def test_default_complexity_range_is_valid() -> None:
    assert 1 <= const.DEFAULT_AGENT_MIN_COMPLEXITY <= const.DEFAULT_AGENT_MAX_COMPLEXITY <= 100


def test_cannot_answer_instruction_names_the_sentinel() -> None:
    assert const.CANNOT_ANSWER_SENTINEL in const.CANNOT_ANSWER_INSTRUCTION


def test_preference_confirm_and_reject_words_do_not_overlap() -> None:
    assert not const.PREFERENCE_CONFIRM_WORDS & const.PREFERENCE_REJECT_WORDS


def test_suggested_order_cap_and_compound_limit_are_positive() -> None:
    assert const.SUGGESTED_ORDER_NAME_MAX_LEN > 0
    assert const.MAX_COMPOUND_FRAGMENTS >= 2


def test_search_providers_is_immutable_and_ordered() -> None:
    """A Final module constant must not be mutable; order drives the provider dropdown."""
    assert isinstance(const.SEARCH_PROVIDERS, tuple)
    assert const.SEARCH_PROVIDERS == (
        const.SEARCH_PROVIDER_BRAVE,
        const.SEARCH_PROVIDER_BRAVE_ANSWERS,
        const.SEARCH_PROVIDER_BRAVE_COMBINED,
    )
