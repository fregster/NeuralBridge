"""Unit and property tests for prompt_builder: prompt construction for LLM agents.

PromptBuilder is exercised directly with light fakes for its HA collaborators (config,
registries, entity-context cache, preference memory), so each branch is reachable
without a full NeuralBridgeAgent.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context
from hypothesis import given
from hypothesis import strategies as st

from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    AGENT_TYPE_LOCAL_HA,
    AGENT_TYPE_OLLAMA,
    AGENT_TYPE_WEB_SEARCH,
    CANNOT_ANSWER_INSTRUCTION,
    CONF_AGENT_ASSIST_MODE,
    CONF_AGENT_TYPE,
    CONF_DEFAULT_PROMPT,
    CONF_FORCE_RESPONSE_LANGUAGE,
    CONF_LANGUAGE,
    CONF_RESPONSE_VERBOSITY,
    CONF_SYSTEM_PROMPT,
    VERBOSITY_BRIEF,
    VERBOSITY_INSTRUCTION_BRIEF,
    VERBOSITY_INSTRUCTION_VERBOSE,
    VERBOSITY_NORMAL,
    VERBOSITY_VERBOSE,
)
from custom_components.neuralbridge.preference_memory import PREF_CATEGORY_FORMAT
from custom_components.neuralbridge.prompt_builder import (
    PromptBuilder,
    get_language_name,
    truncate_to_first_sentence,
)
from custom_components.neuralbridge.router_decision import RouterDecision

_MODULE = "custom_components.neuralbridge.prompt_builder"
_SENSORS = "[Sensors]\nsensor.t: 20"


def _hass(location: str | None = "Home", tz: str | None = "Europe/London", unit: Any = None) -> Any:
    units = SimpleNamespace(temperature_unit=SimpleNamespace(value="°C") if unit is None else unit)
    return SimpleNamespace(
        config=SimpleNamespace(location_name=location, time_zone=tz, units=units)
    )


def _builder(
    config: dict[str, Any] | None = None,
    prefs: list[Any] | None = None,
    hass: Any = None,
    sensors: str = _SENSORS,
) -> PromptBuilder:
    cache = MagicMock()
    cache.get_sensor_values.return_value = sensors
    cache.get_sensor_values_for.return_value = "[Targeted]"
    memory = None
    if prefs is not None:
        memory = MagicMock()
        memory.all_confirmed.return_value = prefs
    return PromptBuilder(hass or _hass(), lambda: dict(config or {}), cache, memory)


def _pref(key: str, value: str, category: str = "source") -> Any:
    return SimpleNamespace(key=key, value=value, category=category)


def _input(text: str = "hello", language: str = "en", device_id: str | None = None) -> Any:
    return ConversationInput(
        text=text,
        context=Context(),
        conversation_id=None,
        device_id=device_id,
        satellite_id=None,
        language=language,
        agent_id="conversation.neuralbridge",
    )


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "name"),
    [("fr", "French"), ("fr-FR", "French"), ("en_GB", "English"), ("ZH-hans-CN", "Chinese")],
)
def test_get_language_name_known(code: str, name: str) -> None:
    assert get_language_name(code) == name


@pytest.mark.parametrize("code", ["", "xx", "xx-YY", "-", "_"])
def test_get_language_name_unknown_returns_input(code: str) -> None:
    assert get_language_name(code) == code


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two.", "One."),
        ("Really? Yes.", "Really?"),
        ("Wow! Ok", "Wow!"),
        ("No boundary here", "No boundary here"),
        ("Version 2.5 is out", "Version 2.5 is out"),
        ("Ends with dot.", "Ends with dot."),
        ("", ""),
    ],
)
def test_truncate_to_first_sentence(text: str, expected: str) -> None:
    assert truncate_to_first_sentence(text) == expected


@pytest.mark.hypothesis
@given(st.text())
def test_truncate_returns_a_prefix(text: str) -> None:
    result = truncate_to_first_sentence(text)
    assert text.startswith(result)
    assert result == text or result[-1] in ".?!"


# ---------------------------------------------------------------------------
# get_device_area
# ---------------------------------------------------------------------------


class TestGetDeviceArea:
    def _lookup(self, device: Any, area: Any) -> str | None:
        dev_reg = MagicMock()
        dev_reg.async_get.return_value = device
        area_reg = MagicMock()
        area_reg.async_get_area.return_value = area
        with (
            patch(f"{_MODULE}.dr.async_get", return_value=dev_reg),
            patch(f"{_MODULE}.ar.async_get", return_value=area_reg),
        ):
            return _builder().get_device_area("dev1")

    @pytest.mark.parametrize("device_id", [None, ""])
    def test_no_device_id(self, device_id: str | None) -> None:
        assert _builder().get_device_area(device_id) is None

    def test_unknown_device(self) -> None:
        assert self._lookup(None, None) is None

    def test_device_without_area(self) -> None:
        assert self._lookup(SimpleNamespace(area_id=None), None) is None

    def test_area_deleted(self) -> None:
        assert self._lookup(SimpleNamespace(area_id="kitchen"), None) is None

    def test_area_name(self) -> None:
        assert (
            self._lookup(SimpleNamespace(area_id="k"), SimpleNamespace(name="Kitchen")) == "Kitchen"
        )


# ---------------------------------------------------------------------------
# build_pref_hint
# ---------------------------------------------------------------------------


class TestBuildPrefHint:
    def test_no_memory_or_no_preferences(self) -> None:
        assert _builder().build_pref_hint("q") is None
        assert _builder(prefs=[]).build_pref_hint("q") is None

    def test_processing_agents_get_every_preference(self) -> None:
        prefs = [_pref("news_source", "BBC"), _pref("time_format", "24h", PREF_CATEGORY_FORMAT)]
        assert _builder(prefs=prefs).build_pref_hint("q") == (
            "[User preferences (apply these):\n- news_source: BBC\n- time_format: 24h]"
        )

    def test_router_gets_routing_preferences_only(self) -> None:
        prefs = [_pref("news_source", "BBC"), _pref("time_format", "24h", PREF_CATEGORY_FORMAT)]
        assert _builder(prefs=prefs).build_pref_hint("q", for_router=True) == (
            "[User context hints:\n- news_source: BBC]"
        )

    def test_router_with_only_format_preferences(self) -> None:
        prefs = [_pref("time_format", "24h", PREF_CATEGORY_FORMAT)]
        assert _builder(prefs=prefs).build_pref_hint("q", for_router=True) is None


# ---------------------------------------------------------------------------
# render_ha_context
# ---------------------------------------------------------------------------


class TestRenderHaContext:
    def test_all_tokens(self) -> None:
        prompt = "{ha_location_name}|{ha_timezone}|{ha_unit_temperature}|{ha_sensor_states}"
        assert _builder().render_ha_context(prompt) == f"Home|Europe/London|°C|{_SENSORS}"

    def test_missing_config_values_render_empty(self) -> None:
        hass = _hass(location=None, tz=None, unit=SimpleNamespace())
        prompt = "[{ha_location_name}][{ha_timezone}][{ha_unit_temperature}]"
        assert _builder(hass=hass).render_ha_context(prompt) == "[][][]"

    def test_sensor_values_only_read_when_requested(self) -> None:
        builder = _builder()
        assert builder.render_ha_context("{ha_timezone} {unknown}") == "Europe/London {unknown}"
        builder._entity_context_cache.get_sensor_values.assert_not_called()

    def test_substituted_values_are_not_expanded_again(self) -> None:
        """Regression: a location named '{ha_sensor_states}' pulled sensor data into prompts."""
        hass = _hass(location="{ha_sensor_states} {ha_timezone}")
        builder = _builder(hass=hass)
        assert builder.render_ha_context("At {ha_location_name}") == (
            "At {ha_sensor_states} {ha_timezone}"
        )
        builder._entity_context_cache.get_sensor_values.assert_not_called()

    @pytest.mark.hypothesis
    @given(
        st.lists(
            st.sampled_from(["{ha_location_name}", "{ha_timezone}", "{ha_unit_temperature}"])
            | st.text(alphabet="ab_ {", max_size=6),
            max_size=8,
        ),
        st.text(max_size=20) | st.just("{ha_sensor_states}{ha_timezone}"),
    )
    def test_each_token_replaced_by_its_value_exactly_once(
        self, parts: list[str], location: str
    ) -> None:
        """Literal parts contain no "}", so tokens only come from the sampled parts."""
        values = {
            "{ha_location_name}": location,
            "{ha_timezone}": "Europe/London",
            "{ha_unit_temperature}": "°C",
        }
        expected = "".join(values.get(p, p) for p in parts)
        builder = _builder(hass=_hass(location=location))
        assert builder.render_ha_context("".join(parts)) == expected
        builder._entity_context_cache.get_sensor_values.assert_not_called()


# ---------------------------------------------------------------------------
# build_system_prompt
# ---------------------------------------------------------------------------


class TestBuildSystemPrompt:
    def test_agent_prompt_wins_and_sentinel_is_last(self) -> None:
        prompt, full = _builder().build_system_prompt({CONF_SYSTEM_PROMPT: "Be nice."}, _input())
        assert prompt == f"Be nice.\n{CANNOT_ANSWER_INSTRUCTION}"
        assert full is False

    def test_falls_back_to_default_prompt(self) -> None:
        builder = _builder({CONF_DEFAULT_PROMPT: "Default {ha_location_name}."})
        prompt, _ = builder.build_system_prompt({CONF_SYSTEM_PROMPT: ""}, _input())
        assert prompt.startswith("Default Home.")

    def test_both_prompts_empty_leaves_only_sentinel(self) -> None:
        builder = _builder({CONF_DEFAULT_PROMPT: ""})
        prompt, _ = builder.build_system_prompt({CONF_SYSTEM_PROMPT: None}, _input())
        assert prompt == CANNOT_ANSWER_INSTRUCTION

    def test_full_sensor_injection_flag(self) -> None:
        prompt, full = _builder().build_system_prompt(
            {CONF_SYSTEM_PROMPT: "S: {ha_sensor_states}"}, _input()
        )
        assert full is True
        assert _SENSORS in prompt

    @pytest.mark.parametrize(
        ("force", "conf_lang", "input_lang", "expected"),
        [
            (True, "en_gb", "fr-FR", "Respond in French."),
            (True, "en_gb", "en-US", None),
            (True, "de", "DE_at", None),
            (False, "en_gb", "fr", None),
            (True, "en_gb", "", None),
            (True, "en_gb", "xx", "Respond in xx."),
        ],
    )
    def test_language_passthrough(
        self, force: bool, conf_lang: str, input_lang: str, expected: str | None
    ) -> None:
        builder = _builder({CONF_FORCE_RESPONSE_LANGUAGE: force, CONF_LANGUAGE: conf_lang})
        prompt, _ = builder.build_system_prompt(
            {CONF_SYSTEM_PROMPT: "P"}, _input(language=input_lang)
        )
        if expected is None:
            assert "Respond in" not in prompt
        else:
            assert prompt == f"P\n{expected}\n{CANNOT_ANSWER_INSTRUCTION}"

    @pytest.mark.parametrize(
        ("verbosity", "instruction"),
        [
            (VERBOSITY_BRIEF, VERBOSITY_INSTRUCTION_BRIEF),
            (VERBOSITY_VERBOSE, VERBOSITY_INSTRUCTION_VERBOSE),
            (VERBOSITY_NORMAL, None),
        ],
    )
    def test_verbosity_instruction(self, verbosity: str, instruction: str | None) -> None:
        builder = _builder({CONF_RESPONSE_VERBOSITY: verbosity})
        prompt, _ = builder.build_system_prompt({CONF_SYSTEM_PROMPT: "P"}, _input())
        middle = [] if instruction is None else [instruction]
        assert prompt.split("\n") == ["P", *middle, CANNOT_ANSWER_INSTRUCTION]


# ---------------------------------------------------------------------------
# build_user_text
# ---------------------------------------------------------------------------


class TestBuildUserText:
    @pytest.mark.parametrize(
        ("verbosity", "prefix"),
        [(VERBOSITY_BRIEF, "[Brief response] "), (VERBOSITY_VERBOSE, "[Verbose response] ")],
    )
    def test_verbosity_prefix_for_integrated_agents(self, verbosity: str, prefix: str) -> None:
        builder = _builder({CONF_RESPONSE_VERBOSITY: verbosity}, sensors="")
        agent = {CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED}
        assert (
            builder.build_user_text(agent, _input("hi"), verbosity_as_prefix=True) == prefix + "hi"
        )
        assert builder.build_user_text(agent, _input("hi")) == "hi"

    def test_no_prefix_for_normal_verbosity_or_other_types(self) -> None:
        builder = _builder({CONF_RESPONSE_VERBOSITY: VERBOSITY_NORMAL}, sensors="")
        integrated = {CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED}
        assert builder.build_user_text(integrated, _input("hi"), verbosity_as_prefix=True) == "hi"
        brief = _builder({CONF_RESPONSE_VERBOSITY: VERBOSITY_BRIEF}, sensors="")
        ollama = {CONF_AGENT_TYPE: AGENT_TYPE_OLLAMA}
        assert brief.build_user_text(ollama, _input("hi"), verbosity_as_prefix=True) == "hi"

    def test_preferences_then_area_then_sensors(self) -> None:
        builder = _builder(prefs=[_pref("news_source", "BBC")])
        with patch.object(builder, "get_device_area", return_value="Kitchen"):
            text = builder.build_user_text(
                {CONF_AGENT_TYPE: AGENT_TYPE_OLLAMA}, _input("hi", device_id="d"), include_area=True
            )
        assert text == (
            "[Area: Kitchen] [User preferences (apply these):\n- news_source: BBC]\n\nhi"
            f"\n\n{_SENSORS}"
        )

    def test_area_skipped_when_unknown(self) -> None:
        builder = _builder(sensors="")
        with patch.object(builder, "get_device_area", return_value=None):
            text = builder.build_user_text(
                {CONF_AGENT_TYPE: AGENT_TYPE_OLLAMA}, _input("hi"), include_area=True
            )
        assert text == "hi"

    @pytest.mark.parametrize(
        ("agent", "injected"),
        [
            ({CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED}, True),
            ({CONF_AGENT_TYPE: AGENT_TYPE_OLLAMA}, True),
            ({CONF_AGENT_TYPE: AGENT_TYPE_LOCAL_HA, CONF_AGENT_ASSIST_MODE: False}, True),
            ({CONF_AGENT_TYPE: AGENT_TYPE_LOCAL_HA, CONF_AGENT_ASSIST_MODE: True}, False),
            ({CONF_AGENT_TYPE: AGENT_TYPE_WEB_SEARCH}, False),
            ({}, False),
        ],
    )
    def test_sensor_injection_by_agent_type(self, agent: dict[str, Any], injected: bool) -> None:
        text = _builder().build_user_text(agent, _input("hi"))
        assert text == (f"hi\n\n{_SENSORS}" if injected else "hi")

    def test_router_relevant_sensors_use_targeted_block(self) -> None:
        builder = _builder()
        decision = RouterDecision(True, 10, relevant_sensors=("sensor.t",))
        agent = {CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED}
        assert builder.build_user_text(agent, _input("hi"), decision) == "hi\n\n[Targeted]"
        builder._entity_context_cache.get_sensor_values_for.assert_called_once_with(
            builder._hass, ("sensor.t",)
        )

    def test_decision_without_sensors_uses_full_block(self) -> None:
        agent = {CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED}
        text = _builder().build_user_text(agent, _input("hi"), RouterDecision(True, 10))
        assert text == f"hi\n\n{_SENSORS}"

    def test_empty_sensor_block_adds_nothing(self) -> None:
        agent = {CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED}
        assert _builder(sensors="").build_user_text(agent, _input("hi")) == "hi"
