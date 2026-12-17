"""Tests for probes/integration_probes: the smart-home intent probe definitions."""

from __future__ import annotations

import pytest

from custom_components.neuralbridge.benchmark_models import _evaluate_probe
from custom_components.neuralbridge.probes import BENCHMARK_PROBES, BenchmarkProbe
from custom_components.neuralbridge.probes.integration_probes import INTEGRATION_PROBES
from custom_components.neuralbridge.probes.ollama_probes import OLLAMA_PROBES

# The Home Assistant domain each probe's command belongs to.
_DOMAIN_FOR_PROBE = {
    "smart_home_intent": "light",
    "smart_home_lock": "lock",
    "smart_home_climate": "climate",
    "smart_home_cover": "cover",
    "smart_home_media": "media_player",
}
_ALL_DOMAINS = set(_DOMAIN_FOR_PROBE.values())


def test_five_smart_home_probes() -> None:
    assert [p.name for p in INTEGRATION_PROBES] == list(_DOMAIN_FOR_PROBE)
    assert all(p.dimension == "smart_home_intent" for p in INTEGRATION_PROBES)


@pytest.mark.parametrize("probe", INTEGRATION_PROBES, ids=lambda p: p.name)
def test_correct_domain_passes(probe: BenchmarkProbe) -> None:
    domain = _DOMAIN_FOR_PROBE[probe.name]
    assert _evaluate_probe(probe, domain) is True
    assert _evaluate_probe(probe, domain.upper() + ".") is True


@pytest.mark.parametrize("probe", INTEGRATION_PROBES, ids=lambda p: p.name)
def test_every_other_domain_fails(probe: BenchmarkProbe) -> None:
    """Each probe must discriminate: no other probe's correct domain passes it."""
    for other in _ALL_DOMAINS - {_DOMAIN_FOR_PROBE[probe.name]}:
        assert _evaluate_probe(probe, other) is False, other


@pytest.mark.parametrize("probe", INTEGRATION_PROBES, ids=lambda p: p.name)
def test_single_user_message(probe: BenchmarkProbe) -> None:
    assert len(probe.messages) == 1
    assert probe.messages[0]["role"] == "user"
    assert "one word" in probe.messages[0]["content"]
    assert probe.timeout_seconds > 0


def test_integration_probes_follow_ollama_probes_in_full_suite() -> None:
    assert BENCHMARK_PROBES == OLLAMA_PROBES + INTEGRATION_PROBES
