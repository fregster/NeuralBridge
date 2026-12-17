"""Unit and property tests for benchmark_telemetry: version invalidation and the rolling
real-world tokens/sec average. The functions are exercised directly on profiles."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from custom_components.neuralbridge.benchmark_models import (
    _TELEMETRY_ALPHA,
    BenchmarkProfile,
    BenchmarkStatus,
)
from custom_components.neuralbridge.benchmark_telemetry import (
    _check_version,
    update_realworld_telemetry,
)
from custom_components.neuralbridge.const import BENCHMARK_PROBE_SUITE_VERSION

# Fields _check_version must clear, and what it must leave alone.
_RESULT_FIELDS = {
    "error",
    "median_latency_ms",
    "p95_latency_ms",
    "probe_tokens_per_sec",
    "probe_prompt_tps",
    "capability_score",
    *(f.name for f in dataclasses.fields(BenchmarkProfile) if f.name.startswith("score_")),
}
_PRESERVED_FIELDS = {
    "agent_id",
    "agent_name",
    "agent_type",
    "host_group",
    "model_name",
    "model_family",
    "parameter_count_billions",
    "quantization",
    "context_window",
    "model_size_bytes",
    "probe_suite_version",
    "benchmark_timestamp",
    "benchmark_duration_ms",
    "realworld_tokens_per_sec",
    "realworld_sample_count",
}


def _full_profile(version: int) -> BenchmarkProfile:
    """A profile with every field set to a non-default value."""
    values: dict[str, Any] = {}
    for f in dataclasses.fields(BenchmarkProfile):
        if f.name == "status":
            values[f.name] = BenchmarkStatus.COMPLETE
        elif f.name == "re_benchmark_on_save":
            values[f.name] = False
        elif f.name == "probe_suite_version":
            values[f.name] = version
        elif f.name == "probe_results":
            values[f.name] = {"math_basic": True}
        elif f.type in ("float | None", "float"):
            values[f.name] = 12.5
        elif f.type in ("int | None", "int"):
            values[f.name] = 7
        else:
            values[f.name] = f"value-{f.name}"
    return BenchmarkProfile(**values)


def _response(tps: float | None) -> Any:
    return SimpleNamespace(tokens_per_second=tps)


def test_field_lists_cover_the_whole_profile() -> None:
    """A new BenchmarkProfile field must be classified as reset or preserved here."""
    names = {f.name for f in dataclasses.fields(BenchmarkProfile)}
    handled = _RESULT_FIELDS | _PRESERVED_FIELDS | {"status", "re_benchmark_on_save"}
    assert names == handled | {"probe_results"}


class TestCheckVersion:
    def test_current_version_is_untouched(self) -> None:
        profile = _full_profile(BENCHMARK_PROBE_SUITE_VERSION)
        before = dataclasses.replace(profile, probe_results=dict(profile.probe_results))
        _check_version(profile)
        assert profile == before

    @pytest.mark.parametrize(
        "version", [0, BENCHMARK_PROBE_SUITE_VERSION - 1, BENCHMARK_PROBE_SUITE_VERSION + 1]
    )
    def test_stale_version_clears_results_and_keeps_metadata(self, version: int) -> None:
        profile = _full_profile(version)
        before = dataclasses.replace(profile)
        _check_version(profile)
        assert profile.status is BenchmarkStatus.PENDING
        assert profile.re_benchmark_on_save is True
        assert profile.probe_results == {}
        for name in _RESULT_FIELDS:
            assert getattr(profile, name) is None, name
        for name in _PRESERVED_FIELDS:
            assert getattr(profile, name) == getattr(before, name), name

    def test_is_idempotent(self) -> None:
        profile = _full_profile(0)
        _check_version(profile)
        once = dataclasses.replace(profile)
        _check_version(profile)
        assert profile == once


class TestUpdateRealworldTelemetry:
    def test_first_sample_is_taken_as_is(self) -> None:
        profile = BenchmarkProfile("a", "b", "c", probe_suite_version=BENCHMARK_PROBE_SUITE_VERSION)
        update_realworld_telemetry(profile, _response(40.0))
        assert profile.realworld_tokens_per_sec == 40.0
        assert profile.realworld_sample_count == 1

    def test_subsequent_samples_use_weighted_average(self) -> None:
        profile = BenchmarkProfile(
            "a",
            "b",
            "c",
            probe_suite_version=BENCHMARK_PROBE_SUITE_VERSION,
            realworld_tokens_per_sec=100.0,
            realworld_sample_count=4,
        )
        update_realworld_telemetry(profile, _response(50.0))
        assert profile.realworld_tokens_per_sec == pytest.approx(
            _TELEMETRY_ALPHA * 50.0 + (1 - _TELEMETRY_ALPHA) * 100.0
        )
        assert profile.realworld_sample_count == 5

    @pytest.mark.parametrize("version", [0, BENCHMARK_PROBE_SUITE_VERSION + 1])
    def test_stale_version_is_ignored(self, version: int) -> None:
        profile = BenchmarkProfile("a", "b", "c", probe_suite_version=version)
        update_realworld_telemetry(profile, _response(40.0))
        assert profile.realworld_tokens_per_sec is None
        assert profile.realworld_sample_count == 0

    def test_missing_tokens_per_second_is_ignored(self) -> None:
        profile = BenchmarkProfile("a", "b", "c", probe_suite_version=BENCHMARK_PROBE_SUITE_VERSION)
        update_realworld_telemetry(profile, _response(None))
        assert profile.realworld_tokens_per_sec is None
        assert profile.realworld_sample_count == 0

    @pytest.mark.hypothesis
    @given(
        st.floats(min_value=0, max_value=1e6),
        st.lists(st.floats(min_value=0, max_value=1e6), min_size=1, max_size=30),
    )
    def test_average_stays_between_extremes(self, start: float, samples: list[float]) -> None:
        profile = BenchmarkProfile(
            "a",
            "b",
            "c",
            probe_suite_version=BENCHMARK_PROBE_SUITE_VERSION,
            realworld_tokens_per_sec=start,
        )
        for sample in samples:
            update_realworld_telemetry(profile, _response(sample))
        low, high = min(start, *samples), max(start, *samples)
        assert profile.realworld_tokens_per_sec is not None
        assert low - 1e-6 <= profile.realworld_tokens_per_sec <= high + 1e-6
        assert profile.realworld_sample_count == len(samples)
