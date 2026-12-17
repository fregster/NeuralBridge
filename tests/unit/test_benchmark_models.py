"""Unit and property tests for benchmark_models: profile persistence, probe evaluation
and score aggregation.

Example-based tests of _evaluate_probe's individual criteria already live in
test_agent_benchmark.py; this module adds the persistence round-trip, malformed
storage data, and properties that hold for every probe and response.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from custom_components.neuralbridge.benchmark_models import (
    BenchmarkProfile,
    BenchmarkStatus,
    ProbeResult,
    ScoreBreakdown,
    _compute_scores,
    _evaluate_probe,
)
from custom_components.neuralbridge.benchmark_probes import (
    BENCHMARK_PROBES,
    PROBES_BY_DIMENSION,
    BenchmarkProbe,
)

_PROBE_NAMES = [p.name for p in BENCHMARK_PROBES]
_SCORE_FIELD_FOR_DIMENSION = {dimension: f"score_{dimension}" for dimension in PROBES_BY_DIMENSION}

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_opt_float = st.none() | st.floats(allow_nan=False, allow_infinity=False)
_opt_int = st.none() | st.integers(min_value=0, max_value=10**12)
_opt_text = st.none() | st.text(max_size=20)


def _profiles() -> st.SearchStrategy[BenchmarkProfile]:
    kwargs: dict[str, st.SearchStrategy[Any]] = {}
    for f in dataclasses.fields(BenchmarkProfile):
        if f.name in ("agent_id", "agent_name", "agent_type"):
            kwargs[f.name] = st.text(max_size=20)
        elif f.name == "status":
            kwargs[f.name] = st.sampled_from(list(BenchmarkStatus))
        elif f.name == "re_benchmark_on_save":
            kwargs[f.name] = st.booleans()
        elif f.name in ("probe_suite_version", "realworld_sample_count"):
            kwargs[f.name] = st.integers(min_value=0, max_value=10**6)
        elif f.name == "probe_results":
            kwargs[f.name] = st.dictionaries(st.sampled_from(_PROBE_NAMES), st.booleans())
        elif f.type in ("float | None",):
            kwargs[f.name] = _opt_float
        elif f.type in ("int | None",):
            kwargs[f.name] = _opt_int
        else:
            kwargs[f.name] = _opt_text
    return st.builds(BenchmarkProfile, **kwargs)


# ---------------------------------------------------------------------------
# BenchmarkProfile persistence
# ---------------------------------------------------------------------------


class TestProfilePersistence:
    @pytest.mark.hypothesis
    @given(_profiles())
    def test_to_dict_from_dict_round_trips(self, profile: BenchmarkProfile) -> None:
        assert BenchmarkProfile.from_dict(profile.to_dict()) == profile

    @pytest.mark.hypothesis
    @given(_profiles())
    def test_to_dict_survives_json_storage(self, profile: BenchmarkProfile) -> None:
        """HA's Store writes JSON: the dict must serialise and reload unchanged."""
        stored = json.loads(json.dumps(profile.to_dict()))
        assert BenchmarkProfile.from_dict(stored) == profile

    def test_to_dict_stores_status_as_plain_string(self) -> None:
        data = BenchmarkProfile("a", "b", "c", status=BenchmarkStatus.COMPLETE).to_dict()
        assert data["status"] == "complete"
        assert type(data["status"]) is str

    def test_to_dict_has_every_field(self) -> None:
        data = BenchmarkProfile("a", "b", "c").to_dict()
        assert set(data) == {f.name for f in dataclasses.fields(BenchmarkProfile)}

    def test_from_dict_reads_every_field(self) -> None:
        """A field added to the dataclass but not to from_dict would silently reset."""
        source = BenchmarkProfile("a", "b", "c")
        data = source.to_dict()
        for f in dataclasses.fields(BenchmarkProfile):
            if f.name == "status":
                data[f.name] = BenchmarkStatus.FAILED.value
            elif f.name == "probe_results":
                data[f.name] = {"math_basic": True}
            elif isinstance(data[f.name], bool):
                data[f.name] = not data[f.name]
            elif data[f.name] is None or isinstance(data[f.name], (int, str)):
                data[f.name] = f"sentinel-{f.name}"
        restored = BenchmarkProfile.from_dict(data).to_dict()
        assert restored == data

    def test_from_dict_empty_uses_defaults(self) -> None:
        assert BenchmarkProfile.from_dict({}) == BenchmarkProfile("", "", "")

    @pytest.mark.parametrize("status", [[], {}, None, 1, "COMPLETE", "done"])
    def test_from_dict_malformed_status_defaults_pending(self, status: object) -> None:
        assert BenchmarkProfile.from_dict({"status": status}).status is BenchmarkStatus.PENDING

    @pytest.mark.parametrize("status", list(BenchmarkStatus))
    def test_from_dict_accepts_every_status(self, status: BenchmarkStatus) -> None:
        assert BenchmarkProfile.from_dict({"status": status.value}).status is status

    def test_default_probe_results_not_shared(self) -> None:
        first = BenchmarkProfile("a", "b", "c")
        first.probe_results["x"] = True
        assert BenchmarkProfile("d", "e", "f").probe_results == {}


def test_probe_result_optional_counters_default_none() -> None:
    result = ProbeResult(probe_name="p", dimension="d", passed=True, latency_ms=1.5)
    assert result.eval_count is None
    assert result.eval_duration_ns is None
    assert result.prompt_eval_count is None
    assert result.prompt_eval_duration_ns is None


# ---------------------------------------------------------------------------
# _evaluate_probe
# ---------------------------------------------------------------------------


@pytest.mark.hypothesis
@given(st.sampled_from(BENCHMARK_PROBES), st.text(max_size=300))
def test_evaluate_probe_is_total(probe: BenchmarkProbe, response: str) -> None:
    assert isinstance(_evaluate_probe(probe, response), bool)


@pytest.mark.hypothesis
@given(st.sampled_from(BENCHMARK_PROBES), st.text(max_size=300), st.text(" \t\n", max_size=4))
def test_evaluate_probe_ignores_surrounding_whitespace(
    probe: BenchmarkProbe, response: str, pad: str
) -> None:
    assert _evaluate_probe(probe, pad + response + pad) == _evaluate_probe(probe, response)


def test_empty_response_fails_every_probe() -> None:
    for probe in BENCHMARK_PROBES:
        assert _evaluate_probe(probe, "") is False, probe.name


# ---------------------------------------------------------------------------
# _compute_scores
# ---------------------------------------------------------------------------


class TestComputeScores:
    def test_breakdown_has_a_field_for_every_dimension(self) -> None:
        assert set(_SCORE_FIELD_FOR_DIMENSION.values()) <= set(ScoreBreakdown._fields)
        assert len(ScoreBreakdown._fields) == len(PROBES_BY_DIMENSION) + 1

    def test_all_pass_gives_maximum_per_dimension(self) -> None:
        scores = _compute_scores(dict.fromkeys(_PROBE_NAMES, True))
        for dimension, field_name in _SCORE_FIELD_FOR_DIMENSION.items():
            assert getattr(scores, field_name) == len(PROBES_BY_DIMENSION[dimension])
        assert scores.capability_score == len(BENCHMARK_PROBES)

    def test_unknown_probe_names_are_ignored(self) -> None:
        scores = _compute_scores({"not_a_probe": True, "math_basic": True})
        assert scores.score_reasoning == 1
        assert scores.capability_score == 1

    @pytest.mark.hypothesis
    @given(st.dictionaries(st.sampled_from([*_PROBE_NAMES, "junk"]), st.booleans()))
    def test_scores_bounded_and_total_is_sum(self, results: dict[str, bool]) -> None:
        scores = _compute_scores(results)
        per_dimension = [getattr(scores, f) for f in _SCORE_FIELD_FOR_DIMENSION.values()]
        for dimension, field_name in _SCORE_FIELD_FOR_DIMENSION.items():
            assert 0 <= getattr(scores, field_name) <= len(PROBES_BY_DIMENSION[dimension])
        assert scores.capability_score == sum(per_dimension)
        assert scores.capability_score == sum(
            1 for name, passed in results.items() if passed and name in _PROBE_NAMES
        )
