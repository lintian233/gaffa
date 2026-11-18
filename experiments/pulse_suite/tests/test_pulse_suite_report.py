import importlib.util
from pathlib import Path

import pytest


path = Path(__file__).parents[1] / "summarize_pulse_suite.py"
spec = importlib.util.spec_from_file_location("summarize_pulse_suite", path)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def measurement(scores, floor=5.0, total=None):
    return dict(false_scores=scores, collection_floor=floor,
                false_tail_truncated=total is not None, false_total_above_floor=total or len(scores))


def test_threshold_matches_candidate_count_not_probability_of_any_false_alarm():
    samples = [measurement([10, 9, 8]), measurement([7])]
    threshold, flags = report.threshold(samples, 1.0)
    assert 8 < threshold < 9
    assert sum(report.false_count(x, threshold) for x in samples) / 2 == 1
    assert "floor_limited" not in flags
    # Both false candidates occur in ONE observation: FAP(any)=1/2, mean count=1.
    assert sum(report.false_count(x, threshold) > 0 for x in samples) / 2 == 0.5


def test_ties_never_exceed_the_requested_training_budget():
    samples = [measurement([8, 8, 8]), measurement([8, 7])]
    cut, _ = report.threshold(samples, 1.0)
    assert sum(report.false_count(x, cut) for x in samples) / 2 <= 1


def test_floor_censoring_and_sparse_calibration_are_visible():
    cut, flags = report.threshold([measurement([])], 0.1)
    assert cut == 5.0
    assert {"floor_limited", "sparse_tail"} <= set(flags)
    assert report.false_count(measurement([9, 8], total=20), 7) is None
    assert report.false_count(measurement([9, 8], total=20), 8.5) == 1


def test_missing_target_is_censored_not_measured_zero():
    assert not report.recovered(dict(fundamental_snr=None, harmonic_snr=None), 7)
    assert report.recovered(dict(fundamental_snr=None, harmonic_snr=8), 7, harmonics=True)
    assert not report.recovered(dict(fundamental_snr=None, harmonic_snr=8), 7)


def test_empty_or_nonfinite_calibration_is_rejected():
    with pytest.raises(ValueError):
        report.threshold([], 1)
    with pytest.raises(ValueError):
        report.threshold([measurement([float("nan")])], 1)


def test_zero_false_observations_have_nonzero_upper_probability_bound():
    low, high = report.wilson(0, 4)
    assert low == pytest.approx(0)
    assert high > 0.4


def test_bootstrap_keeps_methods_and_noise_versions_paired():
    cases, measurements = [], {}
    for role in ("calibration", "statistical"):
        for index in range(2):
            family = f"{role}-{index}"
            for noise in ("white", "red1", "red10"):
                identity = f"{family}-{noise}"
                cases.append(dict(id=identity, kind="main", bank="fast", requested_duration=900,
                                  family_id=family, noise=noise, role=role))
                for method in ("riptide", "presto"):
                    item = measurement([8 + 2 * index, 7 + 2 * index])
                    item["targets"] = [dict(fundamental_snr=9, harmonic_snr=None)] * 6
                    measurements[identity, method] = item
    # Thresholds fluctuate across bootstrap draws, but IDENTICAL paired
    # algorithms must never acquire a fictitious difference from resampling.
    assert report.paired_interval(cases, measurements, 1, "statistical", 40) == [0.0, 0.0]
