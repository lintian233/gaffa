import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def report():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).parents[1]))
        yield importlib.import_module("summarize_pulse_extension")


def item(scores, targets=(), truncated=False):
    return dict(collection_floor=5, false_scores=list(scores), false_tail_truncated=truncated,
                targets=list(targets))


def target(fundamental, harmonic):
    return dict(fundamental_snr=fundamental, harmonic_snr=harmonic,
                decoy_minus_snr=None, decoy_minus_snr_usable=True,
                decoy_plus_snr=20, decoy_plus_snr_usable=False)


def test_only_calibration_cases_choose_the_blind_cut(report):
    train, blind = report.ROLES
    common = dict(bank="fast", requested_duration=900, duration=900, noise="white")
    cases = [dict(common, id="cal", family_id="group-a", role=train, sources=[]),
             dict(common, id="test", family_id="group-b", role=blind,
                  sources=[dict(source_index=0), dict(source_index=1)])]
    measurements = {}
    for method in report.METHODS:
        measurements["cal", method] = item([9, 7])
        measurements["test", method] = item([50, 30, 20], [target(8.5, None), target(None, 10)])
    cuts, sources = report.evaluate(cases, measurements)
    for row in cuts:
        if row["budget_per_observation"] == 1:
            assert row["threshold"] == 8
            assert row["calibration_unmatched_mean"] == 1
            assert row["blind_unmatched_mean"] == 3
            assert row["fundamental_recovery"] == 0.5
            assert row["harmonic_inclusive_recovery"] == 1
    assert len(sources) == 2 * len(report.BUDGETS) * len(report.METHODS)
    assert all(row["case_id"] == "test" and row["decoy_trials"] == 1 and row["decoy_hits"] == 0
               for row in sources)
    assert len(report.aggregate(cuts)) == 2 * len(report.BUDGETS) * len(report.METHODS)


def test_truncated_blind_tail_is_reported_as_a_lower_bound(report):
    samples = [item([12, 10], truncated=True), item([11, 8])]
    assert report.burden(samples, 9) == (None, 1.5, 1)
    assert report.burden(samples, 11) == (0.5, 0.5, 0)


def test_full_shard_markers_do_not_hide_a_missing_measurement(report, tmp_path):
    plan = {"cases": [dict(id="a", family_id="a"), dict(id="b", family_id="b")]}
    marker = dict(tier=30, complete=True, manifest_token="abcd", seconds=1)
    (tmp_path / "generate-30.yaml").write_text(json.dumps(dict(marker, files=2)))
    for i in range(2):
        (tmp_path / f"run-30-shard-{i}-of-2.yaml").write_text(json.dumps(
            dict(marker, files=1, shard_index=i, shard_count=2)))
    with pytest.raises(ValueError, match="4 missing"):
        report.load_measurements(tmp_path, plan, "abcd", 2)


def test_shard_marker_rejects_changed_manifest(report, tmp_path):
    path = tmp_path / "run-30-shard-0-of-2.yaml"
    path.write_text(json.dumps(dict(tier=30, complete=True, manifest_token="old", files=352)))
    with pytest.raises(ValueError, match="stale run marker"):
        report.check_status(path, 352, "new")
