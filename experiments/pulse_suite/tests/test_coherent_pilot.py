from collections import Counter
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coherent_pilot import coherent_measurements, partition, select


def cohort():
    cases = []
    for noise in ("red03", "red1", "red3"):
        common = dict(bank="slow", requested_duration=3600, noise=noise, nsamples=7031250)
        for group in range(3):
            count = 1 if (noise, group) == ("red3", 2) else 9
            for i in range(count):
                cases.append(dict(common, id=f"{noise}-p{group}-{i}", track="oracle-red",
                                  role="injection-blind", sources=[{"period_class": group}]))
        for role, count in (("calibration", 12), ("holdout", 4)):
            for i in range(count):
                cases.append(dict(common, id=f"{noise}-{role}-{i}", track="noise-only",
                                  role=role, sources=[]))
    return cases


def test_pilot_respects_actual_cohort_coverage():
    cases = cohort()
    selection = select(cases, smoke=False)
    assert len(selection) == len({c["id"] for c in selection}) == 72
    assert Counter(c["role"] for c in selection) == {
        "injection-blind": 24, "calibration": 36, "holdout": 12,
    }
    assert sum(c["id"] == "red3-p2-0" for c in selection) == 1
    assert select(list(reversed(cases)), smoke=False) == selection
    assert Counter(c["role"] for c in select(cases, smoke=True)) == {
        "injection-blind": 1, "calibration": 1,
    }


def test_even_only_pilot_rejects_other_shapes():
    cases = cohort()
    for c in cases:
        c["nsamples"] -= 1
    with pytest.raises(ValueError, match="even-length"):
        select(cases, smoke=False)


def test_shards_cover_all_cases_once_with_mixed_lengths():
    cases = cohort()
    cases[0]["nsamples"] -= 1
    first, second = partition(cases, 2)
    assert abs(len(first) - len(second)) <= 1
    assert sorted(c["id"] for c in first + second) == sorted(c["id"] for c in cases)
    assert any(c["nsamples"] % 2 for c in first + second)


def test_mismatched_prepared_data_are_rejected(tmp_path):
    case = {"id": "input"}
    ffa = {("input", "presto-gpu"): {"input_fnv64": "orig", "prepared_fnv64": "expected"}}
    target = tmp_path / "input" / "coherent-fft.yaml"
    target.parent.mkdir()
    target.write_text(yaml.safe_dump(dict(
        complete=True, case_id="input", method="coherent-fft", manifest_token="token",
        collection_floor=5.0, input_fnv64="orig", prepared_fnv64="different",
    )), encoding="ascii")
    with pytest.raises(ValueError, match="does not match the prepared FFA case"):
        coherent_measurements([case], ffa, tmp_path, "token", 5.0)
