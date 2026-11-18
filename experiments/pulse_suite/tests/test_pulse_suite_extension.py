import copy
import importlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def extension():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).parents[1]))
        yield importlib.import_module("pulse_suite_extension")


@pytest.fixture(scope="module")
def baseline(extension):
    return extension.suite.make_plan()


@pytest.fixture(scope="module")
def plan(extension, baseline):
    return extension.make_plan(baseline)


def test_exact_injection_only_budget_and_split(plan):
    cases = plan["cases"]
    assert len(cases) == 704
    assert Counter(c["role"] for c in cases) == {"injection-calibration": 208, "injection-blind": 496}
    assert all(c["min_tier"] == 30 and len(c["sources"]) == 6 for c in cases)
    assert sum(c["bytes"] for c in cases) == 18_008_335_840
    assert sum(c["bytes"] for c in cases if c["role"] == "injection-blind") == 12_622_025_600
    assert plan["baseline"]["input_bytes"] + sum(c["bytes"] for c in cases) == 27_443_268_000
    assert plan["baseline"]["noise_files"] == 153


def test_independent_families_and_paired_variants(plan, baseline):
    groups = defaultdict(list)
    for c in plan["cases"]:
        groups[c["family_id"]].append(c)
    reps = [group[0] for group in groups.values()]
    assert Counter(c["role"] for c in reps) == {"injection-calibration": 80, "injection-blind": 192}
    for group in groups.values():
        assert {c["noise"] for c in group} == ({"white", "red1", "red10"}
                                               if group[0]["bank"] == "slow" else {"white", "red10"})
        for field in ("role", "sources", "white_seed", "red_seed"):
            assert all(c[field] == group[0][field] for c in group)
    streams = {c[k] for c in reps for k in ("white_seed", "red_seed")}
    assert len(streams) == 2 * len(reps)
    assert streams.isdisjoint(c[k] for c in baseline["cases"] for k in ("white_seed", "red_seed"))


def test_source_quotas_and_brightness_slot(plan):
    for c in plan["cases"]:
        s = c["sources"]
        assert sorted(x["period_class"] for x in s) == [0, 0, 1, 1, 2, 2]
        assert sorted(x["duty_class"] for x in s) == [0, 0, 1, 1, 2, 2]
        assert sorted(abs(x["dm_offset"]) for x in s) == [0, 0, .25, .25, .5, .5]
        assert all(0 <= x["dm_true"] <= 3000 and x["dm_trial"] == c["dm_trial"] for x in s)
        assert Counter(x["shape"] for x in s) == {"single": 4, "double": 1, "interpulse": 1}
        assert sorted(x["scatter_ratio"] for x in s)[:5] == [0, 0, .001, .01, .05]
        assert max(x["scatter_ratio"] for x in s) in (.1, .3)
        assert Counter(x["snr_band"] for x in s) == {"faint": 1, "transition": 3, "moderate": 1, "bright": 1}
        bright = next(x for x in s if x["snr_band"] == "bright")
        if c["bank"] == "slow":
            assert 5 <= bright["period"] <= 20 and 16 <= bright["snr"] <= 64
        else:
            assert 16 <= bright["snr"] <= 24


def test_every_required_combination_has_independent_coverage(extension, plan):
    rows = extension.coverage(plan)
    assert len(rows) == 4 * 2 * 27
    assert all(r["independent_families"] >= 1 for r in rows)
    assert all(r["independent_families"] >= 2 for r in rows if r["role"] == "injection-blind")
    assert min(r["independent_families"] for r in rows if r["role"] == "injection-blind"
               and r["requested_duration"] == 3600) == 10


def test_matching_windows_reject_cross_source_harmonic_aliases(extension):
    # 2*1 Hz and 8 Hz/4 coincide, although the 8:1 fundamental ratio
    # passes the old n/m<=4 fundamental-only rejection.
    periods = [1, .125]
    assert extension.suite.separated(periods, 900)
    assert not extension.separated(periods, 900, .05, 1)
    assert extension.separated([1, .13], 900, .05, 1)


def test_invalid_cases_rejected_even_with_a_recomputed_digest(extension, plan):
    invalid = copy.deepcopy(plan)
    case = invalid["cases"][0]
    case["sources"] = []
    invalid["sha256"] = extension.suite.digest(invalid)
    with pytest.raises(ValueError):
        extension.validate_plan(invalid)
    invalid = copy.deepcopy(plan)
    invalid["cases"][0]["white_seed"] ^= 1
    invalid["sha256"] = extension.suite.digest(invalid)
    with pytest.raises(ValueError, match="pair"):
        extension.validate_plan(invalid)


def test_metadata_written_before_any_waveform(extension, plan, tmp_path):
    extension.write_plan(tmp_path, plan)
    assert json.loads((tmp_path / "manifest.json").read_text())["sha256"] == plan["sha256"]
    assert all((tmp_path / name).is_file() for name in ("manifest.csv", "sources.csv", "coverage.csv", "coverage.md"))
    assert not (tmp_path / "inputs").exists()
    with pytest.raises(FileExistsError):
        extension.write_plan(tmp_path, plan)
