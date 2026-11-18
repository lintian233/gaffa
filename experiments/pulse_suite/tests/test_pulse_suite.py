import importlib.util
import sys
from collections import Counter
from pathlib import Path

import pytest


def load(name):
    path = Path(__file__).parents[1] / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def suite():
    return load("pulse_suite")


@pytest.fixture(scope="module")
def plan(suite):
    return suite.make_plan()


def test_nested_tiers_have_realistic_lengths_and_byte_limits(suite, plan):
    previous = set()
    for tier, expected in [(10, 252), (30, 756), (100, 2520), (200, 4536)]:
        cases = suite.select_cases(plan, tier)
        main = [c for c in cases if c["kind"] == "main"]
        assert len(main) == expected
        assert sum(c["bytes"] for c in cases) < tier * 10**9
        assert previous <= {c["id"] for c in cases}
        previous = {c["id"] for c in cases}
        assert {c["requested_duration"] for c in main} == {900, 1800, 3600}
        assert all(c["nsamples"] * 4 == c["bytes"] for c in cases)
        assert all(c["duration"] >= c["requested_duration"] for c in cases)
        assert all(c["duration"] < 1.02 * c["requested_duration"] for c in cases)


def test_full_plan_balances_roles_and_keeps_diagnostics_separate(plan):
    main = [c for c in plan["cases"] if c["kind"] == "main"]
    counts = Counter(c["role"] for c in main)
    assert counts == dict(calibration=1512, holdout=1512, statistical=756, diagnostic=756)
    assert sum(len(c["sources"]) for c in main) == 9072
    assert all(len(c["sources"]) == (0 if c["role"] in {"calibration", "holdout"} else 6)
               for c in main)


def test_pairing_shares_sources_and_white_noise_not_red_noise(plan):
    families = {}
    for case in plan["cases"]:
        if case["kind"] == "main":
            families.setdefault(case["family_id"], []).append(case)
    for family in families.values():
        assert len(family) == 3
        assert len({c["white_seed"] for c in family}) == 1
        assert all(c["red_seed"] != c["white_seed"] for c in family)
        assert all(c["sources"] == family[0]["sources"] for c in family)
        assert len({c["role"] for c in family}) == 1
    assert len({f[0]["white_seed"] for f in families.values()}) == len(families)


def test_statistical_dm_is_not_aliased_with_role_or_tier(suite, plan):
    for bank in suite.BANKS:
        small = [c["dm_trial"] for c in suite.select_cases(plan, 10)
                 if c["bank"] == bank and c["role"] == "statistical"]
        full = [c["dm_trial"] for c in plan["cases"]
                if c["bank"] == bank and c["role"] == "statistical"]
        assert min(small) <= 100
        assert max(small) >= 1500
        assert set(full) == set(suite.DMS)
        for duration in suite.COUNTS:
            assert {c["dm_trial"] for c in plan["cases"] if c["bank"] == bank
                    and c["requested_duration"] == duration and c["role"] == "statistical"} == set(suite.DMS)


def test_physical_sources_share_trial_dm_and_have_separated_frequencies(suite, plan):
    for case in plan["cases"]:
        if case["kind"] != "main":
            continue
        assert case["period_min"] >= case["tsamp"] * case["bins_min"]
        for source in case["sources"]:
            assert source["dm_trial"] == case["dm_trial"]
            assert source["dm_true"] >= 0
            assert case["period_min"] <= source["period"] <= case["period_max"]
            assert 4 <= source["snr"] <= 16
            assert 0 <= source["phase"] < 1
        assert suite.separated([s["period"] for s in case["sources"]], case["duration"])


def test_full_diagnostic_triples_are_covered_in_each_bank_and_duration(suite, plan):
    coverage = suite.coverage(plan, 200)
    triples = [r for r in coverage if r["interaction"] == "period:duty:scatter"]
    assert len(triples) == 27
    assert all(r["covered"] == r["expected"] == 27 for r in triples)
    assert all(r["independent_repeats_min"] >= 2 for r in triples)
    small = [r for r in suite.coverage(plan, 10)
             if r["interaction"] == "period:duty:scatter"]
    assert any(r["covered"] < r["expected"] for r in small)


def test_reference_children_are_exact_integer_integrations(plan):
    cases = {c["id"]: c for c in plan["cases"]}
    references = [c for c in cases.values() if c["kind"] == "reference"]
    assert references
    for child in references:
        if not child["parent_id"]:
            continue
        parent = cases[child["parent_id"]]
        factor = child["integration_factor"]
        assert factor in {4, 8}
        assert parent["nsamples"] == factor * child["nsamples"]
        assert child["tsamp"] == pytest.approx(parent["tsamp"] * factor)
        assert child["duration"] == pytest.approx(parent["duration"])
        assert child["sources"] == parent["sources"]
        assert child["normalization"] == "fixed_amplitude"


def test_planning_is_deterministic_and_tampering_is_rejected(suite, plan):
    assert suite.make_plan() == plan
    suite.validate_plan(plan)
    import copy

    broken = copy.deepcopy(plan)
    broken["cases"][0]["bytes"] += 4
    with pytest.raises(ValueError):
        suite.validate_plan(broken)
    broken = copy.deepcopy(plan)
    broken["cases"][0]["role"] = "statistical"
    broken["sha256"] = suite.digest(broken)
    with pytest.raises(ValueError, match="role/source"):
        suite.validate_plan(broken)


def test_planning_writes_no_time_series(suite, tmp_path):
    suite.write_plan(tmp_path)
    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "manifest.csv").is_file()
    assert (tmp_path / "sources.csv").is_file()
    assert (tmp_path / "coverage.csv").is_file()
    assert (tmp_path / "coverage.md").is_file()
    assert not list(tmp_path.rglob("*.f32"))
    with pytest.raises(FileExistsError):
        suite.write_plan(tmp_path)


def test_explicit_replanning_archives_metadata_without_touching_inputs(suite, tmp_path):
    plan = suite.write_plan(tmp_path)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    frozen = inputs / "sentinel.f32"
    frozen.write_bytes(b"unchanged existing input")
    suite.write_plan(tmp_path, replace=True)
    assert frozen.read_bytes() == b"unchanged existing input"
    assert (tmp_path / "planning-history" / plan["sha256"] / "manifest.json").is_file()
