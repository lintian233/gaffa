import csv
import importlib
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def oracle():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).parents[1]))
        yield importlib.import_module("oracle_suite")


@pytest.fixture(scope="module")
def design(oracle):
    previous = oracle.previous_suite.make_plan(oracle.suite.make_plan())
    draft = oracle.make_draft(previous)
    checksums = {c["id"]: "0" * 64 for c in previous["cases"]}
    unit = {"white": 1., "red03": .8, "red1": .4, "red3": .125, "red10": .06}
    scout = {(c["id"], s["source_index"]):
             (unit[c["noise"]], 4. if s["scatter_ratio"] >= .1 else 16.)
             for c in draft["cases"] for s in c["sources"]}
    return draft, scout, previous, checksums


@pytest.fixture(scope="module")
def plan(oracle, design):
    draft, scout, previous, checksums = design
    return oracle.finalize(draft, scout, previous, "token", checksums)


def test_complete_design_uses_independent_backgrounds_at_every_target(oracle, plan):
    coverage = oracle.validate_plan(plan)
    assert len(coverage) == 216
    assert {len(families) for families in coverage.values()} == {9}
    assert sum(c["bytes"] for c in plan["cases"]) < 30_000_000_000
    red = [c for c in plan["cases"] if c["track"] == "oracle-red"]
    assert Counter(s["target_snr"] for c in red for s in c["sources"]) == dict.fromkeys(oracle.TARGETS, 486)
    assert max(s["snr"] for c in red for s in c["sources"]) <= oracle.WHITE_CAP
    assert not any(c["noise"] in {"white", "red3", "red10"} for c in red)


def test_fixed_fluence_pairs_keep_amplitude_and_reuse_white_noise(plan):
    pair = [c for c in plan["cases"] if c.get("fluence_pair_id") == "v4-slow-1800-fluence-00"]
    assert len(pair) == 4
    assert len({c["white_seed"] for c in pair}) == 1
    assert len({c["red_seed"] for c in pair}) == 1
    assert {c["sources"][0]["snr"] for c in pair} == {6., 12.}


def test_plan_rejects_oracle_cases_that_require_too_much_brightness(oracle, design):
    draft, scout, previous, checksums = design
    weak = {key: (.01, energy) for key, (_, energy) in scout.items()}
    with pytest.raises(ValueError, match="amplitude cap"):
        oracle.finalize(draft, weak, previous, "token", checksums)


def test_plan_rejects_a_calibration_seed_in_holdout(oracle, plan):
    cases = plan["cases"]
    train = next(c for c in cases if c["role"] == "calibration")
    holdout = next(c for c in cases if c["role"] == "holdout")
    modified = [dict(c, white_seed=train["white_seed"]) if c is holdout else c for c in cases]
    with pytest.raises(ValueError, match="background seed leaks"):
        oracle.validate_plan(oracle.with_digest(dict(plan, cases=modified)))


def test_oracle_report_fits_cut_on_pure_noise_only(oracle):
    report = importlib.import_module("summarize_oracle_suite")
    common = dict(bank="slow", requested_duration=1800, noise="red1")
    injection = dict(source_index=0, period=3., period_class=1, duty_class=1,
                     scatter_class=1, duty_fwhm=.05, scatter_ratio=.01,
                     dm_true=10., dm_offset=0., snr=15.)
    case = dict(common, id="injected", role="injection-blind", track="oracle-red",
                noise_family_id="injected", sources=[injection], oracle_sources=[dict(oracle_snr=8.)])
    cases = [dict(common, id="cal", role="calibration"),
             dict(common, id="holdout", role="holdout"), case]
    measurements = {}
    methods = (*report.METHODS, "walk-fit")
    for method in methods:
        for key, scores in (("cal", [9., 7.]), ("holdout", [20., 15.]), ("injected", [100., 90.])):
            measurements[key, method] = dict(collection_floor=5., false_scores=scores,
                                             false_tail_truncated=False,
                                             targets=[dict(fundamental_snr=8.5, harmonic_snr=None)])
    cuts, rows = report.evaluate(cases, measurements, methods)
    for cut in cuts:
        if cut["budget_per_observation"] == 1.:
            assert cut["threshold"] == 8.
            assert cut["holdout_false_per_observation"] == 2.
    total = [r for r in report.recovery_by_stratum(rows) if r["projection"] == "total"]
    assert len(total) == 6
    assert sum(r["fundamental_hits"] for r in total) == 3
    held = report.holdout_counts(cases, measurements, cuts)
    assert {h["case_id"] for h in held} == {"holdout"}
    assert {h["false_candidates"] for h in held if h["budget_per_observation"] == 1} == {2}


def test_oracle_report_writes_only_csv_and_markdown(oracle, tmp_path):
    report = importlib.import_module("summarize_oracle_suite")
    rows = [dict(record_type="source", case_id="a", recovered_fundamental=1),
            dict(record_type="holdout", case_id="b", false_candidates=0)]
    markdown = "# Test Results\n"
    report.write_report(tmp_path, rows, markdown)
    assert {p.name for p in tmp_path.iterdir()} == {"results.csv", "report.md"}
    assert (tmp_path / "report.md").read_text() == markdown
    with (tmp_path / "results.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    assert [r["record_type"] for r in records] == ["source", "holdout"]
    assert records[0]["recovered_fundamental"] == "1"
    assert records[1]["false_candidates"] == "0"


def test_walk_profile_keeps_scratch_and_process_peaks_separate(oracle):
    report = importlib.import_module("report_preprocessing")
    case = dict(id="a", track="oracle-red", noise_family_id="a", requested_duration=1800)
    timing = dict(case_id="a", method="walk-fit", bank="slow", noise="red1", raw_peaks=800,
                  preprocess_seconds=0.25, search_seconds=0.5, scoring_seconds=0.125)
    record = dict(profile_schema=1, read_seconds=0.5, prep_rss_before_bytes=200, prep_rss_peak_bytes=250,
                  peak_rss_bytes=500, peak_device_bytes=600, fft_device_resident_delta_bytes=0,
                  walk_fit_workspace_bytes=64, walk_solve_workspace_bytes=128, walk_block_samples=8192,
                  walk_white_variance=1., walk_step_variance=0.01, walk_fit_log_error=0.1,
                  manifest_token="test", input_fnv64="input", collection_floor=5.0,
                  false_tail_truncated=False, false_scores=[8., 7.])
    rows = report.profile_timings([case], {("a", "walk-fit"): record}, [timing])
    assert rows[0]["compute_seconds"] == 0.875
    assert rows[0]["prep_rss_increase_bytes"] == 50
    assert rows[0]["false_scores_json"] == "[8.0,7.0]"
    total, stratum = report.performance_by_stratum(rows)
    assert total["max_walk_scratch_bytes"] == 128
    assert stratum["max_peak_rss_bytes"] == 500
