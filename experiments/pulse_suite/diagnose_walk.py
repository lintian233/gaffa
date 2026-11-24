"""Compare precision weighting with fixed-trial rescoring and new blind innovations."""

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from oracle_suite import load_plan
from report_preprocessing import MIB, profile_runs, profile_timings
from summarize_oracle_suite import evaluate, holdout_counts, write_report
from summarize_pulse_extension import BUDGETS, load_case_measurements, stratum


METHODS = ("riptide", "presto", "walk-fit", "walk-innov")
PERIODS = ("0.5-2 s", "2-5 s", "5-20 s")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def archived_rows(directory):
    rows = defaultdict(list)
    for r in csv_rows(directory / "results.csv"):
        rows[r["record_type"]].append(r)
    return rows


def requests(plan, archived, token):
    fits = {r["case_id"]: r for r in archived["timing"] if r["method"] == "walk-fit"}
    groups = defaultdict(list)
    for c in plan["cases"]:
        if c["track"] == "oracle-red":
            for source in c["sources"]:
                groups[c["requested_duration"], c["noise"], source["period_class"]].append((c, source))
    rng = random.Random(9031)
    selected = []
    for (_, _, period), group in sorted(groups.items()):
        rng.shuffle(group)
        # Use different observations first. Include multiple sources only in sparse cells.
        occupancy = defaultdict(int)
        ordered = []
        for c, source in group:
            ordered.append((occupancy[c["id"]], c, source))
            occupancy[c["id"]] += 1
        ordered.sort(key=lambda entry: entry[0])
        for _, c, source in ordered[:4 if period == 2 else 2]:
            fit = fits[c["id"]]
            if fit["manifest_token"] != token:
                raise ValueError("archive and probe manifest disagree")
            selected.append(dict(case_id=c["id"], source_index=source["source_index"],
                                 input_fnv64=fit["input_fnv64"], white_variance=float(fit["walk_white_variance"]),
                                 step_variance=float(fit["walk_step_variance"])))
    return dict(manifest_token=token, targets=sorted(selected, key=lambda r: (r["case_id"], r["source_index"])))


def read_probes(path, request):
    found = set()
    rows = []
    fields = ("old_noise_sd", "fitted_noise_sd", "true_noise_sd", "numerator", "oracle_snr",
              "waveform_snr", "fundamental_gain")
    for r in csv_rows(path):
        key = r["case_id"], int(r["source_index"])
        if key in found or r["manifest_token"] != request["manifest_token"]:
            raise ValueError("duplicate or stale probe")
        found.add(key)
        r.update({field: float(r[field]) for field in fields})
        if any(not math.isfinite(r[field]) or r[field] <= 0 for field in fields):
            raise ValueError(f"invalid fixed-trial score: {key}")
        r.update(old_score=r["numerator"] / r["old_noise_sd"],
                 model_score=r["numerator"] / r["fitted_noise_sd"],
                 covariance_score=r["numerator"] / r["true_noise_sd"],
                 actual_to_old_sd=r["true_noise_sd"] / r["old_noise_sd"],
                 fitted_to_actual_sd=r["fitted_noise_sd"] / r["true_noise_sd"],
                 waveform_efficiency=r["waveform_snr"] / r["oracle_snr"])
        rows.append(r)
    if found != {(r["case_id"], r["source_index"]) for r in request["targets"]}:
        raise ValueError("missing fixed-trial probes")
    return rows


def render(probes, sources, holdouts, timings, runs, main_strata):
    lines = ["# Random Walk Attribution", "",
             "The archived Riptide, PRESTO and precision-filter scores are reused. Only innovations were rerun "
             "on all 1,228 v4 observations with the same native CUDA FFA, SNR 5 floor and pure-noise splits.", "",
             "## Fixed Trials", "",
             "Regenerate each clean injected waveform and freeze the archived noise fit. Choose the nearest FFA "
             "frequency and the native boxcar width and phase that maximize its precision-weighted response. "
             "Compare scores for that same boxcar with the native and true-noise denominators. True noise variance "
             "is computed with the suite's generating PSD and the finite weighted template. Waveform SNR uses "
             "the actual injected shape, with the same precision filter and true-noise denominator.", "",
             "| Period | N | Fundamental amplitude gain of Q | True/native noise SD | Fitted/true noise SD | "
             "Native score | Covariance score | Waveform SNR | Waveform/oracle |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, label in enumerate(PERIODS):
        group = [r for r in probes if int(r["period_class"]) == i]
        fields = ("fundamental_gain", "actual_to_old_sd", "fitted_to_actual_sd", "old_score",
                  "covariance_score", "waveform_snr", "waveform_efficiency")
        values = " | ".join(f"{median(r[k] for r in group):.3f}" for k in fields)
        lines.append(f"| {label} | {len(group)} | {values} |")
    lines += ["", "All cells are medians. This fixed-trial diagnostic uses injection truth and is not a blind detection rate.",
              "", "## Blind Recovery", "",
              "Counts retain the order Riptide/PRESTO/precision/innovations. Each main period group has 648 sources.",
              "| Period | Target 0.1, fundamental | Target 1, fundamental | Target 0.1, incl. harmonics | "
              "Target 1, incl. harmonics |", "|---|---|---|---|---|"]
    by_key = defaultdict(list)
    for r in sources:
        if r["track"] == "oracle-red":
            by_key[float(r["budget_per_observation"]), int(r["period_class"]), r["method"]].append(r)
    for i, label in enumerate(PERIODS):
        groups = ["/".join(str(sum(int(r[field]) for r in by_key[b, i, method])) for method in METHODS)
                  for field in ("recovered_fundamental", "recovered_with_harmonics") for b in BUDGETS]
        lines.append(f"| {label} | {' | '.join(groups)} |")
    lines += ["", "| Scope | Measured false/obs at target 0.1 | Measured false/obs at target 1 |",
              "|---|---:|---:|"]
    for label, subset in (("Main strata (24 holdouts)", main_strata), ("All (56 holdouts)", None)):
        cells = ["/".join(f"{mean(int(r['false_candidates']) for r in holdouts if r['method'] == method and float(r['budget_per_observation']) == b and (subset is None or stratum(r) in subset)):.3f}"
                          for method in METHODS) for b in BUDGETS]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines += ["", "## Resource Use", "",
              f"Innovations: median prep {1000*median(r['preprocess_seconds'] for r in timings):.2f} ms, "
              f"median compute {1000*median(r['compute_seconds'] for r in timings):.2f} ms; "
              f"peak process RSS {max(r['peak_rss_bytes'] for r in timings)/MIB:.2f} MiB, "
              f"sampled GPU peak {max(r['peak_device_bytes'] for r in timings)/MIB:.2f} MiB.",
              f"Model-fit scratch {max(r['walk_fit_workspace_bytes'] for r in timings):,} bytes; "
              "in-place whitening uses scalar state and zero allocated scratch. "
              "Two shard times in seconds: " + "/".join(f"{r['seconds']:.2f}" for r in runs) + ".",
              "Thresholds were calibrated separately per method. Achieved false rates differ; "
              "the 0.1 target uses a sparse calibration tail. No production code was changed.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--report", type=Path, help="new report directory; omit to select the fixed trials")
    args = parser.parse_args()
    plan, token = load_plan(args.suite)
    archived = archived_rows(args.suite)
    request = requests(plan, archived, token)
    if args.report is None:
        with (args.scratch / "probes.json").open("x", encoding="utf-8") as stream:
            json.dump(request, stream, indent=2, allow_nan=False)
        return
    if args.report.resolve() == args.suite.resolve():
        parser.error("the diagnostic report must not overwrite the archived comparison")
    probes = read_probes(args.scratch / "probes.csv", request)
    cases = plan["cases"]
    runs = profile_runs(args.scratch, cases, token, 2, methods=("walk-innov",))
    measurements, timings = load_case_measurements(args.suite, plan, token, root=args.scratch / "measurements",
                                                   methods=("walk-innov",))
    timings = profile_timings(cases, measurements, timings)
    fields = ("walk_white_variance", "walk_step_variance", "walk_fit_log_error")
    old = {r["case_id"]: r for r in archived["timing"] if r["method"] == "walk-fit"}
    if any(r["input_fnv64"] != old[r["case_id"]]["input_fnv64"] or
           any(r[k] != float(old[r["case_id"]][k]) for k in fields) for r in timings):
        raise ValueError("the archive and innovations must have identical input and fitted parameters")
    cuts, sources = evaluate(cases, measurements, ("walk-innov",))
    holdouts = holdout_counts(cases, measurements, cuts)
    main_strata = {stratum(c) for c in cases if c["track"] == "oracle-red"}
    previous_holdouts = [dict(r, requested_duration=int(r["requested_duration"])) for r in archived["holdout"]]
    summary = render(probes, sources + archived["source"], holdouts + previous_holdouts, timings, runs, main_strata)
    datasets = (("probe", probes), ("run", runs), ("timing", timings), ("calibration", cuts),
                ("holdout", holdouts), ("source", sources))
    rows = [dict(record_type=kind, **row) for kind, data in datasets for row in data]
    args.report.mkdir(parents=True, exist_ok=True)
    write_report(args.report, rows, summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
