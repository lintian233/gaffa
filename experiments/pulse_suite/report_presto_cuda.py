"""Report the all-device PRESTO parity and microbatch experiment."""

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import mean, median

from oracle_suite import load_plan
from report_preprocessing import MIB, profile_runs
from summarize_oracle_suite import evaluate, holdout_counts, write_report
from summarize_pulse_extension import BUDGETS, load_case_measurements, stratum


SHAPES = (3515625, 5785639, 7031250, 9175040, 37500000)
BATCHES = (1, 2, 4, 8)
METHODS = ("presto", "presto-gpu")
SWEEP_FIELDS = ("nsamples", "tsamp", "batch", "device_id", "reps", "plan_ms", "median_ms", "min_ms", "max_ms",
                "msamples_per_second", "center_ms", "r2c_ms", "median_bands_ms", "scale_ms", "c2r_ms", "normalise_ms",
                "input_bytes", "spectrum_bytes", "fft_work_bytes", "band_bytes", "stats_bytes", "baseline_bytes",
                "allocated_bytes", "peak_device_bytes")
VALIDATION_FIELDS = ("spectra", "time_rows", "invalid_cases", "max_spectrum_error", "max_time_error", "max_relative_rms")


def numeric_rows(path, fields, integer):
    with path.open(newline="") as inp:
        for row in csv.reader(inp):
            if len(row) != len(fields):
                raise ValueError(f"wrong column count: {path}")
            values = {key: (int(value) if key in integer else float(value)) for key, value in zip(fields, row)}
            if any(not math.isfinite(value) or value < 0 for value in values.values()):
                raise ValueError(f"negative/nonfinite values: {path}")
            yield values


def sweep(scratch):
    integer = {f for f in SWEEP_FIELDS if f.endswith("_bytes")} | {"nsamples", "batch", "device_id", "reps"}
    rows = [r for p in sorted(scratch.glob("sweep-*.txt")) for r in numeric_rows(p, SWEEP_FIELDS, integer)]
    if Counter((r["nsamples"], r["batch"]) for r in rows) != Counter((n, b) for n in SHAPES for b in BATCHES):
        raise ValueError("unpaired microbatch sweep")
    for r in rows:
        if (not 0 < r["min_ms"] <= r["median_ms"] <= r["max_ms"] or
                not r["baseline_bytes"] <= r["allocated_bytes"] <= r["peak_device_bytes"] or
                r["input_bytes"] != 4 * r["nsamples"] * r["batch"] or
                r["spectrum_bytes"] != 8 * (r["nsamples"] // 2 + 1) * r["batch"] or
                not math.isclose(r["msamples_per_second"], r["nsamples"] * r["batch"] /
                                 (1000 * r["median_ms"]), rel_tol=1e-9)):
            raise ValueError(f"invalid microbatch row {r}")
        r["peak_delta_bytes"] = r["peak_device_bytes"] - r["baseline_bytes"]
        r["workspace_payload_bytes"] = sum(r[f] for f in ("spectrum_bytes", "fft_work_bytes", "band_bytes", "stats_bytes"))
    return sorted(rows, key=lambda r: (r["nsamples"], r["batch"]))


def transfer_counts(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        transfers = db.execute("SELECT copyKind, COUNT(*), SUM(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind")
        rows = [dict(copy_kind=kind, copies=count, transfer_bytes=size) for kind, count, size in transfers]
    if [(r["copy_kind"], r["copies"], r["transfer_bytes"]) for r in rows] != [(2, 3, 12)]:
        raise ValueError(f"unexpected memory transfers in the captured path: {rows}")
    return rows


def compare_scores(cases, measurements):
    result = []
    for c in cases:
        cid = c["id"]
        a, b = (measurements[cid, method] for method in METHODS)
        fields = ("fundamental_snr", "harmonic_snr", "decoy_plus_snr", "decoy_minus_snr")
        paired = [(l[k], r[k]) for l, r in zip(a["targets"], b["targets"]) for k in fields]
        target_diff = max((abs(u-v) for u, v in paired if u is not None and v is not None), default=0)
        presence = sum((u is None) != (v is None) for u, v in paired)
        tail_diff = max((abs(u-v) for u, v in zip(a["false_scores"], b["false_scores"])), default=0)
        result.append(dict(case_id=cid, bank=c["bank"], role=c["role"], noise=c["noise"],
                           input_fnv64=b["input_fnv64"], requested_duration=c["requested_duration"],
                           max_target_score_delta=target_diff, target_presence_changes=presence,
                           max_sorted_noise_score_delta=tail_diff,
                           raw_peak_delta=b["raw_peaks"] - a["raw_peaks"],
                           grouped_candidate_delta=b["grouped_candidates"] - a["grouped_candidates"],
                           noise_candidate_delta=b["false_total_above_floor"] - a["false_total_above_floor"]))
    return result


def render(rows, checks, transfers, parity, runs, cases, sources, holdouts, times):
    lines = ["# All-GPU PRESTO", "",
             "CUDA 12.8, two RTX 4090 cards. Sweep inputs are deterministic device-generated float rows; lengths "
             "include all three distinct v4 lengths, the earlier 5,785,639-sample observation shape and a "
             "3,600 s / 96 us stress case. Two warm-ups and nine timed runs per configuration, fresh process per shape/batch.",
             "| Samples/DM | B | Cold prepare ms | Hot ms | Gsample/s | FFT work MiB | GPU peak increase MiB |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['nsamples']:,} | {r['batch']} | {r['plan_ms']:.2f} | {r['median_ms']:.3f} | "
                     f"{r['msamples_per_second']/1000:.2f} | {r['fft_work_bytes']/MIB:.1f} | "
                     f"{r['peak_delta_bytes']/MIB:.0f} |")
    lines += ["", "Hot time includes demeaning, R2C, exact band medians, spectral scaling, C2R and normalization. "
              "It excludes initialization, input generation, and host status reads. Peak increase includes input, "
              "FFT plans and work buffers above the initialized process baseline; sampled every 5 ms plus boundaries.",
              "", "## Validation", "",
              f"Spectrum direct parity: {checks['spectra']} rows, max absolute difference {checks['max_spectrum_error']:.3g}. "
              f"Time-domain parity: {checks['time_rows']} rows, max absolute difference {checks['max_time_error']:.3g}, "
              f"max relative RMS {checks['max_relative_rms']:.3g}. Rejected {checks['invalid_cases']} invalid inputs.",
              f"Nsight on N=7,031,250, B=4: three hot calls, zero H2D, {transfers[0]['transfer_bytes']} bytes D2H "
              "(one scalar status per call), no spectrum copies.",
              f"Native FFA parity on {len(parity):,} v4 inputs against the archived PRESTO run. "
              f"Max matched source/decoy score difference: {max(r['max_target_score_delta'] for r in parity):.3g}; "
              f"max difference in sorted unmatched scores: {max(r['max_sorted_noise_score_delta'] for r in parity):.3g}. "
              f"Source/decoy presence changes: {sum(r['target_presence_changes'] for r in parity)}. "
              f"Raw peak count changes: {sum(r['raw_peak_delta'] != 0 for r in parity)} cases; "
              f"grouped candidate count changes: {sum(r['grouped_candidate_delta'] != 0 for r in parity)} cases.",
              "", "| Scope | Target false/obs | Fundamental CPU / GPU | Including harmonics CPU / GPU | "
              "Measured false/obs CPU / GPU |", "|---|---:|---:|---:|---:|"]
    main_strata = {stratum(c) for c in cases if c["track"] == "oracle-red"}
    for main in (True, False):
        for budget in BUDGETS:
            f, h, bad = [], [], []
            for method in METHODS:
                selected = [r for r in sources if r["budget_per_observation"] == budget and r["method"] == method
                            and (not main or r["track"] == "oracle-red")]
                f.append(sum(r["recovered_fundamental"] for r in selected))
                h.append(sum(r["recovered_with_harmonics"] for r in selected))
                bad.append(mean(r["false_candidates"] for r in holdouts if r["budget_per_observation"] == budget
                                and r["method"] == method and (not main or stratum(r) in main_strata)))
            lines.append(f"| {'Main' if main else 'All'} ({len(selected):,} injected sources) | {budget:g} | "
                         f"{f[0]}/{f[1]} | {h[0]}/{h[1]} | {bad[0]:.3f}/{bad[1]:.3f} |")
    prep = {m: 1000 * median(r["preprocess_seconds"] for r in times if r["method"] == m) for m in METHODS}
    comp = {m: 1000 * median(r["preprocess_seconds"] + r["search_seconds"] + r["scoring_seconds"]
                             for r in times if r["method"] == m) for m in METHODS}
    lines += ["", f"V4 paired CPU/GPU PRESTO medians: prep {prep['presto']:.2f}/{prep['presto-gpu']:.2f} ms; "
              f"prep + FFA + scoring {comp['presto']:.2f}/{comp['presto-gpu']:.2f} ms. Initial GPU upload is "
              "included in GPU prep and CPU FFA, so compare pipeline sums for an equivalent boundary.",
              "GPU PRESTO shard walls: " + "/".join(f"{r['seconds']:.2f}" for r in runs) + " s. "
              "The reference CPU PRESTO archive was not rerun; FFA and production code are unchanged.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.suite.resolve():
        parser.error("choose a separate output directory")
    plan, token = load_plan(args.suite)
    cases = plan["cases"]
    rows = sweep(args.scratch)
    checks, = numeric_rows(args.scratch / "self-test.txt", VALIDATION_FIELDS, set(VALIDATION_FIELDS[:3]))
    transfers = transfer_counts(args.scratch / "hot.sqlite")
    runs = profile_runs(args.scratch, cases, token, 2, methods=("presto-gpu",))
    old, old_times = load_case_measurements(args.suite, plan, token)
    new, new_times = load_case_measurements(args.suite, plan, token, root=args.scratch / "measurements",
                                             methods=("presto-gpu",))
    measurements = old | new
    parity = compare_scores(cases, measurements)
    cuts, sources = evaluate(cases, measurements, METHODS)
    holdouts = holdout_counts(cases, measurements, cuts)
    times = [r for r in old_times if r["method"] == "presto"] + new_times
    requested_duration = {c["id"]: c["requested_duration"] for c in cases}
    for r in times:
        record = measurements[r["case_id"], r["method"]]
        r.update(input_fnv64=record["input_fnv64"], false_scores_json=json.dumps(record["false_scores"], separators=(",", ":")),
                 peak_rss_bytes=record.get("peak_rss_bytes"), peak_device_bytes=record.get("peak_device_bytes"),
                 requested_duration=requested_duration[r["case_id"]], manifest_token=token,
                 false_tail_truncated=record["false_tail_truncated"], collection_floor=record["collection_floor"])
    summary = render(rows, checks, transfers, parity, runs, cases, sources, holdouts, times)
    datasets = (("throughput", rows), ("validation", [checks]), ("trace", transfers), ("parity", parity),
                ("run", runs), ("calibration", cuts), ("source", sources), ("holdout", holdouts), ("timing", times))
    results = [dict(record_type=key, **entry) for key, values in datasets for entry in values]
    args.output.mkdir(parents=True, exist_ok=True)
    write_report(args.output, results, summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
