"""Report paired preprocessing profiles from the v4 pulse suite."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from oracle_suite import check_completion, load_plan
from pulse_suite_extension import PERIOD_EDGES
from summarize_oracle_suite import evaluate, holdout_counts, recovery_by_stratum, write_report
from summarize_pulse_extension import BUDGETS, METHODS, check_status, load_case_measurements, stratum


PROFILE_METHODS = (*METHODS, "walk-fit")
WALK_METHODS = ("walk-fit", "walk-innov")
MEMORY_FIELDS = ("prep_rss_before_bytes", "prep_rss_peak_bytes", "peak_rss_bytes",
                 "peak_device_bytes", "fft_device_resident_delta_bytes")
WALK_FIELDS = ("walk_fit_workspace_bytes", "walk_solve_workspace_bytes", "walk_block_samples",
               "walk_white_variance", "walk_step_variance", "walk_fit_log_error")
LABELS = {"riptide": "Riptide", "presto": "PRESTO", "walk-fit": "Walk"}
NOISE_LABELS = {"white": "white", "red03": "0.3 Hz", "red1": "1 Hz", "red3": "3 Hz", "red10": "10 Hz"}
MIB = 1 << 20


def profile_runs(root, cases, token, shards, methods=PROFILE_METHODS):
    families = {}
    expected = Counter(families.setdefault(c["noise_family_id"], len(families)) % shards for c in cases)
    runs = []
    for method in methods:
        for index in range(shards):
            path = root / f"profile-{method}-{index}-of-{shards}.yaml"
            status = check_status(path, expected[index], token)
            if (status["method"], status["shard_index"], status["shard_count"]) != (method, index, shards):
                raise ValueError(f"mismatched profile shard: {path}")
            runs.append(status)
    return runs


def profile_timings(cases, measurements, timings):
    by_id = {c["id"]: c for c in cases}
    result = []
    for timing in timings:
        case_id, method = timing["case_id"], timing["method"]
        data = measurements[case_id, method]
        fields = {k: data[k] for k in (*MEMORY_FIELDS, "read_seconds")}
        if (data["profile_schema"] != 1 or any(not math.isfinite(x) or x < 0 for x in fields.values()) or
                not 0 < fields["prep_rss_before_bytes"] <= fields["peak_rss_bytes"] or
                not 0 < fields["prep_rss_peak_bytes"] <= fields["peak_rss_bytes"] or
                fields["peak_device_bytes"] <= 0):
            raise ValueError(f"invalid profile watermarks: {case_id}/{method}")
        if method in WALK_METHODS:
            fields.update({k: data[k] for k in WALK_FIELDS})
            blocked = method == "walk-fit"
            if (fields["walk_block_samples"] != (8192 if blocked else 0) or
                    fields["walk_fit_workspace_bytes"] <= 0 or
                    not 0 <= fields["walk_solve_workspace_bytes"] <= (16 * MIB if blocked else 0)):
                raise ValueError(f"invalid {method} profile: {case_id}")
        if method != "presto" and fields["fft_device_resident_delta_bytes"] != 0:
            raise ValueError(f"{method} must not allocate a preprocessing FFT")
        fields["prep_rss_increase_bytes"] = max(0, fields["prep_rss_peak_bytes"] - fields["prep_rss_before_bytes"])
        case = by_id[case_id]
        result.append(dict(**timing, **fields, requested_duration=case["requested_duration"],
                           track=case["track"], noise_family_id=case["noise_family_id"],
                           compute_seconds=sum(timing[f"{s}_seconds"] for s in ("preprocess", "search", "scoring")),
                           manifest_token=data["manifest_token"], input_fnv64=data["input_fnv64"],
                           collection_floor=data["collection_floor"],
                           false_tail_truncated=data["false_tail_truncated"],
                           false_scores_json=json.dumps(data["false_scores"], separators=(",", ":"), allow_nan=False)))
    return result


def performance_by_stratum(timings):
    groups = defaultdict(list)
    for row in timings:
        groups[row["method"], None].append(row)
        groups[row["method"], stratum(row)].append(row)
    result = []
    for (method, condition), rows in groups.items():
        entry = dict(method=method, projection="total" if condition is None else "bank+requested_duration+noise",
                     files=len(rows))
        if condition is not None:
            entry.update(dict(zip(("bank", "requested_duration", "noise"), condition)))
        for key in ("preprocess_seconds", "search_seconds", "scoring_seconds", "compute_seconds", "raw_peaks"):
            entry[f"median_{key}"] = median(r[key] for r in rows)
        for key in (*MEMORY_FIELDS, "prep_rss_increase_bytes"):
            entry[f"max_{key}"] = max(r[key] for r in rows)
        if method in WALK_METHODS:
            entry["max_walk_scratch_bytes"] = max(
                max(r["walk_fit_workspace_bytes"], r["walk_solve_workspace_bytes"]) for r in rows)
        result.append(entry)
    return result


def baseline_mismatches(before, after):
    records = ("targets", "false_scores", "false_total_above_floor", "raw_peaks", "grouped_candidates")
    return sum(any(old[k] != after[key][k] for k in records) for key, old in before.items())


def render_report(plan, recovery, holdouts, performance, runs, differences):
    cases = plan["cases"]
    all_strata = sorted({stratum(c) for c in cases})
    main_strata = {stratum(c) for c in cases if c["track"] == "oracle-red"}
    counts = Counter(c["role"] for c in cases)
    items = {(r["track"], r["method"], r["budget_per_observation"], r["projection"],
              r.get(r["projection"])): r for r in recovery
             if r["projection"] == "total" or r["projection"] in r}
    recover_groups = defaultdict(list)
    for r in recovery:
        if r["projection"] == "bank+requested_duration+noise":
            recover_groups[r["method"], r["budget_per_observation"], stratum(r)].append(r)
    metrics = {(r["method"], None if r["projection"] == "total" else stratum(r)): r for r in performance}
    false = defaultdict(list)
    for r in holdouts:
        false[r["method"], r["budget_per_observation"], stratum(r)].append(r["false_candidates"])

    def avg(rows):
        return "unresolved" if None in rows else f"{mean(rows):.3f}"

    def triple(vals):
        return "/".join(map(str, vals))

    def percent(r, name="fundamental_hits"):
        return f"{r[name]/r['sources']:.1%}"

    def title(s):
        return f"{s[0]} {s[1]} s {NOISE_LABELS[s[2]]}"

    def hits(r, name):
        return f"{r[name]:,}/{r['sources']:,} ({percent(r, name)})"

    lines = ["# V4 Preprocessing Comparison", "",
             f"{len(cases):,} inputs ({sum(c['bytes'] for c in cases)/1e9:.2f} GB), "
             f"{len(cases)*len(PROFILE_METHODS):,} searches, {sum(len(c['sources']) for c in cases):,} injections, "
             f"{counts['calibration']} pure-noise calibration "
             f"and {counts['holdout']} held-out pure-noise observations.",
             f"Same native CUDA FFA, same SNR {plan['detection_floor']:g} collection floor. "
             "Walk fits the model from each observation, applies the precision operator in place "
             "with 8,192 samples per block, then normalizes. The FFA score is unchanged.",
             f"Archived baseline checks: {2*len(cases)-differences:,}/{2*len(cases):,} exact matches "
             "for candidate counts, source scores, and stored noise tails.", "",
             "## Slow Red-Noise Main Group", "",
             "| Target false/obs | Method | Fundamental | Including harmonics | Measured false/obs |",
             "|---:|---|---:|---:|---:|"]
    for b in BUDGETS:
        for method in PROFILE_METHODS:
            r = items["oracle-red", method, b, "total", None]
            obs = [x for key in sorted(main_strata) for x in false[method, b, key]]
            lines.append(f"| {b:g} | {LABELS[method]} | {hits(r, 'fundamental_hits')} | "
                         f"{hits(r, 'harmonic_inclusive_hits')} | {avg(obs)} |")
    lines += ["", f"Main-group rates use {sum(c['role'] == 'holdout' and stratum(c) in main_strata for c in cases)} "
              "matched pure-noise holdouts. Cuts are fitted per method and bank/duration/noise stratum; "
              "targets and achieved rates can differ. Target 0.1 uses only one allowed false candidate "
              "per 12 calibration observations, so tail estimates at this target are noisy.",
              "", "## Recovery By Source Parameter", "",
              "Fundamental recovery. Entries within each cell follow the listed levels and use Riptide/PRESTO/Walk.",
              "", "| Main-group axis | Levels (sources) | Target 0.1 | Target 1 |", "|---|---|---|---|"]
    for field, label in (("target_snr", "Oracle SNR"), ("period_class", "Period (s)"), ("noise", "Knee"),
                         ("requested_duration", "Duration (s)"), ("duty_fwhm", "Duty (%)"),
                         ("scatter_ratio", "Scattering/P (%)"), ("dm_trial", "Trial DM"),
                         ("dm_offset", "DM offset (steps)"), ("shape", "Shape")):
        levels = {k[4] for k in items if k[:4] == ("oracle-red", "riptide", 1, field)}
        levels = sorted(levels)
        if field == "noise":
            names = [NOISE_LABELS[x] for x in levels]
        elif field == "period_class":
            edges = PERIOD_EDGES["slow"]
            names = [f"{edges[x]:g}-{edges[x+1]:g}" for x in levels]
        else:
            scale = 100 if field in ("duty_fwhm", "scatter_ratio") else 1
            names = [str(x) if isinstance(x, str) else f"{scale*x:g}" for x in levels]
        names = [f"{name} ({items['oracle-red', 'riptide', 1, field, x]['sources']:,})"
                 for name, x in zip(names, levels)]
        values = ["; ".join(triple(percent(items["oracle-red", m, budget, field, x]) for m in PROFILE_METHODS)
                            for x in levels) for budget in BUDGETS]
        lines.append(f"| {label} | {', '.join(names)} | {' | '.join(values)} |")
    lines += ["", "| Control group | Fundamental hits, target 0.1 | Fundamental hits, target 1 |",
              "|---|---|---|"]
    for track in ("white-reference", "red10-stress", "fixed-fluence", "retained"):
        n = items[track, "riptide", 1, "total", None]["sources"]
        values = [triple(items[track, m, budget, "total", None]["fundamental_hits"] for m in PROFILE_METHODS)
                  for budget in BUDGETS]
        lines.append(f"| {track} ({n} sources) | {' | '.join(values)} |")
    lines += ["", "## Observation Strata", "",
              "Recovery pools injections within each stratum. Triples use Riptide/PRESTO/Walk. "
              "Each false-candidate rate uses four holdouts disjoint from calibration.",
              "| Bank, duration, noise | Sources | Fundamental %, target 0.1 | Fundamental %, target 1 | "
              "Actual false/obs, target 0.1 | Actual false/obs, target 1 | Median prep ms | Median compute ms | "
              "Peak RSS MiB | Sampled peak GPU MiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in all_strata:
        recovery_cells = []
        n = sum(r["sources"] for r in recover_groups["riptide", 1, key])
        for budget in BUDGETS:
            recovery_cells.append(triple(
                f"{sum(r['fundamental_hits'] for r in recover_groups[m, budget, key])/n:.1%}"
                for m in PROFILE_METHODS))
        errors = triple(avg(false[m, BUDGETS[0], key]) for m in PROFILE_METHODS)
        errors_1 = triple(avg(false[m, BUDGETS[1], key]) for m in PROFILE_METHODS)
        prep, tt, rss, gpu = (
            triple(f"{metrics[m, key][field]*scale:.{digits}f}" for m in PROFILE_METHODS)
            for field, scale, digits in (("median_preprocess_seconds", 1000, 1),
                                         ("median_compute_seconds", 1000, 1),
                                         ("max_peak_rss_bytes", 1/MIB, 0),
                                         ("max_peak_device_bytes", 1/MIB, 0)))
        lines.append(f"| {title(key)} | {n} | {recovery_cells[0]} | {recovery_cells[1]} | {errors} | "
                     f"{errors_1} | {prep} | {tt} | {rss} | {gpu} |")
    pool = {b: triple(avg([x for key in all_strata for x in false[m, b, key]]) for m in PROFILE_METHODS)
            for b in BUDGETS}
    lines += ["", f"Across all {counts['holdout']} holdouts, measured false candidates per observation: "
              + "; ".join(f"target {b:g}: {rates}" for b, rates in pool.items()) + ".",
              "", "## Peak Memory And Timing", "",
              "| Method | Median prep/FFA/scoring ms | Median compute ms | Max prep RSS increase MiB | "
              "Max process RSS MiB | Sampled peak GPU MiB | FFT resident delta MiB |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for method in PROFILE_METHODS:
        row = metrics[method, None]
        tt = triple(f"{row[f'median_{s}_seconds']*1000:.2f}" for s in ("preprocess", "search", "scoring"))
        mm = [f"{row[k]/MIB:.2f}" for k in ("max_prep_rss_increase_bytes", "max_peak_rss_bytes",
                                             "max_peak_device_bytes", "max_fft_device_resident_delta_bytes")]
        lines.append(f"| {LABELS[method]} | {tt} | {row['median_compute_seconds']*1000:.2f} | "
                     f"{' | '.join(mm)} |")
    elapsed = [LABELS[m] + " " + triple(format(r["seconds"], ".2f") for r in runs if r["method"] == m)
               for m in PROFILE_METHODS]
    walk = metrics["walk-fit", None]
    pressure = ("slow", 3600, "red3")
    peak_note = ([f"At {title(pressure)}, median raw peaks above the collection floor (Riptide/PRESTO/Walk): "
                  + triple(f"{metrics[m, pressure]['median_raw_peaks']:,.0f}" for m in PROFILE_METHODS) + "."]
                 if pressure in all_strata else [])
    main = [items["oracle-red", m, 1, "total", None] for m in PROFILE_METHODS]
    deltas = [(main[-1]["fundamental_hits"] - r["fundamental_hits"]) * 100 / r["sources"] for r in main[:-1]]
    lines += ["", f"Walk peak solver/fit scratch payload: {walk['max_walk_scratch_bytes']:,} bytes "
              "(excluding the input, normalization and FFA buffers).",
              "Compute is prep + FFA (with transfer and peak collection) + scoring; excludes input reads and plan builds.",
              "RSS uses the Linux high-water mark. Device peaks use 5 ms sampling plus boundary samples "
              "on dedicated GPUs and include resident buffers and CUDA context; shorter transients may be missed.",
              "Parallel shard elapsed seconds: " + "; ".join(elapsed) + ".", *peak_note,
              f"At target 1, Walk main-group fundamental recovery differs by {deltas[0]:+.1f}/{deltas[1]:+.1f} "
              "percentage points from Riptide/PRESTO. This comparison does not exercise Walk's covariance-aware scorer.",
              "The synthetic strata are not fully crossed; per-source outcomes and both targets for every "
              "measured projection are in results.csv.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="verified v4 suite")
    parser.add_argument("profiles", type=Path, help="profile checkpoints")
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--generation-shards", type=int, default=2)
    args = parser.parse_args()
    if min(args.shards, args.generation_shards) < 1:
        parser.error("shard counts must be positive")
    plan, token = load_plan(args.directory)
    cases = plan["cases"]
    check_completion(args.directory, "generate", cases, token, args.generation_shards)
    runs = profile_runs(args.profiles, cases, token, args.shards)
    reference, _ = load_case_measurements(args.directory, plan, token)
    measurements, timings = load_case_measurements(
        args.directory, plan, token, root=args.profiles / "measurements", methods=PROFILE_METHODS)
    differences = baseline_mismatches(reference, measurements)
    timings = profile_timings(cases, measurements, timings)
    cuts, sources = evaluate(cases, measurements, PROFILE_METHODS)
    recovery = recovery_by_stratum(sources)
    holdouts = holdout_counts(cases, measurements, cuts)
    performance = performance_by_stratum(timings)
    summary = render_report(plan, recovery, holdouts, performance, runs, differences)
    rows = [dict(record_type="run", **r, manifest_sha256=plan["sha256"]) for r in runs]
    for kind, dataset in (("source", sources), ("recovery", recovery), ("calibration", cuts),
                          ("holdout", holdouts), ("timing", timings), ("performance", performance)):
        rows.extend(dict(record_type=kind, **r) for r in dataset)
    write_report(args.directory, rows, summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
