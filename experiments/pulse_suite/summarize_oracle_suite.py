"""Report recovery at cuts fitted on independent pure-noise observations."""

import argparse
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from oracle_suite import check_completion, load_plan
from pulse_suite_extension import PERIOD_EDGES
from summarize_pulse_extension import BUDGETS, METHODS, burden, load_case_measurements, stratum
from summarize_pulse_suite import false_count, recovered, threshold


def evaluate(cases, measurements, methods=METHODS):
    groups = defaultdict(lambda: defaultdict(list))
    for case in cases:
        groups[stratum(case)][case["role"]].append(case)
    cuts, sources = [], []
    for (bank, seconds, noise), group in sorted(groups.items()):
        for method in methods:
            background, holdout, injected = [
                [measurements[c["id"], method] for c in group[role]]
                for role in ("calibration", "holdout", "injection-blind")]
            for budget in BUDGETS:
                cut, flags = threshold(background, budget)
                cal_mean, cal_lower, cal_limited = burden(background, cut)
                null_mean, null_lower, null_limited = burden(holdout, cut)
                coordinates = dict(bank=bank, requested_duration=seconds, noise=noise,
                                   method=method, budget_per_observation=budget, threshold=cut)
                cuts.append(dict(**coordinates, calibration_files=len(background), holdout_files=len(holdout),
                                 calibration_false_per_observation=cal_mean, calibration_lower_bound=cal_lower,
                                 calibration_tail_limited_files=cal_limited, holdout_false_per_observation=null_mean,
                                 holdout_lower_bound=null_lower, holdout_tail_limited_files=null_limited,
                                 flags=";".join(flags)))
                for case, item in zip(group["injection-blind"], injected):
                    labels = case.get("oracle_sources", [{}] * len(case["sources"]))
                    for source, target, label in zip(case["sources"], item["targets"], labels):
                        sources.append(dict(**coordinates, **{k: v for k, v in source.items() if k != "snr"},
                                            case_id=case["id"], track=case["track"],
                                            noise_family_id=case["noise_family_id"],
                                            white_snr=source["snr"], oracle_snr=label.get("oracle_snr"),
                                            fundamental_snr=target["fundamental_snr"],
                                            harmonic_snr=target["harmonic_snr"],
                                            recovered_fundamental=int(recovered(target, cut)),
                                            recovered_with_harmonics=int(recovered(target, cut, harmonics=True))))
    return cuts, sources


def recovery_by_stratum(sources):
    single_axes = ("bank", "requested_duration", "period_class", "noise", "target_snr", "snr_band",
                   "duty_fwhm", "duty_class", "scatter_ratio", "scatter_class", "dm_trial",
                   "dm_step", "dm_offset", "shape", "second_height")
    axes = ((), ("bank", "requested_duration", "noise"), ("noise", "scatter_ratio"),
            ("period_class", "noise"), *((axis,) for axis in single_axes))
    core = ("requested_duration", "period_class", "duty_class", "scatter_class", "target_snr")
    groups = defaultdict(list)
    for source in sources:
        context = source["track"], source["method"], source["budget_per_observation"]
        for fields in (*axes, core) if source["track"] == "oracle-red" else axes:
            if all(field in source for field in fields):
                groups[context, fields, tuple(source[field] for field in fields)].append(source)
    return [dict(track=track, method=method, budget_per_observation=budget,
                 projection="+".join(fields) or "total", **dict(zip(fields, values)),
                 sources=len(rows), independent_families=len({r["noise_family_id"] for r in rows}),
                 fundamental_hits=sum(r["recovered_fundamental"] for r in rows),
                 harmonic_inclusive_hits=sum(r["recovered_with_harmonics"] for r in rows))
            for ((track, method, budget), fields, values), rows in groups.items()]


def holdout_counts(cases, measurements, cuts):
    by_stratum = defaultdict(list)
    for c in cases:
        if c["role"] == "holdout":
            by_stratum[stratum(c)].append(c)
    rows = []
    for cut in cuts:
        key = cut["bank"], cut["requested_duration"], cut["noise"]
        method, threshold_snr = cut["method"], cut["threshold"]
        for c in by_stratum[key]:
            item = measurements[c["id"], method]
            rows.append(dict(bank=key[0], requested_duration=key[1], noise=key[2], method=method,
                             budget_per_observation=cut["budget_per_observation"], threshold=threshold_snr,
                             case_id=c["id"], false_candidates=false_count(item, threshold_snr),
                             false_lower_bound=sum(x > threshold_snr for x in item["false_scores"])))
    return rows


def render_report(cases, timings, run_seconds, recovery, holdouts, collection_floor):
    total_sources = sum(len(c["sources"]) for c in cases)
    count = Counter(c["role"] for c in cases)
    main_strata = {stratum(c) for c in cases if c["track"] == "oracle-red"}
    main_holdouts = sum(c["role"] == "holdout" and stratum(c) in main_strata for c in cases)
    lines = ["# GAFFA Pulse Search Results", "",
             f"{len(cases):,} inputs ({sum(c['bytes'] for c in cases)/1e9:.2f} GB), "
             f"{len(timings):,} searches, and {total_sources:,} injected sources.",
             f"Pure noise: {count['calibration']} calibration and {count['holdout']} holdout inputs.",
             f"Both methods use the same native CUDA FFA; candidate collection starts at SNR {collection_floor:g}.",
             "Cuts are fitted per method, bank, duration and noise level on pure calibration noise.", ""]
    totals = {(r["track"], r["method"], r["budget_per_observation"]): r
              for r in recovery if r["projection"] == "total"}

    def hits(row, field="fundamental_hits"):
        return f"{row[field]:,}/{row['sources']:,} ({row[field]/row['sources']:.1%})"

    lines += ["## Slow Red-Noise Main Group", "",
              "| False-candidate target/obs | Method | Fundamental | Including harmonics | Holdout false/obs |",
              "|---:|---|---:|---:|---:|"]
    for budget, method in itertools.product(BUDGETS, METHODS):
        row = totals["oracle-red", method, budget]
        observed = [r["false_candidates"] for r in holdouts if r["method"] == method and
                    r["budget_per_observation"] == budget and
                    (r["bank"], r["requested_duration"], r["noise"]) in main_strata]
        actual = "unresolved" if None in observed else f"{mean(observed):.3f}"
        lines.append(f"| {budget:g} | {method} | {hits(row)} | "
                     f"{hits(row, 'harmonic_inclusive_hits')} | {actual} |")
    lines += ["", f"Holdout rates above use {main_holdouts} pure-noise observations in the same strata.",
              "A common calibration target can yield different measured holdout rates.", "",
              "## Fundamental Recovery At Target 1", "",
              "| Condition | Riptide | PRESTO |", "|---|---:|---:|"]
    projections = [("target_snr", (6, 8, 10, 12), lambda x: f"Oracle SNR {x:g}"),
                   ("noise", ("red03", "red1", "red3"), lambda x: "Knee " + {
                       "red03": "0.3 Hz", "red1": "1 Hz", "red3": "3 Hz"}[x]),
                   ("period_class", range(3), lambda x: f"Period {PERIOD_EDGES['slow'][x]:g}-"
                    f"{PERIOD_EDGES['slow'][x+1]:g} s")]
    main = {(r["projection"], r.get(r["projection"]), r["method"]): r for r in recovery
            if r["track"] == "oracle-red" and r["budget_per_observation"] == 1}
    for field, levels, label in projections:
        for x in levels:
            r, p = (main[field, x, method] for method in METHODS)
            lines.append(f"| {label(x)} | {hits(r)} | {hits(p)} |")
    for track, label in (("white-reference", "White reference"), ("red10-stress", "10 Hz stress"),
                         ("fixed-fluence", "Fixed-fluence scattering"), ("retained", "Fast/middle controls")):
        r, p = (totals[track, method, 1] for method in METHODS)
        lines.append(f"| {label} | {hits(r)} | {hits(p)} |")
    lines += ["", "## Timing And Scope", "",
              f"Search shards: {', '.join(f'{x:.2f}' for x in run_seconds)} s. "
              "Parallel shard times are not additive.",
              "| Method | Median preprocess (ms) | Median FFA (ms) | Median scoring (ms) |",
              "|---|---:|---:|---:|"]
    for method in METHODS:
        rows = [r for r in timings if r["method"] == method]
        values = [1000 * median(r[f"{stage}_seconds"] for r in rows)
                  for stage in ("preprocess", "search", "scoring")]
        lines.append(f"| {method} | {values[0]:.2f} | {values[1]:.2f} | {values[2]:.2f} |")
    lines += ["", "Timings include saved pilot measurements. FFA timing includes data transfer and peak collection.",
              "This is a synthetic test; period and red-noise knee are not fully crossed. "
              "Control groups are reported separately.",
              "All source outcomes, measured strata, calibration, holdout counts, and timings are in results.csv.", ""]
    return "\n".join(lines)


def write_report(directory, rows, report):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    output = directory / "results.csv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    output = directory / "report.md"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(report, encoding="utf-8")
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shards", type=int, default=1, help="number of search shards")
    parser.add_argument("--generation-shards", type=int, default=1)
    args = parser.parse_args()
    if min(args.shards, args.generation_shards) < 1:
        parser.error("shard counts must be positive")
    directory = args.directory
    plan, token = load_plan(directory)
    check_completion(directory, "generate", plan["cases"], token, args.generation_shards)
    run_seconds = check_completion(directory, "run", plan["cases"], token, args.shards)
    measurements, timings = load_case_measurements(directory, plan, token)
    cuts, sources = evaluate(plan["cases"], measurements)
    recovery = recovery_by_stratum(sources)
    holdouts = holdout_counts(plan["cases"], measurements, cuts)
    rows = [dict(record_type="run", manifest_sha256=plan["sha256"], manifest_token=token,
                 files=len(plan["cases"]), searches=len(measurements))]
    for kind, dataset in (("calibration", cuts), ("holdout", holdouts), ("source", sources),
                          ("recovery", recovery), ("timing", timings)):
        rows.extend(dict(record_type=kind, **r) for r in dataset)
    report = render_report(plan["cases"], timings, run_seconds, recovery, holdouts, plan["detection_floor"])
    write_report(directory, rows, report)
    print(report, end="")


if __name__ == "__main__":
    main()
