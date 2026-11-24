"""Select and report the paired v4 detector pilot (5-20 s only)."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

from oracle_suite import load_plan
from summarize_oracle_suite import evaluate, holdout_counts, write_report
from summarize_pulse_extension import BUDGETS, read_yaml, stratum


WHITENERS = ("presto", "walk-innov")
BANKS = ("boxcar", "extra-widths", "extra-tails")
METHODS = tuple(f"{white}/{bank}" for white in WHITENERS for bank in BANKS)


def select(cases):
    by_group = defaultdict(list)
    for c in cases:
        if c["track"] == "oracle-red" and all(5 <= s["period"] <= 20 for s in c["sources"]):
            by_group[stratum(c)].append(c)
    rng = Random(12984)
    subset = [c for key, items in sorted(by_group.items())
              for c in rng.sample(items, min(8, len(items)))]
    subset += [c for c in cases if stratum(c) in by_group and c["role"] in ("calibration", "holdout")]
    return sorted(subset, key=lambda c: (c["requested_duration"], c["id"]))


def measure(suite, scratch, cases, plan, token):
    observations, timings = {}, []
    for c in cases:
        case = c["id"]
        original = read_yaml(suite / "generated" / (case + ".yaml"))
        for white in WHITENERS:
            r = read_yaml(scratch / white / (case + ".yaml"))
            if (r["case_id"], r["manifest_token"], r["input_fnv64"]) != (case, token, original["input_fnv64"]):
                raise ValueError(f"stale result for {case}/{white}")
            for bank in BANKS:
                m = f"{white}/{bank}"
                item = r[bank]
                scores = item["false_scores"]
                count = item["false_total_above_floor"]
                tail = plan["candidate_tail"]
                floor = plan["detection_floor"]
                if (item["collection_floor"] != floor or not item["complete"] or
                        not math.isfinite(item["detector_ms"]) or item["detector_ms"] <= 0 or
                        len(scores) != min(tail, count) or scores != sorted(scores, reverse=True) or
                        any(not math.isfinite(x) or x < floor for x in scores) or
                        item["false_tail_truncated"] != (count > tail) or
                        [p["source_index"] for p in item["targets"]] != [s["source_index"] for s in c["sources"]]):
                    raise ValueError(f"malformed result {case}/{m}")
                observations[case, m] = item
                timings.append(dict(case_id=case, method=m, bank=c["bank"], noise=c["noise"],
                                    requested_duration=c["requested_duration"], role=c["role"],
                                    input_fnv64=r["input_fnv64"], manifest_token=token,
                                    detector_ms=item["detector_ms"], collected_rows=item["raw_peaks"],
                                    grouped_candidates=item["grouped_candidates"],
                                    collection_floor=floor, false_tail_truncated=item["false_tail_truncated"],
                                    false_scores_json=json.dumps(scores, separators=(",", ":"), allow_nan=False)))
            baseline = r[BANKS[0]]["raw_peaks"]
            if any(r[bank]["raw_peaks"] < baseline for bank in BANKS[1:]):
                raise ValueError(f"extra templates removed above-floor rows: {case}/{white}")
    return observations, timings


def report(cases, timings, sources, holdouts):
    by_source, by_hold = defaultdict(list), defaultdict(list)
    durations = sorted({c["requested_duration"] for c in cases})
    lookup = {(r["case_id"], r["method"]): r["detector_ms"] for r in timings}
    for r in sources:
        by_source[r["method"], r["budget_per_observation"]].append(r)
    for r in holdouts:
        by_hold[r["method"], r["budget_per_observation"]].append(r["false_candidates"])
    observations = sum(c["role"] == "injection-blind" for c in cases)
    controls = len(cases) - observations
    n = sum(len(c["sources"]) for c in cases)
    lines = ["# V4 Detector Pilot", "",
             f"{len(cases)} observations ({observations} injections, {controls} noise-only), {n} injected sources. "
             "Six duration/noise strata, each with 12 calibration and four holdout cases. All phases on the native "
             "5-20 s frequency rows were searched. Each whitening arm evaluates all banks on the same GPU fold.",
             "Base: ten native boxcars. Widths: add boxcars of 16 and 34 bins. Tails: add two shapes of the same "
             "total widths, core floor(width/3) at height 1 and remaining bins at height 1/3. The same centered "
             "template norm and native noise scale are used throughout. The tails are fixed, with no refit by whitener.",
             "", "| Method | GPU detector ms 1800 s / 3600 s | Matched GPU time % vs base | "
             "Fundamental / incl. harmonics at 0.1 | Actual false/obs at 0.1 | "
             "Fundamental / incl. harmonics at 1 | Actual false/obs at 1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        base = method.split("/")[0] + "/boxcar"
        durations_ms = [median(r["detector_ms"] for r in timings if r["method"] == method and r["requested_duration"] == d)
                        for d in durations]
        speed = median(lookup[c["id"], method] / lookup[c["id"], base] - 1 for c in cases) * 100
        cells = []
        for b in BUDGETS:
            rows = by_source[method, b]
            actual = by_hold[method, b]
            f, h = (sum(r[k] for r in rows) for k in ("recovered_fundamental", "recovered_with_harmonics"))
            total = "unresolved" if None in actual else f"{sum(actual)}/{len(actual)} ({sum(actual)/len(actual):.3f})"
            cells.extend((f"{f}/{h}", total))
        lines.append(f"| {method} | {' / '.join(f'{x:.3f}' for x in durations_ms)} | {speed:+.1f}% | {' | '.join(cells)} |")
    lines += ["", "Thresholds use each bank's own calibration sample. Signal counts are paired; holdout counts are "
              "small and observed rates need not agree at the same nominal target.",
              "Times are CUDA event sums for the experimental scoring kernel (prefix + scan + one max per row), "
              "excluding fold, preprocessing, transfers and clustering. They do not measure native fused detection latency.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    plan, token = load_plan(args.suite)
    cases = select(plan["cases"])
    if args.report is None:
        with (args.scratch / "cases.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(manifest_token=token, cases=[c["id"] for c in cases]), stream, indent=2)
        print(f"selected {len(cases)} observations, {sum(len(c['sources']) for c in cases)} injected sources")
        return
    if args.report.resolve() == args.suite.resolve():
        parser.error("use a separate report directory")
    results, timings = measure(args.suite, args.scratch, cases, plan, token)
    calibration, sources = evaluate(cases, results, METHODS)
    holdouts = holdout_counts(cases, results, calibration)
    datasets = (("timing", timings), ("calibration", calibration), ("source", sources), ("holdout", holdouts))
    rows = [dict(record_type=kind, **r) for kind, table in datasets for r in table]
    summary = report(cases, timings, sources, holdouts)
    args.report.mkdir(parents=True, exist_ok=True)
    write_report(args.report, rows, summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
