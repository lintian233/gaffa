"""Report blind recovery after calibration on the injected extension."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from pulse_suite_extension import ROLES, manifest_token, validate_plan
from summarize_pulse_suite import dump_csv, false_count, read_yaml, recovered, threshold


METHODS = ("riptide", "presto")
BUDGETS = (0.1, 1.0)


def stratum(case):
    return case["bank"], case["requested_duration"], case["noise"]


def check_status(path, count, token):
    status = read_yaml(path)
    if (not status["complete"] or status["files"] != count or status["tier"] != 30 or
            str(status["manifest_token"]) != token):
        raise ValueError(f"incomplete or stale run marker: {path}")
    return status


def load_measurements(directory, plan, token, shards):
    cases = plan["cases"]
    check_status(directory / "generate-30.yaml", len(cases), token)
    if shards == 1:
        run_times = [check_status(directory / "run-30.yaml", len(cases), token)["seconds"]]
    else:
        families = {}
        counts = Counter(families.setdefault(c["family_id"], len(families)) % shards for c in cases)
        run_times = []
        for i in range(shards):
            status = check_status(directory / f"run-30-shard-{i}-of-{shards}.yaml", counts[i], token)
            if (status["shard_index"], status["shard_count"]) != (i, shards):
                raise ValueError(f"incorrect shard marker for shard {i}")
            run_times.append(status["seconds"])
    measurements, timings = load_case_measurements(directory, plan, token)
    return measurements, timings, run_times


def load_case_measurements(directory, plan, token, *, root=None, methods=METHODS):
    cases = plan["cases"]
    root = root if root is not None else directory / "measurements"
    expected = {root / c["id"] / f"{method}.yaml" for c in cases for method in methods}
    actual = set(root.glob("*/*.yaml"))
    if actual != expected:
        raise ValueError(f"measurement set is incomplete or unexpected: {len(expected - actual)} missing, "
                         f"{len(actual - expected)} extra")
    measurements, timings = {}, []
    floor, tail = plan["detection_floor"], plan["candidate_tail"]
    for case in cases:
        case_id = case["id"]
        generated = read_yaml(directory / "generated" / f"{case_id}.yaml")
        if (generated["case_id"] != case_id or str(generated["manifest_token"]) != token or
                (directory / case["input_file"]).stat().st_size != case["bytes"]):
            raise ValueError(f"stale generation record: {case_id}")
        for method in methods:
            item = read_yaml(root / case_id / f"{method}.yaml")
            if (not item["complete"] or str(item["manifest_token"]) != token or
                    item["case_id"] != case_id or item["method"] != method or
                    item["input_fnv64"] != generated["input_fnv64"] or item["collection_floor"] != floor):
                raise ValueError(f"stale or mismatched search measurement: {case_id}/{method}")
            scores = item["false_scores"]
            nfalse = item["false_total_above_floor"]
            if (nfalse < 0 or len(scores) != min(nfalse, tail) or
                    sorted(scores, reverse=True) != scores or
                    any(not math.isfinite(x) or x < floor for x in scores) or
                    item["false_tail_truncated"] != (nfalse > tail)):
                raise ValueError(f"malformed unmatched candidate tail: {case_id}/{method}")
            targets = item["targets"]
            score_fields = ("fundamental_snr", "harmonic_snr", "decoy_minus_snr", "decoy_plus_snr")
            if ([t["source_index"] for t in targets] != [s["source_index"] for s in case["sources"]] or
                    any(t[k] is not None and (not math.isfinite(t[k]) or t[k] < floor)
                        for t in targets for k in score_fields)):
                raise ValueError(f"malformed target scores: {case_id}/{method}")
            measurements[case_id, method] = item
            timings.append(dict(case_id=case_id, bank=case["bank"], duration=case["duration"],
                                role=case["role"], noise=case["noise"], method=method,
                                **{k: item[k] for k in ("device_id", "build_stamp", "preprocess_seconds",
                                                       "search_seconds", "scoring_seconds", "plan_build_seconds",
                                                       "raw_peaks", "grouped_candidates", "false_total_above_floor")}))
    return measurements, timings


def burden(samples, cut):
    counts = [false_count(item, cut) for item in samples]
    limited = counts.count(None)
    lower_bound = mean(sum(x > cut for x in item["false_scores"]) for item in samples)
    return (None if limited else mean(counts), lower_bound, limited)


def evaluate(cases, measurements):
    groups = defaultdict(lambda: defaultdict(list))
    for case in cases:
        groups[stratum(case)][case["role"]].append(case)
    calibration, sources = [], []
    for (bank, duration, noise), group in sorted(groups.items()):
        for method in METHODS:
            train = [measurements[c["id"], method] for c in group[ROLES[0]]]
            blind = [measurements[c["id"], method] for c in group[ROLES[1]]]
            for budget in BUDGETS:
                cut, flags = threshold(train, budget)
                train_mean, _, _ = burden(train, cut)
                blind_mean, blind_lower_bound, blind_limited = burden(blind, cut)
                hits, any_hits, total = 0, 0, 0
                for case, item in zip(group[ROLES[1]], blind):
                    for source, target in zip(case["sources"], item["targets"]):
                        fundamental = recovered(target, cut)
                        any_match = recovered(target, cut, harmonics=True)
                        usable = [target[k] for k in ("decoy_minus_snr", "decoy_plus_snr")
                                  if target[k + "_usable"]]
                        hits += fundamental
                        any_hits += any_match
                        total += 1
                        sources.append(dict(case_id=case["id"], family_id=case["family_id"], bank=bank,
                                            requested_duration=duration, duration=case["duration"], noise=noise,
                                            method=method, budget_per_observation=budget, threshold=cut,
                                            **source, fundamental_snr=target["fundamental_snr"],
                                            harmonic_snr=target["harmonic_snr"], recovered_fundamental=int(fundamental),
                                            recovered_with_harmonics=int(any_match), decoy_trials=len(usable),
                                            decoy_hits=sum(x is not None and x > cut for x in usable)))
                calibration.append(dict(bank=bank, requested_duration=duration, noise=noise, method=method,
                                        budget_per_observation=budget, threshold=cut, calibration_files=len(train),
                                        blind_files=len(blind), calibration_unmatched_mean=train_mean,
                                        blind_unmatched_mean=blind_mean, blind_unmatched_lower_bound=blind_lower_bound,
                                        blind_tail_limited_files=blind_limited, blind_sources=total,
                                        fundamental_hits=hits, fundamental_recovery=hits / total,
                                        harmonic_inclusive_hits=any_hits, harmonic_inclusive_recovery=any_hits / total,
                                        flags=";".join(flags)))
    return calibration, sources


def aggregate(rows):
    def summarize(group):
        targets = sum(r["blind_sources"] for r in group)
        files = sum(r["blind_files"] for r in group)
        fundamental = sum(r["fundamental_hits"] for r in group)
        harmonic = sum(r["harmonic_inclusive_hits"] for r in group)
        limited = sum(r["blind_tail_limited_files"] for r in group)
        return dict(blind_sources=targets, fundamental_hits=fundamental, harmonic_inclusive_hits=harmonic,
                    fundamental_recovery=fundamental / targets, harmonic_inclusive_recovery=harmonic / targets,
                    balanced_fundamental_recovery=mean(r["fundamental_recovery"] for r in group),
                    blind_unmatched_mean=None if limited else
                    sum(r["blind_unmatched_mean"] * r["blind_files"] for r in group) / files,
                    blind_unmatched_lower_bound=
                    sum(r["blind_unmatched_lower_bound"] * r["blind_files"] for r in group) / files,
                    blind_tail_limited_files=limited, flagged_strata=sum(bool(r["flags"]) for r in group))

    return [dict(budget_per_observation=budget, method=method, noise=noise, **summarize(group))
            for budget in BUDGETS for method in METHODS for noise in ("all", "white", "red1", "red10")
            if (group := [r for r in rows if r["budget_per_observation"] == budget and r["method"] == method
                          and (noise == "all" or r["noise"] == noise)])]


def summarize(directory, shards):
    manifest = (directory / "manifest.json").read_bytes()
    plan = json.loads(manifest)
    validate_plan(plan)
    token = manifest_token(manifest)
    measurements, timings, run_times = load_measurements(directory, plan, token, shards)
    cuts, sources = evaluate(plan["cases"], measurements)
    results = aggregate(cuts)
    performance = {method: {k: median(r[k] for r in timings if r["method"] == method)
                             for k in ("preprocess_seconds", "search_seconds", "scoring_seconds")}
                   for method in METHODS}
    counts = Counter(c["role"] for c in plan["cases"])
    report = dict(complete=True, manifest_sha256=plan["sha256"], manifest_token=token,
                  files=len(plan["cases"]), searches=len(measurements), role_files=dict(counts),
                  input_bytes=sum(c["bytes"] for c in plan["cases"]), shard_seconds=run_times,
                  median_seconds=performance, recovery=results)
    dump_csv(directory / "calibration-30.csv", cuts)
    dump_csv(directory / "source-results-30.csv", sources)
    dump_csv(directory / "timings-30.csv", timings)
    dump_csv(directory / "recovery-30.csv", results)
    lines = ["# Injection Extension Search", "", f"Manifest SHA-256: {plan['sha256']}", "",
             f"Completed {report['files']} inputs and {report['searches']} searches on paired inputs.",
             f"Calibration: {counts[ROLES[0]]} files. Blind evaluation: {counts[ROLES[1]]} files.",
             "Worker elapsed seconds: " + ", ".join(f"{x:.2f}" for x in run_times) + ".", "",
             "## Blind recovery", "",
             "| Calibration budget/obs | Method | Noise | Fundamental | With harmonics | Blind unmatched/obs |",
             "|---:|---|---|---:|---:|---:|"]
    for row in results:
        exact = row["blind_unmatched_mean"]
        burden_text = (f"{exact:.3f}" if exact is not None else
                       f">= {row['blind_unmatched_lower_bound']:.3f} (tail limited)")
        lines.append(f"| {row['budget_per_observation']:g} | {row['method']} | {row['noise']} | "
                     f"{row['fundamental_recovery']:.2%} | {row['harmonic_inclusive_recovery']:.2%} | {burden_text} |")
    lines += ["", "Thresholds are fit on calibration injections only, separately per method, bank, duration and noise.",
              "Unmatched candidate counts on injected observations can include sidelobes and unmodeled harmonics; "
              "they are not a pure-noise false-alarm rate.",
              "Budget is a calibration target, not a claim that the held-out burden matches it.",
              "Recovery here is pooled over sources, including paired noise variants; no independent-source "
              "confidence intervals are claimed. Equal-stratum rates are in recovery-30.csv.",
              "Null target scores mean no matched candidate was recorded, not measured SNR zero.",
              "Calibration limits and off-target frequency controls are in the CSVs.", "",
              "## Artifacts", "", "- calibration-30.csv: cuts, actual blind burden and tail/floor/sparsity flags.",
              "- source-results-30.csv: blind source outcomes and decoys for both budget settings.",
              "- recovery-30.csv: pooled and equal-stratum recovery by method and noise.",
              "- timings-30.csv: elapsed components and peak counts for every search.", ""]
    (directory / "summary-30.md").write_text("\n".join(lines))
    (directory / "summary-30.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be positive")
    report = summarize(args.directory, args.shards)
    print(f"verified_files={report['files']} searches={report['searches']} report={args.directory / 'summary-30.md'}")


if __name__ == "__main__":
    main()
