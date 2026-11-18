"""Validate and report a completed tier, without pooling diagnostics into sensitivity."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml


def read_yaml(path):
    return yaml.load(path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def false_count(sample, cut):
    if cut < sample["collection_floor"]:
        return None
    scores = sample["false_scores"]
    if sample["false_tail_truncated"] and scores and cut <= scores[-1]:
        return None
    return sum(x > cut for x in scores)


def threshold(samples, budget):
    if not samples or not math.isfinite(budget) or budget <= 0:
        raise ValueError("invalid calibration sample or false-candidate budget")
    floors = {s["collection_floor"] for s in samples}
    if len(floors) != 1:
        raise ValueError("mixed collection floors")
    floor = floors.pop()
    if not math.isfinite(floor):
        raise ValueError("nonfinite collection floor")
    values = sorted((float(x) for s in samples for x in s["false_scores"]), reverse=True)
    if not all(math.isfinite(x) and x >= floor for x in values):
        raise ValueError("nonfinite or inconsistent candidate scores")
    allowed = math.floor(budget * len(samples))
    flags = []
    if budget * len(samples) < 5:
        flags.append("sparse_tail")
    if len(values) <= allowed:
        cut = float(floor)
        flags.append("floor_limited")
    elif allowed == 0:
        cut = math.nextafter(values[0], math.inf)
    elif values[allowed - 1] == values[allowed]:
        cut = math.nextafter(values[allowed], math.inf)
    else:
        cut = (values[allowed - 1] + values[allowed]) / 2
    if any(false_count(s, cut) is None for s in samples):
        flags.append("tail_limited")
    return cut, flags


def recovered(target, cut, harmonics=False):
    score = target["fundamental_snr"]
    value = score is not None and score > cut
    if harmonics:
        score = target["harmonic_snr"]
        value |= score is not None and score > cut
    return bool(value)


def wilson(successes, total):
    if total <= 0:
        return math.nan, math.nan
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def dump_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paired_interval(cases, measurements, budget, role, replicates):
    """Resample a complete white/red family AND re-estimate each threshold."""
    groups = defaultdict(lambda: defaultdict(dict))
    for c in cases:
        if c["kind"] == "main" and c["role"] in {"calibration", role}:
            groups[c["bank"], c["requested_duration"]][c["family_id"]][c["noise"]] = c
    rng = random.Random(672310)
    values = []
    for _ in range(replicates):
        deltas = []
        for families in groups.values():
            calibration = [f for f in families.values() if next(iter(f.values()))["role"] == "calibration"]
            evaluation = [f for f in families.values() if next(iter(f.values()))["role"] == role]
            if not calibration or not evaluation:
                raise ValueError("missing independent calibration or evaluation families")
            sampled_cal = rng.choices(calibration, k=len(calibration))
            sampled_eval = rng.choices(evaluation, k=len(evaluation))
            for noise in ("white", "red1", "red10"):
                rates = []
                for method in ("riptide", "presto"):
                    cal = [measurements[f[noise]["id"], method] for f in sampled_cal]
                    cut, flags = threshold(cal, budget)
                    if "tail_limited" in flags or "floor_limited" in flags:
                        return None
                    targets = [t for f in sampled_eval for t in measurements[f[noise]["id"], method]["targets"]]
                    rates.append(sum(recovered(t, cut) for t in targets) / len(targets))
                deltas.append(rates[1] - rates[0])
        values.append(float(np.mean(deltas)))
    if not values:
        return None
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def summarize(directory, tier=10, bootstrap=300, plots=False):
    import pulse_suite

    plan = json.loads((directory / "manifest.json").read_text())
    if plan.get("design") == "injection-extension-v1":
        raise ValueError("the legacy report requires pure-noise splits; use report-pulse-extension")
    pulse_suite.validate_plan(plan)
    cases = pulse_suite.select_cases(plan, tier)
    status = read_yaml(directory / f"run-{tier}.yaml")
    generated_status = read_yaml(directory / f"generate-{tier}.yaml")
    if not status["complete"] or not generated_status["complete"] or status["files"] != len(cases):
        raise ValueError("tier run is incomplete")
    token = status["manifest_token"]
    if generated_status["manifest_token"] != token:
        raise ValueError("generation and search manifests differ")
    manifest_text = (directory / "manifest.json").read_bytes()
    number = 14695981039346656037
    for byte in manifest_text:
        number = ((number ^ byte) * 1099511628211) & ((1 << 64) - 1)
    if token != f"{number:016x}":
        raise ValueError("measurement manifest token is stale")
    measurements = {}
    integrity, timings, reference = [], [], []
    warnings = set()
    total_bytes = 0
    for c in cases:
        path = directory / c["input_file"]
        if path.stat().st_size != c["bytes"]:
            raise ValueError(f"wrong input length: {c['id']}")
        total_bytes += c["bytes"]
        generated = read_yaml(directory / "generated" / f"{c['id']}.yaml")
        if generated["manifest_token"] != token:
            raise ValueError("stale generation record")
        integrity.append(dict(case_id=c["id"], bytes=c["bytes"], sha256=sha256(path)))
        for method in ("riptide", "presto"):
            item = read_yaml(directory / "measurements" / c["id"] / f"{method}.yaml")
            if (not item["complete"] or item["manifest_token"] != token or item["case_id"] != c["id"]
                    or item["input_fnv64"] != generated["input_fnv64"] or item["method"] != method):
                raise ValueError("unpaired, stale, or incomplete measurement")
            if len(item["targets"]) != len(c["sources"]):
                raise ValueError("missing target measurements")
            scores = item["false_scores"]
            if (scores != sorted(scores, reverse=True) or
                    not all(math.isfinite(x) and x >= item["collection_floor"] for x in scores) or
                    item["false_total_above_floor"] < len(scores) or
                    item["false_tail_truncated"] != (item["false_total_above_floor"] > len(scores))):
                raise ValueError("malformed or inconsistently truncated false-candidate tail")
            measurements[c["id"], method] = item
            timings.append(dict(case_id=c["id"], bank=c["bank"], duration=c["duration"],
                role=c["role"], noise=c["noise"], method=method,
                preprocess_seconds=item["preprocess_seconds"], search_seconds=item["search_seconds"],
                scoring_seconds=item["scoring_seconds"], plan_build_seconds=item["plan_build_seconds"],
                raw_peaks=item["raw_peaks"], grouped_candidates=item["grouped_candidates"],
                false_total=item["false_total_above_floor"]))
            if c["kind"] == "reference":
                for source, target, info in zip(c["sources"], item["targets"], generated["source_stats"]):
                    reference.append(dict(case_id=c["id"], parent_id=c["parent_id"], bank=c["bank"],
                        noise=c["noise"], method=method, source_index=source["source_index"],
                        period=source["period"], expected_white_snr=info["expected_white_snr"],
                        input_reference_snr=source["snr"], fundamental_snr=target["fundamental_snr"],
                        harmonic_snr=target["harmonic_snr"]))
    if total_bytes >= tier * 10**9:
        raise ValueError("materialized tier exceeds the input budget")
    # A selected tier must never silently materialize a larger tier.
    expected_paths = {c["input_file"] for c in cases}
    extras = {str(p.relative_to(directory)) for p in (directory / "inputs").glob("*.f32")} - expected_paths
    if extras:
        warnings.add("additional_tier_inputs_exist")
    main = [c for c in cases if c["kind"] == "main"]
    grouped = defaultdict(list)
    for c in main:
        grouped[c["bank"], c["requested_duration"], c["noise"]].append(c)
    calibration_rows, source_rows, aggregate = [], [], []
    for budget in (0.1, 1.0):
        strata_rates = defaultdict(list)
        unsupported = False
        for key, group in sorted(grouped.items()):
            for method in ("riptide", "presto"):
                cal = [measurements[c["id"], method] for c in group if c["role"] == "calibration"]
                hold = [measurements[c["id"], method] for c in group if c["role"] == "holdout"]
                if not hold:
                    raise ValueError("missing independent noise holdout")
                cut, flags = threshold(cal, budget)
                counts = [false_count(item, cut) for item in hold]
                valid = all(x is not None for x in counts)
                if not valid:
                    flags.append("holdout_tail_limited")
                unsupported |= bool(flags)
                warnings.update(flags)
                successes = sum(x > 0 for x in counts) if valid else 0
                lo, hi = wilson(successes, len(hold)) if valid else (None, None)
                calibration_rows.append(dict(bank=key[0], requested_duration=key[1], noise=key[2],
                    method=method, false_budget=budget, threshold=cut, calibration_n=len(cal),
                    holdout_n=len(hold), training_false_mean=np.mean([false_count(x, cut) for x in cal])
                    if "tail_limited" not in flags else None,
                    holdout_false_mean=float(np.mean(counts)) if valid else None,
                    holdout_any_false=successes / len(hold) if valid else None,
                    any_false_probability_low=lo, any_false_probability_high=hi, flags=";".join(flags)))
                for role in ("statistical", "diagnostic"):
                    selected = [c for c in group if c["role"] == role]
                    outcomes = []
                    for c in selected:
                        item = measurements[c["id"], method]
                        for source, target in zip(c["sources"], item["targets"]):
                            outcome = recovered(target, cut)
                            outcomes.append(outcome)
                            decoy_trials = sum(target.get(label + "_usable", False)
                                               for label in ("decoy_minus_snr", "decoy_plus_snr"))
                            decoy_hits = sum(target.get(label + "_usable", False)
                                and target.get(label) is not None and target[label] > cut
                                for label in ("decoy_minus_snr", "decoy_plus_snr"))
                            source_rows.append(dict(case_id=c["id"], family_id=c["family_id"],
                                design_id=source["design_id"], role=role, bank=c["bank"],
                                requested_duration=c["requested_duration"], noise=c["noise"], method=method,
                                false_budget=budget, source_index=source["source_index"], period=source["period"],
                                duty_fwhm=source["duty_fwhm"], dm_true=source["dm_true"],
                                scatter_ratio=source["scatter_ratio"], injected_snr=source["snr"],
                                threshold=cut, fundamental_snr=target["fundamental_snr"],
                                harmonic_snr=target["harmonic_snr"], recovered=int(outcome),
                                recovered_any=int(recovered(target, cut, harmonics=True)),
                                below_collection_floor=target["fundamental_snr"] is None,
                                decoy_trials=decoy_trials, decoy_hits=decoy_hits,
                                stratum_weight=1 / (6 * len(selected))))
                    if outcomes:
                        strata_rates[role, method].append(float(np.mean(outcomes)))
        for role in ("statistical", "diagnostic"):
            a = float(np.mean(strata_rates[role, "riptide"]))
            b = float(np.mean(strata_rates[role, "presto"]))
            ci = None if unsupported else paired_interval(main, measurements, budget, role, bootstrap)
            aggregate.append(dict(role=role, false_budget=budget, riptide=a, presto=b,
                                  presto_minus_riptide=b-a, difference_interval=ci,
                                  calibrated_comparison_supported=not unsupported and ci is not None))
    actual_coverage = pulse_suite.coverage(plan, tier)
    dump_csv(directory / f"coverage-materialized-{tier}.csv", actual_coverage)
    for name, rows in [("checksums", integrity), ("timings", timings), ("calibration", calibration_rows),
                       ("source-results", source_rows), ("references", reference)]:
        dump_csv(directory / f"{name}-{tier}.csv", rows)
    metadata = dict(tier=tier, manifest_sha256=plan["sha256"], input_files=len(cases),
        input_bytes=total_bytes, paired_observations=len(cases), individual_searches=len(timings),
        generated_seconds=generated_status["seconds"], search_wall_seconds=status["seconds"],
        raw_responses=sum(t["raw_peaks"] for t in timings), warnings=sorted(warnings), aggregate=aggregate,
        methods="same input bytes; running-median 5s+normalize vs PRESTO whitening+normalize",
        false_metric="mean unmatched Fourier-cell candidates per complete observation, NOT P(any false)",
        phase_coordinates="same observation, no acceleration/jerk/snap",
        bootstrap_policy="paired noise families and recalibrated thresholds; suppressed if sparse/censored",
        deferred=plan["deferred"])
    (directory / f"summary-{tier}.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    lines = [f"# Pulse Suite {tier} GB Validation", "",
        f"Inputs: {len(cases)} files, {total_bytes/1e9:.4f} GB; paired comparisons: {len(cases)}; individual searches: {len(timings)}.",
        f"Generation wall time: {generated_status['seconds']:.2f} s; search wall time: {status['seconds']:.2f} s.",
        f"Manifest SHA-256: {plan['sha256']}", "",
        "## Scope", "",
        "900/1800/3600 s, 10 ms-20 s, three sampling/FFA-depth banks. Synthetic 1D post-dedispersion signals.",
        "Finite channels, residual DM, periodic scattering, sample integration, six separated sources per injection.",
        "Main injection SNR is measured against a finite-window zero-mean unit-L2 template in unit white noise.",
        "This controls waveform difficulty; it is NOT fixed-flux sensitivity versus DM or a Galactic population.",
        "Reference integrations preserve the same physical signal and noise, without restoring SNR.", "",
        "## Main Input Storage", "",
        "| Bank | Sample time (us) | Files | Input GB |", "|---|---:|---:|---:|", *[
            f"| {bank} | {pulse_suite.BANKS[bank]['tsamp']*1e6:.3f} | "
            f"{sum(c['bank']==bank for c in main)} | "
            f"{sum(c['bytes'] for c in main if c['bank']==bank)/1e9:.4f} |"
            for bank in pulse_suite.BANKS], "",
        "## Balanced Recovery (Descriptive Pilot Estimates)", "",
        "Each bank/duration/noise stratum has equal weight. Statistical and diagnostic cohorts stay separate.",
        "| Cohort | False budget/obs | Riptide | PRESTO | Difference | Confirmatory comparison supported |",
        "|---|---:|---:|---:|---:|---|"]
    for item in aggregate:
        lines.append(f"| {item['role']} | {item['false_budget']:g} | {item['riptide']:.3f} | "
                     f"{item['presto']:.3f} | {item['presto_minus_riptide']:+.3f} | "
                     f"{item['calibrated_comparison_supported']} |")
    lines += ["", "## Calibration Limits", "",
        "Thresholds target mean false CANDIDATES per observation, independently in each stratum.",
        "Each file searches ONE period bank. Three per-bank budgets are not one full-range false-alarm budget.",
        "P(any false), with Wilson intervals, is a separate holdout diagnostic and is not the calibration metric.",
        "Sparse calibration tails (<5 expected false candidates), reporting floors, or truncated tails disable",
        "confirmatory aggregate intervals. A missing target score is censored below the collection floor, not zero.",
        "Low-FAR precision cannot be claimed from this small tier. Recovery differences alone do not establish a winner.",
        "The common candidate product is best response per fixed [k/T,(k+1)/T) Fourier cell; no backend reduction.",
        "Fundamental tolerance is 0.5/T Hz. Harmonics/subharmonics 2-4 are separate; phase-known folding is not scored.",
        "Candidate-flood chance coincidences require caution; no measured recovery is automatically true sensitivity.",
        "", "Warnings: " + (", ".join(sorted(warnings)) or "none"), "",
        "## Materialized Coverage", ""]
    triples = [r for r in actual_coverage if r["interaction"] == "period:duty:scatter"]
    lines += [f"Complete coarse diagnostic strata: {sum(r['covered']==27 for r in triples)}/27.",
        "See coverage-materialized CSV for every missing coarse cell and fine pair.",
        "The full 200 GB manifest coverage is PLANNED, not evidence that those inputs were generated or searched.",
        "", "## Files", "",
        f"- checksums-{tier}.csv: SHA-256 of every selected materialized input.",
        f"- calibration-{tier}.csv: thresholds, actual holdout burden, uncertainty and flags.",
        f"- source-results-{tier}.csv: all source matches, stratifiers, and censoring flags.",
        f"- references-{tier}.csv: fixed-amplitude integration pairs; no borrowed main thresholds.",
        f"- timings-{tier}.csv: preprocessing, GPU search, CPU scoring, raw/grouped output counts.",
        "", "Deferred (not claimed tested): " + "; ".join(plan["deferred"]), ""]
    (directory / f"summary-{tier}.md").write_text("\n".join(lines))
    if plots:
        plot_results(directory, tier, source_rows, calibration_rows)
    print("\n".join(lines[:6]))
    print("warnings", sorted(warnings))
    print("report", directory / f"summary-{tier}.md")
    return metadata


def plot_results(directory, tier, source_rows, calibration_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, field, bins, label in zip(axes, ["injected_snr", "period", "duty_fwhm"],
            [[4, 6, 8, 10, 12, 16.001], [.01, .05, .5, 2, 5, 20.001], [.003, .01, .03, .1, .201]],
            ["Injected white-reference SNR", "Period (s)", "Intrinsic FWHM / period"]):
        for method, color in [("riptide", "#b85b32"), ("presto", "#227a9d")]:
            points = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                sample = [r for r in source_rows if r["role"] == "statistical" and r["method"] == method
                          and r["false_budget"] == 1 and lo <= r[field] < hi]
                points.append(np.average([r["recovered"] for r in sample],
                                         weights=[r["stratum_weight"] for r in sample]) if sample else np.nan)
            ax.plot(range(len(points)), points, marker="o", label=method, color=color)
        ax.set_xticks(range(len(bins)-1), [f"{a:g}-{b:g}" for a, b in zip(bins[:-1], bins[1:])], rotation=25)
        ax.set_ylim(-.03, 1.03)
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Recovery fraction (descriptive)")
    axes[0].legend()
    fig.suptitle("Statistical cohort only; nominal 1 false candidate/observation; inspect calibration flags")
    fig.tight_layout()
    fig.savefig(directory / f"recovery-{tier}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tier", type=int, choices=[10, 30, 100, 200], default=10)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    summarize(args.directory, args.tier, args.bootstrap, args.plots)
