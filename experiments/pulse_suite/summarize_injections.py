"""Summarize the isolated pulse-injection pilot, not population completeness."""

import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def paired_counts(results, field="recovered"):
    pairs = defaultdict(dict)
    for row in results:
        key = (row["case_id"], row["repeat"], row["level"])
        if row["method"] in pairs[key]:
            raise ValueError(f"duplicate method in pair {key}")
        pairs[key][row["method"]] = row
    counts = Counter()
    for key, pair in pairs.items():
        if set(pair) != {"riptide", "presto"}:
            raise ValueError(f"incomplete pair {key}")
        a, b = pair["riptide"], pair["presto"]
        if a["amplitude"] != b["amplitude"] or a["seed"] != b["seed"]:
            raise ValueError(f"unpaired input {key}")
        state = int(a[field]) + 2 * int(b[field])
        if state not in range(4):
            raise ValueError("invalid recovery flag")
        counts[("neither", "riptide_only", "presto_only", "both")[state]] += 1
    return counts, pairs


def transition(points):
    """A single-realization amplitude bracket, deliberately not called A50/A90."""
    points = sorted(points)
    first = next((i for i, (_, recovered) in enumerate(points) if recovered), None)
    if first is None:
        return "above_range", points[-1][0], math.nan
    if any(not recovered for _, recovered in points[first:]):
        return "nonmonotonic", math.nan, math.nan
    if first == 0:
        return "below_range", 0.0, points[0][0]
    return "bracketed", points[first - 1][0], points[first][0]


def wilson(successes, total):
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - radius, center + radius


def summarize(directory, plots=False):
    cases = rows(directory / "cases.csv")
    results = rows(directory / "results.csv")
    calibration = rows(directory / "calibration.csv")
    with (directory / "metadata.csv").open(newline="") as stream:
        metadata = dict((row[0], row[1]) for row in list(csv.reader(stream))[1:])
    if int(metadata.get("completed_groups", "0")) != len(cases):
        raise ValueError("run is incomplete")
    if len(cases) != int(metadata["groups"]):
        raise ValueError("missing generated source cases")
    if len(results) != len(cases) * 7 * 2 * int(metadata["repeats"]):
        raise ValueError("incomplete amplitude sweep")
    if {c["case_id"] for c in cases} != {r["case_id"] for r in results}:
        raise ValueError("source manifest does not match results")
    counts, pairs = paired_counts(results)
    harmonic_counts, _ = paired_counts(results, "recovered_any")
    grouped = defaultdict(list)
    for row in results:
        grouped[(row["case_id"], row["repeat"], row["method"])].append(row)
    statuses = Counter()
    with (directory / "transitions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "repeat", "method", "status", "amplitude_low", "amplitude_high"])
        for key, group in grouped.items():
            value = transition([(float(row["amplitude"]), bool(int(row["recovered"]))) for row in group])
            writer.writerow([*key, *value])
            statuses[value[0]] += 1
    total_bytes = 0
    largest = 0
    with (directory / "checksums.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "input_file", "bytes", "sha256"])
        for case in cases:
            path = directory / case["input_file"]
            size = path.stat().st_size
            if size != 4 * int(case["nsamples"]):
                raise ValueError(f"wrong input length: {path}")
            digest = hashlib.sha256()
            with path.open("rb") as data:
                for block in iter(lambda: data.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            writer.writerow([case["case_id"], case["input_file"], size, digest.hexdigest()])
            total_bytes += size
            largest = max(largest, size)
    lines = [
        "# 50-Group One-Dimensional Injection Pilot", "",
        f"Completed groups: {len(cases)}; paired amplitude tests: {len(pairs)}.",
        f"Input data: {total_bytes / 1024**3:.3f} GiB; largest file: {largest / 1024**2:.3f} MiB.",
        f"Wall time: {float(metadata['total_seconds']):.3f} s.", "",
        "## Scope", "",
        "Synthetic white/red noise; ideal continuous channel-center dedispersion response. "
        "Finite-channel boxcar smearing, frequency-dependent periodic scattering, sample integration, "
        "Gaussian/double/interpulse profiles. No actual DM kernel or candidate pipeline is tested.",
        "Full blind search: fixed 256 bins, Pmin=0.05 s, Pmax=min(20 s, T/20). "
        "No claim about millisecond-pulsar completeness is made.",
        "Seven shared amplitudes per source, chosen using independent pilot noise and truth-known folds. "
        "The physical unit-flux template is NOT renormalized after scattering. "
        "Amplitude scans vary the source brightness explicitly.",
        f"Only {metadata['repeats']} held-out injection realization(s) per amplitude: "
        "these are screening results, NOT estimates of A50/A90 or population completeness.",
        "Duration strata contain different sources; they are not a fixed-source sqrt(T) growth experiment.",
        "The amplitude trials share a noise realization within a case and are correlated. "
        "Pair counts are descriptive; they are not independent statistical significance trials.", "",
        "## Paired Recovery", "",
        "| Criterion | Both | Riptide Only | PRESTO Only | Neither |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in [("Fundamental", counts), ("Fundamental or harmonic 2-4", harmonic_counts)]:
        lines.append(f"| {name} | {values['both']} | {values['riptide_only']} | "
                     f"{values['presto_only']} | {values['neither']} |")
    lines += ["", "## Duration Strata", "",
              "| Requested T (s) | Groups | Both | Riptide Only | PRESTO Only | Neither |",
              "|---|---:|---:|---:|---:|---:|"]
    for duration in sorted({float(c["requested_duration"]) for c in cases}):
        ids = {c["case_id"] for c in cases if float(c["requested_duration"]) == duration}
        values, _ = paired_counts([r for r in results if r["case_id"] in ids])
        lines.append(f"| {duration:g} | {len(ids)} | {values['both']} | {values['riptide_only']} | "
                     f"{values['presto_only']} | {values['neither']} |")
    lines += ["", "## Null Holdout", "",
              "Separate method-duration-noise thresholds target nominal 10% false alarms over the "
              "entire searched trial bank. Finite calibration and holdout sets give wide uncertainty. "
              "Observed false-alarm differences must be considered before claiming a sensitivity gain.", "",
              "| Actual T (s) | Noise | Method | Threshold | Holdout | 95% Wilson Interval |",
              "|---|---|---|---:|---:|---|"]
    for row in calibration:
        successes, total = int(row["holdout_exceedances"]), int(row["holdout_trials"])
        low, high = wilson(successes, total)
        lines.append(f"| {float(row['duration']):.3f} | {row['noise']} | {row['method']} | "
                     f"{float(row['threshold']):.3f} | {successes}/{total} | {low:.3f}-{high:.3f} |")
    lines += ["", "## Transition Coverage", "",
              "Single-realization brackets only. Below/above-range cases need wider amplitude scans; "
              "nonmonotonic cases must not be forced into a threshold fit.", ""]
    for status in ("bracketed", "below_range", "above_range", "nonmonotonic"):
        lines.append(f"- {status}: {statuses[status]}")
    lines += ["", "## Files", "",
              "- cases.csv: source truth, observation shape, physical amplitudes, independent noise seeds.",
              "- inputs/case_ID.f32: injected series at the nominal pilot-selected amplitude.",
              "- inputs/profile_ID.f32: 16384-point unit-mean effective periodic profile.",
              "- results.csv: both methods on all seven amplitudes; NaN target score means censored below 4.",
              "- baselines.csv: uninjected truth-fold diagnostics.",
              "- nulls.csv and calibration.csv: calibration/holdout statistics and thresholds.",
              "- transitions.csv: observed amplitude transition brackets, not population sensitivity.",
              "- checksums.csv: input byte lengths and SHA-256 checksums.", ""]
    (directory / "summary.md").write_text("\n".join(lines))
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        import numpy as np

        image = np.empty((len(cases), 7))
        if int(metadata["repeats"]) != 1:
            raise ValueError("recovery map currently expects one held-out repetition")
        for y, case in enumerate(cases):
            for level in range(7):
                pair = pairs[(case["case_id"], "0", str(level))]
                image[y, level] = int(pair["riptide"]["recovered"]) + 2 * int(pair["presto"]["recovered"])
        fig, ax = plt.subplots(figsize=(10, max(4, len(cases) * 0.23)))
        cmap = ListedColormap(["#e7e7e7", "#df9954", "#4188bd", "#49966b"])
        plot = ax.imshow(image, aspect="auto", interpolation="nearest", cmap=cmap,
                         norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N))
        ax.set_yticks(range(len(cases)), [
            f"{c['case_id']:>2}  T={float(c['requested_duration']):g}s  "
            f"P={float(c['period']):.3g}s  {c['noise']}" for c in cases], fontsize=8)
        ax.set_xlabel("Shared amplitude level (low to high; source-specific range)")
        ax.set_title("Fundamental recovery: one held-out noise realization per source")
        colorbar = fig.colorbar(plot, ax=ax, ticks=[0, 1, 2, 3], shrink=0.5)
        colorbar.ax.set_yticklabels(["Neither", "Riptide only", "PRESTO only", "Both"])
        fig.tight_layout()
        fig.savefig(directory / "recovery.png", dpi=160)
        plt.close(fig)
    print("\n".join(lines[:15]))
    print("paired_recovery", dict(counts))
    print("transition_coverage", dict(statuses))
    print("report", directory / "summary.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    summarize(args.directory, args.plots)
