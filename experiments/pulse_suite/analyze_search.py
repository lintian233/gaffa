"""Reproduce the detailed comparison from saved search scores, not waveforms."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from summarize_pulse_suite import read_yaml


METHODS = ("riptide", "presto")
BUDGETS = (0.1, 1.0)
SEED = 20261118
DRAWS = 4000
PERIODS = {
    "fast": ("10-17 ms", "17-29 ms", "29-50 ms"),
    "middle": ("50-100 ms", "100-250 ms", "250-500 ms"),
    "slow": ("0.5-2 s", "2-5 s", "5-20 s"),
}


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, data):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def measurement(directory, case, method):
    return read_yaml(directory / "measurements" / case / f"{method}.yaml")


def cohort(row):
    return f"{row['bank']}-{row['requested_duration']}"


def outcomes(pairs):
    hits = np.array([[int(pair[m]["recovered_fundamental"]) for m in METHODS] for pair in pairs])
    result = dict(sources=len(pairs), both=int(np.sum(hits.all(axis=1))),
                  riptide_only=int(np.sum((hits[:, 0] == 1) & (hits[:, 1] == 0))),
                  presto_only=int(np.sum((hits[:, 0] == 0) & (hits[:, 1] == 1))),
                  neither=int(np.sum(~hits.any(axis=1))))
    for i, method in enumerate(METHODS):
        result[f"{method}_hits"] = int(hits[:, i].sum())
        for field in ("recovered_with_harmonics", "decoy_trials", "decoy_hits"):
            result[f"{method}_{field}"] = sum(int(pair[method][field]) for pair in pairs)
    return result


def recovery_table(pairs):
    groups = defaultdict(list)
    for (budget, _, _), pair in pairs.items():
        r = pair["riptide"]
        noise = r["noise"]
        p = PERIODS[r["bank"]][int(r["period_class"])]
        dm = float(r["dm_trial"])
        labels = [
            ("all", "all"), ("noise", noise), ("cohort", cohort(r)),
            ("stratum", f"{cohort(r)}:{noise}"), ("period", p), ("period-noise", f"{p}:{noise}"),
            ("dm-trial", "0-100" if dm <= 100 else "300-1000" if dm <= 1000 else "1500-3000"),
            ("abs-dm-offset-steps", f"{abs(float(r['dm_offset'])):g}"),
            ("duty-fwhm", ("0.3-1%", "3-5%", "10-20%")[int(r["duty_class"])]),
            ("scatter-over-period", f"{float(r['scatter_ratio']):g}"), ("snr-band", r["snr_band"]),
            ("snr-noise", f"{r['snr_band']}:{noise}"), ("profile", r["shape"]),
        ]
        if p == "5-20 s" and r["snr_band"] == "bright":
            labels.append(("long-bright", f"{cohort(r)}:{noise}"))
        for field, value in labels:
            groups[budget, field, value].append(pair)
    return [dict(budget=budget, dimension=dimension, group=group, **outcomes(selected))
            for (budget, dimension, group), selected in sorted(groups.items())]


def burden_table(directory, cases, cuts):
    groups = defaultdict(list)
    for c in cases:
        if c["role"] != "injection-blind":
            continue
        key = (cohort(c), c["noise"])
        for method in METHODS:
            m = measurement(directory, c["id"], method)
            for budget in BUDGETS:
                cut = cuts[budget, key[0], key[1], method]
                scores = m["false_scores"]
                if cut < m["collection_floor"] or (m["false_tail_truncated"] and cut <= scores[-1]):
                    raise ValueError("cannot count the full unmatched tail at this benchmark threshold")
                count = sum(x > cut for x in scores)
                groups[budget, method, "all"].append(count)
                groups[budget, method, c["noise"]].append(count)
                groups[budget, method, ":".join(key)].append(count)
    return [dict(budget=budget, method=method, group=key, observations=len(values),
                 total_unmatched=sum(values), mean_unmatched=np.mean(values),
                 any_unmatched=sum(x > 0 for x in values), maximum_unmatched=max(values))
            for (budget, method, key), values in sorted(groups.items())]


def performance_table(timings):
    groups = defaultdict(list)
    for row in timings:
        for key in ("all", row["noise"], f"{row['bank']}-{float(row['duration']):.0f}:{row['noise']}"):
            groups[row["method"], key].append(row)
    result = []
    phases = ("preprocess_seconds", "search_seconds", "scoring_seconds")
    for (method, key), group in sorted(groups.items()):
        times = np.array([[float(r[k]) for k in phases] for r in group])
        times = np.column_stack((times, times.sum(axis=1)))
        stats = dict(method=method, group=key, observations=len(group))
        for i, field in enumerate((*phases, "stages_seconds")):
            stats.update({f"{field}_sum": times[:, i].sum(), f"{field}_p50": np.median(times[:, i]),
                          f"{field}_p95": np.quantile(times[:, i], 0.95)})
        for field in ("raw_peaks", "grouped_candidates"):
            values = [int(r[field]) for r in group]
            stats.update({f"{field}_sum": sum(values), f"{field}_p50": np.median(values),
                          f"{field}_p95": np.quantile(values, 0.95), f"{field}_max": max(values)})
        result.append(stats)
    return result


def calibration_cuts(samples, indices):
    """Vectorized budget-1 cut; reproduce the saved report's ordering and ties."""
    floor, = {m["collection_floor"] for m in samples}
    tails = np.array([m["false_scores"][-1] if m["false_tail_truncated"] else -np.inf for m in samples])
    width = max(len(m["false_scores"]) for m in samples)
    values = np.full((len(samples), width), -np.inf)
    for i, m in enumerate(samples):
        values[i, :len(m["false_scores"])] = m["false_scores"]
    cuts, support = np.full(len(indices), floor, dtype=float), np.zeros(len(indices), dtype=bool)
    boundary = indices.shape[1] * (width - 1)
    if boundary <= 0:
        return cuts, support
    for start in range(0, len(indices), 128):
        batch = indices[start:start + 128]
        pooled = values[batch].reshape(len(batch), -1)
        order = np.partition(pooled, (boundary - 1, boundary), axis=1)
        lo, hi = order[:, boundary - 1], order[:, boundary]
        resolved = np.isfinite(lo)
        cut = np.full(len(batch), floor, dtype=float)
        cut[resolved] = np.where(lo[resolved] == hi[resolved], np.nextafter(lo[resolved], np.inf),
                                 (lo[resolved] + hi[resolved]) / 2)
        cuts[start:start + len(batch)] = cut
        support[start:start + len(batch)] = resolved & (cut > tails[batch].max(axis=1))
    return cuts, support


def bootstrap(directory, cases, cuts, by_case):
    # Resample independent background families once, sharing the draw across
    # each method and all paired white/red variants in that bank and duration.
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for c in cases:
        groups[cohort(c)][c["role"]][c["family_id"]][c["noise"]] = c["id"]
    rng = np.random.default_rng(SEED)
    strata = []
    for bank, group in groups.items():
        cal, test = (list(group[f"injection-{r}"].values()) for r in ("calibration", "blind"))
        cal_draw = rng.integers(len(cal), size=(DRAWS, len(cal)))
        test_draw = rng.integers(len(test), size=(DRAWS, len(test)))
        for noise in cal[0]:
            rates, valid = [], []
            for method in METHODS:
                samples = [measurement(directory, f[noise], method) for f in cal]
                cut, supported = calibration_cuts(samples, cal_draw)
                expected, ok = calibration_cuts(samples, np.arange(len(cal))[None, :])
                assert ok[0] and expected[0] == cuts[1.0, bank, noise, method]
                targets = np.array([[float(r["fundamental_snr"] or "-inf")
                                     for r in by_case[f[noise], method]] for f in test])
                counts = np.sum(targets[test_draw] > cut[:, None, None], axis=(1, 2))
                rates.append(counts / targets.size)
                valid.append(supported)
            strata.append((bank, noise, targets.size, rates[1] - rates[0], valid[0] & valid[1]))
    combined = [("pooled", strata, False), ("equal-stratum", strata, True)]
    combined += [(noise, [s for s in strata if s[1] == noise], False) for noise in ("white", "red1", "red10")]
    combined += [(f"{s[0]}:{s[1]}", [s], False) for s in strata]
    result = []
    for name, group, balanced in combined:
        valid = np.logical_and.reduce([s[4] for s in group])
        accepted = int(valid.sum())
        delta = np.average([s[3] for s in group], axis=0, weights=[1 if balanced else s[2] for s in group])
        # Suppress intervals rather than condition on supported draws.
        lo, hi = np.quantile(delta, (0.025, 0.975)) if accepted == DRAWS else (None, None)
        result.append(dict(group=name, budget=1.0, draws=DRAWS, supported_draws=accepted,
                           lower_delta=lo, upper_delta=hi, seed=SEED))
    return result


def legacy_white_control(directory, baseline, plan, cuts, by_case):
    legacy = json.loads((baseline / "manifest.json").read_text())
    assert legacy["sha256"] == plan["baseline"]["manifest_sha256"]
    assert legacy["detection_floor"] == plan["detection_floor"]
    result = []
    for row in rows(baseline / "calibration-10.csv"):
        if row["bank"] != "slow" or row["noise"] != "white" or float(row["false_budget"]) != 1:
            continue
        bank = cohort(row)
        test = [c for c in plan["cases"] if cohort(c) == bank and c["noise"] == "white" and
                c["role"] == "injection-blind"]
        if not test:
            continue
        calibration = [c for c in legacy["cases"] if cohort(c) == bank and c["noise"] == "white" and
                       c["role"] == "calibration" and c["min_tier"] <= 10]
        geometry = ("nsamples", "tsamp", "period_min", "period_max", "bins_min", "bins_max")
        assert len(calibration) == int(row["calibration_n"])
        assert all(c[k] == test[0][k] for k in geometry for c in calibration + test)
        method, old_cut = row["method"], float(row["threshold"])
        cut = cuts[1.0, bank, "white", method]
        targets = [r for c in test for r in by_case[c["id"], method] if 0.5 <= float(r["period"]) < 5]
        scores = np.array([float(r["fundamental_snr"] or "-inf") for r in targets])
        unmatched_lower, limited = 0, 0
        for c in test:
            m = measurement(directory, c["id"], method)
            assert old_cut >= m["collection_floor"]
            off_target = m["false_scores"]
            unmatched_lower += sum(s > old_cut for s in off_target)
            limited += m["false_tail_truncated"] and old_cut <= off_target[-1]
        result.append(dict(stratum=bank, method=method, calibration_n_old=len(calibration),
                           blind_files=len(test), sources=len(scores), old_cut=old_cut, injection_cut=cut,
                           hits_at_old_cut=int(np.sum(scores > old_cut)), hits_at_injection_cut=int(np.sum(scores > cut)),
                           old_cut_unmatched_lower_bound=unmatched_lower / len(test),
                           old_cut_tail_limited_files=limited))
    return result


def plot_strata(recovery, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strata = [r for r in recovery if r["budget"] == 1 and r["dimension"] == "stratum"]
    strata.sort(key=lambda r: (r["group"].split(":")[0], ("white", "red1", "red10").index(r["group"].split(":")[1])))
    y = np.arange(len(strata))
    a, b = (np.array([r[f"{method}_hits"] / r["sources"] * 100 for r in strata]) for method in METHODS)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.hlines(y, a, b, color="#a7b4bf", linewidth=1.5, zorder=2)
    ax.scatter(a, y, label="Riptide-style", color="#205b92", marker="o", s=46, zorder=3)
    ax.scatter(b, y, label="PRESTO-style", color="#be4c12", marker="D", s=36, zorder=3)
    labels = [f"{r['group'].replace(':', ' / ')}  (n={r['sources']})" for r in strata]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set(xlabel="Blind fundamental recovery (%)", xlim=(-2, 77),
           title="Same injected series, same CUDA FFA")
    ax.grid(axis="x", color="#e1e6ec", zorder=0)
    ax.legend(loc="lower right", title="Calibration target: 1 unmatched / observation", frameon=False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze(directory, output, baseline=None, plots=False):
    plan = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary-30.json").read_text())
    assert summary["complete"] and summary["manifest_sha256"] == plan["sha256"]
    cases = plan["cases"]
    lookup = {c["id"]: c for c in cases}
    pairs, by_case = defaultdict(dict), defaultdict(list)
    for row in rows(directory / "source-results-30.csv"):
        budget = float(row["budget_per_observation"])
        key = (budget, row["case_id"], int(row["source_index"]))
        method = row["method"]
        assert method in METHODS and method not in pairs[key] and budget in BUDGETS
        assert lookup[row["case_id"]]["role"] == "injection-blind"
        pairs[key][method] = row
        if budget == 1.0:
            by_case[row["case_id"], method].append(row)
    assert len(pairs) == summary["role_files"]["injection-blind"] * 6 * len(BUDGETS)
    for pair in pairs.values():
        assert pair["riptide"]["design_id"] == pair["presto"]["design_id"]
    cuts = {(float(r["budget_per_observation"]), cohort(r), r["noise"], r["method"]): float(r["threshold"])
            for r in rows(directory / "calibration-30.csv")}
    stratified = recovery_table(pairs)
    for r in summary["recovery"]:
        field = "all" if r["noise"] == "all" else "noise"
        match, = [s for s in stratified if s["budget"] == r["budget_per_observation"] and
                  s["dimension"] == field and s["group"] == r["noise"]]
        assert match[f"{r['method']}_hits"] == r["fundamental_hits"] and match["sources"] == r["blind_sources"]
    output.mkdir(parents=True, exist_ok=True)
    save(output / "stratified-recovery-30.csv", stratified)
    save(output / "unmatched-burden-30.csv", burden_table(directory, cases, cuts))
    save(output / "performance-breakdown-30.csv",
         performance_table(rows(directory / "timings-30.csv")))
    intervals = bootstrap(directory, cases, cuts, by_case)
    save(output / "paired-intervals-30.csv", intervals)
    if baseline is not None:
        save(output / "legacy-white-control-30.csv",
             legacy_white_control(directory, baseline, plan, cuts, by_case))
    if plots:
        plot_strata(stratified, output / "recovery-strata-30.png")
    print(f"paired_sources_per_budget={len(pairs) // len(BUDGETS)} resamples={DRAWS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="completed extension result directory")
    parser.add_argument("output", type=Path, help="directory for derived tables")
    parser.add_argument("--baseline", type=Path, help="legacy 10 GB result directory")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    analyze(args.directory, args.output, args.baseline, args.plots)
