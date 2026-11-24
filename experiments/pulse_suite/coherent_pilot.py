"""Compare native FFA and CoherentSearch on the same GPU PRESTO rows."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
from random import Random
import subprocess
from statistics import median
from struct import pack, unpack
from tempfile import TemporaryDirectory
from time import perf_counter

import yaml

from oracle_suite import load_plan
from summarize_oracle_suite import evaluate, holdout_counts, recovery_by_stratum, write_report
from summarize_pulse_extension import load_case_measurements, read_yaml, stratum


METHODS = ("presto-gpu", "coherent-fft")


def select(cases, smoke):
    pool = [c for c in cases if c["bank"] == "slow" and c["requested_duration"] == 3600]
    knees = ("red03", "red1", "red3")
    injected, controls = [], []
    rng = Random(12984)
    for noise in knees:
        groups = [sorted((c for c in pool if c["noise"] == noise and c["track"] == "oracle-red"
                          and c["sources"] and all(s["period_class"] == period_class for s in c["sources"])),
                         key=lambda c: c["id"]) for period_class in range(3)]
        if not all(groups) or sum(map(len, groups)) < 8:
            raise ValueError(f"insufficient injection coverage for {noise}")
        counts = [min(len(group), target) for group, target in zip(groups, (3, 3, 2))]
        while sum(counts) < 8:
            i = max(range(3), key=lambda j: len(groups[j]) - counts[j])
            counts[i] += 1
        for group, count in zip(groups, counts):
            injected.extend(rng.sample(group, count))
        nulls = [c for c in pool if c["noise"] == noise and c["role"] in ("calibration", "holdout")]
        if Counter(c["role"] for c in nulls) != {"calibration": 12, "holdout": 4}:
            raise ValueError(f"incomplete pure-noise stratum {noise}")
        controls.extend(nulls)
    chosen = injected[:1] + [next(c for c in controls if c["role"] == "calibration")] if smoke else injected + controls
    if any(c["nsamples"] % 2 for c in chosen):
        raise ValueError("the pilot only accepts even-length PRESTO spectra")
    return sorted(chosen, key=lambda c: c["id"])


def make_jobs(runs, cases, measurements, token):
    path = runs / "jobs.tsv"
    with path.open("x", encoding="ascii") as stream:
        for c in cases:
            case_id = c["id"]
            record = measurements[case_id, "presto-gpu"]
            original_hash = record["input_fnv64"]
            if not isinstance(original_hash, str):
                path = runs / "ffa" / "measurements" / case_id / "presto-gpu.yaml"
                original_hash = yaml.load(path.read_text(), Loader=yaml.BaseLoader)["input_fnv64"]
            values = (case_id, c["nsamples"], c["tsamp"], 1 / c["period_max"],
                      1 / c["period_min"], original_hash, record["prepared_fnv64"], token)
            stream.write("\t".join(map(str, values)) + "\n")
    return path


def coherent_measurements(cases, measurements, root, token, floor):
    result, timings = {}, []
    for c in cases:
        case_id = c["id"]
        item = read_yaml(root / case_id / "coherent-fft.yaml")
        ffa = measurements[case_id, "presto-gpu"]
        if (not item["complete"] or item["case_id"] != case_id or item["method"] != "coherent-fft"
                or str(item["manifest_token"]) != token or item["collection_floor"] != floor
                or any(item[k] != ffa[k] for k in ("input_fnv64", "prepared_fnv64"))):
            raise ValueError(f"coherent result does not match the prepared FFA case: {case_id}")
        result[case_id, "coherent-fft"] = item
        timings.append(dict(case_id=case_id, bank=c["bank"], method="coherent-fft", **{
            k: item[k] for k in ("fft_seconds", "search_seconds", "scoring_seconds",
                                 "raw_peaks", "grouped_candidates", "false_total_above_floor")}))
    return result, timings


def comparison_rows(cases, calibration, sources, holdouts):
    slow_red = {stratum(c) for c in cases if c["track"] == "oracle-red"}
    scopes = (
        ("all", lambda r: True, lambda r: True),
        ("fast", lambda r: r["bank"] == "fast", lambda r: r["bank"] == "fast"),
        ("middle", lambda r: r["bank"] == "middle", lambda r: r["bank"] == "middle"),
        ("slow", lambda r: r["bank"] == "slow", lambda r: r["bank"] == "slow"),
        ("slow red main", lambda r: r["track"] == "oracle-red", lambda r: stratum(r) in slow_red),
    )
    result = []
    for scope, source_filter, noise_filter in scopes:
        for budget in (1.0, 0.1):
            for method in METHODS:
                def matches(r):
                    return r["method"] == method and r["budget_per_observation"] == budget

                hits = [r for r in sources if matches(r) and source_filter(r)]
                if not hits:
                    continue
                null = [r["false_candidates"] for r in holdouts if matches(r) and noise_filter(r)]
                cuts = [r for r in calibration if matches(r) and noise_filter(r)]
                limited = any("floor_limited" in r["flags"] or "tail_limited" in r["flags"] for r in cuts)
                result.append(dict(scope=scope, method=method, budget_per_observation=budget,
                                   sources=len(hits), fundamental_hits=sum(r["recovered_fundamental"] for r in hits),
                                   harmonic_inclusive_hits=sum(r["recovered_with_harmonics"] for r in hits),
                                   holdouts=len(null), false_candidates=sum(x for x in null if x is not None),
                                   resolved=bool(null) and not limited and None not in null))
    return result


def emit_report(output, cases, measurements, timings, args, elapsed):
    roles = Counter(c["role"] for c in cases)
    title = "full suite" if args.all else ("smoke test" if args.smoke else "pilot")
    lines = ["# V4 coherent search " + title, "",
             f"{len(cases):,} observations ({sum(c['bytes'] for c in cases) / 1e9:.2f} decimal GB): "
             f"{roles['injection-blind']:,} injection observations with "
             f"{sum(len(c['sources']) for c in cases):,} injected sources, "
             f"{roles['calibration']} calibration and {roles['holdout']} independent holdouts.",
             f"CoherentSearch backend={args.backend}, Julia threads per worker={args.threads}, "
             f"{args.harmonics} harmonics, devices={','.join(map(str, args.devices))}, "
             "one decimation; first and last periods bounded by the V4 bank.",
             "The two detectors consumed the same fingerprinted GPU PRESTO rows. "
             "Their peaks were grouped and matched with the same C++ scorer. "
             "There was no time-domain truncation or padding.",
             f"Comparison wall time: {elapsed:.1f} s including both detectors and the file handoff.",
             "", "| Bank | Native CUDA FFA search median (ms) | Coherent search median (ms) | "
             "Coherent adapter FFT median (ms) |", "|---|---:|---:|---:|"]
    for bank in (None, *sorted({c["bank"] for c in cases})):
        ffa, coherent = ([r for r in timings if r["method"] == method and (bank is None or r["bank"] == bank)]
                         for method in METHODS)
        times = (median(r["search_seconds"] for r in ffa),
                 median(r["search_seconds"] for r in coherent),
                 median(r["fft_seconds"] for r in coherent))
        lines.append(f"| {bank or 'all'} | " + " | ".join(f"{x * 1000:.2f}" for x in times) + " |")
    datasets = [("timing", timings)]
    if args.smoke:
        lines += ["", "Integration check only; no thresholds or detection-rate estimates are fitted.",
                  "", "| Role | Detector | Raw peaks | Grouped candidates |",
                  "|---|---|---:|---:|"]
        for c in cases:
            for method in METHODS:
                record = measurements[c["id"], method]
                lines.append(f"| {c['role']} | {method} | {record['raw_peaks']} | {record['grouped_candidates']} |")
    else:
        calibration, sources = evaluate(cases, measurements, METHODS)
        holdouts = holdout_counts(cases, measurements, calibration)
        recovery = recovery_by_stratum(sources)
        comparison = comparison_rows(cases, calibration, sources, holdouts)
        datasets += [("calibration", calibration), ("source", sources),
                     ("holdout", holdouts), ("recovery", recovery), ("comparison", comparison)]
        lines += ["", "| Scope | Target false/obs | Detector | Fundamentals | Including harmonics | Holdout false/obs |",
                  "|---|---:|---|---:|---:|---:|"]
        for row in comparison:
            count = row["sources"]
            rate = row["false_candidates"] / row["holdouts"] if row["resolved"] else None
            false = "unresolved" if rate is None else f"{rate:.3f} ({row['false_candidates']}/{row['holdouts']})"
            lines.append(f"| {row['scope']} | {row['budget_per_observation']:g} | {row['method']} | "
                         f"{row['fundamental_hits']}/{count} | {row['harmonic_inclusive_hits']}/{count} | {false} |")
        lines += ["", "A floor- or tail-limited target is unresolved. "
                  "The 0.1 target is exploratory with only four holdouts per red-noise stratum."]
    lines += ["", "Stage medians omit the intermediate-file handoff. "
              "A CPU reference run does not establish a GPU speed comparison. No real fil data were used.", ""]
    report = "\n".join(lines)
    write_report(output, [dict(record_type=k, **r) for k, records in datasets for r in records], report)
    print(report, end="")


def partition(cases, workers):
    ordered = sorted(cases, key=lambda c: (c["bank"], c["nsamples"], c["id"]))
    return [ordered[i::workers] for i in range(workers)]


def run_logged(command, env, path):
    with path.open("x") as log:
        try:
            subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as exc:
            with path.open() as source:
                tail = "".join(deque(source, maxlen=20))
            raise RuntimeError(f"step failed ({exc.returncode}), see {path}:\n{tail}") from exc


def run_shard(args, plan, token, floor, cases, runs, device):
    subplan = dict(plan, cases=cases)
    tmp = runs / "tmp"
    tmp.mkdir(parents=True)
    depot = args.depot.resolve()
    env = dict(os.environ, TMPDIR=str(tmp), CUDA_CACHE_PATH=str(depot / "cuda-cache"), OMP_NUM_THREADS="4")
    julia_env = dict(env, JULIA_DEPOT_PATH=str(depot) + os.pathsep, JULIA_LOAD_PATH="@:@stdlib",
                    XDG_CACHE_HOME=str(depot / "xdg-cache"), COHERENT_WISDOM=str(runs / "fftw.wisdom"))
    julia_env.pop("LD_LIBRARY_PATH", None)
    julia = [str(args.julia.resolve()), "--startup-file=no", f"--project={args.project.resolve()}",
             f"--threads={args.threads}", str(Path(__file__).with_name("coherent_search.jl"))]
    prefix = [str(args.benchmark.resolve()), str(args.suite)]
    selection = [item for c in cases for item in ("--case", c["id"])]
    with TemporaryDirectory(prefix="prepared-", dir=runs) as prepared:
        print(f"device={device} cases={len(cases)} phase=native-ffa", flush=True)
        run_logged(prefix + ["profile", "30", str(device), "--method", "presto-gpu",
                             "--output", str(runs / "ffa"), "--export-prepared", prepared] + selection,
                   env, runs / "ffa.log")
        measurements, timings = load_case_measurements(
            args.suite, subplan, token, root=runs / "ffa" / "measurements", methods=("presto-gpu",))
        jobs = make_jobs(runs, cases, measurements, token)
        peaks = runs / "coherent-peaks"
        print(f"device={device} cases={len(cases)} phase=coherent-search", flush=True)
        run_logged(julia + [str(jobs), prepared, str(peaks), str(floor), str(args.harmonics),
                            args.backend, str(device)], julia_env, runs / "coherent.log")
    scored = runs / "coherent-scored"
    run_logged(prefix + ["score-coherent", "30", str(device), "--output", str(scored),
                         "--coherent-peaks", str(peaks)] + selection, env, runs / "scoring.log")
    coherent, other_timings = coherent_measurements(cases, measurements, scored, token, floor)
    print(f"device={device} cases={len(cases)} phase=complete", flush=True)
    return measurements | coherent, timings + other_timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("suite", "output", "--benchmark", "--julia", "--project", "--depot"):
        parser.add_argument(name, type=Path, **({"required": True} if name.startswith("--") else {}))
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--device", type=int, default=0)
    gpu.add_argument("--devices", help="comma-separated CUDA devices for paired shards")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--harmonics", type=int, default=60)
    parser.add_argument("--floor", type=float, default=5.0)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--smoke", action="store_true")
    scope.add_argument("--all", action="store_true", help="run all manifest cases including odd-length slow inputs")
    args = parser.parse_args()
    args.suite, args.output = args.suite.resolve(), args.output.resolve()
    if args.output.is_relative_to(args.suite):
        parser.error("use a fresh output directory outside the suite")
    try:
        args.devices = tuple(map(int, args.devices.split(","))) if args.devices is not None else (args.device,)
    except ValueError:
        parser.error("invalid comma-separated device list")
    if len(set(args.devices)) != len(args.devices) or min(args.devices) < 0 or args.threads < 1 or args.harmonics < 2:
        parser.error("invalid devices, threads, or harmonic count")
    if not (args.project / "Project.toml").is_file() or not args.depot.is_dir():
        parser.error("Julia project and depot must exist")
    plan, token = load_plan(args.suite)
    if not math.isfinite(args.floor) or not 0 < args.floor <= plan["detection_floor"]:
        parser.error("coherent collection floor must be positive and no higher than the FFA floor")
    # Match SearchParams and the C++ score record's Float32 collection floor.
    floor = unpack("f", pack("f", args.floor))[0]
    if floor <= 0:
        parser.error("collection floor underflows Float32")
    cases = plan["cases"] if args.all else select(plan["cases"], args.smoke)
    if len(args.devices) > len(cases):
        parser.error("more devices than selected cases")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.depot / "cuda-cache").mkdir(exist_ok=True)
    runs = args.output / "runs"
    start = perf_counter()
    measurements, timings = {}, []
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        tasks = [pool.submit(run_shard, args, plan, token, floor, shard,
                             runs if len(args.devices) == 1 else runs / f"device-{device}", device)
                 for device, shard in zip(args.devices, partition(cases, len(args.devices)))]
        for task in tasks:
            measured, timed = task.result()
            measurements.update(measured)
            timings.extend(timed)
    if len(measurements) != len(cases) * len(METHODS):
        raise RuntimeError("incomplete comparison measurement set")
    emit_report(args.output, cases, measurements, timings, args, perf_counter() - start)


if __name__ == "__main__":
    main()
