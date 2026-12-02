"""Paired CPU benchmark. Only the frozen development/calibration split is eligible."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from chirp_screen import LEVELS, ScreenOracle, factors, search, slopes
from chirp_tree import DR, DZ, NR, NZ, SLACK, geometry, shrink

SHA = "7cdbe3079fa8c82aac19d807a00f875a4033c4ca7c8f9c9dba3677b840752379"
METHODS = ("dense", "center", "oracle", "guard")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
THRESHOLD = 7.


def inputs(data, reference):
    blob = (data/"manifest.json").read_bytes()
    generation = json.loads((data/"runs"/"generation.json").read_text())
    if hashlib.sha256(blob).hexdigest() != SHA or generation["manifest_sha256"] != SHA:
        raise ValueError("not the frozen generated input manifest")
    cases = [c for c in json.loads(blob)["cases"] if c["role"] in ("development", "calibration")]
    if Counter(c["role"] for c in cases) != {"development": 78, "calibration": 78}:
        raise ValueError("unexpected split")
    files = {r["id"]: r for r in generation["files"]}
    with reference.open() as f:
        expected = {r["id"]: (int(r["hits"]), int(r["fine"])) for r in csv.DictReader(f)
                    if r["kind"] == "threshold" and float(r["threshold"]) == THRESHOLD}
    # The old reference counts are used ONLY after the independently timed searches.
    rng = np.random.default_rng(3041)
    return [(i, c, files[c["id"]], expected[c["id"]])
            for i, c in enumerate(cases[k] for k in rng.permutation(len(cases)))]


def measure(data, oracle, case_info):
    index, case, record, (old_hits, old_visited) = case_info
    rc, zc, valid = geometry(case)
    start = perf_counter()
    raw = np.fromfile(data/record["input_file"], dtype="<f4")
    if raw.size != case["nsamples"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(case["id"])
    x = oracle.whiten(raw, case["duration"])
    del raw
    shared = perf_counter()-start
    base = dict(id=case["id"], role=case["role"], bank=case["bank"],
                duration=case["requested_duration"], nsamples=x.size, threshold=THRESHOLD)
    rows = [dict(kind="input", **base, shared_s=shared, valid=int(valid.sum()))]
    root_reference = None
    for rep in range(2):
        runs = {}
        for order, n in enumerate(ORDERS[(index+2*rep) % len(ORDERS)]):
            method = METHODS[n]
            start = perf_counter()
            result, hits = search(oracle, x, rc, zc, valid, method, THRESHOLD)
            elapsed = perf_counter()-start
            runs[method] = result, hits, order, elapsed
        ref, truth, _, _ = runs["dense"]
        if int(truth.sum()) != old_hits:
            raise AssertionError((case["id"], "historical hit count", truth.sum(), old_hits))
        maxima = [ref.scores]
        for _ in range(1, LEVELS):
            maxima.append(shrink(maxima[-1]))
        for method, (res, hits, order, elapsed) in runs.items():
            evaluated = np.isfinite(res.scores)
            missed = int((truth & ~hits).sum())
            extra = int((hits & ~truth).sum())
            score_error = float(np.max(abs(ref.scores[evaluated]-res.scores[evaluated]), initial=0))
            if missed or extra or score_error > SLACK:
                raise AssertionError((case["id"], method, missed, extra, score_error))
            row = dict(kind="timing", **base, repeat=rep+1, order=order+1, method=method,
                       valid=int(valid.sum()), hits=int(hits.sum()), fine_scored=int(evaluated.sum()),
                       fine_projected=res.fine_projected, centers=res.centers, missed=missed,
                       extra=extra, score_error=score_error, search_s=elapsed, moments_s=res.moments_s,
                       project_s=res.project_s, screen_s=res.screen_s, leaves_s=res.leaves_s,
                       fallback=int(res.fallback))
            if method in ("center", "guard"):
                row["non_singleton_floor"] = res.floor
            if res.bounds:
                row["root_gap"] = float(res.bounds[LEVELS-1].item()-maxima[-1].item())
                upper_min, gap_min = np.inf, np.inf
                for level, upper in res.bounds.items():
                    mask = np.isfinite(upper) & np.isfinite(maxima[level])
                    upper_min = min(upper_min, np.min(upper[mask], initial=np.inf))
                    gap_min = min(gap_min, np.min(upper[mask]-maxima[level][mask], initial=np.inf))
                row.update(min_upper=float(upper_min), min_gap=float(gap_min))
                if gap_min < -SLACK:
                    raise AssertionError((case["id"], method, "unsafe", gap_min))
            if method == "oracle" and evaluated.sum() != old_visited:
                raise AssertionError((case["id"], "historical oracle visits", old_visited))
            if method == "center" and res.root_coeff is not None:
                if root_reference is None:
                    # Root is the midpoint between the endpoints, not the witness trial.
                    root_reference = oracle.spot(x, rc-DR/2, zc-DZ/2).sum(axis=0)
                row["root_error"] = float(np.max(abs(root_reference-res.root_coeff)))
                if row["root_error"] > SLACK:
                    raise AssertionError((case["id"], "center projection", row["root_error"]))
            rows.append(row)
    return rows


def shard(data, library, cpus, jobs):
    # Also pin pre-existing BLAS threads created when NumPy was imported by spawn.
    for task in Path("/proc/self/task").iterdir():
        os.sched_setaffinity(int(task.name), cpus)
    oracle = ScreenOracle(library)
    t = perf_counter()
    factors(0)
    leaf_setup = perf_counter()-t
    t = perf_counter()
    slopes()
    for level in range(1, LEVELS):
        factors(level)
    center_setup = perf_counter()-t
    warm = np.random.default_rng(85).normal(size=2048).astype("f4")
    valid = np.ones((NZ, NR), dtype=bool)
    for m in METHODS:
        search(oracle, warm, 15., 0., valid, m, THRESHOLD)
    rows = []
    for i, job in enumerate(jobs, 1):
        rows.extend(measure(data, oracle, job))
        if i % 13 == 0 or i == len(jobs):
            print(f"cores {min(cpus)}-{max(cpus)}: {i}/{len(jobs)}", flush=True)
    rows.append(dict(kind="worker", cores=":".join(map(str, sorted(cpus))),
                     leaf_setup_s=leaf_setup, center_setup_s=center_setup,
                     worker_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "reference_csv", "library", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--cores", default="8:9:10:11,24:25:26:27")
    args = p.parse_args()
    cpu_sets = [set(map(int, group.split(":"))) for group in args.cores.split(",")]
    if sum(map(len, cpu_sets)) != len(set.union(*cpu_sets)):
        raise ValueError("worker CPU allocations overlap")
    jobs = inputs(args.data, args.reference_csv)
    rows = []
    t = perf_counter()
    with ProcessPoolExecutor(len(cpu_sets), mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(shard, args.data, args.library.resolve(), cpus, jobs[i::len(cpu_sets)])
                   for i, cpus in enumerate(cpu_sets)]
        for f in futures:
            rows.extend(f.result())
    wall = perf_counter()-t
    rows.append(dict(kind="run", wall_s=wall, manifest_sha256=SHA, workers=len(cpu_sets),
                     repeats=2, threshold=THRESHOLD, numpy=np.__version__,
                     openmp=os.environ.get("OMP_NUM_THREADS"),
                     blas=os.environ.get("OPENBLAS_NUM_THREADS")))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"results.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        wr.writeheader()
        wr.writerows(rows)
    print(f"completed {len(jobs)} windows, {wall:.2f} s", flush=True)


if __name__ == "__main__":
    main()
