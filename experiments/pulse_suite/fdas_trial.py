"""Frozen single-DM FDAS comparison; raw run records are kept outside reports.

Use Python with CuPy/CUDA, SciPy and NumPy. Build the existing experiment
oracle with c++ -O3 -std=c++20 -fopenmp -fPIC -shared chirp_oracle.cpp -o chirp.so.
Pass DATA LIB OUT/runs/windows0.jsonl --historical TREE/report/results.csv.
For two GPUs repeat with unique record names and --shards 2 --shard I --device I.
Run fdas_fft_benchmark.py and fdas_band_trial.py with DATA LIB and respectively
OUT/runs/paired.jsonl and OUT/runs/band.jsonl. Use the latter with --compare-tiles
for tiles.jsonl and --confirm-tile 65536 for confirm.jsonl; render with
fdas_report.py OUT. Run timed commands only when their GPU is otherwise idle.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from scipy import fft

from chirp_tree import DR, DZ, H, NR, NZ, Oracle, best, geometry, patch
from fdas_coherent import coefficients, detect

SHA = "7cdbe3079fa8c82aac19d807a00f875a4033c4ca7c8f9c9dba3677b840752379"
GUARDS = (32, 128)


def load_suite(data):
    blob = (data/"manifest.json").read_bytes()
    records = json.loads((data/"runs"/"generation.json").read_text())
    if hashlib.sha256(blob).hexdigest() != SHA or records["manifest_sha256"] != SHA:
        raise ValueError("unexpected input manifest")
    return json.loads(blob)["cases"], {r["id"]: r for r in records["files"]}


def prepare(data, case, record, oracle):
    raw = np.fromfile(data/record["input_file"], dtype="<f4")
    n = case["nsamples"]
    if raw.size != n or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"bad input: {case['id']}")
    ft = fft.rfft(raw-np.float32(raw.mean(dtype=np.float64)))
    if oracle.lib.whiten(ft, n, case["duration"]):
        raise ValueError("PRESTO whitening failed")
    x = fft.irfft(ft, n=n)
    x -= np.float32(x.mean(dtype=np.float64))
    sd = np.float32(np.sqrt(np.einsum("i,i->", x, x, dtype=np.float64)/n))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("invalid whitening scale")
    return x/sd, ft/sd


def window(case):
    # Preserve the original geometry/seeds; injections are LOCAL, witness-
    # centered searches even in the held-out split. Noise locations are blind.
    equivalent = "development" if case["source"] is not None else "calibration"
    return geometry(dict(case, role=equivalent))


def sync():
    cp.cuda.get_current_stream().synchronize()


def gpu_search(data, n, rf, zs, guard):
    sync()
    start = perf_counter()
    coeff = coefficients(data, n, rf, zs, guard=guard)
    scores = detect(coeff, cp)
    sync()
    elapsed = perf_counter()-start
    return coeff.get(), scores.get(), elapsed


def peak_stats(coeff, scores, valid, near, reference):
    s = np.where(valid, scores, -np.inf)
    iz, ir = np.unravel_index(s.argmax(), s.shape)
    winning, width, phase = best(coeff[iz, ir])
    if abs(winning-s[iz, ir]) > 2e-4:
        raise AssertionError("CPU/GPU boxcar mismatch")
    return dict(peak=float(s[iz, ir]), iz=int(iz), ir=int(ir), width=width, phase=phase,
                associated=float(np.max(s[near])), hits=int(np.count_nonzero(s > 7)),
                lost_cells=int(np.count_nonzero(valid & (reference > 7) & (s <= 7))),
                extra_cells=int(np.count_nonzero(valid & (reference <= 7) & (s > 7))),
                max_score_error=float(np.max(abs(scores[valid]-reference[valid]))))


def measure(data, case, record, oracle, index):
    start = perf_counter()
    x, ft = prepare(data, case, record, oracle)
    rc, zc, valid = window(case)
    rs = (np.arange(NR)-NR//2)*DR
    zs = (np.arange(NZ)-NZ//2)*DZ
    near = valid & (abs(rs) <= .5) & (abs(zs[:, None]) <= 1.)
    if not near.any():
        raise ValueError("empty association region")
    dft = cp.asarray(ft)
    sync()
    common = perf_counter()-start
    source = case["source"] or {}
    base = dict(id=case["id"], role=case["role"], family=case["family"],
                bank=case["bank"], duration=case["requested_duration"], n=x.size,
                model=source.get("model", "noise"), duty=source.get("duty"),
                predicted=(case.get("snr") or {}).get("accel"), rc=rc, zc=zc,
                valid=int(valid.sum()), common_s=common)
    tick = perf_counter()
    ref = patch(oracle.project(x, rc, zc)).sum(axis=0)
    truth = detect(ref, np)
    sec = perf_counter()-tick
    base_ref = peak_stats(ref, truth, valid, near, truth)
    spot_error = None
    if index % 13 == 0:
        iz, ir = base_ref["iz"], base_ref["ir"]
        exact = oracle.spot(x, rc+rs[ir], zc+zs[iz]).sum(axis=0)
        spot_error = float(np.max(abs(exact-ref[iz, ir])))
        if spot_error > 1e-6:
            raise AssertionError(("unreliable dense oracle", base["id"], spot_error))
    rows = [dict(base, method="ref", search_s=sec, coef_error=0., spot=spot_error, **base_ref)]
    for guard in (GUARDS if index % 2 else GUARDS[::-1]):
        coeff, scores, elapsed = gpu_search(dft, x.size, rc+rs[0], zc+zs, guard)
        if not np.isfinite(scores[valid]).all():
            raise ValueError("nonfinite FDAS score")
        rows.append(dict(base, method=f"g{guard}", search_s=elapsed,
                         coef_error=float(np.max(abs(coeff[valid]-ref[valid]))),
                         **peak_stats(coeff, scores, valid, near, truth)))
    return rows


def read_records(path):
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text().splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "library", "record"):
        p.add_argument(name, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--historical", required=True, type=Path)
    args = p.parse_args()
    cp.cuda.Device(args.device).use()
    cp.fft.config.get_plan_cache().set_memsize(384 * 1024**2)
    cases, records = load_suite(args.data)
    with args.historical.open() as f:
        prior = {r["id"]: int(r["hits"]) for r in csv.DictReader(f)
                 if r["kind"] == "threshold" and float(r["threshold"]) == 7}
    if len(prior) != 156:
        raise ValueError("wrong historical oracle")
    cases = sorted(cases, key=lambda c: (c["role"] not in ("development","calibration"), c["id"]))
    jobs = list(enumerate(cases))[args.shard::args.shards]
    oracle = Oracle(args.library.resolve())
    done = {rows[0]["id"] for rows in read_records(args.record)}
    args.record.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with args.record.open("a") as f:
        for j, (i, c) in enumerate(jobs, 1):
            if c["id"] not in done:
                rows = measure(args.data, c, records[c["id"]], oracle, i)
                if c["id"] in prior and rows[0]["hits"] != prior[c["id"]]:
                    raise AssertionError(("historical hit count", c["id"], rows[0]["hits"], prior[c["id"]]))
                f.write(json.dumps(rows, allow_nan=False)+"\n")
                f.flush()
            if j % 25 == 0 or j == len(jobs):
                print(f"GPU {args.device}: {j}/{len(jobs)} ({perf_counter()-start:.1f}s)", flush=True)
    print(f"cores {sorted(os.sched_getaffinity(0))}", flush=True)


if __name__ == "__main__":
    main()
