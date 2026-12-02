"""A preselected slow bank searched edge to edge, without witness-centered tiles."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from accel_response import C
from chirp_tree import DR, DZ, H, Oracle
from fdas_coherent import coefficients, detect
from fdas_fft_benchmark import full_record, readout
from fdas_trial import load_suite, prepare, sync


def select(cases):
    pool = [c for c in cases if c["bank"] == "slow" and c["requested_duration"] == 900]
    noise = sorted((c for c in pool if c["role"] == "holdout"), key=lambda c: c["id"])
    src = sorted((c for c in pool if c["role"] == "blind"), key=lambda c: c["id"])
    rng = np.random.default_rng(6143)
    sources = {}
    for i in rng.permutation(len(src)):
        c = src[i]
        sources.setdefault(c["family"], c)
    if len(noise) != 5 or len(sources) < 5:
        raise ValueError("unexpected full-band split")
    return [c for pair in zip(list(sources.values())[:5], noise) for c in pair]


def grid(case):
    t = case["duration"]
    lo, hi = t/case["period_max"], t/case["period_min"]
    rs = lo + np.arange(1+int(np.floor((hi-lo)/DR)))*DR
    layers = int(np.floor(500*rs[-1]*t/(C*DZ)))
    zs = np.arange(-layers, layers+1)*DZ
    valid = abs(zs[:, None]) <= 500*rs*t/C
    return rs, zs, valid


def score_band(data, n, rs, zs, valid, method, weights, tile=4096):
    scores = cp.full(valid.shape, -cp.inf, dtype=cp.float32)
    # The full-record comparator transforms each distinct h*z only once over
    # the ENTIRE bank, not once per frequency tile. Tile only the detection.
    if method == "fft":
        full, _ = full_record(data, rs, zs, weights=weights, valid=valid)
    for j in range(0, len(rs), tile):
        sl = slice(j, min(j+tile, len(rs)))
        active = np.flatnonzero(valid[:, sl].any(axis=1))
        if method == "fft":
            a = full[active, sl, :]
        else:
            a = coefficients(data, n, rs[j], zs[active], guard=int(method[1:]), nr=sl.stop-j)
        for k in range(j, sl.stop, 4096):
            stop = min(sl.stop, k+4096)
            scores[active, k:stop] = detect(a[:, k-j:stop-j], cp)
    return scores.get()


def compare_tiles(args, cases, records):
    # Performance follow-up on a development case, never used to change the
    # frozen guard or reclassify held-out results. Include transfer for all.
    c = next(c for c in cases if c["id"] == "family-171")
    if c["role"] != "development":
        raise ValueError("tile comparison is development-only")
    x, ft = prepare(args.data, c, records[c["id"]], Oracle(args.library.resolve()))
    dx, ds = cp.asarray(x), cp.asarray(ft)
    rs, zs, valid = grid(c)
    weights = {h: readout(x.size, h*rs) for h in range(1, H+1)}
    tiles = (0, 4096, 16384, 32768, 65536)
    with args.record.open("x") as f:
        for rep in range(4):
            for tile in tiles[rep%len(tiles):] + tiles[:rep%len(tiles)]:
                m = "g128" if tile else "fft"
                sync()
                start = perf_counter()
                s = score_band(ds if tile else dx, x.size, rs, zs, valid, m, weights, tile or 4096)
                sec = perf_counter()-start
                if not rep and not tile:
                    ref = s
                if rep:
                    row = dict(kind="tile", method=m, tile=tile, repeat=rep, id=c["id"],
                               n=x.size, valid=int(valid.sum()), search_s=sec,
                               max_score_error=float(np.max(abs(s[valid]-ref[valid]))),
                               lost_cells=int(np.sum(valid & (ref>7) & (s<=7))),
                               extra_cells=int(np.sum(valid & (ref<=7) & (s>7))))
                    f.write(json.dumps(row, allow_nan=False)+"\n")
                    f.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","library","record"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--compare-tiles", action="store_true")
    p.add_argument("--confirm-tile", type=int, help="repeat paired FFT/G128 after development timing")
    args = p.parse_args()
    cp.cuda.Device(args.device).use()
    cp.fft.config.get_plan_cache().set_memsize(512 * 1024**2)
    cases, records = load_suite(args.data)
    args.record.parent.mkdir(parents=True, exist_ok=True)
    if args.compare_tiles:
        compare_tiles(args, cases, records)
        return
    sample = select(cases)
    rs, zs, valid = grid(sample[0])
    n = sample[0]["nsamples"]
    weights = {h:readout(n, h*rs) for h in range(1, H+1)}
    oracle = Oracle(args.library.resolve())
    with args.record.open("x") as f:
        for i, c in enumerate(sample):
            if c["nsamples"] != n or c["duration"] != sample[0]["duration"]:
                raise ValueError("full-band geometry changed")
            x, ft = prepare(args.data, c, records[c["id"]], oracle)
            dx, ds = cp.asarray(x), cp.asarray(ft)
            scores, timings = {}, {}
            methods = ("fft", "g128") if args.confirm_tile else ("fft","g32","g128")
            order = i % len(methods)
            for m in methods[order:]+methods[:order]:
                sync()
                start = perf_counter()
                tile = (args.confirm_tile or 4096) if m != "fft" else 4096
                scores[m] = score_band(dx if m == "fft" else ds, n, rs, zs, valid, m, weights, tile)
                timings[m] = perf_counter()-start
            # Truth is used only after ALL three blind searches are finished.
            near = None
            if c["source"] is not None:
                r, z = c["grid_points"]["accel"][:2]
                near = valid & (abs(rs-r) <= .5) & (abs(zs[:, None]-z) <= 1.)
            for m in methods:
                s = np.where(valid, scores[m], -np.inf)
                iz, ir = np.unravel_index(s.argmax(), s.shape)
                hits = valid & (s > 7)
                ref = valid & (scores["fft"] > 7)
                row = dict(kind="confirm" if args.confirm_tile else "full_band",
                           tile=(args.confirm_tile or 4096) if m != "fft" else 0,
                           method=m, role=c["role"], id=c["id"],
                           bank=c["bank"], n=n, nr=len(rs), nz=len(zs), valid=int(valid.sum()),
                           duration=c["duration"], peak=float(s[iz,ir]), best_r=float(rs[ir]),
                           best_z=float(zs[iz]), hits=int(hits.sum()), lost_cells=int((ref & ~hits).sum()),
                           extra_cells=int((~ref & hits).sum()), search_s=timings[m],
                           associated=None if near is None else float(np.max(s[near])),
                           max_score_error=float(np.max(np.abs(s[valid]-scores["fft"][valid]))))
                f.write(json.dumps(row, allow_nan=False)+"\n")
            f.flush()
            print(f"full band {i+1}/{len(sample)}: {c['id']}", flush=True)


if __name__ == "__main__":
    main()
