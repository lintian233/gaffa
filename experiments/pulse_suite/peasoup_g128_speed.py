"""Same-device speed comparison: DATA ORACLE OUT/runs/RECORD HISTORICAL SENSITIVITY.

Run serially on one idle card: timing-final.jsonl (no flags),
timing-wide.jsonl (--wide), profile.jsonl (--profile). Render OUT with
peasoup_g128_speed_report.py. No full-resolution score planes are saved.

Inputs to the timer are whitened RFFTs on device; the output is one host
float per valid template. Time-grid search includes one inverse FFT per DM.
The two native lattices intersect but are not identical. Grid records the
actual coordinates and the displacement of every paired cell.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from accel_response import C
from chirp_tree import DR, DZ, H, Oracle
from fdas_band_trial import grid as band_grid
from fdas_band_trial import select
from fdas_coherent import coefficients, detect
from fdas_fft_benchmark import interpolate, readout
from fdas_trial import load_suite, prepare, sync, window
from peasoup_resampling import RADIUS, SUB, curvature, make_control, sinc_table, warp

TIME = ("pea_nn", "inverse_nn")
G128 = "g128"
FREQ_TILE = 65536
SCORE_TILE = 131072

# Fractional offsets repeat every 32 fundamental frequencies at dr=1/64 in
# a 2N FFT. Share the 49 Kaiser-sinc weights from the sensitivity test across
# acceleration layers. Adjacent lanes read adjacent frequencies of ONE harmonic.
_read = cp.RawKernel(
    r"""
extern "C" __global__ void speed_read(
    const float2* ft, const int* idx, int regular, int offset, int len,
    const int* centers, const float2* weights, double r0, double middle,
    double shift, float2* out) {
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= len) return;
    int h = blockIdx.y+1;
    int ir = regular ? offset+j : idx[offset+j];
    int table = (h-1)*32 + (ir & 31);
    int k = centers[table] + h*(ir >> 5);
    float re = 0, im = 0;
    for (int t=0;t<49;++t) {
        float2 w = weights[table*49+t], x = ft[k+t-24];
        re += x.x*w.x - x.y*w.y;
        im += x.x*w.y + x.y*w.x;
    }
    double cycles = (.5*k)*middle + (h*(r0+ir/64.))*shift;
    float s, c;
    __sincosf(float(cycles-nearbyint(cycles))*6.283185307179586f,&s,&c);
    out[j*32+h-1] = make_float2(re*c-im*s,im*c+re*s);
}
""",
    "speed_read",
)


class ReadPlan:
    def __init__(self, n, r0, nr):
        if 2 * r0 < 25 or 2 * H * (r0 + (nr - 1) * DR) + 25 > n:
            raise ValueError("unsupported readout coordinates")
        self.r0, self.n = float(r0), n
        hrs = (np.arange(1, H + 1)[:, None] * (self.r0 + DR * np.arange(32))).ravel()
        self.centers, group, _, taps = readout(n, hrs)
        self.centers = self.centers.astype("i4")
        self.weights = taps[group].copy()
        self.dummy = cp.empty(1, "i4")

    def read(self, ft, indices, offset, count, k, out):
        n = self.n
        _read(
            ((count + 127) // 128, H),
            (128,),
            (
                ft,
                self.dummy if indices is None else indices,
                np.int32(indices is None),
                np.int32(offset),
                np.int32(count),
                self.centers,
                self.weights,
                np.float64(self.r0),
                np.float64(0.5 - 0.5 / n),
                np.float64(k * ((n - 1) * 0.5) ** 2 / n),
                out,
            ),
        )


class Grid:
    def __init__(self, case, rs, zs, valid, kind, anchor=None):
        if not np.allclose(rs, rs[0] + np.arange(len(rs)) * DR, rtol=0, atol=1e-10):
            raise ValueError("irregular frequency sampling")
        self.t, self.dt = case["duration"], case["tsamp"]
        self.n, self.rs, self.zs = case["nsamples"], rs, zs
        self.kind = kind
        iz, ir = np.nonzero(valid)
        if not len(ir):
            raise ValueError("empty grid")
        if kind == "anchor":
            accel = -zs * C / (anchor * self.t)
            unique, layer = np.unique(iz, return_inverse=True)
            self.accels = accel[unique]
        elif kind == "mapped":
            # Choose a grid at least as fine as dz at the HIGHEST frequency.
            # Keep exactly one physical trial for each valid old (r,z) cell.
            side = int(np.ceil(500 * rs[-1] * self.t / (C * DZ)))
            ai = np.rint((-zs[iz] * C / (rs[ir] * self.t)) * (side / 500)).astype("i4")
            unique, layer = np.unique(ai, return_inverse=True)
            self.accels = unique * (500.0 / side)
        elif kind == "uniform":
            side = int(np.ceil(500 * rs[-1] * self.t / (C * DZ)))
            self.accels = np.arange(-side, side + 1) * (500.0 / side)
            layer = np.repeat(np.arange(len(self.accels)), len(rs))
            ir = np.tile(np.arange(len(rs)), len(self.accels))
            iz = None
        else:
            raise ValueError(kind)
        if np.max(abs(self.accels)) > 500 + 1e-7:
            raise ValueError("out of physical bounds")
        order = np.lexsort((ir, layer))
        self.ir = ir[order].astype("i4")
        self.iz = None if iz is None else iz[order].astype("i4")
        self.count = len(ir)
        self.groups = []
        self.max_dz = None
        self.exact = 0
        self.linear = None
        self.peak_coords = []
        cumulative = np.r_[0, np.cumsum(np.bincount(layer))]
        self.spans = list(zip(cumulative[:-1], cumulative[1:]))
        maxerr = 0.0
        for a, (lo, hi) in zip(self.accels, self.spans):
            ids = self.ir[lo:hi]
            if not np.all(np.diff(ids) > 0):
                raise AssertionError("two old cells mapped to the same (f,a)")
            contiguous = ids[-1] - ids[0] + 1 == len(ids)
            self.groups.append(
                (
                    float(a),
                    None if contiguous else cp.asarray(ids),
                    int(ids[0]) if contiguous else 0,
                    int(hi - lo),
                )
            )
            if self.iz is not None:
                dz = np.abs(zs[self.iz[lo:hi]] + a * rs[ids] * self.t / C)
                self.exact += int(np.count_nonzero(dz < 1e-9))
                maxerr = max(maxerr, dz.max())
        if self.iz is not None:
            self.max_dz = float(maxerr)
            self.linear = cp.asarray((self.iz.astype("i8") * len(rs) + self.ir).astype("i4"))
            if kind == "mapped" and maxerr > DZ / 2 + 1e-8:
                raise AssertionError("grid pairing exceeded its mismatch budget")
        self.active = [
            np.flatnonzero(valid[:, j : j + FREQ_TILE].any(axis=1))
            for j in range(0, len(rs), FREQ_TILE)
        ]
        self.read = ReadPlan(self.n, rs[0], len(rs))
        sync()

    def info(self):
        return {
            "grid": self.kind,
            "n": self.n,
            "T": self.t,
            "nr": len(self.rs),
            "nz": len(self.zs),
            "na": len(self.accels),
            "cells": self.count,
            "exact_cells": self.exact,
            "max_delta_z": self.max_dz,
            "r0": float(self.rs[0]),
            "r1": float(self.rs[-1]),
            "amin": float(min(self.accels)),
            "amax": float(max(self.accels)),
        }

    def physical_z(self):
        return np.concatenate(
            [
                -a * self.rs[self.ir[lo:hi]] * self.t / C
                for a, (lo, hi) in zip(self.accels, self.spans)
            ]
        )


_pea = cp.ElementwiseKernel(
    "raw float32 x, int64 n, float64 kp",
    "float32 y",
    "double s=i; y=x[__double2ull_rn(s+s*kp*(s-double(n)))];",
    "speed_pea_nn",
)
_inverse = cp.ElementwiseKernel(
    "raw float32 x, int64 n, float64 k",
    "float32 y",
    """double s=i, A=1.+k*(n-1.);
    y=x[__double2ull_rn(2.*s/(A+sqrt(A*A-4.*k*s)))];""",
    "speed_taylor_nn",
)


def nearest(x, a, dt, method):
    k, kp = curvature(a, dt)
    if not k:
        return x, k
    kernel, factor = (_pea, kp) if method == "pea_nn" else (_inverse, k)
    return kernel(x, np.int64(x.size), factor, size=x.size), k


def search_time(spec, g, method):
    x = cp.fft.irfft(spec, n=g.n)
    result = cp.empty(g.count, "f4")
    batch = cp.empty((min(g.count, SCORE_TILE), H), "c8")
    filled = written = 0
    for a, ids, start, length in g.groups:
        y, k = nearest(x, a, g.dt, method)
        ft = cp.fft.rfft(y, n=2 * g.n)
        done = 0
        while done < length:
            count = min(len(batch) - filled, length - done)
            g.read.read(ft, ids, start + done, count, k, batch[filled : filled + count])
            done += count
            filled += count
            if filled == len(batch):
                result[written : written + filled] = detect(batch, cp)
                written += filled
                filled = 0
        del ft, y
    if filled:
        result[written:] = detect(batch[:filled], cp)
    return result.get()


def search_g128(spec, g):
    # The previously measured G128 implementation and its 65536 frequency
    # tile; compact to the same host output order as the physical bank.
    result = cp.empty((len(g.zs), len(g.rs)), "f4")
    for active, j in zip(g.active, range(0, len(g.rs), FREQ_TILE)):
        stop = min(j + FREQ_TILE, len(g.rs))
        if not len(active):
            continue
        c = coefficients(spec, g.n, g.rs[j], g.zs[active], guard=128, nr=stop - j)
        for p in range(j, stop, 4096):
            end = min(p + 4096, stop)
            result[active, p:end] = detect(c[:, p - j : end - j], cp)
        del c
    return result.ravel()[g.linear].get()


def check_readout(g, x):
    # Check our cached interpolation, phase and index indirection against the
    # original speed-independent sensitivity code at endpoints and interior.
    ids = np.unique(np.linspace(0, len(g.rs) - 1, min(19, len(g.rs)), dtype=int)).astype("i4")
    a = float(max(g.accels, key=abs))
    k, kp = curvature(a, g.dt)
    for method in TIME:
        y, _ = nearest(x, a, g.dt, method)
        previous = warp(
            x,
            sinc_table(),
            np.int64(x.size),
            k,
            kp,
            np.int32(1 if method == "pea_nn" else 3),
            np.int32(0),
            np.int32(RADIUS),
            np.int32(SUB),
            size=x.size,
        )
        if not bool(cp.array_equal(y, previous)):
            raise AssertionError("specialized gather differs from sensitivity run")
        del previous
    ft = cp.fft.rfft(y, n=2 * g.n)
    out = cp.empty((len(ids), H), "c8")
    g.read.read(ft, cp.asarray(ids), 0, len(ids), k, out)
    hr = (g.rs[ids, None] * np.arange(1, H + 1)).ravel()
    centers, group, phase, taps = readout(g.n, hr)
    rot = cp.asarray(
        np.exp(2j * np.pi * (hr * (k * ((g.n - 1) * 0.5) ** 2 / g.n) % 1)).astype("c8")
    )
    ref = interpolate(ft, centers, group, phase, taps, np.int64(2 * g.n)) * rot
    err = float(cp.max(abs(ref - out.ravel())))
    if err > 3e-4:
        raise AssertionError(("readout differs from sensitivity run", err))
    return err


def benchmark(name, case, spec, g, write, reps=5, validation=None):
    methods = (*TIME, G128) if g.iz is not None else TIME
    extra = dict(validation or {})
    if case.get("source"):
        r, z = case["grid_points"]["accel"][:2]
        matched_r = abs(g.rs[g.ir] - r) <= 0.5
        near_time = matched_r & (abs(g.physical_z() - z) <= 1)
        near_g = None if g.iz is None else matched_r & (abs(g.zs[g.iz] - z) <= 1)
    else:
        near_time = near_g = None
    reference = {}
    for rep in range(reps + 1):
        order = rep % len(methods)
        for m in methods[order:] + methods[:order]:
            sync()
            start = perf_counter()
            s = search_g128(spec, g) if m == G128 else search_time(spec, g, m)
            elapsed = perf_counter() - start
            if not np.isfinite(s).all() or len(s) != g.count:
                raise AssertionError("invalid result")
            if not rep:
                reference[m] = float(s.max())
            elif abs(reference[m] - s.max()) > 1e-4:
                raise AssertionError("unstable peak")
            near = near_g if m == G128 else near_time
            write(
                dict(
                    kind="timing",
                    work=name,
                    id=case["id"],
                    method=m,
                    rep=rep,
                    seconds=elapsed,
                    peak=float(s.max()),
                    hits=int((s > 7).sum()),
                    associated=float(s[near].max()) if near is not None and near.any() else None,
                    **g.info(),
                    **extra,
                )
            )
    print(f"{name}, {case['id']}: {g.count} cells, a layers={len(g.groups)}", flush=True)


def stages(x, spec, g, write):
    a = 500.0
    fns = {
        "ifft": lambda: cp.fft.irfft(spec, n=g.n),
        "pea_gather": lambda: nearest(x, a, g.dt, "pea_nn")[0],
        "inverse_gather": lambda: nearest(x, a, g.dt, "inverse_nn")[0],
        "rfft2n": lambda: cp.fft.rfft(x, n=2 * g.n),
    }
    for rep in range(21):
        keys = list(fns)
        for key in keys[rep % 4 :] + keys[: rep % 4]:
            sync()
            start = cp.cuda.Event()
            end = cp.cuda.Event()
            start.record()
            y = fns[key]()
            end.record()
            end.synchronize()
            ms = cp.cuda.get_elapsed_time(start, end)
            if rep:
                write(
                    {
                        "kind": "stage",
                        "work": "3600-stage",
                        "method": key,
                        "rep": rep,
                        "seconds": ms / 1000,
                        "n": g.n,
                    }
                )
            del y


class RegularBand:
    """A complete regular frequency band without host arrays per template."""

    def __init__(self, n, dt, accels):
        self.n, self.dt, self.t = n, dt, n * dt
        self.r0 = self.t / 20
        self.nr = 1 + int(np.floor((self.t / 0.005 - self.r0) / DR))
        self.groups = [(a, None, 0, self.nr) for a in accels]
        self.count = self.nr * len(accels)
        self.read = ReadPlan(n, self.r0, self.nr)


def zero_g128(spec, g):
    result = cp.empty(g.nr, "f4")
    for j in range(0, g.nr, FREQ_TILE):
        end = min(j + FREQ_TILE, g.nr)
        coeff = coefficients(spec, g.n, g.r0 + j * DR, np.array([0.0]), guard=128, nr=end - j)
        for k in range(j, end, 4096):
            high = min(k + 4096, end)
            result[k:high] = detect(coeff[0, k - j : high - j], cp)
    return result.get()


def long_input(sensitivity):
    # Same input as the 3600 s sensitivity study; no disk-sized score artifacts.
    x, dt, rc = make_control((3600, 0.005, 500, 0.05, False))
    checks = [
        json.loads(l)
        for p in (sensitivity / "runs").glob("gpu*.jsonl")
        for l in p.read_text().splitlines()
    ]
    scale = next(
        c["methods"]["reference"]["peak"]
        for c in checks
        if c["kind"] == "control"
        and (c["duration"], c["P"], c["a"], c["duty"], c["native"])
        == (3600, 0.005, 500, 0.05, False)
    )
    x = cp.random.RandomState(7312096).standard_normal(x.size, dtype="f4") + x * np.float32(
        8 / scale
    )
    spec = cp.fft.rfft(x)
    return x, dt, rc, spec


def wide(args):
    x, dt, _, spec = long_input(args.sensitivity)
    args.record.parent.mkdir(exist_ok=True, parents=True)
    with args.record.open("x") as f:
        for accels in ((0,), (-500, 0, 500)):
            g = RegularBand(x.size, dt, accels)
            # At a=0 both NN methods skip the warp and execute identical code.
            methods = ("inverse_nn", G128) if len(accels) == 1 else TIME
            for rep in range(4):
                order = rep % len(methods)
                for m in methods[order:] + methods[:order]:
                    sync()
                    start = perf_counter()
                    s = zero_g128(spec, g) if m == G128 else search_time(spec, g, m)
                    sec = perf_counter() - start
                    if not np.isfinite(s).all() or s.size != g.count:
                        raise AssertionError("invalid full-band result")
                    row = {
                        "kind": "timing",
                        "work": "wide-zero" if len(accels) == 1 else "wide-three",
                        "id": "stress-7312096",
                        "method": m,
                        "rep": rep,
                        "seconds": sec,
                        "n": g.n,
                        "T": g.t,
                        "nr": g.nr,
                        "na": len(accels),
                        "nz": 1 if len(accels) == 1 else None,
                        "cells": g.count,
                        "exact_cells": g.nr if len(accels) == 1 else None,
                        "max_delta_z": 0.0 if len(accels) == 1 else None,
                        "amin": min(accels),
                        "amax": max(accels),
                        "peak": float(s.max()),
                        "hits": int((s > 7).sum()),
                    }
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                    f.flush()
                    print(f"{row['work']} {rep} {m} {sec:.3f}s", flush=True)
                    del s


def profile(args):
    signal, dt, _, spec = long_input(args.sensitivity)
    g = RegularBand(signal.size, dt, (500,))
    del signal
    result = cp.empty(g.nr, "f4")
    batch = cp.empty((SCORE_TILE, H), "c8")
    pieces = list(range(0, g.nr, SCORE_TILE))
    events = [cp.cuda.Event() for _ in range(5 + 2 * len(pieces))]
    args.record.parent.mkdir(exist_ok=True, parents=True)
    with args.record.open("x") as f:
        for rep in range(6):
            sync()
            start = perf_counter()
            events[0].record()
            x = cp.fft.irfft(spec, n=g.n)
            events[1].record()
            y, k = nearest(x, 500.0, dt, "inverse_nn")
            events[2].record()
            ft = cp.fft.rfft(y, n=2 * g.n)
            events[3].record()
            for i, p in enumerate(pieces):
                n = min(g.nr - p, SCORE_TILE)
                g.read.read(ft, None, p, n, k, batch[:n])
                events[4 + 2 * i].record()
                result[p : p + n] = detect(batch[:n], cp)
                events[5 + 2 * i].record()
            s = result.get()
            events[-1].record()
            events[-1].synchronize()
            wall = perf_counter() - start
            spans = (
                np.array([cp.cuda.get_elapsed_time(a, b) for a, b in zip(events, events[1:])])
                / 1000
            )
            groups = {
                "ifft": spans[0],
                "inverse_gather": spans[1],
                "rfft2n": spans[2],
                "read49": spans[3:-1:2].sum(),
                "boxcar": spans[4:-1:2].sum(),
                "d2h": spans[-1],
                "wall": wall,
            }
            peak = float(s.max())
            for key, sec in groups.items():
                f.write(
                    json.dumps(
                        {
                            "kind": "profile",
                            "work": "full-layer-500",
                            "method": key,
                            "rep": rep,
                            "seconds": sec,
                            "peak": peak,
                        }
                    )
                    + "\n"
                )
            f.flush()
            del x, y, ft, s


def main(args):
    cp.cuda.Device(args.device).use()
    cp.fft.config.get_plan_cache().set_memsize(3 * 1024**3)
    if args.wide:
        wide(args)
        return
    if args.profile:
        profile(args)
        return
    cases, files = load_suite(args.data)
    by_id = {c["id"]: c for c in cases}
    oracle = Oracle(args.library.resolve())
    hist = [
        json.loads(l) for l in (args.historical / "runs" / "confirm.jsonl").read_text().splitlines()
    ]
    hist = {c["id"]: c for c in hist if c["method"] == G128}
    if len(hist) != 10:
        raise ValueError("wrong historical G128 baseline")
    args.record.parent.mkdir(exist_ok=True, parents=True)
    with args.record.open("x") as f:

        def write(row):
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()

        write(
            {
                "kind": "env",
                "gpu": cp.cuda.runtime.getDeviceProperties(args.device)["name"].decode(),
                "cupy": cp.__version__,
                "runtime": cp.cuda.runtime.runtimeGetVersion(),
            }
        )
        for id, nr in (
            ("family-171", 128),
            ("family-183-B", 128),
            ("family-335", 128),
            ("family-183-B", 8192),
        ):
            c = by_id[id]
            rc, zc, _ = window(c)
            t = c["duration"]
            rs = rc + (np.arange(nr) - nr // 2) * DR
            zs = zc + (np.arange(0, 64, 1 if c["bank"] == "slow" else 8) - 32) * DZ
            zs = zs[abs(zs) * C / (rc * t) <= 500]
            valid = (
                (abs(zs[:, None]) * C <= 500 * t * rs)
                & (rs >= t / c["period_max"])
                & (rs <= t / c["period_min"])
            )
            x, ft = prepare(args.data, c, files[id], oracle)
            spec = cp.asarray(ft)
            g = Grid(c, rs, zs, valid, "anchor", rc)
            err = check_readout(g, cp.asarray(x))
            benchmark(f"local-{c['bank']}-{nr}", c, spec, g, write, validation={"read_error": err})
        del x, ft, spec, g
        cp.fft.config.get_plan_cache().clear()
        cp.get_default_memory_pool().free_all_blocks()

        sample = select(cases)
        rs, zs, valid = band_grid(sample[0])
        banks = []
        for kind in ("mapped", "uniform"):
            sync()
            start = perf_counter()
            banks.append(Grid(sample[0], rs, zs, valid, kind))
            write({"kind": "setup", "work": "band-" + kind, "seconds": perf_counter() - start})
        for c in sample:
            x, ft = prepare(args.data, c, files[c["id"]], oracle)
            spec = cp.asarray(ft)
            for g in banks:
                info = {}
                if g.iz is not None:
                    frozen = hist[c["id"]]
                    if g.count != frozen["valid"] or g.n != frozen["n"]:
                        raise AssertionError("different historical workload")
                    info = {"history_peak": frozen["peak"], "history_hits": frozen["hits"]}
                benchmark("band-" + g.kind, c, spec, g, write, reps=3, validation=info)
        del x, ft, spec, g, banks
        cp.fft.config.get_plan_cache().clear()
        cp.get_default_memory_pool().free_all_blocks()

        # Same 5 ms/5% duty/500 m/s^2 controlled experiment, with one fixed
        # white-noise seed and reference noiseless score 8. No truth used by
        # the wide slow-band run above. The 3600 s patches are NOT full bands.
        x, dt, rc, spec = long_input(args.sensitivity)
        t = x.size * dt
        c = {"id": "stress-7312096", "duration": t, "nsamples": x.size, "tsamp": dt}
        for nr, layers in ((1, 8), (128, 1), (128, 8), (65536, 64)):
            rs = rc + DR * (np.arange(nr) - nr + 1)
            # Wide patch: benchmark a rectangle inside the physical boundary.
            z0 = -500 * (rs[0] if nr == 65536 else rc) * t / C
            zs = z0 + np.arange(layers) * DZ
            valid = abs(zs[:, None]) * C <= 500 * t * rs + 1e-6
            if nr == 128 and layers == 1:
                # At the physical boundary only the anchor survives a constant-z
                # mask. Run this one-layer throughput case just inside the edge.
                zs = np.array([-499.99 * rc * t / C])
                valid = np.ones((1, nr), bool)
            g = Grid(c, rs, zs, valid, "mapped" if nr == 65536 else "anchor", rc)
            err = check_readout(g, x)
            benchmark(
                f"long-{nr}x{layers}", c, spec, g, write, reps=5, validation={"read_error": err}
            )
            if nr == 1:
                stages(x, spec, g, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "library", "record", "historical", "sensitivity"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", type=int, default=0)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--wide", action="store_true")
    modes.add_argument("--profile", action="store_true")
    main(p.parse_args())
