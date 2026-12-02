"""Same-device, same trial coordinates: full-record dechirp/FFT versus FDAS."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from accel_response import C
from chirp_tree import DR, DZ, H, NR, NZ, Oracle, patch
from fdas_coherent import coefficients, detect
from fdas_trial import load_suite, prepare, sync, window


dechirp = cp.ElementwiseKernel(
    "raw float32 x, raw float64 w, int64 n", "complex64 y",
    """
    long long j = i % n;
    double u = (j + .5) / n - .5;
    double s, c;
    sincospi(-w[i / n] * u * u, &s, &c);
    y = complex<float>(float(c) * x[j], float(s) * x[j]);
    """, "fdas_test_dechirp")


def readout(n, rs):
    # The 2N FFT oversamples by two. Interpolate *centered complex* values
    # with a Kaiser-windowed sinc; validate the readout against the oracle.
    t = 2*rs
    center = np.floor(t+.5).astype(np.int64)
    # Only a few fractional offsets occur on a regular lattice. The common
    # weights fit in cache, including when the full band has >100k frequencies.
    frac, group = np.unique(np.round(t-center, 9), return_inverse=True)
    offsets = np.arange(-24, 25)
    d = frac[:, None]-offsets
    weight = np.sinc(d)*np.i0(12*np.sqrt(np.maximum(0., 1-(d/24.5)**2)))
    weight /= weight.sum(axis=1, keepdims=True)
    weight = weight*np.exp(2j*np.pi*(offsets/2)*(.5-.5/n))/np.sqrt(n)
    phase = np.exp(2j*np.pi*(center/2)*(.5-.5/n))
    return (cp.asarray(center), cp.asarray(group.astype("i4")), cp.asarray(phase.astype("c8")),
            cp.asarray(weight.astype("c8")))


interpolate = cp.ElementwiseKernel(
    "raw complex64 row, int64 center, int32 group, complex64 phase, raw complex64 taps, int64 size",
    "complex64 y", """
    complex<float> v(0.f, 0.f);
    for (int j=0; j<49; ++j) {
        long long k = (center+j-24) % size;
        v += row[k < 0 ? k+size : k] * taps[group*49+j];
    }
    y = v*phase;
    """, "fdas_test_readout")


def full_record(x, rs, zs, harmonics=H, weights=None, valid=None):
    n = x.size
    shape = (len(zs), len(rs), harmonics)
    out = (cp.empty if valid is None else cp.zeros)(shape, dtype=cp.complex64)
    spans = [slice(None)] * len(zs)
    if valid is not None:
        for iz in range(len(zs)):
            cols = np.flatnonzero(valid[iz])
            if cols.size and cols[-1]-cols[0]+1 != cols.size:
                raise ValueError("expected contiguous physical frequency range per drift")
            spans[iz] = slice(cols[0], cols[-1]+1) if cols.size else None
    by_drift = {}
    if weights is None:
        weights = {h: readout(n, h*rs) for h in range(1, harmonics+1)}
    for h in range(1, harmonics+1):
        for iz, z in enumerate(zs):
            if spans[iz] is not None:
                by_drift.setdefault(float(h*z), []).append((iz, h))
    drift = list(by_drift)
    chunk = max(1, min(8, (1 << 22)//n))
    for start in range(0, len(drift), chunk):
        block = drift[start:start+chunk]
        w = cp.asarray(block)
        waves = dechirp(x, w, np.int64(n), size=len(w)*n).reshape(len(w), n)
        rows = cp.fft.fft(waves, n=2*n, axis=-1)
        for j, hz in enumerate(block):
            for iz, h in by_drift[hz]:
                sl = spans[iz]
                k, group, phase, taps = weights[h]
                out[iz, sl, h-1] = interpolate(rows[j], k[sl], group[sl], phase[sl],
                                               taps, np.int64(2*n))
    return out, len(drift)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "library", "record"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", type=int, default=0)
    a = p.parse_args()
    cp.cuda.Device(a.device).use()
    cp.fft.config.get_plan_cache().set_memsize(512 * 1024**2)
    cases, records = load_suite(a.data)
    oracle = Oracle(a.library.resolve())
    # Predetermined: largest |witness z| in each bank's 900 s development
    # split; no outcomes or held-out data used for choosing timing examples.
    selected = [max((c for c in cases if c["role"] == "development" and
                     c["bank"] == bank and c["requested_duration"] == 900),
                    key=lambda c: (abs(c["grid_points"]["accel"][1]), c["id"]))
                for bank in ("slow", "middle", "fast")]
    a.record.parent.mkdir(parents=True, exist_ok=True)
    with a.record.open("x") as f:
        for case, nr in [(c, NR) for c in selected] + [(selected[1], 8192)]:
            x, ft = prepare(a.data, case, records[case["id"]], oracle)
            rc, zc, _ = window(case)
            rs = rc + (np.arange(nr)-nr//2)*DR
            idx = np.arange(0, NZ, 1 if case["bank"] == "slow" else 8)
            zs = zc + (idx-NZ//2)*DZ
            t = case["duration"]
            valid = ((rs >= t/case["period_max"]-1e-10) & (rs <= t/case["period_min"]+1e-10)
                     & (abs(zs[:, None]) <= 500*rs*t/C))
            true_scores = None
            if nr == NR:
                truth = patch(oracle.project(x, rc, zc)).sum(axis=0)[idx]
                true_scores = detect(truth, np)
            spots = [(0, 0), (len(zs)//2, nr//2), (len(zs)-1, nr-1)]
            exact = [oracle.spot(x, rs[j], zs[i]).sum(axis=0) for i, j in spots]
            dx, ds = cp.asarray(x), cp.asarray(ft)
            weights = {h: readout(x.size, h*rs) for h in range(1, H+1)}
            methods = ("fft", "g32", "g128")
            for repeat in range(4):  # warmup excluded, rotate the timed order
                for method in methods[repeat%3:] + methods[:repeat%3]:
                    sync()
                    start = perf_counter()
                    if method == "fft":
                        c, layers = full_record(dx, rs, zs, weights=weights)
                    else:
                        c = coefficients(ds, x.size, rs[0], zs, guard=int(method[1:]), nr=nr)
                        layers = None
                    s = detect(c, cp)
                    sync()
                    sec = perf_counter()-start
                    if true_scores is None:
                        assert method == "fft" and repeat == 0
                        true_scores = s.get()
                    err = float(np.max(abs(s.get()[valid]-true_scores[valid])))
                    spot = max(float(np.max(abs(c[i, j].get()-v)))
                               for (i, j), v in zip(spots, exact))
                    if method == "fft" and max(err, spot) > 3e-4:
                        raise AssertionError(("full FFT accuracy", case["id"], err))
                    if repeat:
                        row = dict(kind="paired", id=case["id"], bank=case["bank"],
                                   n=x.size, duration=case["requested_duration"], zc=zc,
                                   nr=nr, nz=len(idx), valid=int(valid.sum()),
                                   method=method, repeat=repeat, search_s=sec,
                                   unique_drift=layers, max_score_error=err, spot=spot)
                        f.write(json.dumps(row, allow_nan=False)+"\n")
                        f.flush()
                    del c, s
            print(f"{case['id']} ({case['bank']}, {nr} frequencies) complete", flush=True)
            del dx, ds, ft, x, weights
            cp.fft.config.get_plan_cache().clear()
            cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    main()
