"""Materialise a frozen binary-injection manifest as raw, little-endian float32."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from math import sqrt
from pathlib import Path
import shutil
import tempfile
from time import monotonic

import numpy as np
import scipy
from scipy.fft import irfft
from scipy.optimize import brentq

from accel_manifest import VERSION, validate
from accel_preflight import data_rows, report as preflight_report
from accel_response import C, phase_law, profile_harmonics


BLOCK = 1 << 18
PROFILE_BINS = 1 << 15
PROBES = 257
DTYPE = np.dtype("<f4")


def background(n, dt, knee, white_seed, red_seed):
    """Unit white noise plus independent Gaussian modes with PSD (knee/f)^2."""
    white = np.random.Generator(np.random.PCG64(white_seed)).standard_normal(n, dtype=np.float32)
    white -= np.float32(white.mean(dtype=np.float64))
    if knee == 0:
        return white
    rng = np.random.Generator(np.random.PCG64(red_seed))
    spectrum = rng.standard_normal(2*(n//2+1), dtype=np.float32).view(np.complex64)
    spectrum[0] = 0.
    # Positive modes each have two N(0,N/2) components before PSD shaping;
    # only the (even-N) Nyquist mode has a single real N(0,N) component.
    if not n % 2:
        spectrum[-1] = sqrt(2)*float(spectrum[-1].real)
    scale = sqrt(n/2)*knee*(n*dt)
    for start in range(1, spectrum.size, BLOCK):
        stop = min(start+BLOCK, spectrum.size)
        spectrum[start:stop] *= (scale/np.arange(start, stop, dtype=np.float64)).astype(np.float32)
    white += irfft(spectrum, n=n, workers=1, overwrite_x=True)
    return white


def add_pulse(data, case, coeffs, f, residual):
    """Add the unwhitened, DC-free propagated profile at sample midpoints."""
    lut = np.fft.irfft(np.r_[0., coeffs], n=PROFILE_BINS)*(PROFILE_BINS*case["mean_flux"])
    n = data.size
    phase_poly = np.polynomial.polynomial.polyadd(residual.coef, [0., f*case["duration"]/2])
    energy = 0.
    for start in range(0, n, BLOCK):
        stop = min(start+BLOCK, n)
        u = (np.arange(start, stop, dtype=np.float64)+.5)*(2/n)-1
        position = np.polynomial.polynomial.polyval(u, phase_poly)*PROFILE_BINS
        index = np.floor(position).astype(np.int64)
        frac = position-index
        left = lut[index & (PROFILE_BINS-1)]
        wave = left + frac*(lut[(index+1) & (PROFILE_BINS-1)]-left)
        energy += np.dot(wave, wave)
        data[start:stop] += wave
    return sqrt(energy)


def direct_signal(case, indices, coeffs):
    """Independent sparse check without phase interpolation or the profile LUT."""
    s = case["source"]
    if s is None:
        return np.zeros(len(indices))
    t = (indices.astype(np.float64)+.5)*case["tsamp"]-case["duration"]/2
    if s["model"] == "orbit":
        w = 2*np.pi/s["pb_s"]
        x, theta = s["x_lts"], s["theta_rad"]
        # Solve arrival = emission + differential light travel time.
        em = [brentq(lambda u: (u-ti)+x*(np.sin(theta+w*u)-np.sin(theta)),
                     ti-2*x-1, ti+2*x+1) for ti in t]
        phase = np.array(em)/s["period"]
    else:
        delay = (s["a"]*t**2/2 + s["j"]*t**3/6 + s["s"]*t**4/24)/C
        phase = (t-delay)/s["period"]
    h = np.arange(1, len(coeffs)+1)
    return 2*case["mean_flux"]*(np.exp(2j*np.pi*(phase % 1)[:, None]*h) @ coeffs).real


def check_file(path, case, digest, indices, bg, coeffs):
    sha = hashlib.sha256()
    size, total, squares, lo, hi = 0, 0., 0., np.inf, -np.inf
    with path.open("rb") as stream:
        while raw := stream.read(4*BLOCK):
            sha.update(raw)
            x = np.frombuffer(raw, dtype=DTYPE)
            low, high = float(x.min()), float(x.max())
            if not (np.isfinite(low) and np.isfinite(high)):
                raise ValueError(f"nonfinite sample in {path}")
            lo, hi = min(lo, low), max(hi, high)
            y = x.astype(np.float64)
            total += y.sum()
            squares += np.dot(y, y)
            size += x.size
    if size != case["nsamples"] or sha.hexdigest() != digest:
        raise ValueError(f"payload length or SHA-256 mismatch: {path}")
    mean = float(total/size)
    std = sqrt(squares/size-mean**2)
    if std == 0:
        raise ValueError(f"constant observation: {path}")
    truth = direct_signal(case, indices, coeffs)
    disk = np.memmap(path, dtype=DTYPE, mode="r")[indices].astype(np.float64)
    err = np.abs((disk-bg)-truth)
    if case["source"] is not None:
        # Linear table interpolation: max |p''| * bin_width^2/8. Also allow
        # the preflight orbit interpolator's documented 1e-8 cycle bound.
        h = 2*np.pi*np.arange(1, len(coeffs)+1)
        margin = 2*case["mean_flux"]*np.sum(np.abs(coeffs)*(h*h/(8*PROFILE_BINS**2)+1.1e-8*h))
        if np.any(err > 2*np.spacing(np.abs(bg+truth).astype(np.float32))+margin+1e-12):
            raise ValueError(f"on-disk injection disagrees with direct Fourier synthesis: {path}")
    elif np.any(err):
        raise ValueError(f"nonzero injected signal in noise control: {path}")
    return dict(sha256=digest, input_bytes=4*size, sample_mean=mean, sample_sd=std,
                sample_min=lo, sample_max=hi, probe_samples=len(indices), probe_max_abs_error=float(max(err)))


def render_one(task):
    directory, case = task
    n, dt, s = case["nsamples"], case["tsamp"], case["source"]
    knee = (s if s is not None else case)["knee_hz"]
    data = background(n, dt, knee, case["white_seed"], case["red_seed"])
    # Shared probe locations for paired observations, including both boundaries.
    gen = np.random.Generator(np.random.PCG64(case["white_seed"] ^ 0xF17E))
    indices = np.unique(np.r_[0, n-1, gen.integers(0, n, size=PROBES-2)])
    bg = data[indices].astype(np.float64)
    coeffs = np.empty(0, dtype=np.complex128)
    actual, expected = 0., 0.
    if s is not None:
        f, residual = phase_law(s, case["duration"])
        _, coeffs = profile_harmonics(s, f, dt)
        actual = add_pulse(data, case, coeffs, f, residual)
        expected = sqrt(2*n)*np.linalg.norm(coeffs)*case["mean_flux"]
        if not abs(actual/expected-1) < .004 + 1.5/(f*case["duration"]):
            raise ValueError(f"finite-window signal energy outside tolerance: {case['id']}")
    path = directory/(case["id"]+".f32")
    raw = memoryview(data.astype(DTYPE, copy=False)).cast("B")
    digest = hashlib.sha256(raw).hexdigest()
    with path.open("xb") as stream:
        stream.write(raw)
    del raw, data
    checked = check_file(path, case, digest, indices, bg, coeffs)
    return dict(id=case["id"], input_file="inputs/"+path.name, raw_signal_l2=actual,
                periodic_raw_signal_l2=float(expected), **checked)


def generation_report(cases, stats, elapsed):
    total = sum(s["input_bytes"] for s in stats)
    lookup = {r["id"]: r for r in cases}
    white = [s["sample_sd"] for s in stats if lookup[s["id"]]["source"] is None
             and lookup[s["id"]]["knee_hz"] == 0]
    rel = [abs(s["raw_signal_l2"]/s["periodic_raw_signal_l2"]-1) for s in stats if s["raw_signal_l2"]]
    strata = Counter((c["bank"], c["requested_duration"]) for c in cases)
    return (f"\n## 数据生成验收\n\n"
            f"实写并重新读取 {len(stats)} 个小端 float32 一维序列，{total//4:,} 个样本，"
            f"{total:,} 字节（{total/1e9:.3f} GB，{total/2**30:.3f} GiB）。"
            f"生成和回读用时 {elapsed:.1f} 秒。\n\n"
            "|周期档|900 s|1800 s|3600 s|\n|---|---:|---:|---:|\n"
            + "".join("|"+bank+"|"+"|".join(str(strata[bank,t]) for t in (900,1800,3600))+"|\n"
                      for bank in ("fast","middle","slow"))
            + f"\n全部逐文件字节数、SHA-256、有限值和非恒值检查通过。"
            f"{sum(s['probe_samples'] for s in stats):,} 个磁盘样点减去本次实现的噪声后，"
            f"与直接傅里叶合成的最大绝对差 {max(s['probe_max_abs_error'] for s in stats):.3g} "
            f"（每采样白噪声标准差单位）；无源对照的信号差为零。"
            f"注入波形 L2 相对周期平均预测的绝对偏差：中位 {np.median(rel)*100:.4f}%，"
            f"最大 {max(rel)*100:.4f}%。{len(white)} 条白噪声无源对照样本标准差 "
            f"{min(white):.6f}–{max(white):.6f}。\n\n"
            "文件无头，无单独 RF 频道；采样间隔、DM、运动真值和期望分数见 manifest。"
            "按冻结通量在未白化的噪声上注入，未按实现的噪声或测得分数重新调幅。"
            "此次未运行搜索，S/N 栏仍为先验预测。\n")


def run(root, expected_hash, jobs):
    blob = (root/"manifest.json").read_bytes()
    manifest_hash = hashlib.sha256(blob).hexdigest()
    if manifest_hash != expected_hash:
        raise ValueError("manifest SHA-256 mismatch")
    m = json.loads(blob)
    cases = m["cases"]
    if m["design"] != VERSION or jobs < 1:
        raise ValueError("unexpected manifest design or worker count")
    validate(cases)
    total = sum(c["bytes"] for c in cases)
    if total != m["planned_input_bytes"] or shutil.disk_usage(root).free < total + (1 << 28):
        raise ValueError("incorrect size declaration or insufficient disk space")
    if (root/"inputs").exists() or (root/"runs"/"generation.json").exists():
        raise FileExistsError("refusing to overwrite published observations")
    start = monotonic()
    with tempfile.TemporaryDirectory(prefix=".render-", dir=root) as tmp:
        stage = Path(tmp)
        inputs = stage/"inputs"
        inputs.mkdir()
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            stats = []
            for row in pool.map(render_one, ((inputs,c) for c in cases)):
                stats.append(row)
                if len(stats) % 50 == 0 or len(stats) == len(cases):
                    print(f"{len(stats)}/{len(cases)} observations written and verified", flush=True)
        elapsed = monotonic()-start
        if (sum(s["input_bytes"] for s in stats) != total or
                len({s["sha256"] for s in stats}) != len(cases)):
            raise ValueError("invalid dataset size or duplicate observations")
        gen = {s["id"]: s for s in stats}
        predictions = {r["id"]: r for r in data_rows(cases)}
        columns = list(next(iter(predictions.values()))) + [k for k in stats[0] if k != "id"]
        with (stage/"results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for c in cases:
                row = predictions.get(c["id"], {k:c[k] for k in ("id","family","role","track","bank",
                                      "requested_duration","duration","nsamples","tsamp")})
                if c["source"] is None:
                    row = dict(row, knee_hz=c["knee_hz"])
                writer.writerow(dict(row, **{k:v for k,v in gen[c["id"]].items() if k != "id"}))
        # Preserve preflight results; its historical opening describes that stage only.
        text = preflight_report(cases).replace("只生成 manifest，未生成时序或运行盲搜。未来输入为",
                                               "预检时尚未生成时序；下节记录数据生成验收。计划输入为", 1)
        (stage/"report.md").write_text(text+generation_report(cases, stats, elapsed))
        record = dict(manifest_sha256=manifest_hash, format="little-endian float32, headerless",
                      renderer="binary-render-v1", numpy=np.__version__, scipy=scipy.__version__,
                      rng="NumPy PCG64; float32 standard_normal; white DC removed; red independent Fourier modes",
                      model="unwhitened channel transfer at f_mid; phase at bin centres relative to T/2",
                      profile_bins=PROFILE_BINS, workers=jobs, elapsed_seconds=elapsed, files=stats)
        (stage/"generation.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
        (root/"runs").mkdir(exist_ok=True)
        (root/"report").mkdir(exist_ok=True)
        inputs.rename(root/"inputs")
        (stage/"generation.json").replace(root/"runs"/"generation.json")
        for name in ("results.csv", "report.md"):
            (stage/name).replace(root/"report"/name)
    print(f"Published {total:,} bytes at {root/'inputs'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--jobs", type=int, default=1)
    opts = parser.parse_args()
    run(opts.root, opts.manifest_sha256, opts.jobs)
