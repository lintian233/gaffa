"""Aggregate timing-final.jsonl and timing-wide.jsonl. One CSV and one MD."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = ("pea_nn", "inverse_nn", "g128")
LABEL = {
    "local-slow-128": "900 s slow, 128 x 32",
    "local-middle-128": "900 s middle, 128 x 8",
    "local-fast-128": "900 s fast, 128 x 8",
    "local-middle-8192": "900 s middle, 8192 x 8",
    "band-mapped": "903.168 s, full 0.5-20 s, paired cells",
    "band-uniform": "903.168 s, full 0.5-20 s, regular 45 a",
    "long-1x8": "3600 s, 5 ms, 1 x 8, EXACT cells",
    "long-128x1": "3600 s, 5 ms, 128 x 1",
    "long-128x8": "3600 s, 5 ms, 128 x 8",
    "long-65536x64": "3600 s, fast patch, 65536 x 64",
    "wide-zero": "3600 s, full 5 ms-20 s, a=0",
    "wide-three": "3600 s, full 5 ms-20 s, a=-500,0,+500",
}


def main(root):
    records = [
        json.loads(line)
        for name in ("timing-final", "timing-wide", "profile")
        for line in (root / "runs" / f"{name}.jsonl").read_text().splitlines()
    ]
    data = [r for r in records if r["kind"] == "timing" and r["rep"]]
    grouped = defaultdict(dict)
    for r in data:
        key = (r["work"], r["method"], r["id"])
        assert r["rep"] not in grouped[key]
        grouped[key][r["rep"]] = r
    summaries, per_file, med = [], defaultdict(dict), {}
    for (work, method, obs), runs in grouped.items():
        assert set(runs) == set(range(1, 4 if work.startswith(("band-", "wide-")) else 6))
        r = runs[1]
        assert all(v["hits"] == r["hits"] for v in runs.values())
        per_file[work, method][obs] = np.median([v["seconds"] for v in runs.values()])
        if method == "g128" and work == "band-mapped":
            assert abs(r["peak"] - r["history_peak"]) < 1e-4 and r["hits"] == r["history_hits"]
    env = next(r for r in records if r["kind"] == "env")
    doc = [
        "# Speed: Peasoup NN, Taylor inverse NN and complex FDAS G128",
        "",
        f"Single {env['gpu']} (CuPy {env['cupy']}, CUDA runtime {env['runtime']}); no concurrent GPU jobs. Same resident PRESTO-whitened complex spectrum (synthetic post-whitening input in the 3600 s tests), H32, 64 phases, eight boxcar widths, frequency step 1/64 Fourier bin. Wall clock from device spectrum to all valid float scores copied to host, including synchronization. Time methods include one inverse FFT per DM and one 2N RFFT per physical acceleration, reused across frequencies and harmonics. G128 is the existing spectral implementation (128 guard bins, 65536-frequency tile). Excludes file IO, dedispersion, common whitening, reusable grid setup, JIT warm-up and final candidate selection.",
        "",
        "One warm-up, 5 rotated repeats per local patch; 3 per file on the two full bands. Report median of repeats, then median across the 10 files for the 903 s band. Ratio = G128 time / inverse time (above 1 favors inverse).",
        "",
        "| Search (frequency x drift where given) | Output scores | Peasoup ms | Inverse ms | G128 ms | Ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for work, description in LABEL.items():
        methods = [m for m in METHODS if (work, m) in per_file]
        expected = (
            ["inverse_nn", "g128"]
            if work == "wide-zero"
            else list(METHODS[:2])
            if work in ("wide-three", "band-uniform")
            else list(METHODS)
        )
        assert methods == expected
        r = next(r for r in data if r["work"] == work)
        for m in methods:
            vals = list(per_file[work, m].values())
            assert len(vals) == (10 if work.startswith("band-") else 1)
            p25, median, p75 = np.percentile(vals, (25, 50, 75))
            med[work, m] = median
            summaries.append(
                {
                    "kind": "summary",
                    "work": work,
                    "method": m,
                    "seconds": median,
                    "files": len(vals),
                    "file_p25_s": p25,
                    "file_p75_s": p75,
                    "cells": r["cells"],
                    "max_delta_z": r["max_delta_z"],
                    "exact_cells": r["exact_cells"],
                }
            )
        vals = [f"{1000 * med[work, m]:.2f}" if m in methods else "n/a" for m in METHODS]
        ratio = f"{med[work, 'g128'] / med[work, 'inverse_nn']:.2f}" if "g128" in methods else "n/a"
        doc.append(f"| {description} | {r['cells']:,} | " + " | ".join(vals) + f" | {ratio} |")
    setup = {r["work"]: r["seconds"] for r in records if r["kind"] == "setup"}
    doc += [
        "",
        f"On the slow band both paired searches return 2,514,496 scores. G128 uses 43 uniform z layers, the physical bank uses 45 a layers with a different subset of frequencies in each. Each valid (r,z) maps to its nearest physical layer; max |delta z|=0.06104, 112,716 cells exactly coincide. The regular version evaluates all 5,072,220 (r,a) pairs on the same 45 layers; relative to G128's native 43-layer search it took {med['band-uniform', 'inverse_nn']:.4f} vs {med['band-mapped', 'g128']:.4f} s/DM, with different template counts. Benchmark grid/ordering construction, reused for all files: {setup['band-mapped']:.3f} s paired, {setup['band-uniform']:.3f} s regular (includes validation/host indexing).",
        "",
    ]
    for m in METHODS:
        r = [r for r in data if r["work"] == "band-mapped" and r["method"] == m and r["rep"] == 1]
        recover = sum(v["associated"] > 7 for v in r if v["associated"] is not None)
        false = sum(v["hits"] > 0 for v in r if v["associated"] is None)
        assert sum(v["associated"] is not None for v in r) == 5
        summaries.append(
            {
                "kind": "check",
                "work": "band-mapped",
                "method": m,
                "injections_recovered": recover,
                "injections": 5,
                "false_obs": false,
                "nulls": 5,
            }
        )
    checks = [v for v in summaries if v["kind"] == "check"]
    tiny = [
        next(v["peak"] for v in data if v["work"] == "long-1x8" and v["method"] == m)
        for m in METHODS
    ]
    read_error = max(r.get("read_error", 0) for r in data)
    wide_peaks = [
        next(r for r in data if r["work"] == "wide-three" and r["method"] == m) for m in METHODS[:2]
    ]
    doc += [
        "On the 5 injections / 5 independent noise observations, threshold >7 and association within 0.5 frequency bin and 1 drift bin, recovered/false-observation counts in method order: "
        + ", ".join(f"{c['injections_recovered']}/{c['false_obs']}" for c in checks)
        + ". G128 reproduced all 10 historical peak scores and hit counts. The specialized gather matched the sensitivity-run arrays bitwise on the checked inputs; the cached complex readout differed from the old readout by at most "
        + f"{read_error:.2g} in normalized coefficient amplitude at the checked points. At 5 ms and eight strictly identical nonzero (r,a) trials the peak scores were {', '.join(f'{v:.3f}' for v in tiny)}. Over the three whole physical tracks the Peasoup/inverse peaks were "
        + "/".join(f"{r['peak']:.3f}" for r in wide_peaks)
        + " with "
        + "/".join(str(r["hits"]) for r in wide_peaks)
        + " cells above 7. This is one weak injection, not a recovery-rate estimate.",
        "",
    ]
    sm = {}
    for key in ("ifft", "pea_gather", "inverse_gather", "rfft2n"):
        t = [r["seconds"] for r in records if r["kind"] == "stage" and r["method"] == key]
        assert len(t) == 20
        sm[key] = np.median(t) * 1000
        summaries.append(
            {"kind": "stage_summary", "work": "3600-stage", "method": key, "seconds": np.median(t)}
        )
    doc += [
        f"72 million samples at 50 us on the same card, isolated CUDA event medians (20 repeats): inverse FFT {sm['ifft']:.2f} ms once per DM, Peasoup gather {sm['pea_gather']:.2f} ms/layer, Taylor inverse gather {sm['inverse_gather']:.2f} ms/layer, padded real FFT {sm['rfft2n']:.2f} ms/layer. The inverse adds {sm['inverse_gather'] - sm['pea_gather']:.2f} ms to the gather. These component measurements do not include interpolation/scoring and are not independent end-to-end measurements.",
        "",
        "The 128 x 8 long patch has 897 physical cells after the |a|<=500 boundary cut. The 65536 x 64 long patch samples the fast edge (about 0.284 Hz wide): 4,194,304 paired cells, 64 z vs 113 physical layers, maximum drift discrepancy 0.06250. Other local banks fix z vs a at the center and nearly coincide off-center. The zero-acceleration full band has exactly the same trials for all algorithms (both time methods literally execute identical code; measured once). The unchanged G128 has no zero-drift shortcut; its time there must not be multiplied by the number of acceleration layers. For the three physical tracks, G128 cannot represent three constant-a tracks with three constant-z rows; no fictitious G128 time is reported.",
        "",
    ]
    phases = {}
    for key in ("ifft", "inverse_gather", "rfft2n", "read49", "boxcar", "d2h", "wall"):
        vals = [
            r["seconds"]
            for r in records
            if r["kind"] == "profile" and r["method"] == key and r["rep"]
        ]
        assert len(vals) == 5 and min(vals) > 0
        phases[key] = np.median(vals)
        summaries.append(
            {
                "kind": "profile_summary",
                "work": "full-layer-500",
                "method": key,
                "seconds": phases[key],
            }
        )
    share = 100 * (phases["read49"] + phases["boxcar"]) / phases["wall"]
    doc += [
        "Full 3600 s band, ONE physical +500 layer, continuous inverse pipeline, medians over 5 instrumented repeats: "
        + ", ".join(f"{k} {v * 1000:.2f} ms" for k, v in phases.items())
        + f". Reading H32 fractional-bin coefficients plus profile/boxcar scoring consumed {share:.1f}% of wall time, of which profile/boxcar alone accounted for {100 * phases['boxcar'] / phases['wall']:.1f}% of the total. Medians need not add exactly.",
        "",
    ]
    layers = 1 + 2 * int(np.ceil(500 * 200 * 3600**2 / (299792458 * 0.125)))
    per = med["wide-three", "inverse_nn"] / 3
    hours = per * layers / 3600
    summaries.append(
        {
            "kind": "extrapolation",
            "work": "uniform-full-a500",
            "method": "inverse_nn",
            "na": layers,
            "cells": layers * 46068481,
            "seconds_per_layer": per,
            "gpu_h_per_dm": hours,
        }
    )
    doc += [
        f"Scale only, not a measured survey: the three whole physical tracks average {per:.3f} s per track. A uniform physical bank with worst-case delta z<=1/8 at 200 Hz would have {layers:,} layers ({layers * 46068481:,} templates/DM). Holding that throughput gives about {hours:.1f} GPU h/DM. This requires streaming small groups of acceleration layers, includes bulk score download, and slightly overcounts the once-per-DM inverse FFT. The earlier G128 triangular-grid estimate was 29.24 GPU h/DM for 1,593,627,216,757 templates; these grids and trial counts differ. No full 1500-DM survey was run.",
        "",
        "Conclusion: the accurate inverse is competitive on a small number of physical tracks and won the tested slow-band workload. G128 won the dense high-drift patches. A physical FFT should be shared across the full frequency band before moving to the next acceleration. Local timings are not a universal speedup, and standalone Peasoup's power-harmonic search is not this coherent H32 statistic.",
    ]
    rows = summaries + records
    fields = list(dict.fromkeys(key for row in rows for key in row))
    out = root / "report"
    out.mkdir(exist_ok=True)
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    text = "\n".join(doc) + "\n"
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
