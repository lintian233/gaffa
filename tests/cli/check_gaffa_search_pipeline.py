"""Exercise the built CLI with a small synthetic filterbank, using only stdlib."""

import csv
import ctypes
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def write_filterbank(path, count=64, pulse_period=8, noise=False):
    with path.open("wb") as output:

        def write_key(value):
            encoded = value.encode("ascii")
            output.write(struct.pack("<i", len(encoded)))
            output.write(encoded)

        write_key("HEADER_START")
        for name, value, kind in (
            ("nchans", 4, "i"),
            ("nifs", 1, "i"),
            ("nbits", 8, "i"),
            ("tsamp", 0.001, "d"),
            ("tstart", 60432.125, "d"),
            ("fch1", 1400.0, "d"),
            ("foff", 0.0, "d"),
        ):
            write_key(name)
            output.write(struct.pack("<" + kind, value))
        write_key("HEADER_END")
        rng = random.Random(271)
        width = 4 if noise else 1
        output.write(
            bytes(
                (100 + rng.randint(-8, 8) if noise else 20)
                + (36 if noise else 10) * (sample % pulse_period < width)
                for sample in range(count)
                for _ in range(4)
            )
        )


def run(binary, config, *args, check=True):
    return subprocess.run(
        [binary, "--config", str(config), *args],
        capture_output=True,
        text=True,
        check=check,
        env=dict(os.environ, OMP_NUM_THREADS="4"),
        timeout=60,
    )


def cpu_test(binary):
    with tempfile.TemporaryDirectory(prefix="gaffa-search-pipeline-") as temporary:
        directory = Path(temporary)
        observation = directory / "observation.fil"
        write_filterbank(observation)
        prefix = directory / "result"
        config = directory / "search.yaml"
        config.write_text("""
version: 2
dm: [{low: 10, step: 1, count: 6}]
search:
  snr_threshold: -1000000
  native-cpu:
    reduction: {top_k: 1, max_groups: 1}
    ranges: [{period: [8ms, 9ms], bins: [8, 8]}]
preprocess: {kind: none}
execution: {dedispersion: {backend: cpu-subband}}
""")
        preview = run(binary, config, "--check", "-f", str(observation), "--cand", str(prefix))
        assert "Check passed" in preview.stdout, preview.stdout
        assert "samples=64" in preview.stdout, preview.stdout
        assert "dm=[10.000,15.000]" in preview.stdout, preview.stdout
        assert sorted(p.name for p in directory.iterdir()) == ["observation.fil", "search.yaml"]

        bad = directory / "bad.yaml"
        bad.write_text(config.read_text().replace("[8ms, 9ms]", "[7ms, 9ms]"))
        bad_check = run(binary, bad, "--check", "-f", str(observation), check=False)
        assert bad_check.returncode != 0, bad_check.stdout
        assert "period_min is smaller than" in bad_check.stderr, bad_check.stderr

        completed = run(binary, config, "-f", str(observation), "--cand", str(prefix))
        report = prefix.with_suffix(".out").read_text()
        candidates = prefix.with_suffix(".cand").read_text()
        for text in (completed.stdout, report):
            assert "complete           no" in text, text
            for trial in range(6):
                assert f"DM trial {trial}:" in text, text
        assert "# complete,false" in candidates, candidates
        assert "# warning," in candidates, candidates


def cuda_device_count():
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 0
    count = ctypes.c_int()
    if driver.cuInit(0) != 0 or driver.cuDeviceGetCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


def assert_pulse(candidates):
    rows = csv.DictReader(line for line in candidates.splitlines() if not line.startswith("#"))
    assert any(abs(float(row["period_seconds"]) - 0.064) < 0.001 for row in rows), candidates


def gpu_test(binary, mode):
    devices = cuda_device_count()
    if not devices:
        return 77
    with tempfile.TemporaryDirectory(prefix="gaffa-search-gpu-") as temporary:
        directory = Path(temporary)
        config = directory / "search.yaml"
        write_filterbank(directory / "observation.fil", count=6145, pulse_period=64, noise=True)
        base = """
version: 2
input: observation.fil
dm: [{low: 0, step: 1, count: 3}]
search:
"""
        native = """
  native-cuda:
    ranges: [{period: [48ms, 80ms], bins: [32, 40]}]
"""
        loki = """
  loki-cuda:
    ranges: [{period: [48ms, 80ms], bins: [32, 40]}]
"""
        execution = """
execution:
  dm_tile_size: 1
"""

        def search(name, search_ranges, extra="", resources=execution):
            config.write_text(base + search_ranges + resources + extra)
            prefix = directory / name
            result = run(binary, config, "--cand", str(prefix))
            candidates = prefix.with_suffix(".cand").read_text()
            assert_pulse(candidates)
            return result.stdout, candidates

        if mode == "cuda":
            report, implicit = search("native-auto", native)
            assert "preprocess=presto" in report and "window=original" in report, report
            _, explicit = search("native-presto", native, "preprocess: {kind: presto}\n")
            assert implicit == explicit
        else:
            report, implicit = search("loki-auto", loki)
            assert "preprocess=riptide" in report and "window=truncate" in report, report
            _, explicit = search("loki-riptide", loki, "preprocess: {kind: riptide}\n")
            assert implicit == explicit
            assert "search_samples=4096" in run(binary, config, "--check").stdout
            padded = loki.replace("loki-cuda:\n", "loki-cuda:\n    window: zero-pad\n")
            report, _ = search("loki-pad", padded)
            assert "window=zero-pad" in report, report
            assert "search_samples=8192" in run(binary, config, "--check").stdout
            report, mixed = search("mixed", native + loki)
            assert report.count("preprocess=riptide") == 2, report
            assert mixed.count("# raw_peaks,") == 1, mixed
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 2:
        cpu_test(sys.argv[1])
    else:
        sys.exit(gpu_test(sys.argv[1], sys.argv[2]))
