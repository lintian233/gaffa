"""Exercise the built CLI with a small synthetic filterbank, using only stdlib."""

import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def write_filterbank(path):
    with path.open("wb") as output:
        def write_key(value):
            encoded = value.encode("ascii")
            output.write(struct.pack("<i", len(encoded)))
            output.write(encoded)

        write_key("HEADER_START")
        for name, value, kind in (
            ("nchans", 4, "i"), ("nifs", 1, "i"), ("nbits", 8, "i"),
            ("tsamp", 0.001, "d"), ("tstart", 60432.125, "d"),
            ("fch1", 1400.0, "d"), ("foff", 0.0, "d"),
        ):
            write_key(name)
            output.write(struct.pack("<" + kind, value))
        write_key("HEADER_END")
        output.write(bytes(
            value for sample in range(64)
            for value in [20 + (10 if sample % 8 == 0 else 0)] * 4
        ))


def main(binary):
    with tempfile.TemporaryDirectory(prefix="gaffa-search-pipeline-") as temporary:
        directory = Path(temporary)
        observation = directory / "observation.fil"
        write_filterbank(observation)
        prefix = directory / "result"
        environment = dict(os.environ, OMP_NUM_THREADS="4")
        completed = subprocess.run([
            binary, "-f", str(observation), "--dm-range", "10:1:6",
            "--search", "native-cpu:0.008:0.009:8:8",
            "--dedisp-backend", "cpu-subband", "--preprocess", "none",
            "--search-top-k", "0:1", "--search-max-groups", "0:1",
            "--snr-threshold", "-1000000", "--cand", str(prefix),
        ], capture_output=True, text=True, check=True, env=environment, timeout=30)
        report = prefix.with_suffix(".out").read_text()
        candidates = prefix.with_suffix(".cand").read_text()
        for text in (completed.stdout, report):
            assert "complete           no" in text, text
            for trial in range(6):
                assert f"DM trial {trial}:" in text, text
        assert "# complete,false" in candidates, candidates
        assert "# warning," in candidates, candidates


if __name__ == "__main__":
    main(sys.argv[1])
