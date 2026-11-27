# gaffa

CUDA/C++ and Python library for pulsar data processing and fast-folding
algorithm (FFA) periodicity searches.

## Environment

```bash
conda env create -f environment.yml
conda activate gaffa
source env/dev.sh
```

The system layer should provide only the NVIDIA driver. The conda environment
provides Python 3.12, CUDA Toolkit 12.8, GCC/G++ 13, CMake, Ninja, and Conan.

## Search CLI

```bash
gaffa_search --config tests/data/example.yaml --check
gaffa_search --config tests/data/example.yaml -f observation.fil --cand results/observation
```

The CLI requires YAML `version: 2`. See [the complete example](tests/data/example-full.yaml)
for multiple search backends, device assignments, and candidate settings.
`--check` reads the observation metadata without loading samples or running a search.

For native CUDA-only searches, `gaffa_search` defaults to GPU PRESTO
whitening followed by normalisation. Use `preprocess: {kind: riptide}`
in YAML to select Riptide explicitly. With
automatic selection, specifying a running median width also selects Riptide.
CPU and Loki searches default to Riptide, including when mixed with Native CUDA.
Coherent CUDA uses PRESTO internally and does not affect this selection.
CUDA PRESTO and cuFFT are included in the standard build.

The FFT processes one DM at a time and reuses the same two plans for all tiles
on a worker. The FFA tile size remains independent. YAML can limit the explicit
PRESTO workspace with `execution.native-cuda.max_preprocess_memory`, e.g.
`512MiB`; the CLI also checks free memory and reserves space for FFA growth.
Spectra rejected by PRESTO and insufficient workspace surface as errors, with
no automatic preprocessing fallback.

## Development

```bash
just install
just test-all
```
