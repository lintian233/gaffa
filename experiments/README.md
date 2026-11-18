# Algorithm experiments

Experiments compare proposed algorithms and validate them against the existing
GAFFA API. They are opt-in, not installed, and not part of the default tests or
the production `gaffa_benchmarks` target. Production code must not depend on
this directory.

With the GAFFA development environment active:

```sh
just --list experiments
just experiments build
just experiments test
```

The recipes keep their build cache in `build/experiments`. CUDA smoke tests
require a visible GPU. Give large experiments an explicit output directory
outside the repository, or under the ignored `reports/` directory. Keep
source code, small fixtures and reproduction instructions in Git, not generated
time series, measurement sets or profiler captures.

## FFA experiments

- `bench-ffa-sampling`: trial sampling versus estimated pulse loss.
- `bench-ffa-graph`: fixed-bin dependency pruning versus the exact transform.
- `bench-ffa-merge`: experimental CUDA merge fusion versus the production
  kernels. Its target alone compiles the private headers for the reference.
- `bench-ffa-tiling`: full batch versus serial tiles using one prepared CUDA
  program and fixed buffers. Both timings use CUDA events on the same stream;
  input upload and validation are outside the measurements.

Small transform check:

```sh
just experiments bench-ffa-tiling 137 511 7 3 1 0 validate
```

## Preprocessing

[PRESTO whitening](whitening/presto_whitening.md) compares the reference
frequency-domain whitening with the current running-median preprocessing.
Both paths use the same GAFFA FFA search.

## Injection validation

[Pulse suite](pulse_suite/pulse_suite.md) covers metadata planning, waveform
generation, paired CUDA searches and offline reports. The
[small injection pilot](pulse_suite/pulse_injection.md) can validate this
workflow without materializing a full suite. Existing data and resume
markers remain compatible after the directory move.
