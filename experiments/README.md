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
