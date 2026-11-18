# Nested pulse suite (isolated experiment)

This benchmark does not change production algorithms, plans, Python APIs, or
candidate rules. It compares the same native CUDA FFA search after either the
5-second Riptide running median and normalization, or the separately tested
PRESTO whitening extraction, inverse FFT, and normalization.

## Commands

Activate the `gaffa` conda environment; the recipes source `env/dev.sh`.
`just` recipe arguments are positional, not `name=value`.

```sh
just experiments test-pulse-suite
just experiments plan-pulse-suite /path/on/hdd/new-suite
just experiments generate-pulse-suite /path/on/hdd/new-suite 10 0 --resume
just experiments run-pulse-suite /path/on/hdd/new-suite 10 0 --resume
just experiments report-pulse-suite /path/on/hdd/new-suite 10 --plots
```

Planning creates the complete manifest and coverage reports, never `.f32`
inputs. Generation and search are independent, explicitly tier-limited steps.
There is no recipe that silently generates the 200 GB layer. Resume checks the
complete manifest token and the input content hash. SHA-256 input hashes are
also recorded by the final report. Interruptions leave completed per-case
artifacts intact; a partial run is not accepted as a complete tier.

Python analysis needs NumPy and PyYAML; plots additionally need Matplotlib.
Planning itself uses only the Python standard library. Explicit `--replace`
can revise a recognized suite: planning archives previous metadata, while
generation/search replace only the explicitly selected tier. It is mutually
exclusive with `--resume`; an old-manifest result is never accepted as current.

## Injection-only 30 GB extension

The revised 30 GB design adds 704 injected inputs (208 for threshold
calibration, 496 for blind evaluation) to the existing 10 GB dataset, without
copying it or generating more pure-noise data. This is not the legacy tier-30
selection. Paths below are positional, with `output` first.

```sh
just experiments plan-pulse-extension /path/on/hdd/extension /path/on/hdd/baseline
just experiments generate-pulse-suite /path/on/hdd/extension 30 0
just experiments verify-pulse-extension /path/on/hdd/extension
```

Planning writes `manifest.json`, `manifest.csv`, `sources.csv`, and per-split
`coverage.csv`/`coverage.md` before materializing any samples. Each family has
six pulse sources, one trial DM, and paired white/red variants. Independent
seeds separate the two roles; period subrange, DM class, and intrinsic width
class are checked together. Faint through bright sources are included, with
extra bright 5-20 s examples in the slow bank. To inspect this bright end, the
planner also supports `--probe`, which selects only 12 red10 calibration files
for a stand-alone development run with the benchmark executable.

Verification checks all file lengths, finite samples, rendered template SNRs
and paired amplitudes, and emits `checksums.csv`, `rendered-sources.csv`, and
`generation-summary.md`. Payload is about 18.01 GB new, or 27.44 GB with the
unchanged baseline. The extension contains no real backgrounds; those and the
fixed-amplitude comparisons are separate.

To search the entire extension on one GPU and report the completed run:

```sh
just experiments run-pulse-suite /path/on/hdd/extension 30 0 --resume
just experiments report-pulse-extension /path/on/hdd/extension
```

On two GPUs, launch one `run` worker per device from
`build/experiments/bin/gaffa_pulse_suite_benchmark` with `--shard 0 2` and
`--shard 1 2`, respectively. Both use the same directory, with disjoint
case outputs and separate shard completion markers. Shards round-robin whole
background families in manifest order. After both workers finish, use
`just experiments report-pulse-extension /path/on/hdd/extension 2`. Do not run overlapping
partitions against the same directory.

The extension report fits unmatched-candidate thresholds on its injection
calibration cases and applies them to the blind cases. It reports actual
blind burden, including lower bounds when the saved score tail is truncated.
This is not pure-noise false-alarm calibration: unmatched candidates can be
caused by the injections. `report-pulse-suite` is for the legacy suite only.

For stratified tables and paired bootstrap intervals from the completed report:

```sh
just experiments analyze-pulse-extension /path/on/hdd/extension reports/experiments/pulse-suite \
  --baseline /path/on/hdd/baseline --plots
```

The analysis reads saved scores, not waveforms. The output directory is
explicit. The legacy threshold comparison and plotting are optional.

## Plan and storage

The main suite has three banks:

| Bank | Search period | Input sample time | FFA bins |
|---|---|---|---|
| fast | 10-50 ms | 98.304 us | 64-72 |
| middle | 50-500 ms | 196.608 us | 128-144 |
| slow | 0.5-20 s | 512 us | 256-288 |

Each bank includes approximately 900, 1800, and 3600 seconds. Nearby
FFT-friendly sample counts represent actual generated observation lengths,
never zero padding. The actual duration is always `nsamples * tsamp`.

Layers 10/30/100/200 are nested metadata selections. Their main inputs are
approximately 8.9/26.8/89.2/160.6 decimal GB. Current fixed-amplitude references
bring these to approximately 9.43/28.30/94.35/169.83 GB. The remaining budget is
reserved, not reported as already generated or covered. Additional real data,
RFI, and red-slope experiments are explicitly deferred.

The complete main plan contains 1512 calibration, 1512 holdout, 756 statistical,
and 756 diagnostic observations. Small layers use the same immutable role
assignment and are only feasibility pilots. Diagnostic and statistical
cohorts have separate reports; neither is a claimed Galactic source population.

`manifest.json` is the structured execution contract. `manifest.csv` is its
human-readable observation table; `sources.csv` contains all source coordinates.
`coverage.csv` lists missing fine pairs and coarse triples for EVERY layer.
The 200 GB plan must cover all 27 coarse period/duty/scattering triples in each
bank/duration/noise stratum with at least two independent noise families.
This is a planning check, not proof that the 10 GB subset covers them.

## Signal and noise semantics

Every injection observation contains six frequency-separated sources and one
trial DM. All six true DMs lie near that trial; channel smearing uses absolute
true DM. The default band is 1000-1500 MHz in 512 channels, weighted with
spectral index -1.6. Scatter time is at 1500 MHz and scales as frequency^-4.
The Fourier response includes residual channel delays, finite-channel boxcar
smearing, the steady periodic exponential tail, and sample integration.

The complete finite sampled template is centered and scaled by
`A = injected_snr / sqrt(sum((template - mean(template))^2))`. This is the
expected known-template score in unit-variance white noise, NOT a guaranteed
blind-search score or a fixed physical flux. Physical DM/scattering losses
cannot be inferred from this L2-normalized main population.

Each white/red1/red10 family reuses the same white noise, amplitudes, and source
parameters. Independently generated red noise has additional PSD `(knee/f)^2`
with knee 1 or 10 Hz; no signal is rescaled after adding it. Red and white
streams are separate, and calibration, holdout, and injection families never
reuse their white-noise seed. Exact regenerated normals depend on the C++
standard library; saved input bytes freeze the test data across toolchains.
DM assignments are balanced independently within each role, using a spread
low/high/middle prefix; file-index modulo selection must not alias with the
periodic role assignment. Tests check both small-tier high-DM coverage and the
complete main statistical DM support.

References use a finer parent observation. Its coarser child is the SAME input
integrated by integer factors 4 (fast) or 8 (slow), divided by sqrt(factor) to
preserve the white-noise convention. The signal is not renormalized after
integration. Their FFA depths differ deliberately, so these are diagnostics;
main-bank thresholds are NOT borrowed for reference recovery claims.

## Candidate and statistical contract

Detection collects responses with SNR >= 5, without backend peak reduction or
max-peaks truncation. The unchanged CUDA search must finish with no warnings.
The benchmark's common candidate product keeps the highest response in every
fixed Fourier cell `[k/T, (k+1)/T)`. Unlike a data-dependent chain cluster, its
boundaries do not change when faint responses appear or disappear. This is an
experimental comparison product, not a replacement for production candidates.

Fundamental matching uses 0.5/T Hz. Integer harmonics and subharmonics 2-4 are
tracked separately. Missing target scores are censored below the collection
floor, not measured zeros. The strongest 512 unmatched candidate scores are
stored; counting below an incomplete tail is explicitly unsupported.

Thresholds target the mean unmatched candidate count per entire observation,
separately per bank, duration, and noise. The report includes nominal budgets
0.1 and 1. A budget of 0.1 is NOT a 10% probability of any false candidate.
The independent holdout's P(any false) and its Wilson interval are separate
diagnostics. Reporting-floor limits, score ties, sparse calibration tails,
and incomplete tails remain visible. Sparse or censored calibration disables
confirmatory aggregate confidence intervals.
Every file searches one period bank: three per-bank budgets must not be
represented as a single 10 ms-20 s false-alarm budget.

Balanced recovery gives each bank/duration/noise stratum equal weight. Paired
bootstrap intervals, when supported, resample complete white/red families and
re-estimate thresholds on every draw. Six sources sharing one noise sample,
paired noise levels, and independent repetitions are not interchangeable.
Off-target frequency controls are also recorded as chance-match diagnostics;
candidate floods must not be read automatically as improved sensitivity.

## Tests

CPU tests cover finite-window SNR, constant/nonfinite templates, integration
loss and white-noise variance, fixed-cell grouping, and frequency tolerance.
Python tests cover nested budgets, role isolation, paired streams, common trial
DM, separated frequencies, required coarse triples and independent repeats,
reference shapes, deterministic plans, tampering, and metadata-only planning.
Report tests distinguish candidate-count rate from P(any), tie behavior,
floor/tail censoring, missing scores, and finite-sample uncertainty.
