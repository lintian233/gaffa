# PRESTO whitening experiment

This is not a production preprocessing backend. Nothing in `src/`, `include/`
or the Python API depends on this experiment.

## Reproduce

Activate the `gaffa` conda environment, then use the recipes (which source
`env/dev.sh`):

```sh
just experiments test-presto-whitening
just experiments bench-presto-whitening tests/data/PT2023_0192_Mercer_5_20231221_c8_t4_filtool_01.fil --dm 1032 --null-trials 128 --output reports/experiments/presto-whitening/mercer
```

The file is a positional argument. Remaining options use `--name value`.
`--max-samples 0` uses the complete dedispersed series; it does not truncate to
a power of two. `--calibration-samples` defaults to 262144 and applies only to
the null/injection experiments. `--period-min`, `--period-max`, and `--bins`
control an identical FFA plan for both preprocessing methods.

## Reference and boundaries

The reference is PRESTO commit `280e822d1ef8186eff04ef692ba385374435493e`:
<https://github.com/scottransom/presto/tree/280e822d1ef8186eff04ef692ba385374435493e>

`tests/presto_reference.cpp` extracts the unchanged in-memory
adapters, `dered_engine`, `deredden`, and `invsqrtf` from `src/misc_utils.c`.
Allocation helpers use calloc/free and the GSL median is replaced by a sorted
median with the same even-count averaging. Tests compare the array-based
adaptation in `presto_whitening.h` against this reference across block and
tail boundaries. The code retains the upstream approximate inverse square
root, odd-block interpolation, and tail extrapolation. Invalid powers or
nonpositive noise estimates are explicitly rejected instead of propagated.
Source attribution and the GPL version election are recorded in both files;
the repository `LICENSE` contains the selected GPLv3 terms.

The benchmark uses cuFFT for transforms, but whitening itself runs on the
CPU. Its preprocessing time includes host/device FFT transfers and final
time-domain normalization; cuFFT plan construction is excluded. It is not
a measurement of an optimized GPU whitening pipeline.

For even input lengths, the separate cuFFT Nyquist bin is zeroed to match
PRESTO's packed DC/Nyquist convention; odd lengths have no Nyquist bin.
The final mean subtraction makes the upstream DC value immaterial.

## Measurements

- `real.csv`: warmed, alternating preprocessing/search timings on the full
  chosen real series, raw peak counts above the same 7.5 threshold.
- `peaks.csv`: the top 100 raw responses per method, not clustered candidates.
- `nulls.csv`: search maxima for independent white and colored Gaussian noise.
  Colored noise uses PSD `1 + (1 Hz / f)^2`; this is not a model of real RFI.
- `calibration.csv`: separate empirical thresholds for each method/noise model,
  followed by independent holdout false-alarm counts. The default target 0.1
  is the probability of any peak in one complete search, not a per-trial FAP.
- `injections.csv`: 27 period/duty/amplitude combinations per noise source,
  including injections into the real prefix. Gaussian pulses are added before
  preprocessing, with identical amplitude/phase/noise for the two methods.
  `injected_white_snr` is the ideal Gaussian-template SNR at the input's white
  noise level, not a promise about the recovered boxcar statistic.
- `metadata.csv`: input, search shape, upstream version and interpretation.

Null calibration is for the short simulation search only: it must not be
applied to the full real observation. No real-data FAP is claimed; corresponding
injection threshold/recovery fields are NaN/empty. A target score of zero is
censored below the output floor of 4, not an actual measured zero SNR.
Injection matching uses only the fundamental within `0.5 / T` Hz, without
harmonic recovery. Small injection/null ensembles are diagnostic, not a
population sensitivity study. Fewer raw peaks or higher SNR alone is not
evidence of improved detection probability.
