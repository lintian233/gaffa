# One-dimensional pulse-injection pilot

This is an isolated experiment. No production algorithms, planners, Python APIs,
or candidate rules are modified.

## Run

Activate the `gaffa` environment and source `env/dev.sh`, then:

```bash
just experiments test-pulse-injection
just experiments bench-pulse-injection /path/on/large-disk/new-run --groups 50 --null-trials 32 --repeats 1
just experiments report-pulse-injection /path/on/large-disk/new-run --plots
```

The output directory must be new or empty. `just` arguments are positional;
additional benchmark arguments use `--name value`, not `name=value`.

## Signal model

The pilot contains 50 duration-stratified cases around 16, 64, 300, 900, 1800,
and 3600 seconds. Samples are generated at 98.304 us; nearby FFT-friendly sample
counts are actual observation lengths, not zero padding. The native FFA search
uses fixed 256 bins over 0.05 s to min(20 s, T/20). Injected periods span roughly
0.06-20 s. Millisecond-pulsar coverage is outside this first pilot.

The intrinsic profile is a wrapped Gaussian or two equal-width components, with
unit mean flux. Positive-frequency Fourier coefficients combine:

- channel-center residual delays from true DM minus trial DM;
- the finite-channel boxcar approximation to intra-channel dispersive smearing;
- the steady periodic exponential-scattering response, including previous pulses;
- the normalized channel weights for a spectral index of -1.6;
- the finite exposure of each time sample.

The band is 1000-1500 MHz with 512 channels; scattering is specified at 1500 MHz
and scales as frequency^-4. DM and scattering time are independent parameters.
Only the DC is removed when adding the signal to a background. No amplitude is
restored to compensate for scattering or DM smearing. A 16384-point effective
periodic profile is interpolated at sample centers. Tests cover flux conservation,
analytic scattering/delay limits, interpulses, and grid convergence.

This represents the expected signal AFTER ideal continuous channel-center
dedispersion. It does not validate actual integer/subband dedispersion, channel
noise/RFI propagation, or correlations between trial-DM noise series.

## Statistical scope

White and red backgrounds are synthetic. Red PSD is 1 + (1 Hz/f)^2. There are no
real-observation backgrounds or orbital parameters in this first run.

Each duration/noise/method has an independent calibration split and holdout split
of full-search null maxima. The finite-sample order statistic targets a nominal
10% full-search false-alarm rate. Thirty-two nulls per split are only a pilot:
report observed holdout rates and intervals, not a claim of precisely matched FAP.

An independent pilot noise realization estimates an amplitude range using
truth-known folding before and after a probe injection. The same seven physical
amplitudes and heldout input samples are then searched by both methods. This is
deliberately a boundary-focused screening set, NOT a population-weighted survey.
Duration strata have different source parameters; they do not measure a fixed
source's sqrt(T) growth.

At one repeat, outcomes and transition brackets describe one noise realization,
not A50/A90 or recovery probabilities. Amplitude levels sharing a background are
correlated. Keep nonmonotonic and out-of-range transitions visible. Fundamental
and harmonic (orders 2-4) recovery are recorded separately. An absent raw target
is NaN (censored below the collection floor of 4), never a measured zero response.
The separate truth-fold score is uncensored but is not a blind detection.

## Storage and reproduction

Each group saves one nominal injected float32 series and its effective periodic
profile. `cases.csv` supplies sample count, actual duration, source truth, nominal
amplitude, amplitude range, background seed, and file location. `results.csv`
contains all amplitude comparisons. The summary checks every file length and
generates SHA-256 hashes and a paired recovery map.

Backgrounds use `std::mt19937` and `std::normal_distribution<float>`: exact
regeneration requires the same standard-library implementation and numerical
toolchain. The saved nominal inputs freeze the actual data independently of RNG
portability. PRESTO is the separately tested experimental CPU extraction pinned
to 280e822d1ef8186eff04ef692ba385374435493e; FFT transport uses cuFFT.
