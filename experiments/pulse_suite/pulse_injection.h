#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace gaffa_benchmark::injection {

struct Pulse {
  double period = 1.0;
  double duty_fwhm = 0.03;
  double phase = 0.0;
  double dm_true = 0.0;
  double dm_trial = 0.0;
  double scatter_seconds = 0.0;
  double scatter_index = 4.0;
  double second_height = 0.0;
  double second_phase = 0.25;
};

struct Band {
  double low_mhz = 1000.0;
  double high_mhz = 1500.0;
  std::size_t channels = 512;
  double reference_mhz = 1500.0;
  double spectral_index = -1.6;
};

inline void validate(const Pulse& p, const Band& b, double tsamp) {
  for (const auto x : {p.period, p.duty_fwhm, p.phase, p.dm_true, p.dm_trial,
                       p.scatter_seconds, p.scatter_index, p.second_height,
                       p.second_phase, b.low_mhz, b.high_mhz, b.reference_mhz,
                       b.spectral_index, tsamp}) {
    if (!std::isfinite(x)) throw std::invalid_argument("nonfinite injection parameter");
  }
  if (p.period <= 0 || p.duty_fwhm <= 0 || p.duty_fwhm > 0.5 ||
      p.phase < 0 || p.phase >= 1 || p.dm_true < 0 || p.dm_trial < 0 ||
      p.scatter_seconds < 0 || p.scatter_index <= 0 || p.second_height < 0 ||
      p.second_phase < 0 || p.second_phase >= 1 || b.low_mhz <= 0 ||
      b.high_mhz <= b.low_mhz || b.reference_mhz <= 0 || b.channels == 0 ||
      tsamp <= 0 || tsamp >= p.period) {
    throw std::invalid_argument("invalid injection parameters");
  }
}

inline double sinc(double x) { return x == 0 ? 1.0 : std::sin(x) / x; }

inline std::complex<double> intrinsic_harmonic(const Pulse& p, std::size_t h) {
  const double sigma = p.duty_fwhm / std::sqrt(8.0 * std::log(2.0));
  const double omega = 2.0 * std::numbers::pi * h;
  const auto second = std::polar(p.second_height, -omega * p.second_phase);
  return std::exp(-0.5 * omega * omega * sigma * sigma) *
         (1.0 + second) / (1.0 + p.second_height);
}

// Steady periodic signal after ideal channel-center dedispersion. Finite
// channels use the usual boxcar approximation to intra-channel dispersion;
// frequency-dependent scattering and residual channel offsets remain separate.
// H(0) == 1: broadening preserves mean flux, never restores lost modulation.
inline std::vector<std::complex<double>> profile_harmonics(
    const Pulse& p, const Band& b, double tsamp, std::size_t count) {
  validate(p, b, tsamp);
  if (count < 2 || count > 65537) throw std::invalid_argument("invalid harmonic count");
  constexpr double dispersion_seconds_mhz2 = 4148.808;
  const double channel_width = (b.high_mhz - b.low_mhz) / b.channels;
  std::vector<std::complex<double>> transfer(count);
  double weight_sum = 0;
  for (std::size_t c = 0; c < b.channels; ++c) {
    const double low = b.low_mhz + c * channel_width;
    const double high = low + channel_width;
    const double frequency = 0.5 * (low + high);
    const double weight = std::pow(frequency / b.reference_mhz, b.spectral_index);
    const double smear = dispersion_seconds_mhz2 * p.dm_true *
                        (1.0 / (low * low) - 1.0 / (high * high));
    const double residual = dispersion_seconds_mhz2 * (p.dm_true - p.dm_trial) *
        (1.0 / (frequency * frequency) - 1.0 / (b.reference_mhz * b.reference_mhz));
    const double tau = p.scatter_seconds *
                       std::pow(frequency / b.reference_mhz, -p.scatter_index);
    weight_sum += weight;
    for (std::size_t h = 0; h < count; ++h) {
      const double omega = 2.0 * std::numbers::pi * h / p.period;
      transfer[h] += weight * sinc(0.5 * omega * smear) *
          std::polar(1.0, -omega * residual) / std::complex<double>(1.0, omega * tau);
    }
  }
  if (!(weight_sum > 0) || !std::isfinite(weight_sum)) {
    throw std::invalid_argument("invalid injection band weights");
  }
  for (std::size_t h = 0; h < count; ++h) {
    transfer[h] *= intrinsic_harmonic(p, h) / weight_sum *
                   sinc(std::numbers::pi * h * tsamp / p.period);
    if (!std::isfinite(transfer[h].real()) || !std::isfinite(transfer[h].imag())) {
      throw std::invalid_argument("nonfinite injection response");
    }
  }
  return transfer;
}

// phase_profile includes its unit mean. Only the unobservable DC is removed
// when adding to a background; the modulation is not L2-renormalized.
inline std::vector<float> render(std::span<const float> phase_profile,
                                 const Pulse& p, double tsamp, std::size_t n) {
  if (phase_profile.size() < 16 || n == 0 || !std::isfinite(tsamp) || tsamp <= 0 ||
      !std::isfinite(p.period) || p.period <= tsamp || !std::isfinite(p.phase)) {
    throw std::invalid_argument("invalid injection render shape");
  }
  for (const auto x : phase_profile) {
    if (!std::isfinite(x)) throw std::invalid_argument("nonfinite pulse profile");
  }
  std::vector<float> result(n);
  double phase = 0.5 * tsamp / p.period - p.phase;
  phase -= std::floor(phase);
  const double step = tsamp / p.period;
  for (auto& x : result) {
    const double location = phase * phase_profile.size();
    const auto i = std::min(static_cast<std::size_t>(location), phase_profile.size() - 1);
    const double fraction = location - i;
    x = static_cast<float>((1 - fraction) * phase_profile[i] +
        fraction * phase_profile[(i + 1) % phase_profile.size()] - 1.0);
    phase += step;
    if (phase >= 1.0) phase -= 1.0;
  }
  return result;
}

inline double energy(std::span<const float> data) {
  double sum = 0;
  for (const double x : data) sum += x * x;
  return sum;
}

// Truth-known fold is an uncensored diagnostic, NOT a blind-search detection.
// Normalize each boxcar using its actual sample counts, including partial periods.
inline double fold_score(std::span<const float> data, double period, double tsamp,
                          std::size_t bins, std::span<const std::size_t> widths) {
  if (data.empty() || bins < 2 || !std::isfinite(period) || period <= tsamp ||
      !std::isfinite(tsamp) || tsamp <= 0 || widths.empty()) {
    throw std::invalid_argument("invalid diagnostic fold");
  }
  std::vector<double> sums(2 * bins + 1), counts(2 * bins + 1);
  double phase = 0.5 * tsamp / period;
  for (const auto value : data) {
    const auto bin = std::min(static_cast<std::size_t>(phase * bins), bins - 1);
    sums[bin + 1] += value;
    counts[bin + 1] += 1;
    phase += tsamp / period;
    if (phase >= 1.0) phase -= 1.0;
  }
  for (std::size_t i = 0; i < bins; ++i) {
    sums[bins + i + 1] = sums[i + 1];
    counts[bins + i + 1] = counts[i + 1];
  }
  for (std::size_t i = 1; i <= 2 * bins; ++i) {
    sums[i] += sums[i - 1];
    counts[i] += counts[i - 1];
  }
  double best = 0;
  for (const auto width : widths) {
    if (width == 0 || width >= bins) throw std::invalid_argument("invalid fold width");
    for (std::size_t i = 0; i < bins; ++i) {
      const double n_on = counts[i + width] - counts[i];
      if (n_on <= 0 || n_on >= data.size()) continue;
      const double sum = sums[i + width] - sums[i] - n_on / data.size() * sums[bins];
      best = std::max(best, sum / std::sqrt(n_on * (1.0 - n_on / data.size())));
    }
  }
  return best;
}

}  // namespace gaffa_benchmark::injection
