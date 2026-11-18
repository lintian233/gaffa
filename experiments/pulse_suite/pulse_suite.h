#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace gaffa_benchmark::suite {

struct Normalization {
  double mean = 0;
  double energy = 0;
  double amplitude = 0;
};

inline Normalization center_template(std::span<float> signal, double snr) {
  if (signal.empty() || !std::isfinite(snr) || snr <= 0) {
    throw std::invalid_argument("invalid sampled-template normalization");
  }
  Normalization result;
  for (const double x : signal) {
    if (!std::isfinite(x)) throw std::invalid_argument("nonfinite signal template");
    result.mean += x;
  }
  result.mean /= signal.size();
  for (auto& x : signal) {
    x = static_cast<float>(x - result.mean);
    result.energy += double(x) * x;
  }
  if (!(result.energy > 1e-20) || !std::isfinite(result.energy)) {
    throw std::invalid_argument("template has no resolvable modulation");
  }
  result.amplitude = snr / std::sqrt(result.energy);
  return result;
}

inline std::vector<float> integrate(std::span<const float> input, std::size_t factor) {
  if (factor == 0 || input.empty() || input.size() % factor != 0) {
    throw std::invalid_argument("reference integration must divide the complete input");
  }
  std::vector<float> result(input.size() / factor);
  const double scale = 1.0 / std::sqrt(double(factor));
  for (std::size_t i = 0; i < result.size(); ++i) {
    double sum = 0;
    for (std::size_t j = 0; j < factor; ++j) sum += input[i * factor + j];
    result[i] = static_cast<float>(sum * scale);
  }
  return result;
}

struct Peak {
  double frequency = 0;
  double snr = 0;
};

// A fixed Fourier-cell product is independent of the collection floor: one
// best response per [k/T,(k+1)/T), with no transitive frequency-chain merging.
inline std::vector<Peak> group_peaks(std::vector<Peak> peaks, double duration) {
  if (!std::isfinite(duration) || duration <= 0) throw std::invalid_argument("invalid duration");
  for (const auto& p : peaks) {
    if (!std::isfinite(p.frequency) || p.frequency <= 0 || !std::isfinite(p.snr) ||
        p.frequency * duration >= double(std::numeric_limits<std::int64_t>::max())) {
      throw std::invalid_argument("invalid candidate coordinates");
    }
  }
  std::sort(peaks.begin(), peaks.end(), [](auto a, auto b) {
    return a.frequency < b.frequency || (a.frequency == b.frequency && a.snr > b.snr);
  });
  std::vector<Peak> result;
  std::int64_t last = -1;
  for (const auto p : peaks) {
    const auto cell = static_cast<std::int64_t>(std::floor(p.frequency * duration));
    if (cell != last) {
      result.push_back(p);
      last = cell;
    } else if (p.snr > result.back().snr) {
      result.back() = p;
    }
  }
  return result;
}

inline bool matches(double observed, double truth, double duration) {
  return std::abs(observed - truth) <= 0.5 / duration;
}

}  // namespace gaffa_benchmark::suite
