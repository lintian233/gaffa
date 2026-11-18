// SPDX-License-Identifier: GPL-3.0-only
// Derived from PRESTO src/misc_utils.c, Copyright (c) 1998-2026 Scott M. Ransom.
// Upstream 280e822d1ef8186eff04ef692ba385374435493e, GPL-2.0-or-later.
// Experiment only: array-based implementation with validation and RAII.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace gaffa_benchmark::whitening {

struct Options {
  int start_width = 6;
  int end_width = 100;
  double end_frequency = 6.0;
};

inline float median(std::vector<float>& values) {
  const auto middle = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), middle, values.end());
  if (values.size() % 2) return *middle;
  return static_cast<float>(0.5 * (static_cast<double>(*middle) +
      *std::max_element(values.begin(), middle)));
}

// Retain PRESTO's approximate inverse square root for reference parity.
inline float inverse_sqrt(float value) {
  const auto bits = 0x5f3759dfU - (std::bit_cast<std::uint32_t>(value) >> 1);
  const float y = std::bit_cast<float>(bits);
  return y * (1.5F - 0.5F * value * y * y);
}

// spectrum[0] is DC; the remaining elements are positive-frequency bins.
// For even-length RFFT input, EXCLUDE the separate Nyquist element here.
// PRESTO stores DC/Nyquist together, setting them to 1/0 respectively.
// Invalid/zero local noise estimates are rejected, not silently floored.
inline void whiten_spectrum(std::span<std::complex<float>> spectrum,
                            double duration, const Options& options = {}) {
  if (!std::isfinite(duration) || duration <= 0.0 ||
      duration > std::numeric_limits<float>::max() ||
      static_cast<float>(duration) == 0.0F ||
      options.start_width < 2 || options.end_width < options.start_width ||
      !std::isfinite(options.end_frequency) || options.end_frequency <= 0.0 ||
      spectrum.size() <= static_cast<std::size_t>(options.start_width)) {
    throw std::invalid_argument("invalid experimental whitening shape/options");
  }
  struct Block {
    std::size_t begin;
    std::size_t count;
    float mean;
  };
  std::vector<Block> blocks;
  std::vector<float> powers;
  int width = options.start_width;
  for (std::size_t begin = 1; begin < spectrum.size();) {
    const auto count = std::min<std::size_t>(width, spectrum.size() - begin);
    powers.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto value = spectrum[begin + i];
      powers[i] = value.real() * value.real() + value.imag() * value.imag();
      if (!std::isfinite(powers[i])) {
        throw std::invalid_argument("nonfinite experimental whitening power");
      }
    }
    const float mean = static_cast<float>(median(powers) / std::log(2.0));
    if (!(mean > 0.0F) || !std::isfinite(mean)) {
      throw std::invalid_argument("nonpositive experimental whitening noise");
    }
    blocks.push_back({begin, count, mean});
    begin += count;
    // PRESTO always grows the second block before applying end_frequency.
    if (blocks.size() == 1 ||
        static_cast<float>(begin) / static_cast<float>(duration) <
            options.end_frequency) {
      width = static_cast<int>(std::min<double>(options.end_width,
          options.start_width * std::log(static_cast<double>(begin))));
    } else {
      width = options.end_width;
    }
  }
  if (!std::isfinite(spectrum[0].real()) ||
      !std::isfinite(spectrum[0].imag())) {
    throw std::invalid_argument("nonfinite experimental whitening DC");
  }
  // Form and validate every scale before touching the caller's input.
  std::vector<float> scales(spectrum.size());
  auto fill = [&](std::size_t begin, std::size_t count, float mean, float slope) {
    for (std::size_t i = 0; i < count; ++i) {
      const float noise = mean + slope * static_cast<float>(i);
      if (!(noise > 0.0F) || !std::isfinite(noise)) {
        throw std::invalid_argument("nonpositive interpolated whitening noise");
      }
      scales[begin + i] = inverse_sqrt(noise);
    }
  };
  fill(1, blocks.front().count / 2, blocks.front().mean, 0.0F);
  float slope = 1.0F;
  for (std::size_t index = 1; index < blocks.size(); ++index) {
    const auto& previous = blocks[index - 1];
    const auto& next = blocks[index];
    slope = static_cast<float>((next.mean - previous.mean) /
                              (0.5 * (previous.count + next.count)));
    fill(previous.begin + previous.count / 2,
         previous.count - previous.count / 2 + next.count / 2,
         previous.mean, slope);
  }
  const auto& last = blocks.back();
  // Preserve the upstream tail extrapolation, including its reset offset.
  fill(last.begin + last.count / 2, last.count - last.count / 2,
       last.mean, slope);
  spectrum[0] = {1.0F, 0.0F};
  for (std::size_t i = 1; i < spectrum.size(); ++i) spectrum[i] *= scales[i];
}

}  // namespace gaffa_benchmark::whitening
