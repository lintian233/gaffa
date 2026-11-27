#include "detail/coherent_plan.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <ranges>
#include <stdexcept>

namespace gaffa {
namespace detail::coherent {
namespace {

// For spacing 1/(2H), each harmonic samples a finite cycle of fractional
// bins. Tabulate the complex sinc kernel's real reciprocal and common factor.
InterpRow interpolation_row(double fraction, int residue, int bins) {
  InterpRow row{};
  const double u = fraction + double(residue) / bins;
  row.carry = u >= 1.0;
  const double delta = u - row.carry;
  if (delta < 1e-15) {
    row.factor = {1, 0};
    row.taps[-kCoherentFirstTap] = 1;
  } else {
    const double phase = std::numbers::pi * delta;
    const double a = std::sin(phase) / std::numbers::pi;
    row.factor = {static_cast<float>(a * std::cos(phase)),
                  static_cast<float>(-a * std::sin(phase))};
    for (int k = 0; k < kCoherentTaps; ++k) {
      row.taps[k] = static_cast<float>(1 / (delta - (kCoherentFirstTap + k)));
    }
  }
  return row;
}

}  // namespace

Geometry make_coherent_geometry(std::size_t n, double tsamp,
                                const CoherentSearchRange& range) {
  const int hcount = range.harmonics;
  const double low = 1 / range.period_max;
  const double high = 1 / range.period_min;
  const double duration = n * tsamp;
  if (n < 16 || n >= std::numeric_limits<int>::max() - 1 ||
      !std::isfinite(tsamp) || !(tsamp > 0) ||
      !std::isfinite(duration) || !(duration > 0) ||
      !std::isfinite(range.period_min) || !std::isfinite(range.period_max) ||
      !(low > 0 && high > low && high < 0.5 / tsamp) ||
      hcount < 2 || hcount > 64 ||
      !(range.duty_cycle_max > 0 && range.duty_cycle_max < 1)) {
    throw std::invalid_argument("invalid coherent search geometry");
  }

  const int bins = 2 * hcount;
  if (range.duty_cycle_max < 1.0 / bins) {
    throw std::invalid_argument(
        "coherent duty_cycle_max must be at least 1 / (2 * harmonics); "
        "increase harmonics or duty_cycle_max");
  }
  Geometry g{.duration = duration, .first_bin = low * duration,
             .harmonic_starts = {}, .weights = {}, .bands = {}, .widths = {},
             .width_count = 0};
  const auto count = static_cast<std::uint64_t>(
      std::floor((high * duration - g.first_bin) / (0.5 / hcount))) + 1;
  const auto trials = std::views::iota(std::uint64_t{0}, count);
  std::vector<std::uint64_t> edges{0, count};
  std::vector<std::uint64_t> first(hcount), end(hcount);
  for (int h = 1; h <= hcount; ++h) {
    const double start = h * g.first_bin;
    const auto whole = static_cast<std::int64_t>(std::floor(start));
    g.harmonic_starts.push_back(whole);
    const auto offset = g.weights.size();
    for (int residue = 0; residue < bins; ++residue) {
      g.weights.push_back(interpolation_row(start - whole, residue, bins));
    }
    const auto window = [&](std::uint64_t trial) {
      const auto p = trial * h;
      return std::uint64_t(whole) + p / bins + g.weights[offset + p % bins].carry;
    };
    first[h - 1] = std::ranges::partition_point(trials, [&](auto t) {
      return window(t) < -kCoherentFirstTap;
    }) - trials.begin();
    // Match the reference's packed layout: bins [0, floor(N/2)).
    end[h - 1] = std::ranges::partition_point(trials, [&](auto t) {
      return window(t) + kCoherentTaps / 2 < n / 2;
    }) - trials.begin();
    edges.push_back(first[h - 1]);
    edges.push_back(end[h - 1]);
  }
  std::ranges::sort(edges);
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

  std::vector<int> widths;
  for (int w = 1; w < bins && static_cast<double>(w) / bins <= range.duty_cycle_max;
       w = std::max(w + 1, 3 * w / 2)) {
    widths.push_back(w);
  }
  g.width_count = static_cast<int>(widths.size());
  for (std::size_t i = 1; i < edges.size(); ++i) {
    const auto begin = edges[i - 1];
    std::uint64_t active = 0;
    for (int h = 0; h < hcount; ++h) {
      if (first[h] <= begin && begin < end[h]) active |= std::uint64_t{1} << h;
    }
    if (!active) continue;
    g.bands.push_back({begin, edges[i], active});
    for (const int w : widths) {
      // The reconstructed bins are correlated. Each live harmonic contributes
      // the variance of its response to a width-w boxcar, with a real-only
      // coefficient at the profile Nyquist bin.
      double variance = 0;
      for (int h = 1; h < hcount; ++h) {
        if (!(active & (std::uint64_t{1} << (h - 1)))) continue;
        const double angle = std::numbers::pi * h / bins;
        const double response = std::sin(angle * w) / std::sin(angle);
        variance += 2 * response * response;
      }
      if ((active >> (hcount - 1)) && (w % 2)) variance += 0.5;
      g.widths.push_back({w, variance > 0 ? static_cast<float>(1 / std::sqrt(variance)) : 0});
    }
  }
  if (g.bands.empty()) {
    throw std::invalid_argument("coherent search band has no usable harmonics");
  }
  return g;
}

}  // namespace detail::coherent

void validate_coherent_search_geometry(std::size_t nsamples, double tsamp,
                                       const CoherentSearchRange& range) {
  (void)detail::coherent::make_coherent_geometry(nsamples, tsamp, range);
}

}  // namespace gaffa
