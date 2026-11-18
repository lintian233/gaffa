#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace gaffa_benchmark::sampling {

struct Edge {
  std::size_t begin = 0;
  std::size_t end = 0;
  double seconds = 0.0;
  double retention = 1.0;
};

// Optimal only for this finite DAG and additive, serial edge costs.
inline std::vector<std::size_t> cheapest_cover(
    std::size_t node_count,
    std::span<const Edge> edges,
    double minimum_retention) {
  if (node_count < 2 || !std::isfinite(minimum_retention) ||
      minimum_retention <= 0.0 || minimum_retention > 1.0) {
    throw std::invalid_argument("invalid sampling optimization domain");
  }
  for (const auto& edge : edges) {
    if (edge.begin >= edge.end || edge.end >= node_count ||
        !std::isfinite(edge.seconds) || edge.seconds < 0.0 ||
        !std::isfinite(edge.retention) || edge.retention < 0.0 ||
        edge.retention > 1.0) {
      throw std::invalid_argument("invalid sampling optimization edge");
    }
  }
  const auto missing = std::numeric_limits<std::size_t>::max();
  std::vector<double> distance(node_count,
                                std::numeric_limits<double>::infinity());
  std::vector<std::size_t> previous(node_count, missing);
  distance[0] = 0.0;
  for (std::size_t end = 1; end < node_count; ++end) {
    for (std::size_t index = 0; index < edges.size(); ++index) {
      const auto& edge = edges[index];
      if (edge.end != end || edge.retention < minimum_retention) {
        continue;
      }
      const double candidate = distance[edge.begin] + edge.seconds;
      if (candidate < distance[end]) {
        distance[end] = candidate;
        previous[end] = index;
      }
    }
  }
  if (previous.back() == missing) {
    throw std::runtime_error("no sampling plan satisfies the response budget");
  }
  std::vector<std::size_t> path;
  for (std::size_t end = node_count - 1; end != 0;) {
    const auto index = previous[end];
    path.push_back(index);
    end = edges[index].begin;
  }
  std::reverse(path.begin(), path.end());
  return path;
}

// Expected zero-DC boxcar response to a unit-area wrapped Gaussian. Drift is
// the full phase range over the observation, averaged by midpoint quadrature.
// This is a planning surrogate, not a bound on arbitrary pulses or FFA rounding.
inline double gaussian_boxcar_response(double duty,
                                        double width,
                                        double start,
                                        double drift) {
  if (!std::isfinite(duty) || duty <= 0.0 || duty > 0.25 ||
      !std::isfinite(width) || width <= 0.0 || width >= 1.0 ||
      !std::isfinite(start) || !std::isfinite(drift) || drift < 0.0) {
    throw std::invalid_argument("invalid Gaussian response parameters");
  }
  start = std::remainder(start, 1.0);
  const double sigma = duty / std::sqrt(8.0 * std::log(2.0));
  const double scale = std::sqrt(2.0) * sigma;
  constexpr int samples = 9;
  double mass = 0.0;
  for (int point = 0; point < samples; ++point) {
    const double offset = drift * ((point + 0.5) / samples - 0.5);
    for (int wrap = -1; wrap <= 2; ++wrap) {
      const double left = start - offset - wrap;
      mass += 0.5 * (std::erf((left + width) / scale) -
                     std::erf(left / scale)) / samples;
    }
  }
  return (mass - width) / std::sqrt(width * (1.0 - width));
}

inline double ideal_gaussian_response(double duty) {
  double low = duty * 0.25;
  double high = std::min(0.75, duty * 4.0);
  for (int iteration = 0; iteration < 60; ++iteration) {
    const double left = low + (high - low) / 3.0;
    const double right = high - (high - low) / 3.0;
    if (gaussian_boxcar_response(duty, left, -left / 2.0, 0.0) <
        gaussian_boxcar_response(duty, right, -right / 2.0, 0.0)) {
      low = left;
    } else {
      high = right;
    }
  }
  const double width = (low + high) / 2.0;
  return gaussian_boxcar_response(duty, width, -width / 2.0, 0.0);
}

inline double gaussian_retention(std::size_t bins,
                                  std::span<const std::size_t> widths,
                                  double duty) {
  if (bins <= 1 || widths.empty() || !std::isfinite(duty) || duty <= 0.0 ||
      duty > 0.25) {
    throw std::invalid_argument("invalid Gaussian retention inputs");
  }
  for (const auto width : widths) {
    if (width == 0 || width >= bins) {
      throw std::invalid_argument("invalid Gaussian boxcar width");
    }
  }
  const double reference = ideal_gaussian_response(duty);
  double retention = 1.0;
  constexpr int phases = 16;
  for (int point = 0; point < phases; ++point) {
    const double phase = static_cast<double>(point) / (phases * bins);
    double best = 0.0;
    for (const auto width_bins : widths) {
      const double width = static_cast<double>(width_bins) / bins;
      const double start = std::floor((phase - width / 2.0) * bins) / bins;
      for (int neighbor = 0; neighbor <= 1; ++neighbor) {
        best = std::max(best, gaussian_boxcar_response(
                                  duty, width,
                                  start + static_cast<double>(neighbor) / bins -
                                      phase,
                                  0.5 / bins));
      }
    }
    retention = std::min(retention, best / reference);
  }
  return std::clamp(retention, 0.0, 1.0);
}

}  // namespace gaffa_benchmark::sampling
