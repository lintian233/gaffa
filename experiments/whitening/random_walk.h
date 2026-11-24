#pragma once

#include <cstddef>
#include <span>

namespace gaffa_benchmark::random_walk {

inline constexpr std::size_t default_workspace_bytes = 16 * 1024 * 1024;

struct WalkNoise {
  double white_variance = 1.0;
  double step_variance = 0.0;

  [[nodiscard]] double step_ratio() const;
};

struct NoiseFit {
  WalkNoise noise;
  double mean_abs_log_error = 0.0;
  std::size_t scales = 0;
  std::size_t workspace_bytes = 0;
};

NoiseFit fit_walk_noise(std::span<const float> input);

// Overwrites x with D^T (q I + sigma^2 D D^T)^-1 D x. The initial offset
// is unknown. Returns the allocated scratch payload, excluding x.
std::size_t apply_walk_precision(
    std::span<float> data, WalkNoise noise, std::size_t block_samples = 65536,
    std::size_t workspace_limit_bytes = default_workspace_bytes);

// Overwrites x with standardized innovations, W x with W^T W = precision.
// Assumes an unknown initial offset and allocates no workspace.
void whiten_walk_inplace(std::span<float> data, WalkNoise noise);

}  // namespace gaffa_benchmark::random_walk
