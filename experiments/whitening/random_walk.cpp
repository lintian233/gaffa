#include "random_walk.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace gaffa_benchmark::random_walk {
namespace {

constexpr std::size_t min_pairs = 64;
constexpr std::size_t max_pairs = 1024;
constexpr double mad_to_sigma = 1.482602218505602;

double checked_sample(float value) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument("random walk input must be finite");
  }
  return value;
}

float checked_output(double value) {
  if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) {
    throw std::overflow_error("random walk precision result does not fit float");
  }
  return static_cast<float>(value);
}

double median(std::span<double> values) {
  auto mid = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), mid, values.end());
  return values.size() % 2 == 0
      ? 0.5 * (*mid + *std::max_element(values.begin(), mid))
      : *mid;
}

struct Scale {
  std::size_t length;
  std::size_t stride;
  std::size_t next_pair;
  double left_sum = 0.0;
  std::vector<double> differences;
};

struct ScaleVariance {
  double length;
  double log_variance;
};

constexpr auto max_scales = std::numeric_limits<std::size_t>::digits;

NoiseFit fit_variances(std::span<const ScaleVariance> variances) {
  auto score = [&](double ratio) {
    std::array<double, max_scales> storage{};
    auto log_scales = std::span(storage).first(variances.size());
    for (std::size_t i = 0; i < variances.size(); ++i) {
      const auto [length, log_variance] = variances[i];
      const double model = (2.0 + ratio * (2.0 * length * length + 1.0) / 3.0) / length;
      log_scales[i] = log_variance - std::log(model);
    }
    // For fixed q/sigma^2, the median minimizes absolute log error over sigma^2.
    const double center = median(log_scales);
    double error = 0.0;
    for (double value : log_scales) error += std::abs(value - center);
    const double white = std::exp(center);
    return NoiseFit{.noise = WalkNoise{white, white * ratio},
                    .mean_abs_log_error = error / variances.size(),
                    .scales = variances.size()};
  };

  auto best = score(0.0);
  // Search the crossover scales spanned by the measurements, with a margin
  // for weak or strong red components. Zero is a separate white-only model.
  const double first = std::log2(3.0) - 2.0 * std::log2(variances.back().length) - 6.0;
  const double last = std::log2(3.0) - 2.0 * std::log2(variances.front().length) + 6.0;
  double best_exponent = first;
  auto consider = [&](double exponent) {
    const auto candidate = score(std::exp2(exponent));
    if (candidate.mean_abs_log_error < best.mean_abs_log_error) {
      best = candidate;
      best_exponent = exponent;
    }
  };
  for (double exponent = first; exponent <= last; exponent += 0.25) {
    consider(exponent);
  }
  if (best.noise.step_variance > 0.0) {
    const double center = best_exponent;
    for (int i = -7; i <= 7; ++i) consider(center + i / 32.0);
  }
  return best;
}

struct Boundary {
  double pivot_deficit = 1.0;
  double rhs = 0.0;
};

struct Eliminated {
  double inverse_pivot;
  double rhs;
};

Eliminated eliminate(Boundary& state, double ratio, double difference) {
  // Store 1 - inverse_pivot to avoid losing small q when adding it to 2.
  const double offset = ratio + state.pivot_deficit;
  const double inv_pivot = 1.0 / (1.0 + offset);
  state = {offset * inv_pivot, (difference + state.rhs) * inv_pivot};
  return {inv_pivot, state.rhs};
}

void center_and_scale(std::span<float> data, double divisor) {
  const double reference = checked_sample(data.front());
  double sum = 0.0;
  for (const float x : data) sum += checked_sample(x) - reference;
  const double centered_mean = sum / data.size();
  for (auto& x : data) {
    x = checked_output(((static_cast<double>(x) - reference) - centered_mean) / divisor);
  }
}

}  // namespace

double WalkNoise::step_ratio() const {
  const double ratio = step_variance / white_variance;
  if (!(white_variance > 0.0) || !std::isfinite(white_variance) ||
      !(step_variance >= 0.0) || !std::isfinite(ratio) ||
      (step_variance > 0.0 && ratio == 0.0)) {
    throw std::invalid_argument("invalid random walk noise variances");
  }
  return ratio;
}

NoiseFit fit_walk_noise(std::span<const float> input) {
  const auto max_length = input.size() / 2 / min_pairs;
  if (max_length < 4) {
    throw std::invalid_argument("not enough input for random walk scale fit");
  }
  std::vector<Scale> scales;
  scales.reserve(std::bit_width(max_length));
  std::size_t payload_bytes = scales.capacity() * sizeof(Scale);
  for (std::size_t length = 1; length <= max_length; length *= 2) {
    const auto pairs = input.size() / 2 / length;
    const auto stride = (pairs - 1) / max_pairs + 1;
    auto& scale = scales.emplace_back(Scale{length, stride, stride / 2, 0.0, {}});
    scale.differences.reserve((pairs - 1) / stride + 1);
    payload_bytes += scale.differences.capacity() * sizeof(double);
  }

  const double reference = checked_sample(input.front());
  for (std::size_t index = 0; index < input.size(); ++index) {
    double sum = checked_sample(input[index]) - reference;
    std::size_t block_index = index;
    // Every completed dyadic pair also forms one block of the next scale.
    for (auto& scale : scales) {
      if (block_index % 2 == 0) {
        scale.left_sum = sum;
        break;
      }
      block_index /= 2;
      if (block_index == scale.next_pair) {
        scale.differences.push_back((sum - scale.left_sum) / scale.length);
        scale.next_pair += scale.stride;
      }
      sum += scale.left_sum;
    }
  }

  std::array<ScaleVariance, max_scales> variances{};
  std::size_t count = 0;
  for (auto& scale : scales) {
    auto& differences = scale.differences;
    const double center = median(differences);
    for (auto& x : differences) x = std::abs(x - center);
    const double sigma = mad_to_sigma * median(differences);
    if (sigma > 0.0) {
      variances[count++] = {static_cast<double>(scale.length), 2.0 * std::log(sigma)};
    }
  }
  if (count < 3) {
    throw std::invalid_argument("too few nonconstant scales for random walk fit");
  }
  auto fit = fit_variances(std::span(variances).first(count));
  fit.workspace_bytes = payload_bytes;
  return fit;
}

std::size_t apply_walk_precision(std::span<float> data, WalkNoise noise,
                                 std::size_t block_samples,
                                 std::size_t workspace_limit_bytes) {
  const double ratio = noise.step_ratio();
  if (data.size() < 2 || block_samples == 0) {
    throw std::invalid_argument("random walk precision needs at least two samples and a block size");
  }
  if (ratio == 0.0) {
    center_and_scale(data, noise.white_variance);
    return 0;
  }

  const auto count = data.size() - 1;
  const auto block = std::min(count, block_samples);
  const auto blocks = (count - 1) / block + 1;
  if (blocks > workspace_limit_bytes / sizeof(Boundary) ||
      block > (workspace_limit_bytes - blocks * sizeof(Boundary)) / sizeof(Eliminated)) {
    throw std::invalid_argument("random walk block workspace exceeds limit");
  }
  auto boundaries = std::make_unique_for_overwrite<Boundary[]>(blocks);
  auto work = std::make_unique_for_overwrite<Eliminated[]>(block);
  Boundary state;
  double previous = checked_sample(data.front());
  for (std::size_t chunk = 0; chunk < blocks; ++chunk) {
    boundaries[chunk] = state;
    const auto begin = chunk * block;
    const auto end = begin + std::min(block, count - begin);
    for (std::size_t i = begin; i < end; ++i) {
      const double next = checked_sample(data[i + 1]);
      eliminate(state, ratio, next - previous);
      previous = next;
    }
  }

  double right = 0.0;
  for (std::size_t chunk = blocks; chunk-- > 0;) {
    state = boundaries[chunk];
    const auto begin = chunk * block;
    const auto size = std::min(block, count - begin);
    for (std::size_t i = 0; i < size; ++i) {
      work[i] = eliminate(state, ratio,
                          static_cast<double>(data[begin + i + 1]) - data[begin + i]);
    }
    for (std::size_t i = size; i-- > 0;) {
      const double current = work[i].rhs + work[i].inverse_pivot * right;
      // The leftmost raw sample of this block is still needed by its neighbor.
      data[begin + i + 1] = checked_output((current - right) / noise.white_variance);
      right = current;
    }
  }
  data.front() = checked_output(-right / noise.white_variance);
  return blocks * sizeof(Boundary) + block * sizeof(Eliminated);
}

void whiten_walk_inplace(std::span<float> data, WalkNoise noise) {
  const double ratio = noise.step_ratio();
  if (data.size() < 2) throw std::invalid_argument("random walk whitening needs at least two samples");
  const double white_sigma = std::sqrt(noise.white_variance);
  if (ratio == 0.0) {
    center_and_scale(data, white_sigma);
    return;
  }
  for (float sample : data) checked_sample(sample);
  const double origin = data.front();
  data.front() = 0.0F;
  double prediction = 0.0;
  // The first sample sets the offset; its posterior state variance is sigma^2.
  double relative_prior_variance = 1.0 + ratio;
  for (float& sample : data.subspan(1)) {
    const double innovation = (static_cast<double>(sample) - origin) - prediction;
    const double relative_variance = 1.0 + relative_prior_variance;
    const double gain = relative_prior_variance / relative_variance;
    sample = checked_output(innovation / std::sqrt(relative_variance) / white_sigma);
    prediction += gain * innovation;
    relative_prior_variance = gain + ratio;
  }
}

}  // namespace gaffa_benchmark::random_walk
