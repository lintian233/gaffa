// The real-valued weighted-sum downsampling and variance model in this file are
// derived from riptide (https://github.com/v-morello/riptide), licensed under
// the MIT License.

#include "gaffa/time_series.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gaffa {
namespace {

void validate_downsample_factor(std::size_t nsamples, double factor) {
  if (nsamples == 0) {
    throw std::invalid_argument("time series must not be empty");
  }
  if (!std::isfinite(factor) || factor <= 1.0 ||
      factor > static_cast<double>(nsamples)) {
    throw std::invalid_argument(
        "downsample factor must satisfy 1 < factor <= nsamples");
  }
}

void validate_input_span(std::span<const float> input, const char* name) {
  if (input.empty()) {
    throw std::invalid_argument(name);
  }
}

void validate_finite_samples(std::span<const float> input) {
  for (const float value : input) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("time series samples must be finite");
    }
  }
}

}  // namespace

void validate_time_series(const TimeSeries& time_series) {
  if (time_series.data.empty()) {
    throw std::invalid_argument("time series data must not be empty");
  }
  if (!(time_series.tsamp > 0.0) || !std::isfinite(time_series.tsamp)) {
    throw std::invalid_argument("time series tsamp must be finite and > 0");
  }
}

TimeSeriesStats time_series_stats_cpu(std::span<const float> input,
                                      const NormaliseOptions& /*options*/) {
  validate_input_span(input, "time series stats input must not be empty");
  validate_finite_samples(input);

  double sum = 0.0;
  double sum_squares = 0.0;
  for (const float value : input) {
    const double sample = static_cast<double>(value);
    sum += sample;
    sum_squares += sample * sample;
  }

  const double count = static_cast<double>(input.size());
  const double mean = sum / count;
  double variance = sum_squares / count - mean * mean;
  if (variance < 0.0 && variance > -1.0e-12) {
    variance = 0.0;
  }
  if (variance < 0.0 || !std::isfinite(variance)) {
    throw std::invalid_argument("time series variance must be finite and >= 0");
  }

  return TimeSeriesStats{
      .mean = mean,
      .variance = variance,
      .stddev = std::sqrt(variance),
  };
}

void normalise_cpu(std::span<const float> input,
                   std::span<float> output,
                   const NormaliseOptions& options) {
  validate_input_span(input, "normalise input must not be empty");
  if (output.size() != input.size()) {
    throw std::invalid_argument("normalise output size must match input size");
  }

  const TimeSeriesStats stats = time_series_stats_cpu(input, options);
  if (!(stats.stddev > 0.0) || !std::isfinite(stats.stddev)) {
    if (options.reject_constant) {
      throw std::invalid_argument(
          "normalise input standard deviation must be finite and > 0");
    }
    std::fill(output.begin(), output.end(), 0.0F);
    return;
  }

  const double scale = 1.0 / stats.stddev;
  for (std::size_t index = 0; index < input.size(); ++index) {
    output[index] =
        static_cast<float>((static_cast<double>(input[index]) - stats.mean) *
                           scale);
  }
}

std::vector<float> normalise_cpu(std::span<const float> input,
                                 const NormaliseOptions& options) {
  std::vector<float> output(input.size());
  normalise_cpu(input, output, options);
  return output;
}

void normalise_inplace_cpu(std::span<float> data,
                           const NormaliseOptions& options) {
  normalise_cpu(std::span<const float>(data.data(), data.size()), data, options);
}

std::size_t downsampled_size(std::size_t nsamples, double factor) {
  validate_downsample_factor(nsamples, factor);
  return static_cast<std::size_t>(
      std::floor(static_cast<double>(nsamples) / factor));
}

double downsampled_variance(std::size_t nsamples, double factor) {
  validate_downsample_factor(nsamples, factor);

  const double whole = std::floor(factor);
  const double fractional = factor - whole;
  const double fractional_span =
      static_cast<double>(downsampled_size(nsamples, factor)) * fractional;

  if (fractional_span > 1.0) {
    return factor - 1.0 / 3.0;
  }

  // For an integer factor the weighted sum contains `whole` unit-variance
  // samples. The short fractional-span correction must be continuous there.
  return whole + (2.0 / 3.0) * fractional_span * fractional_span -
         fractional_span;
}

void downsample_weighted_sum_cpu(std::span<const float> input,
                                 double factor,
                                 std::span<float> output) {
  const std::size_t expected_size = downsampled_size(input.size(), factor);
  if (output.size() != expected_size) {
    throw std::invalid_argument(
        "downsample output size must match downsampled_size");
  }

  const double last_input_index = static_cast<double>(input.size() - 1);
  for (std::size_t output_index = 0; output_index < output.size();
       ++output_index) {
    const double start = static_cast<double>(output_index) * factor;
    const double end = start + factor;

    const auto first_input =
        static_cast<std::size_t>(std::floor(start));
    const auto last_input = static_cast<std::size_t>(
        std::min(std::floor(end), last_input_index));

    const auto first_weight =
        static_cast<float>(static_cast<double>(first_input + 1) - start);
    const auto last_weight =
        static_cast<float>(end - static_cast<double>(last_input));

    float sum = first_weight * input[first_input];
    for (std::size_t input_index = first_input + 1; input_index < last_input;
         ++input_index) {
      sum += input[input_index];
    }
    sum += last_weight * input[last_input];

    output[output_index] = sum;
  }
}

std::vector<float> downsample_weighted_sum_cpu(std::span<const float> input,
                                               double factor) {
  std::vector<float> output(downsampled_size(input.size(), factor));
  downsample_weighted_sum_cpu(input, factor, output);
  return output;
}

}  // namespace gaffa
