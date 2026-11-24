#pragma once

#include "../ffa/graph/ffa_graph.h"
#include "trial_score.h"
#include "whitening_pipeline.h"

#include "gaffa/ffa_detection.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>

namespace gaffa_benchmark::suite {

struct WalkProbe {
  random_walk::BoxcarTrial trial;
  double trial_frequency;
  double fold_response;
  double white_sd;
  double fitted_sd;
  double true_sd;
  double waveform_snr;
  double fundamental_gain;
};

// Variance of a deterministic linear filter against the suite's actual
// periodic white-plus-f^-2 noise generator, including its white DC term.
inline double probe_null_sd(std::span<const float> weights, double knee_bins,
                            whitening_experiment::Fft& fft) {
  const auto spectrum = fft.forward(weights);
  const auto power = [](auto value) {
    const double real = value.real(), imag = value.imag();
    return real * real + imag * imag;
  };
  double variance = power(spectrum[0]);
  for (std::size_t i = 1; i < spectrum.size(); ++i) {
    const double ratio = knee_bins / static_cast<double>(i);
    variance += (i == weights.size() - i ? 1 : 2) * (1 + ratio * ratio) * power(spectrum[i]);
  }
  return std::sqrt(variance / weights.size());
}

inline WalkProbe probe_walk(std::span<const float> signal, const gaffa::FfaSearchPlan& plan,
                            double true_frequency, double knee_hz, double weighted_input_sd,
                            random_walk::WalkNoise noise, whitening_experiment::Fft& fft) {
  const gaffa::FfaSearchTask* closest = nullptr;
  std::size_t shift = 0;
  double distance = std::numeric_limits<double>::infinity();
  for (const auto& task : plan.tasks) {
    const double start = graph::trial_frequency(task, 0);
    const double spacing = task.rows_eval > 1
        ? (start - graph::trial_frequency(task, task.rows_eval - 1)) / (task.rows_eval - 1) : 1;
    const double row = std::clamp(std::round((start - true_frequency) / spacing),
                                  0.0, double(task.rows_eval - 1));
    const auto candidate = static_cast<std::size_t>(row);
    const double error = std::abs(graph::trial_frequency(task, candidate) - true_frequency);
    if (error < distance) {
      distance = error;
      closest = &task;
      shift = candidate;
    }
  }
  if (!closest) throw std::runtime_error("no FFA trial for the walk probe");
  const double knee_bins = knee_hz * plan.observation.duration_seconds();
  std::vector<float> weighted(signal.begin(), signal.end());
  random_walk::apply_walk_precision(weighted, noise, 8192);
  const double energy = std::inner_product(signal.begin(), signal.end(), weighted.begin(), 0.0,
      std::plus<>(), [](float a, float b) { return static_cast<double>(a) * b; });
  const double waveform_snr = energy / probe_null_sd(weighted, knee_bins, fft);

  const auto profile = random_walk::fold_trial_profile(weighted, *closest, shift);
  const auto detection = gaffa::make_ffa_detection_plan(plan.width_trials, closest->bins);
  const auto stdnoise = gaffa::ffa_task_stdnoise(plan.observation, *closest);
  std::vector<float> prefix(closest->bins + detection.max_width + 1);
  std::vector<gaffa::FfaPeak> peaks;
  gaffa::FfaPeakCollector collector{.peaks = &peaks};
  gaffa::detect_ffa_row_cpu(profile, shift, *closest, detection, stdnoise,
                            {.snr_threshold = 0.0F}, prefix, collector);
  const auto peak = std::max_element(peaks.begin(), peaks.end(),
      [](const auto& a, const auto& b) { return a.snr < b.snr; });
  if (peak == peaks.end()) throw std::runtime_error("no targeted boxcar response");

  // Hold the observed weights fixed to isolate the effect of the denominator.
  const random_walk::BoxcarTrial trial{*closest, shift, peak->width, peak->phase};
  const auto score = random_walk::score_walk_trial(weighted, trial, noise);
  const double boxcar_norm = std::sqrt(trial.width * (1 - double(trial.width) / closest->bins));
  const double white_sd = weighted_input_sd * stdnoise * boxcar_norm;
  const double from_fold = peak->snr * stdnoise * boxcar_norm;
  if (std::abs(from_fold - score.numerator) > 2e-4 * std::abs(score.numerator)) {
    throw std::runtime_error("probe numerator does not match the native fold");
  }
  std::ranges::fill(weighted, 0.0F);
  random_walk::add_trial_boxcar(weighted, trial, 1.0);
  random_walk::apply_walk_precision(weighted, noise, 8192);
  const double true_sd = probe_null_sd(weighted, knee_bins, fft);
  const double omega = 2 * std::sin(std::numbers::pi * true_frequency * plan.observation.tsamp_seconds);
  return {trial, peak->frequency, score.numerator, white_sd, std::sqrt(score.variance),
          true_sd, waveform_snr, omega * omega / (omega * omega + noise.step_ratio())};
}

}  // namespace gaffa_benchmark::suite
