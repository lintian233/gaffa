#include "random_walk.h"
#include "trial_score.h"
#include "whitening_pipeline.h"

#include "../ffa/graph/ffa_graph.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace walk = gaffa_benchmark::random_walk;
namespace whitening = gaffa_benchmark::whitening_experiment;
namespace {

using Clock = std::chrono::steady_clock;
constexpr double white_snr = 16.0;

double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

template <typename Int>
Int integer(std::string_view text) {
  Int result{};
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument("expected an integer argument");
  }
  return result;
}

walk::WalkNoise noise_model(double knee_hz, double tsamp) {
  const double step_sigma = 2.0 * std::sin(std::numbers::pi * knee_hz * tsamp);
  return {1.0, step_sigma * step_sigma};
}

void generate_noise(std::span<float> samples, walk::WalkNoise noise,
                    std::uint32_t seed) {
  std::mt19937 random(seed);
  std::normal_distribution<double> normal;
  const double sigma = std::sqrt(noise.white_variance);
  const double step_sigma = std::sqrt(noise.step_variance);
  double drift = 0.0;
  for (auto& value : samples) {
    value = static_cast<float>(drift + sigma * normal(random));
    drift += step_sigma * normal(random);
  }
}

void workspace(std::size_t n, std::size_t block) {
  constexpr double tsamp = 98.304e-6;
  if (n < 512 || block == 0) throw std::invalid_argument("invalid workspace run shape");
  std::vector<float> samples(n);
  const auto noise = noise_model(10, tsamp);
  generate_noise(samples, noise, 1534);
  const auto fit_start = Clock::now();
  const auto fit = walk::fit_walk_noise(samples);
  const double fit_seconds = seconds(fit_start);
  const auto solve_start = Clock::now();
  const auto bytes = walk::apply_walk_precision(samples, fit.noise, block);
  const double solve_seconds = seconds(solve_start);
  const double checksum = std::inner_product(samples.begin(), samples.end(), samples.begin(), 0.0,
      std::plus<>(), [](float a, float b) { return static_cast<double>(a) * b; });
  std::cout << "workspace samples=" << n << " duration_seconds=" << n * tsamp
            << " block_samples=" << block << " input_bytes=" << samples.capacity() * sizeof(float)
            << " fit_workspace_bytes=" << fit.workspace_bytes
            << " solve_workspace_bytes=" << bytes
            << " peak_scratch_bytes=" << std::max(fit.workspace_bytes, bytes)
            << " fit_seconds=" << fit_seconds << " solve_seconds=" << solve_seconds
            << " fitted_white_variance=" << fit.noise.white_variance
            << " fitted_step_variance=" << fit.noise.step_variance
            << " true_step_variance=" << noise.step_variance
            << " fit_log_error=" << fit.mean_abs_log_error << " output_energy=" << checksum << '\n';
}

struct Moments {
  std::size_t count = 0;
  double mean = 0;
  double squares = 0;

  void add(double x) {
    const double delta = x - mean;
    mean += delta / ++count;
    squares += delta * (x - mean);
  }

  double stddev() const { return std::sqrt(squares / (count - 1)); }
};

enum class Method { Riptide, Presto, Estimated, Oracle };
constexpr std::array methods{Method::Riptide, Method::Presto, Method::Estimated, Method::Oracle};
constexpr std::array names{"riptide", "presto", "walk-fit", "walk-oracle"};

double score(std::span<const float> samples, const walk::BoxcarTrial& trial,
             Method method, double tsamp, walk::WalkNoise truth, whitening::Fft& fft) {
  if (method == Method::Riptide || method == Method::Presto) {
    const auto prepared = whitening::preprocess(samples, tsamp, method == Method::Presto, fft);
    return walk::score_walk_trial(prepared, trial, {}).snr();
  }
  auto model = method == Method::Estimated ? walk::fit_walk_noise(samples).noise : truth;
  std::vector<float> buffer(samples.begin(), samples.end());
  walk::apply_walk_precision(buffer, model);
  return walk::score_walk_trial(buffer, trial, model).snr();
}

std::vector<float> make_signal(std::size_t n, const walk::BoxcarTrial& trial,
                               double tsamp, double period, bool smooth) {
  std::vector<float> signal(n);
  if (smooth) {
    const double center = (trial.phase + 0.5 * trial.width) / trial.task.bins;
    const double sigma = static_cast<double>(trial.width) / trial.task.bins / 2.354820045;
    for (std::size_t i = 0; i < n; ++i) {
      const double distance = std::remainder(i * tsamp / period - center, 1.0) / sigma;
      signal[i] = static_cast<float>(std::exp(-0.5 * distance * distance));
    }
  } else {
    walk::add_trial_boxcar(signal, trial, 1.0);
  }
  const double mean = std::accumulate(signal.begin(), signal.end(), 0.0) / n;
  double energy = 0;
  for (auto& value : signal) {
    value = static_cast<float>(value - mean);
    energy += static_cast<double>(value) * value;
  }
  for (auto& value : signal) value = static_cast<float>(value * white_snr / std::sqrt(energy));
  return signal;
}

void probe(std::size_t repeats, int device) {
  if (repeats < 2 || repeats > 4096 || device < 0) throw std::invalid_argument("invalid probe arguments");
  whitening::check(cudaSetDevice(device));
  constexpr double tsamp = 0.001;
  constexpr std::size_t n = 131072;
  const auto plan = gaffa::make_riptide_ffa_plan(n, tsamp,
      {.period_min = 5.0, .period_max = 5.05, .bins_min = 64, .bins_max = 72});
  const auto& task = plan.tasks.front();
  const walk::BoxcarTrial trial{task, task.rows_eval / 3, 4, 9};
  const double period = 1.0 / gaffa_benchmark::graph::trial_frequency(task, trial.shift);
  whitening::Fft fft(n);
  std::vector<float> noise(n), injected(n);
  for (const bool smooth : {false, true}) {
    const auto signal = make_signal(n, trial, tsamp, period, smooth);
    for (const double knee : {0.0, 1.0, 10.0}) {
      const auto model = noise_model(knee, tsamp);
      auto weighted_signal = signal;
      walk::apply_walk_precision(weighted_signal, model);
      const double boxcar_oracle = walk::score_walk_trial(weighted_signal, trial, model).snr();
      const double waveform_oracle = std::sqrt(std::inner_product(
          signal.begin(), signal.end(), weighted_signal.begin(), 0.0,
          std::plus<>(), [](float a, float b) { return static_cast<double>(a) * b; }));
      std::array<Moments, methods.size()> nulls, deltas;
      for (std::size_t rep = 0; rep < repeats; ++rep) {
        generate_noise(noise, model, static_cast<std::uint32_t>(17291 + rep));
        for (std::size_t i = 0; i < n; ++i) injected[i] = noise[i] + signal[i];
        for (std::size_t m = 0; m < methods.size(); ++m) {
          const double null = score(noise, trial, methods[m], tsamp, model, fft);
          const double with_signal = score(injected, trial, methods[m], tsamp, model, fft);
          nulls[m].add(null);
          deltas[m].add(with_signal - null);
        }
      }
      std::cout << "probe shape=" << (smooth ? "gaussian" : "matched_boxcar")
                << " knee_hz=" << knee << " repeats=" << repeats
                << " duration_seconds=" << n * tsamp << " period_seconds=" << period
                << " width=" << trial.width << " phase=" << trial.phase
                << " boxcar_oracle_snr=" << boxcar_oracle
                << " waveform_oracle_snr=" << waveform_oracle
                << " boxcar_efficiency=" << boxcar_oracle / waveform_oracle << '\n';
      for (std::size_t m = 0; m < methods.size(); ++m) {
        const double scale = nulls[m].stddev();
        std::cout << "probe_result method=" << names[m] << " null_stddev=" << scale
                  << " paired_mean_response=" << deltas[m].mean
                  << " empirical_snr=" << deltas[m].mean / scale << '\n';
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << std::setprecision(9);
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (mode == "workspace" && argc <= 4) {
      workspace(argc > 2 ? integer<std::size_t>(argv[2]) : 36621093,
                argc > 3 ? integer<std::size_t>(argv[3]) : 65536);
    } else if (mode == "probe" && argc <= 4) {
      probe(argc > 2 ? integer<std::size_t>(argv[2]) : 32,
            argc > 3 ? integer<int>(argv[3]) : 0);
    } else {
      throw std::invalid_argument("usage: gaffa_random_walk_benchmark workspace [samples block_samples] | probe [repeats device]");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
