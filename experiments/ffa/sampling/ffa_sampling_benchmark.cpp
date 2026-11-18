#include "ffa_sampling.h"

#include "gaffa/cuda_memory.h"
#include "gaffa/dedispersion_cuda.h"
#include "gaffa/ffa_cuda.h"
#include "gaffa/filterbank.h"
#include "gaffa/filterbank_view.h"
#include "gaffa/preprocessing.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
namespace sampling = gaffa_benchmark::sampling;
using Clock = std::chrono::steady_clock;

struct Args {
  std::filesystem::path file;
  double dm = 1032.0;
  double period_min = 0.05;
  double period_max = 1.0;
  std::size_t ndm = 4;
  int iterations = 3;
  double loss = 0.10;
  double min_duty = 0.02;
  std::size_t max_samples = 0;
};

struct Configuration {
  sampling::Edge edge;
  std::size_t bins_min = 0;
  std::size_t bins_max = 0;
  gaffa::FfaSearchPlan plan;
  double build_seconds = 0.0;
};

struct Probe {
  double frequency = 0.0;
  double duty = 0.0;
  double phase = 0.0;
  bool control = false;
};

void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

double elapsed(Clock::time_point begin) {
  return std::chrono::duration<double>(Clock::now() - begin).count();
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  return values.size() % 2 != 0 ? values[middle]
      : (values[middle - 1] + values[middle]) / 2.0;
}

Args parse_args(int argc, char** argv) {
  if (argc < 2 || argc > 10) {
    throw std::invalid_argument(
        "usage: ffa_sampling_benchmark <file> [dm period_min period_max "
        "ndm iterations max_loss min_duty max_samples]");
  }
  Args args{.file = argv[1]};
  if (argc > 2) args.dm = std::stod(argv[2]);
  if (argc > 3) args.period_min = std::stod(argv[3]);
  if (argc > 4) args.period_max = std::stod(argv[4]);
  if (argc > 5) args.ndm = std::stoull(argv[5]);
  if (argc > 6) args.iterations = std::stoi(argv[6]);
  if (argc > 7) args.loss = std::stod(argv[7]);
  if (argc > 8) args.min_duty = std::stod(argv[8]);
  if (argc > 9) args.max_samples = std::stoull(argv[9]);
  if (!std::isfinite(args.dm) || args.dm < 0.0 ||
      !std::isfinite(args.period_min) || args.period_min <= 0.0 ||
      !std::isfinite(args.period_max) || args.period_max <= args.period_min ||
      args.ndm == 0 || args.ndm > 16 || args.iterations < 1 ||
      !std::isfinite(args.loss) || args.loss <= 0.0 || args.loss >= 0.5 ||
      !std::isfinite(args.min_duty) || args.min_duty <= 0.0 ||
      args.min_duty > 0.08) {
    throw std::invalid_argument("invalid sampling benchmark arguments");
  }
  return args;
}

gaffa::CudaFfaExecutionOptions execution_options(std::size_t capacity) {
  return {.series_tile_size = capacity,
          .initial_peak_buffer_bytes = 16ULL * 1024 * 1024,
          .max_peak_buffer_bytes = 1024ULL * 1024 * 1024};
}

std::vector<double> frequency_boundaries(const Args& args) {
  const double high = 1.0 / args.period_min;
  std::vector<double> boundaries{1.0 / args.period_max};
  while (boundaries.back() * 2.0 < high) {
    boundaries.push_back(boundaries.back() * 2.0);
  }
  boundaries.push_back(high);
  return boundaries;
}

gaffa::FfaSearchPlan make_plan(std::size_t nsamples, double tsamp,
                               double low, double high,
                               std::size_t bins_min, std::size_t bins_max) {
  return gaffa::make_riptide_ffa_plan(
      nsamples, tsamp, {.period_min = 1.0 / high,
                       .period_max = 1.0 / low,
                       .bins_min = bins_min,
                       .bins_max = bins_max});
}

gaffa::FfaSearchPlan reference_band(const gaffa::FfaSearchPlan& source,
                                    double low, double high) {
  auto plan = source;
  const double margin = 1.0 / source.observation.duration_seconds();
  std::erase_if(plan.tasks, [&](const auto& task) {
    return 1.0 / task.period_begin < low - margin ||
           1.0 / task.period_end > high + margin;
  });
  return plan;
}

// The surrogate samples Gaussian FWHM duties and sub-bin phases. It omits
// sampling covariance and the actual rounded FFA paths; held-out tests below
// deliberately check that approximation using the production search engine.
double modeled_retention(const gaffa::FfaSearchPlan& plan, double min_duty) {
  std::vector<std::size_t> bins;
  for (const auto& task : plan.tasks) bins.push_back(task.bins);
  std::sort(bins.begin(), bins.end());
  bins.erase(std::unique(bins.begin(), bins.end()), bins.end());
  std::vector<double> duties{min_duty, 0.02, 0.04, 0.08};
  double retention = 1.0;
  for (const auto duty : duties) {
    if (duty < min_duty) continue;
    for (const auto count : bins) {
      retention = std::min(retention, sampling::gaussian_retention(
                                          count, plan.width_trials, duty));
    }
  }
  return retention;
}

double modeled_additions(const gaffa::FfaSearchPlan& plan) {
  double result = 0.0;
  for (const auto& task : plan.tasks) {
    if (task.rows == 1) continue;
    const double levels = std::ceil(std::log2(task.rows));
    const double row_additions = task.rows * (levels + 1.0) -
                                std::exp2(levels);
    result += task.bins * (row_additions - task.rows + task.rows_eval);
  }
  return result;
}

std::size_t prepared_samples(const gaffa::FfaSearchPlan& plan) {
  std::size_t result = 0;
  double previous = -1.0;
  for (const auto& task : plan.tasks) {
    if (task.downsample_factor != previous) {
      result += task.prepared_nsamples;
      previous = task.downsample_factor;
    }
  }
  return result;
}

gaffa::FfaBatchSearchResult checked_search(gaffa::CudaFfaProgram& program,
                                           gaffa::CudaTimeSeriesBatchView input,
                                           float threshold) {
  auto result = gaffa::search_ffa_raw_batch_cuda(
      program, input, {.snr_threshold = threshold});
  if (!result.complete || !result.warnings.empty()) {
    throw std::runtime_error("sampling experiment received incomplete peaks");
  }
  return result;
}

double measure_prepared(Configuration& configuration,
                         gaffa::CudaTimeSeriesBatchView input,
                         std::size_t capacity, int iterations) {
  const auto begin = Clock::now();
  gaffa::CudaFfaProgram program(configuration.plan, {},
                                 execution_options(capacity));
  configuration.build_seconds = elapsed(begin);
  (void)checked_search(program, input, 7.5F);
  std::vector<double> measurements;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const auto start = Clock::now();
    auto result = checked_search(program, input, 7.5F);
    measurements.push_back(elapsed(start));
  }
  return median(std::move(measurements));
}

std::vector<float> load_preprocessed(const gaffa::FilterbankData& filterbank,
                                      const Args& args,
                                      std::size_t& nsamples) {
  const auto& header = filterbank.header;
  auto dedispersed = std::visit([&](const auto& samples) {
    using T = typename std::decay_t<decltype(samples)>::value_type;
    const auto result = gaffa::dedisperse_multi_dm_cuda(
        gaffa::sample_view<T>(filterbank), header.frequency_table,
        {.dm_low = args.dm, .dm_step = 0.5, .ndm = args.ndm,
         .ref_frequency_mhz = header.frequency_table.back(),
         .tsamp = header.tsamp, .chan_begin = 0,
         .chan_end = static_cast<std::size_t>(header.nchans)});
    nsamples = args.max_samples == 0
                   ? result.shape.nsamples
                   : std::min(args.max_samples, result.shape.nsamples);
    std::vector<float> output(args.ndm * nsamples);
    for (std::size_t series = 0; series < args.ndm; ++series) {
      const auto row = result.view().dm_series(series);
      std::transform(row.begin(), row.begin() + nsamples,
                     output.begin() + series * nsamples,
                     [](auto value) { return static_cast<float>(value); });
    }
    return output;
  }, filterbank.samples);
  const auto preprocessing = gaffa::make_riptide_preprocess_plan(header.tsamp);
  for (std::size_t series = 0; series < args.ndm; ++series) {
    gaffa::preprocess_time_series_inplace_cpu(
        std::span<float>(dedispersed).subspan(series * nsamples, nsamples),
        preprocessing);
  }
  return dedispersed;
}

std::vector<gaffa::FfaBatchPeak> run_schedule(
    std::span<const Configuration> configurations,
    std::span<const std::size_t> path,
    gaffa::CudaFfaProgram& program,
    gaffa::CudaTimeSeriesBatchView input, float threshold) {
  std::vector<gaffa::FfaBatchPeak> result;
  for (const auto index : path) {
    program.prepare(configurations[index].plan);
    auto part = checked_search(program, input, threshold);
    result.insert(result.end(), std::make_move_iterator(part.peaks.begin()),
                   std::make_move_iterator(part.peaks.end()));
  }
  return result;
}

double measure_schedule(std::span<const Configuration> configurations,
                          std::span<const std::size_t> path,
                          gaffa::CudaTimeSeriesBatchView input,
                          std::size_t capacity, int iterations,
                          std::vector<gaffa::FfaBatchPeak>& peaks) {
  gaffa::CudaFfaProgram program({}, execution_options(capacity));
  (void)run_schedule(configurations, path, program, input, 7.5F);
  std::vector<double> measurements;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const auto begin = Clock::now();
    peaks = run_schedule(configurations, path, program, input, 7.5F);
    measurements.push_back(elapsed(begin));
  }
  return median(std::move(measurements));
}

double best_snr(std::span<const gaffa::FfaBatchPeak> peaks,
                 std::size_t series, double frequency, double tolerance) {
  double best = 0.0;
  for (const auto& peak : peaks) {
    if (peak.series_index == series &&
        std::abs(peak.peak.frequency - frequency) <= tolerance) {
      best = std::max(best, static_cast<double>(peak.peak.snr));
    }
  }
  return best;
}

std::vector<Probe> make_probes(double low, double high, double min_duty,
                               double duration) {
  std::vector<Probe> probes;
  for (const double fraction : {0.09, 0.27, 0.41, 0.59, 0.79, 0.95}) {
    const double frequency = low * std::pow(high / low, fraction);
    for (const double scale : {1.0, 1.7}) {
      probes.push_back({frequency, std::min(0.08, min_duty * scale),
                        std::fmod(fraction * 3.17 + scale * 0.131, 1.0), false});
    }
  }
  probes.push_back({low * std::pow(high / low, 0.31), min_duty / 4.0,
                     0.371, true});
  probes.push_back({low * std::pow(high / low, 0.81), min_duty / 4.0,
                     0.619, true});
  if (low * 2.0 < high) {
    probes.push_back({low * 2.0 - 0.37 / duration, min_duty, 0.217, false});
    probes.push_back({low * 2.0 + 0.37 / duration, min_duty, 0.853, false});
  }
  return probes;
}

std::vector<float> injected_signals(std::span<const Probe> probes,
                                    std::size_t nsamples, double tsamp) {
  std::vector<float> signals(probes.size() * nsamples);
#pragma omp parallel for schedule(static)
  for (std::size_t index = 0; index < probes.size(); ++index) {
    const auto& probe = probes[index];
    auto row = std::span<float>(signals).subspan(index * nsamples, nsamples);
    const double sigma = probe.duty / std::sqrt(8.0 * std::log(2.0));
    double sum = 0.0;
    for (std::size_t sample = 0; sample < nsamples; ++sample) {
      const double phase = std::remainder(
          sample * tsamp * probe.frequency - probe.phase, 1.0);
      row[sample] = static_cast<float>(std::exp(-phase * phase /
                                               (2.0 * sigma * sigma)));
      sum += row[sample];
    }
    const double mean = sum / nsamples;
    double energy = 0.0;
    for (auto& value : row) {
      value = static_cast<float>(value - mean);
      energy += static_cast<double>(value) * value;
    }
    // Unit-variance background gives an ideal matched-filter SNR of 15.
    const double scale = 15.0 / std::sqrt(energy);
    for (auto& value : row) value = static_cast<float>(value * scale);
  }
  return signals;
}

double calibrate_configuration(const Configuration& config,
                                 const Configuration& baseline,
                                 double low, double high, double min_duty,
                                 std::size_t nsamples, double tsamp,
                                 std::size_t capacity) {
  std::vector<Probe> probes;
  for (const double fraction : {0.17, 0.51, 0.83}) {
    for (const double scale : {1.0, 1.7}) {
      for (const double phase : {0.113, 0.673}) {
        probes.push_back({low * std::pow(high / low, fraction),
                          std::min(0.08, min_duty * scale), phase, false});
      }
    }
  }
  const double tolerance = 1.0 / (nsamples * tsamp);
  Configuration reference = baseline;
  reference.plan = reference_band(baseline.plan, low, high);
  const auto signals = injected_signals(probes, nsamples, tsamp);
  gaffa::CudaDeviceBuffer<float> device(signals.size());
  check_cuda(cudaMemcpy(device.data(), signals.data(), signals.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
  const gaffa::CudaTimeSeriesBatchView input{
      .data = device.data(), .nseries = probes.size(),
      .nsamples = nsamples, .device_id = 0};
  gaffa::CudaFfaProgram program({}, execution_options(capacity));
  const std::vector<std::size_t> path{0};
  const auto expected = run_schedule(
      std::vector<Configuration>{reference}, path, program, input, 5.0F);
  const auto actual = run_schedule(
      std::vector<Configuration>{config}, path, program, input, 5.0F);
  double retention = 1.0;
  for (std::size_t index = 0; index < probes.size(); ++index) {
    const double reference_snr = best_snr(expected, index, probes[index].frequency,
                                           tolerance);
    if (reference_snr <= 0.0) {
      throw std::runtime_error("missing reference calibration signal");
    }
    retention = std::min(retention,
        best_snr(actual, index, probes[index].frequency, tolerance) / reference_snr);
  }
  return retention;
}

void print_natural_recovery(std::span<const gaffa::FfaBatchPeak> baseline,
                             std::span<const gaffa::FfaBatchPeak> optimized,
                             double duration) {
  std::vector<const gaffa::FfaBatchPeak*> ranked;
  for (const auto& item : baseline) {
    if (item.series_index == 0) ranked.push_back(&item);
  }
  std::sort(ranked.begin(), ranked.end(), [](const auto* lhs, const auto* rhs) {
    return gaffa::is_better_ffa_peak(lhs->peak, rhs->peak);
  });
  std::vector<double> selected;
  for (const auto* item : ranked) {
    const double frequency = item->peak.frequency;
    if (std::any_of(selected.begin(), selected.end(), [&](double prior) {
          return std::abs(prior - frequency) <= 1.0 / duration;
        })) continue;
    selected.push_back(frequency);
    const double reference = best_snr(baseline, 0, frequency, 1.0 / duration);
    const double recovered = best_snr(optimized, 0, frequency, 1.0 / duration);
    std::cout << "natural frequency=" << frequency
              << " baseline_snr=" << reference
              << " optimized_snr=" << recovered
              << " ratio=" << recovered / reference << '\n';
    if (selected.size() == 8) break;
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << std::setprecision(17) << std::unitbuf;
    const Args args = parse_args(argc, argv);
    auto begin = Clock::now();
    auto filterbank = gaffa::read_filterbank(args.file);
    const double read_seconds = elapsed(begin);
    const double tsamp = filterbank.header.tsamp;
    begin = Clock::now();
    std::size_t nsamples = 0;
    const auto real = load_preprocessed(filterbank, args, nsamples);
    const double prepare_seconds = elapsed(begin);
    filterbank = {};
    const double duration = nsamples * tsamp;
    const auto boundaries = frequency_boundaries(args);
    const auto probes = make_probes(boundaries.front(), boundaries.back(),
                                    args.min_duty, duration);
    // Keep half of the requested budget for unmodeled paths and unsampled
    // pulse phases. This is an empirical margin, not a sensitivity theorem.
    const double selection_retention = 1.0 - args.loss / 2.0;
    const std::size_t capacity = std::max(args.ndm, probes.size());
    gaffa::CudaDeviceBuffer<float> device_real(real.size());
    check_cuda(cudaMemcpy(device_real.data(), real.data(),
                            real.size() * sizeof(float), cudaMemcpyHostToDevice));
    const gaffa::CudaTimeSeriesBatchView input{
        .data = device_real.data(), .nseries = args.ndm,
        .nsamples = nsamples, .device_id = 0};
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, 0));
    std::cout << "experiment file=" << std::quoted(args.file.string())
              << " device=" << std::quoted(properties.name)
              << " nsamples=" << nsamples << " tsamp=" << tsamp
              << " duration=" << duration << " ndm=" << args.ndm
              << " min_duty=" << args.min_duty << " max_loss=" << args.loss
              << " selection_retention=" << selection_retention
              << " read_seconds=" << read_seconds
              << " data_prepare_seconds=" << prepare_seconds << '\n';

    Configuration baseline;
    baseline.bins_min = 180;
    baseline.bins_max = 256;
    baseline.plan = make_plan(nsamples, tsamp, boundaries.front(),
                               boundaries.back(), 180, 256);
    baseline.edge.seconds = measure_prepared(baseline, input, capacity,
                                               args.iterations);
    std::cout << "baseline task_count=" << baseline.plan.tasks.size()
              << " additions_per_series=" << modeled_additions(baseline.plan)
              << " prepared_samples=" << prepared_samples(baseline.plan)
              << " search_seconds=" << baseline.edge.seconds
              << " build_seconds=" << baseline.build_seconds << '\n';

    begin = Clock::now();
    const double reference_model = modeled_retention(baseline.plan, args.min_duty);
    std::vector<Configuration> configurations;
    std::vector<sampling::Edge> edges;
    for (const std::size_t bins_min : {32U, 64U, 96U, 128U, 180U}) {
      const std::size_t bins_max = bins_min * 256 / 180;
      const auto full = make_plan(nsamples, tsamp, boundaries.front(),
                                   boundaries.back(), bins_min, bins_max);
      const double raw_retention = bins_min == 180
                                       ? reference_model
                                       : modeled_retention(full, args.min_duty);
      const double retention = std::min(1.0, raw_retention / reference_model);
      std::cout << "model bins_min=" << bins_min << " bins_max=" << bins_max
                << " retention=" << retention
                << " ideal_boxcar_retention=" << raw_retention
                << " feasible=" << (retention >= selection_retention) << '\n';
      if (retention < selection_retention) continue;
      for (std::size_t low = 0; low + 1 < boundaries.size(); ++low) {
        for (std::size_t high = low + 1; high < boundaries.size(); ++high) {
          Configuration config;
          config.bins_min = bins_min;
          config.bins_max = bins_max;
          config.plan = bins_min == 180
                            ? reference_band(baseline.plan, boundaries[low],
                                               boundaries[high])
                            : make_plan(nsamples, tsamp, boundaries[low],
                                          boundaries[high], bins_min, bins_max);
          config.edge = {low, high, 0.0, retention};
          config.edge.seconds = measure_prepared(config, input, capacity,
                                                   args.iterations);
          std::cout << "configuration id=" << configurations.size()
                    << " frequency_min=" << boundaries[low]
                    << " frequency_max=" << boundaries[high]
                    << " bins_min=" << bins_min << " bins_max=" << bins_max
                    << " task_count=" << config.plan.tasks.size()
                    << " additions_per_series=" << modeled_additions(config.plan)
                    << " prepared_samples=" << prepared_samples(config.plan)
                    << " search_seconds=" << config.edge.seconds
                    << " build_seconds=" << config.build_seconds << '\n';
          edges.push_back(config.edge);
          configurations.push_back(std::move(config));
        }
      }
    }
    // Lazily evaluate the expensive response constraint only on paths which
    // could win. Rejected edges stay rejected; the final path is cheapest for
    // the measured additive costs and this finite calibration set.
    std::vector<std::size_t> path;
    std::vector<bool> calibrated(configurations.size(), false);
    for (;;) {
      path = sampling::cheapest_cover(boundaries.size(), edges,
                                        selection_retention);
      bool rejected = false;
      for (const auto index : path) {
        if (!calibrated[index]) {
          auto& config = configurations[index];
          const double retention = calibrate_configuration(
              config, baseline, boundaries[config.edge.begin],
              boundaries[config.edge.end], args.min_duty, nsamples, tsamp,
              capacity);
          calibrated[index] = true;
          config.edge.retention = std::min(config.edge.retention, retention);
          edges[index].retention = config.edge.retention;
          std::cout << "calibration id=" << index << " retention=" << retention
                    << " feasible=" << (retention >= selection_retention)
                    << '\n';
        }
        if (edges[index].retention < selection_retention) {
          rejected = true;
          break;
        }
      }
      if (!rejected) break;
    }
    const double tuning_seconds = elapsed(begin);
    double predicted = 0.0;
    double additions = 0.0;
    for (const auto index : path) {
      const auto& config = configurations[index];
      predicted += config.edge.seconds;
      additions += modeled_additions(config.plan);
      std::cout << "selected id=" << index
                << " frequency_min=" << boundaries[config.edge.begin]
                << " frequency_max=" << boundaries[config.edge.end]
                << " bins_min=" << config.bins_min
                << " bins_max=" << config.bins_max
                << " retention=" << config.edge.retention << '\n';
    }
    std::vector<gaffa::FfaBatchPeak> baseline_peaks;
    std::vector<gaffa::FfaBatchPeak> optimized_peaks;
    const std::vector<std::size_t> baseline_path{0};
    const std::vector<Configuration> reference{baseline};
    const double baseline_time = measure_schedule(
        reference, baseline_path, input, capacity, args.iterations,
        baseline_peaks);
    const double optimized_time = measure_schedule(
        configurations, path, input, capacity, args.iterations,
        optimized_peaks);
    std::cout << "validation baseline_seconds=" << baseline_time
              << " optimized_seconds=" << optimized_time
              << " speedup=" << baseline_time / optimized_time
              << " predicted_seconds=" << predicted
              << " addition_reduction="
              << modeled_additions(baseline.plan) / additions
              << " tuning_seconds=" << tuning_seconds
              << " baseline_peaks=" << baseline_peaks.size()
              << " optimized_peaks=" << optimized_peaks.size() << '\n';
    print_natural_recovery(baseline_peaks, optimized_peaks, duration);

    auto signals = injected_signals(probes, nsamples, tsamp);
    gaffa::CudaDeviceBuffer<float> device_probes(signals.size());
    const gaffa::CudaTimeSeriesBatchView probe_input{
        .data = device_probes.data(), .nseries = probes.size(),
        .nsamples = nsamples, .device_id = 0};
    gaffa::CudaFfaProgram probe_program({}, execution_options(capacity));
    double minimum_signal_ratio = 1.0;
    std::size_t response_violations = 0;
    for (const bool with_background : {false, true}) {
      if (with_background) {
        for (std::size_t index = 0; index < signals.size(); ++index) {
          signals[index] += real[index % nsamples];
        }
      }
      check_cuda(cudaMemcpy(device_probes.data(), signals.data(),
                              signals.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
      const auto baseline_probes = run_schedule(
          reference, baseline_path, probe_program, probe_input, 5.0F);
      const auto optimized_probes = run_schedule(
          configurations, path, probe_program, probe_input, 5.0F);
      for (std::size_t index = 0; index < probes.size(); ++index) {
        const auto& probe = probes[index];
        const double reference_snr = best_snr(baseline_probes, index,
                                               probe.frequency, 1.0 / duration);
        const double optimized_snr = best_snr(optimized_probes, index,
                                               probe.frequency, 1.0 / duration);
        if (reference_snr <= 0.0) {
          throw std::runtime_error("missing held-out reference signal");
        }
        const double ratio = optimized_snr / reference_snr;
        if (!with_background && !probe.control) {
          minimum_signal_ratio = std::min(minimum_signal_ratio, ratio);
          if (ratio < 1.0 - args.loss) ++response_violations;
        }
        std::cout << "probe background=" << with_background << " id=" << index
                  << " frequency=" << probe.frequency
                  << " duty=" << probe.duty << " phase=" << probe.phase
                  << " outside_target=" << probe.control
                  << " reporting_threshold=5"
                  << " baseline_snr=" << reference_snr
                  << " optimized_snr=" << optimized_snr
                  << " ratio=" << ratio << '\n';
      }
    }
    std::cout << "held_out minimum_signal_ratio=" << minimum_signal_ratio
              << " response_violations=" << response_violations
              << " passed=" << (response_violations == 0) << '\n';
    if (response_violations != 0) return 2;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
