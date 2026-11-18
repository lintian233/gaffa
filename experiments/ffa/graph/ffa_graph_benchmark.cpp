#include "ffa_graph.h"

#include "gaffa/cuda_memory.h"
#include "gaffa/dedispersion_cuda.h"
#include "gaffa/ffa.h"
#include "gaffa/ffa_cuda.h"
#include "gaffa/filterbank.h"
#include "gaffa/filterbank_view.h"
#include "gaffa/preprocessing.h"
#include "gaffa/time_series.h"

#include <cuda_runtime.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>

namespace {
namespace graph = gaffa_benchmark::graph;
using Clock = std::chrono::steady_clock;

struct Args {
  std::filesystem::path file;
  std::filesystem::path output = "reports/ffa-graph";
  double dm = 1032.0;
  double period_min = 0.06;
  double period_max = 1.0;
  std::size_t bins = 256;
  std::size_t max_samples = 0;
  std::size_t probe_tasks = 3;
  int iterations = 3;
  std::vector<double> budgets{0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0};
};

struct TaggedPeak {
  std::size_t task = 0;
  gaffa::FfaPeak peak;
};

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void check_cuda(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

double number(const std::string& value) {
  std::size_t end = 0;
  const double result = std::stod(value, &end);
  if (end != value.size() || !std::isfinite(result)) {
    throw std::invalid_argument("invalid numeric argument: " + value);
  }
  return result;
}

std::size_t count(const std::string& value) {
  if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
    throw std::invalid_argument("invalid integer argument: " + value);
  }
  return std::stoull(value);
}

Args parse_args(int argc, char** argv) {
  if (argc < 2) {
    throw std::invalid_argument(
        "usage: gaffa_ffa_graph_benchmark FILE [--bins 256 --dm 1032 "
        "--period-min 0.06 --period-max 1 --phase-budgets 0,0.5,1,2,4,8,16 "
        "--probe-tasks 3 --iterations 3 --max-samples 0 --output reports/ffa-graph]");
  }
  Args args{.file = argv[1]};
  for (int index = 2; index < argc; index += 2) {
    const std::string key = argv[index];
    if (index + 1 == argc) throw std::invalid_argument("missing value: " + key);
    const std::string value = argv[index + 1];
    if (key == "--bins") args.bins = count(value);
    else if (key == "--dm") args.dm = number(value);
    else if (key == "--period-min") args.period_min = number(value);
    else if (key == "--period-max") args.period_max = number(value);
    else if (key == "--max-samples") args.max_samples = count(value);
    else if (key == "--probe-tasks") args.probe_tasks = count(value);
    else if (key == "--iterations") {
      const auto iterations = count(value);
      if (iterations > 100) throw std::invalid_argument("iterations must be <= 100");
      args.iterations = static_cast<int>(iterations);
    } else if (key == "--output") args.output = value;
    else if (key == "--phase-budgets") {
      args.budgets.clear();
      std::istringstream stream(value);
      std::string item;
      while (std::getline(stream, item, ',')) args.budgets.push_back(number(item));
    } else throw std::invalid_argument("unknown argument: " + key);
  }
  if (args.bins < 2 || args.bins > 4096 || args.dm < 0.0 ||
      args.period_min <= 0.0 || args.period_max <= args.period_min ||
      args.iterations < 1 || args.probe_tasks > 32 || args.output.empty() ||
      args.budgets.empty() ||
      std::any_of(args.budgets.begin(), args.budgets.end(),
                  [](double value) { return value < 0.0; })) {
    throw std::invalid_argument("invalid FFA graph benchmark arguments");
  }
  args.budgets.push_back(0.0);
  std::sort(args.budgets.begin(), args.budgets.end());
  args.budgets.erase(std::unique(args.budgets.begin(), args.budgets.end()),
                     args.budgets.end());
  return args;
}

std::ofstream csv(const std::filesystem::path& path, const char* header) {
  std::ofstream output;
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output.open(path);
  output << std::setprecision(17) << header << '\n';
  return output;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const auto middle = values.size() / 2;
  return values.size() % 2 ? values[middle]
      : (values[middle - 1] + values[middle]) / 2.0;
}

std::vector<float> load_series(const gaffa::FilterbankData& filterbank,
                               const Args& args) {
  const auto& header = filterbank.header;
  auto values = std::visit([&](const auto& samples) {
    using T = typename std::decay_t<decltype(samples)>::value_type;
    const auto result = gaffa::dedisperse_multi_dm_cuda(
        gaffa::sample_view<T>(filterbank), header.frequency_table,
        {.dm_low = args.dm, .dm_step = 0.5, .ndm = 1,
         .ref_frequency_mhz = header.frequency_table.back(),
         .tsamp = header.tsamp, .chan_begin = 0,
         .chan_end = static_cast<std::size_t>(header.nchans)});
    const auto length = args.max_samples == 0 ? result.shape.nsamples
        : std::min(args.max_samples, result.shape.nsamples);
    const auto row = result.view().dm_series(0).first(length);
    return std::vector<float>(row.begin(), row.end());
  }, filterbank.samples);
  gaffa::preprocess_time_series_inplace_cpu(
      values, gaffa::make_riptide_preprocess_plan(header.tsamp));
  return values;
}

std::vector<float> prepare(std::span<const float> source,
                            const gaffa::FfaSearchTask& task) {
  std::vector<float> result(task.prepared_nsamples);
  if (task.downsample_factor == 1.0) {
    std::copy(source.begin(), source.end(), result.begin());
  } else {
    gaffa::downsample_weighted_sum_cpu(source, task.downsample_factor, result);
  }
  result.resize(task.rows * task.bins);
  return result;
}

graph::Statistics dense_statistics(const gaffa::FfaSearchTask& task,
                                   std::size_t subtree_rows) {
  std::vector<std::size_t> all(task.rows);
  std::iota(all.begin(), all.end(), 0);
  auto result = graph::Graph(task.rows, task.bins, std::move(all))
                    .statistics(subtree_rows);
  // Today's executor only avoids unneeded root outputs when the terminal
  // merge is fused with detection; the two child transforms remain dense.
  if (task.rows > subtree_rows) {
    const auto omitted = task.rows - task.rows_eval;
    result.merge_nodes -= omitted;
    result.merges_by_depth.front() -= omitted;
    result.fused_merge_nodes -= omitted;
    result.terminal_merge_nodes -= omitted;
  }
  return result;
}

void add(graph::Statistics& total, const graph::Statistics& value) {
  total.merge_nodes += value.merge_nodes;
  total.leaf_nodes += value.leaf_nodes;
  total.fused_merge_nodes += value.fused_merge_nodes;
  total.global_merge_nodes += value.global_merge_nodes;
  total.terminal_merge_nodes += value.terminal_merge_nodes;
  total.subtree_rows += value.subtree_rows;
}

std::size_t source_task(const gaffa::FfaSearchPlan& plan,
                        const gaffa::FfaPeak& peak) {
  const double tolerance = 64 * std::numeric_limits<double>::epsilon();
  auto begin = std::lower_bound(
      plan.tasks.begin(), plan.tasks.end(), peak.period * (1.0 - tolerance),
      [](const auto& task, double period) { return task.period_end < period; });
  std::size_t matches = 0, result = 0;
  for (auto it = begin; it != plan.tasks.end() &&
       it->period_begin <= peak.period * (1.0 + tolerance); ++it) {
    if (peak.shift < it->rows_eval && peak.bins == it->bins &&
        std::abs(graph::trial_frequency(*it, peak.shift) - peak.frequency) <=
            tolerance * peak.frequency) {
      ++matches;
      result = it - plan.tasks.begin();
    }
  }
  if (matches != 1) throw std::runtime_error("ambiguous dense peak task mapping");
  return result;
}

std::vector<TaggedPeak> measure_dense(const gaffa::FfaSearchPlan& plan,
                                     std::span<const float> source,
                                     int iterations) {
  gaffa::CudaDeviceBuffer<float> device(source.size());
  check_cuda(cudaMemcpy(device.data(), source.data(), source.size_bytes(),
                         cudaMemcpyHostToDevice));
  const auto start = Clock::now();
  gaffa::CudaFfaProgram program(
      plan, {}, {.series_tile_size = 1,
                 .initial_peak_buffer_bytes = 16ULL * 1024 * 1024,
                 .max_peak_buffer_bytes = 256ULL * 1024 * 1024});
  std::cout << "dense_program_build_seconds=" << elapsed(start) << '\n';
  const gaffa::CudaTimeSeriesBatchView input{
      .data = device.data(), .nseries = 1, .nsamples = source.size(),
      .device_id = 0};
  auto search = [&] {
    auto result = gaffa::search_ffa_raw_batch_cuda(program, input,
                                                  {.snr_threshold = 7.5F});
    if (!result.complete || !result.warnings.empty()) {
      throw std::runtime_error("dense reference search is incomplete");
    }
    return result;
  };
  (void)search();
  std::vector<double> seconds;
  std::vector<TaggedPeak> peaks;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const auto begin = Clock::now();
    auto result = search();
    seconds.push_back(elapsed(begin));
    if (iteration == iterations - 1) {
      for (const auto& item : result.peaks) {
        peaks.push_back({source_task(plan, item.peak), item.peak});
      }
    }
  }
  std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
    return gaffa::is_better_ffa_peak(a.peak, b.peak);
  });
  std::cout << "dense_cuda_search_seconds=" << median(seconds)
            << " dense_real_peaks=" << peaks.size()
            << " (includes_prepare_detection_collection)\n";
  return peaks;
}

std::vector<gaffa::FfaPeak> best_rows(std::span<const float> transform,
                                    const gaffa::FfaSearchPlan& plan,
                                    const gaffa::FfaSearchTask& task) {
  const auto detection = gaffa::make_ffa_detection_plan(plan.width_trials,
                                                       task.bins);
  std::vector<float> prefix(task.bins + detection.max_width + 1);
  std::vector<gaffa::FfaPeak> row_peaks;
  row_peaks.reserve(plan.width_trials.size());
  gaffa::FfaPeakCollector collector{.peaks = &row_peaks};
  std::vector<gaffa::FfaPeak> result;
  const float stdnoise = gaffa::ffa_task_stdnoise(plan.observation, task);
  for (std::size_t shift = 0; shift < task.rows_eval; ++shift) {
    row_peaks.clear();
    gaffa::detect_ffa_row_cpu(
        transform.subspan(shift * task.bins, task.bins), shift, task, detection,
        stdnoise,
        {.snr_threshold = -std::numeric_limits<float>::max()}, prefix, collector);
    result.push_back(*std::max_element(
        row_peaks.begin(), row_peaks.end(),
        [](const auto& a, const auto& b) { return a.snr < b.snr; }));
  }
  return result;
}

void probe(const Args& args, std::span<const float> source,
            const gaffa::FfaSearchPlan& plan,
            std::span<const TaggedPeak> peaks) {
  auto cpu = csv(args.output / "cpu.csv",
      "task,budget_bins,stride,rows,selected_rows,seconds,workspace_bytes,bit_exact");
  auto signals = csv(args.output / "signals.csv",
      "task,budget_bins,duty_fwhm,phase,frequency,dense_snr,selected_snr,snr_retention");
  std::vector<double> cpu_seconds(args.budgets.size(), 0.0);
  std::vector<double> worst_retention(args.budgets.size(), 1.0);
  std::vector<std::size_t> signal_counts(args.budgets.size(), 0);
  std::vector<std::size_t> tasks;
  if (args.probe_tasks != 0) tasks.push_back(0);
  std::vector<double> frequencies;
  for (const auto& tagged : peaks) {
    if (tasks.size() == args.probe_tasks) break;
    if (std::find(tasks.begin(), tasks.end(), tagged.task) != tasks.end() ||
        std::any_of(frequencies.begin(), frequencies.end(), [&](double value) {
          return std::abs(value - tagged.peak.frequency) <
                 2.0 / plan.observation.duration_seconds();
        })) continue;
    frequencies.push_back(tagged.peak.frequency);
    tasks.push_back(tagged.task);
  }
  for (std::size_t index = 0; tasks.size() < args.probe_tasks &&
       index < plan.tasks.size(); ++index) {
    if (std::find(tasks.begin(), tasks.end(), index) == tasks.end()) tasks.push_back(index);
  }
  for (const auto task_index : tasks) {
    const auto& task = plan.tasks[task_index];
    std::cout << "probe task=" << task_index << " rows=" << task.rows << '\n'
              << std::flush;
    const auto input = prepare(source, task);
    std::vector<float> full(input.size()), scratch(input.size());
    gaffa::ffa_transform_block_cpu(input, {task.rows, task.bins}, scratch, full);
    for (std::size_t index = 0; index < args.budgets.size(); ++index) {
      const auto budget = args.budgets[index];
      const auto selection = graph::select_shifts(
          task, plan.observation.duration_seconds(), budget);
      const graph::Graph graph(task.rows, task.bins, selection.shifts);
      std::vector<float> output(graph.output_elements());
      std::vector<float> workspace(graph.workspace_elements());
      graph.execute(input, output, workspace);
      for (std::size_t row = 0; row < selection.shifts.size(); ++row) {
        if (std::memcmp(output.data() + row * task.bins,
                        full.data() + selection.shifts[row] * task.bins,
                        task.bins * sizeof(float)) != 0) {
          throw std::runtime_error("pruned FFA differs from production transform");
        }
      }
      std::vector<double> seconds;
      for (int iteration = 0; iteration < args.iterations; ++iteration) {
        const auto start = Clock::now();
        graph.execute(input, output, workspace);
        seconds.push_back(elapsed(start));
      }
      const auto seconds_median = median(seconds);
      cpu_seconds[index] += seconds_median;
      cpu << task_index << ',' << budget << ',' << selection.stride << ','
          << task.rows << ',' << selection.shifts.size() << ',' << seconds_median
          << ',' << workspace.size() * sizeof(float) << ",1\n";
    }

    // Off-grid, signal-only holdouts on the real observation's exact length,
    // sampling and preparation. These are finite response checks, not a bound
    // on all pulse shapes or detection probabilities in real noise.
    const double shift = 0.371 * (task.rows_eval - 1);
    const double step_hz = task.rows > 1
        ? 1.0 / (task.effective_tsamp * task.bins * task.bins * (task.rows - 1))
        : 0.0;
    const double frequency = graph::trial_frequency(task, 0) - shift * step_hz;
    for (const double duty : {1.0 / args.bins, 2.0 / args.bins, 0.02}) {
      for (const double phase : {0.137, 0.493}) {
        std::vector<float> signal(source.size());
        const double sigma = duty / std::sqrt(8.0 * std::log(2.0));
        for (std::size_t sample = 0; sample < signal.size(); ++sample) {
          const double value = frequency *
              ((sample + 0.5) * plan.observation.tsamp_seconds -
               plan.observation.reference_time_seconds()) - phase;
          const double distance = std::remainder(value, 1.0);
          signal[sample] = static_cast<float>(
              std::exp(-0.5 * distance * distance / (sigma * sigma)));
        }
        const auto prepared = prepare(signal, task);
        gaffa::ffa_transform_block_cpu(prepared, {task.rows, task.bins}, scratch, full);
        const auto responses = best_rows(full, plan, task);
        const auto dense = std::max_element(responses.begin(), responses.end(),
            [](const auto& a, const auto& b) { return a.snr < b.snr; })->snr;
        for (std::size_t index = 0; index < args.budgets.size(); ++index) {
          const auto budget = args.budgets[index];
          const auto selection = graph::select_shifts(
              task, plan.observation.duration_seconds(), budget);
          float selected = -std::numeric_limits<float>::max();
          for (const auto row : selection.shifts) selected = std::max(selected, responses[row].snr);
          worst_retention[index] = std::min(
              worst_retention[index], static_cast<double>(selected / dense));
          ++signal_counts[index];
          signals << task_index << ',' << budget << ',' << duty << ',' << phase
                  << ',' << frequency << ',' << dense << ',' << selected << ','
                  << selected / dense << '\n';
        }
      }
    }
  }
  auto validation = csv(args.output / "validation.csv",
      "budget_bins,bit_exact_tasks,signal_probes,worst_snr_retention,"
      "cpu_graph_seconds,cpu_graph_speedup");
  for (std::size_t index = 0; index < args.budgets.size(); ++index) {
    validation << args.budgets[index] << ',' << tasks.size() << ','
               << signal_counts[index] << ',';
    if (signal_counts[index] != 0) validation << worst_retention[index];
    validation << ',' << cpu_seconds[index] << ',';
    if (cpu_seconds[index] > 0.0) validation << cpu_seconds.front() / cpu_seconds[index];
    validation << '\n';
  }
}

int run(const Args& args) {
  std::filesystem::create_directories(args.output);
  const auto start = Clock::now();
  const auto filterbank = gaffa::read_filterbank(args.file);
  const auto source = load_series(filterbank, args);
  const auto plan = gaffa::make_riptide_ffa_plan(
      source.size(), filterbank.header.tsamp,
      {.period_min = args.period_min, .period_max = args.period_max,
       .bins_min = args.bins, .bins_max = args.bins});
  int shared_bytes = 0;
  check_cuda(cudaDeviceGetAttribute(&shared_bytes,
      cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  const auto capacity = std::bit_floor(static_cast<std::size_t>(shared_bytes) /
                                       (3 * args.bins * sizeof(float)));
  const auto subtree_rows = std::max<std::size_t>(1, capacity);
  std::size_t prepared_samples = 0, roots = 0;
  for (const auto& task : plan.tasks) {
    prepared_samples += task.prepared_nsamples;
    roots += task.rows_eval;
    if (task.bins != args.bins) throw std::runtime_error("profile resolution changed");
  }
  std::cout << std::setprecision(10)
            << "file=" << args.file << " dm=" << args.dm
            << " nsamples=" << source.size()
            << " tsamp=" << filterbank.header.tsamp
            << " duration=" << plan.observation.duration_seconds()
            << " bins=" << args.bins << " tasks=" << plan.tasks.size()
            << " dense_trials=" << roots << " shared_subtree_rows=" << subtree_rows
            << " prepared_samples=" << prepared_samples
            << " load_seconds=" << elapsed(start) << '\n';
  const auto real_peaks = measure_dense(plan, source, args.iterations);
  auto summary = csv(args.output / "summary.csv",
      "budget_bins,actual_phase_bins,selected_trials,merge_nodes,additions,"
      "leaf_nodes,fused_additions,boundary_bytes_model,trial_reduction,"
      "ideal_add_speedup,fused_add_speedup,boundary_speedup,retained_real_peaks,"
      "bins,tasks,prepared_samples,graph_build_seconds");
  auto tasks = csv(args.output / "tasks.csv",
      "budget_bins,task,rows,rows_eval,bins,stride,selected_trials,actual_phase_bins,"
      "dense_merge_nodes,pruned_merge_nodes,fused_merge_nodes,boundary_bytes_model");
  auto levels = csv(args.output / "levels.csv",
      "budget_bins,task,depth,dense_merge_nodes,pruned_merge_nodes");
  auto peak_report = csv(args.output / "peaks.csv",
      "budget_bins,rank,dense_frequency,dense_snr,selected_frequency,selected_snr,detected");
  graph::Statistics baseline;
  std::vector<graph::Statistics> dense;
  for (const auto& task : plan.tasks) {
    dense.push_back(dense_statistics(task, subtree_rows));
    add(baseline, dense.back());
  }
  std::cout << "baseline_merge_nodes=" << baseline.merge_nodes
            << " baseline_additions=" << baseline.merge_nodes * args.bins
            << " boundary_bytes_model=" << baseline.boundary_bytes(args.bins)
            << '\n';
  for (const auto budget : args.budgets) {
    const auto begin = Clock::now();
    graph::Statistics total;
    std::size_t selected_trials = 0, retained_peaks = 0;
    double actual_phase = 0.0;
    std::vector<graph::Selection> selections;
    for (std::size_t index = 0; index < plan.tasks.size(); ++index) {
      const auto& task = plan.tasks[index];
      selections.push_back(graph::select_shifts(
          task, plan.observation.duration_seconds(), budget));
      const auto& selection = selections.back();
      const graph::Graph graph(task.rows, task.bins, selection.shifts);
      const auto stats = graph.statistics(subtree_rows);
      add(total, stats);
      selected_trials += selection.shifts.size();
      actual_phase = std::max(actual_phase, selection.additional_phase_bins);
      tasks << budget << ',' << index << ',' << task.rows << ',' << task.rows_eval
            << ',' << task.bins << ',' << selection.stride << ','
            << selection.shifts.size() << ',' << selection.additional_phase_bins
            << ',' << dense[index].merge_nodes << ',' << stats.merge_nodes << ','
            << stats.fused_merge_nodes << ',' << stats.boundary_bytes(args.bins) << '\n';
      for (std::size_t depth = 0; depth < dense[index].merges_by_depth.size(); ++depth) {
        levels << budget << ',' << index << ',' << depth << ','
               << dense[index].merges_by_depth[depth] << ','
               << (depth < stats.merges_by_depth.size()
                       ? stats.merges_by_depth[depth] : 0) << '\n';
      }
    }
    const auto selected = [&](const TaggedPeak& peak) {
      const auto& shifts = selections[peak.task].shifts;
      return std::binary_search(shifts.begin(), shifts.end(), peak.peak.shift);
    };
    for (const auto& peak : real_peaks) retained_peaks += selected(peak);
    std::vector<double> reported;
    for (const auto& peak : real_peaks) {
      const double radius = 2.0 / plan.observation.duration_seconds();
      if (std::any_of(reported.begin(), reported.end(), [&](double frequency) {
            return std::abs(frequency - peak.peak.frequency) < radius;
          })) continue;
      reported.push_back(peak.peak.frequency);
      auto found = std::find_if(real_peaks.begin(), real_peaks.end(), [&](const auto& item) {
        return selected(item) && std::abs(item.peak.frequency - peak.peak.frequency) < radius;
      });
      peak_report << budget << ',' << reported.size() << ',' << peak.peak.frequency
                  << ',' << peak.peak.snr << ',';
      if (found == real_peaks.end()) peak_report << ",,0\n";
      else peak_report << found->peak.frequency << ',' << found->peak.snr << ",1\n";
      if (reported.size() == 8) break;
    }
    const double add_speed = static_cast<double>(baseline.merge_nodes) / total.merge_nodes;
    const double fused_speed = static_cast<double>(baseline.fused_merge_nodes) / total.fused_merge_nodes;
    const double boundary_speed = baseline.boundary_bytes(args.bins) / total.boundary_bytes(args.bins);
    summary << budget << ',' << actual_phase << ',' << selected_trials << ','
            << total.merge_nodes << ',' << total.merge_nodes * args.bins << ','
            << total.leaf_nodes << ',' << total.fused_merge_nodes * args.bins << ','
            << total.boundary_bytes(args.bins) << ','
            << static_cast<double>(roots) / selected_trials << ',' << add_speed
            << ',' << fused_speed << ',' << boundary_speed << ',' << retained_peaks
            << ',' << args.bins << ',' << plan.tasks.size() << ',' << prepared_samples
            << ',' << elapsed(begin) << '\n';
    std::cout << "budget_bins=" << budget << " selected_trials=" << selected_trials
              << " merge_nodes=" << total.merge_nodes << " ideal_add_speedup="
              << add_speed << " boundary_speedup=" << boundary_speed << '\n'
              << std::flush;
  }
  probe(args, source, plan, real_peaks);
  std::cout << "reports=" << args.output << " total_seconds=" << elapsed(start)
            << "\nModel ratios are not CUDA speed measurements. Prepare is unchanged; "
               "phase budgets are additional to the dense grid, not SNR guarantees.\n";
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parse_args(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
