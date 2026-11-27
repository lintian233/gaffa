#include "config.h"

#include "config_yaml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gaffa_search {
namespace {

bool has_motion(const MotionRangeConfig& motion) {
  return motion.accel.has_value() || motion.jerk.has_value();
}

void validate_candidate_config(const CandidateConfig& candidate) {
  if (!std::isfinite(candidate.grouping.max_phase_distance_cycles) ||
      candidate.grouping.max_phase_distance_cycles < 0.0) {
    throw std::invalid_argument(
        "candidate grouping phase distance must be finite and non-negative");
  }
  if (!std::isfinite(candidate.clustering.max_phase_distance_cycles) ||
      candidate.clustering.max_phase_distance_cycles < 0.0) {
    throw std::invalid_argument(
        "candidate clustering phase distance must be finite and non-negative");
  }
  if (!std::isfinite(candidate.clustering.max_dm_distance) ||
      candidate.clustering.max_dm_distance < 0.0) {
    throw std::invalid_argument(
        "candidate clustering DM distance must be finite and non-negative");
  }
  if (candidate.harmonic.max_harmonic < 2) {
    throw std::invalid_argument("candidate harmonic max must be >= 2");
  }
  if (candidate.harmonic.denominator_max == 0) {
    throw std::invalid_argument(
        "candidate harmonic denominator max must be > 0");
  }
  if (candidate.harmonic.frequency_tolerance_bins &&
      (!std::isfinite(*candidate.harmonic.frequency_tolerance_bins) ||
       *candidate.harmonic.frequency_tolerance_bins < 0.0)) {
    throw std::invalid_argument(
        "candidate harmonic frequency tolerance must be finite and non-negative");
  }
  if (!std::isfinite(candidate.harmonic.phase_distance_max) ||
      candidate.harmonic.phase_distance_max < 0.0 ||
      !std::isfinite(candidate.harmonic.dm_distance_max) ||
      candidate.harmonic.dm_distance_max < 0.0 ||
      !std::isfinite(candidate.harmonic.snr_distance_max) ||
      candidate.harmonic.snr_distance_max < 0.0) {
    throw std::invalid_argument(
        "candidate harmonic distances must be finite and non-negative");
  }
  if (!std::isfinite(candidate.selection.snr_min)) {
    throw std::invalid_argument(
        "candidate selection SNR minimum must be finite");
  }
}

void validate_motion_range(const std::optional<gaffa::ValueRange>& range,
                           const char* name) {
  if (!range) {
    return;
  }
  if (!std::isfinite(range->minimum) || !std::isfinite(range->maximum) ||
      range->maximum <= range->minimum) {
    throw std::invalid_argument(std::string(name) +
                                " range must be finite with max > min");
  }
}

bool only_native_cuda_ffa(const Config& config) {
  bool has_native = false;
  for (const auto& search : config.search_ranges) {
    if (search.backend == Backend::NativeCuda) {
      has_native = true;
    } else if (search.backend != Backend::CoherentCuda) {
      return false;
    }
  }
  return has_native;
}

void validate_config_impl(const Config& config) {
  if (config.input.empty()) {
    throw std::invalid_argument("input is required (YAML input or -f)");
  }
  if (config.dm_ranges.empty()) {
    throw std::invalid_argument("dm must contain at least one range");
  }
  if (config.search_ranges.empty()) {
    throw std::invalid_argument("search must contain at least one range");
  }
  if (config.dm_tile_size == 0 || config.subband_channels == 0 ||
      config.ndm_per_nominal == 0) {
    throw std::invalid_argument("tile and subband sizes must be > 0");
  }
  if (config.resources.native_cuda.max_peak_memory_bytes == 0) {
    throw std::invalid_argument(
        "native CUDA max peak memory must be greater than zero");
  }
  validate_candidate_config(config.candidate);
  if (config.candidate_output && config.candidate_output->empty()) {
    throw std::invalid_argument("--cand path must not be empty");
  }
  if (config.dedispersion_device < 0) {
    throw std::invalid_argument("dedispersion device must be non-negative");
  }
  if (config.overwrite_output && !config.candidate_output) {
    throw std::invalid_argument("output.overwrite requires an output path");
  }
  if (config.preprocess != "none" && config.preprocess != "normalise" &&
      config.preprocess != "riptide" && config.preprocess != "presto" &&
      config.preprocess != "auto") {
    throw std::invalid_argument(
        "preprocess.kind must be auto, none, normalise, riptide, or presto");
  }
  const bool has_ffa = std::ranges::any_of(config.search_ranges, [](const auto& range) {
    return range.backend != Backend::CoherentCuda;
  });
  if (!has_ffa && (config.preprocess != "auto" || config.running_median_seconds)) {
    throw std::invalid_argument("preprocess only applies to Native FFA and Loki");
  }
  if (config.preprocess == "presto") {
    if (!only_native_cuda_ffa(config)) {
      throw std::invalid_argument("preprocess.kind=presto requires only native-cuda FFA ranges");
    }
    if (config.running_median_seconds) {
      throw std::invalid_argument("running median seconds cannot be used with PRESTO preprocessing");
    }
  }
  if (config.resources.native_cuda.max_preprocess_memory_bytes != 0 &&
      effective_preprocess(config) != "presto") {
    throw std::invalid_argument("max_preprocess_memory requires PRESTO preprocessing");
  }
  if (config.running_median_seconds &&
      (!(*config.running_median_seconds > 0.0) ||
       !std::isfinite(*config.running_median_seconds))) {
    throw std::invalid_argument(
        "running median seconds must be finite and > 0");
  }

  double previous_end = -std::numeric_limits<double>::infinity();
  std::size_t previous_global_end = 0;
  for (std::size_t index = 0; index < config.dm_ranges.size(); ++index) {
    const auto& range = config.dm_ranges[index];
    if (range.ndm == 0 || range.dm_low < 0.0 || !(range.dm_step > 0.0) ||
        !std::isfinite(range.dm_low) || !std::isfinite(range.dm_step)) {
      throw std::invalid_argument(
          "DM ranges must have finite non-negative lows and positive steps");
    }
    const double range_end =
        range.dm_low + static_cast<double>(range.ndm) * range.dm_step;
    if (!std::isfinite(range_end)) {
      throw std::invalid_argument("DM range endpoint must be finite");
    }
    if (index != 0 && range.dm_low < previous_end) {
      throw std::invalid_argument("DM ranges must not overlap");
    }
    if (previous_global_end >
        std::numeric_limits<std::size_t>::max() - range.ndm) {
      throw std::overflow_error("DM trial index range overflows size_t");
    }
    previous_global_end += range.ndm;
    previous_end = range_end;
  }
  for (const auto& search : config.search_ranges) {
    if (!(search.period_min > 0.0) ||
        !(search.period_max > search.period_min) ||
        !std::isfinite(search.period_min) ||
        !std::isfinite(search.period_max)) {
      throw std::invalid_argument("invalid search range");
    }
    if (!std::isfinite(search.snr_threshold)) {
      throw std::invalid_argument("search snr_threshold must be finite");
    }
    if (search.backend == Backend::LokiCuda && !(search.snr_threshold > 0.0F)) {
      throw std::invalid_argument("loki-cuda snr_threshold must be positive");
    }
    validate_motion_range(search.motion.accel, "accel");
    validate_motion_range(search.motion.jerk, "jerk");
    if (!std::isfinite(search.duty_cycle_max) ||
        !(search.duty_cycle_max > 0.0 && search.duty_cycle_max < 1.0)) {
      throw std::invalid_argument(
          "search duty_cycle_max must be finite and in (0, 1)");
    }
    if (search.backend == Backend::CoherentCuda) {
      if (search.harmonics < 2 || search.harmonics > 64 ||
          search.snr_threshold < 0.0F ||
          config.resources.coherent_frequency_chunk_size == 0 ||
          config.resources.coherent_frequency_chunk_size > 65536) {
        throw std::invalid_argument(
            "coherent-cuda requires harmonics in [2,64], a non-negative SNR "
            "threshold and frequency_chunk_size in [1,65536]");
      }
      continue;
    }
    if (search.bins_min <= 1 || search.bins_max < search.bins_min) {
      throw std::invalid_argument("invalid search bins range");
    }
    if (!std::isfinite(search.width_trial_spacing) ||
        !(search.width_trial_spacing > 1.0)) {
      throw std::invalid_argument(
          "search width_trial_spacing must be finite and > 1");
    }
    if (search.reduction.top_k_per_group != 0 &&
        search.reduction.max_groups_per_series == 0) {
      throw std::invalid_argument(
          "reduction max_groups must be > 0 when top_k is enabled");
    }
    if (!std::isfinite(search.reduction.frequency_tolerance_hz) ||
        search.reduction.frequency_tolerance_hz < 0.0) {
      throw std::invalid_argument(
          "reduction frequency tolerance must be finite and non-negative");
    }
    if (!std::isfinite(search.reduction.phase_tolerance_cycles) ||
        search.reduction.phase_tolerance_cycles < 0.0) {
      throw std::invalid_argument(
          "reduction phase tolerance must be finite and non-negative");
    }
    if (search.motion.jerk && !search.motion.accel) {
      throw std::invalid_argument("jerk search requires accel search");
    }
    if (has_motion(search.motion) && search.backend != Backend::LokiCuda) {
      throw std::invalid_argument(
          "accel and jerk search are currently supported only by loki-cuda");
    }
  }
}

}  // namespace

void validate_config(const Config& config) {
  validate_config_impl(config);
}

std::string_view effective_preprocess(const Config& config) {
  if (config.preprocess != "auto") return config.preprocess;
  if (!config.running_median_seconds && only_native_cuda_ffa(config)) {
    return "presto";
  }
  return "riptide";
}

const std::vector<int>& search_devices(const Config& config, Backend backend) {
  switch (backend) {
    case Backend::NativeCuda: return config.native_cuda_devices;
    case Backend::LokiCuda: return config.loki_cuda_devices;
    case Backend::CoherentCuda: return config.coherent_cuda_devices;
    case Backend::NativeCpu: break;
  }
  throw std::logic_error("CPU search does not have CUDA search devices");
}

void print_usage(const char* program) {
  std::cout << "Usage:\n  " << program
            << " --config FILE [-f FILE_OR_DIR] [--cand PATH] [--check]\n"
            << "  " << program << " --help\n\n"
            << "  --config FILE           Search configuration (YAML version 2)\n"
            << "  -f, --input FILE_OR_DIR Override the YAML input path\n"
            << "  --cand PATH             Override the output prefix or directory\n"
            << "  --check                 Check configuration and file headers without searching\n"
            << "  -h, --help              Show this message\n";
}

Config parse_arguments(int argc, char** argv) {
  if (argc == 2 && (std::string_view(argv[1]) == "--help" ||
                    std::string_view(argv[1]) == "-h")) {
    print_usage(argv[0]);
    std::exit(EXIT_SUCCESS);
  }

  std::optional<std::filesystem::path> config_path;
  std::optional<std::filesystem::path> input;
  std::optional<std::filesystem::path> output;
  bool check = false;
  for (int index = 1; index < argc; ++index) {
    const std::string_view arg(argv[index]);
    const auto set_path = [&](auto& target) {
      if (target) {
        throw std::invalid_argument(std::string(arg) + " specified more than once");
      }
      if (index + 1 >= argc || std::string_view(argv[index + 1]).empty() ||
          std::string_view(argv[index + 1]).starts_with('-')) {
        throw std::invalid_argument(std::string(arg) + " requires a path");
      }
      target = argv[++index];
    };

    if (arg == "--config") {
      set_path(config_path);
    } else if (arg == "-f" || arg == "--input") {
      set_path(input);
    } else if (arg == "--cand") {
      set_path(output);
    } else if (arg == "--check") {
      if (std::exchange(check, true)) {
        throw std::invalid_argument("--check specified more than once");
      }
    } else {
      throw std::invalid_argument("unknown argument '" + std::string(arg) +
                                  "'; see --help");
    }
  }
  if (!config_path) {
    throw std::invalid_argument("--config FILE is required");
  }
  Config config = load_yaml_config(*config_path);
  if (input) config.input = std::move(*input);
  if (output) config.candidate_output = std::move(output);
  config.check_only = check;
  validate_config(config);
  return config;
}

const char* backend_name(Backend backend) noexcept {
  switch (backend) {
    case Backend::NativeCpu:
      return "native-cpu";
    case Backend::NativeCuda:
      return "native-cuda";
    case Backend::LokiCuda:
      return "loki-cuda";
    case Backend::CoherentCuda:
      return "coherent-cuda";
  }
  return "unknown";
}

const char* window_mode_name(WindowMode mode) noexcept {
  return mode == WindowMode::Truncate ? "truncate" : "zero-pad";
}

}  // namespace gaffa_search
