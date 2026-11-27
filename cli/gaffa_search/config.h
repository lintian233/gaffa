#pragma once

#include "gaffa/candidate_analysis.h"
#include "gaffa/coherent_plan.h"
#include "gaffa/peak_reduction.h"
#include "gaffa/periodic_peak.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gaffa_search {

enum class Backend {
  NativeCpu,
  NativeCuda,
  LokiCuda,
  CoherentCuda,
};

inline constexpr Backend kSearchBackendOrder[] = {
    Backend::NativeCpu, Backend::NativeCuda, Backend::LokiCuda,
    Backend::CoherentCuda};

enum class DedispersionBackend {
  CpuSubband,
  CudaSubband,
};

enum class WindowMode {
  Truncate,
  ZeroPad,
};

struct DmRangeConfig {
  double dm_low = 0.0;
  double dm_step = 1.0;
  std::size_t ndm = 0;
};

struct MotionRangeConfig {
  // Values use SI units: accel is m/s^2 and jerk is m/s^3. An absent range
  // means that the corresponding Taylor coefficient is not searched.
  std::optional<gaffa::ValueRange> accel;
  std::optional<gaffa::ValueRange> jerk;
};

struct SearchRangeConfig {
  std::size_t id = 0;
  Backend backend = Backend::NativeCpu;
  double period_min = 0.0;
  double period_max = 0.0;
  std::size_t bins_min = 0;
  std::size_t bins_max = 0;
  // Shared Riptide/Loki boxcar-width planning parameters.
  double duty_cycle_max = 0.20;
  double width_trial_spacing = 1.5;
  WindowMode window_mode = WindowMode::Truncate;
  int harmonics = 16;
  float snr_threshold = 7.5F;
  MotionRangeConfig motion{};
  gaffa::PeakReductionOptions reduction{};
};

inline gaffa::CoherentSearchRange coherent_range(const SearchRangeConfig& search) {
  return {.period_min = search.period_min,
          .period_max = search.period_max,
          .harmonics = search.harmonics,
          .duty_cycle_max = search.duty_cycle_max};
}

inline constexpr std::size_t kDefaultNativeCudaMaxPeakMemoryBytes =
    1024ULL * 1024ULL * 1024ULL;

struct NativeCudaResourceConfig {
  // Maximum device memory reserved for compact Native CUDA FFA peaks.
  std::size_t max_peak_memory_bytes =
      kDefaultNativeCudaMaxPeakMemoryBytes;
  // Zero leaves the PRESTO workspace bounded only by free device memory.
  std::size_t max_preprocess_memory_bytes = 0;
};

struct ResourceConfig {
  NativeCudaResourceConfig native_cuda{};
  std::size_t coherent_workspace_bytes = 0;
  std::size_t coherent_frequency_chunk_size = 8192;
};

struct SearchLimits {
  std::size_t max_peaks_per_dm = 0;
  std::size_t max_total_raw_peaks = 0;
};

struct CandidateConfig {
  gaffa::DmPeakGroupingOptions grouping{};
  gaffa::CandidateClusteringOptions clustering{};
  gaffa::HarmonicOptions harmonic{};
  gaffa::CandidateSelectionOptions selection{};
};

struct Config {
  std::filesystem::path input;
  std::vector<DmRangeConfig> dm_ranges;
  std::vector<SearchRangeConfig> search_ranges;

  DedispersionBackend dedispersion_backend =
      DedispersionBackend::CudaSubband;
  int dedispersion_device = 0;
  std::vector<int> native_cuda_devices{0};
  std::vector<int> loki_cuda_devices{0};
  std::vector<int> coherent_cuda_devices{0};

  std::size_t dm_tile_size = 16;
  std::string preprocess = "auto";
  // Preserve whether a Riptide-only parameter was explicitly requested.
  std::optional<double> running_median_seconds;
  std::size_t subband_channels = 32;
  std::size_t ndm_per_nominal = 32;

  ResourceConfig resources{};
  SearchLimits limits{};
  CandidateConfig candidate{};
  std::size_t print_candidates = 64;

  // When set, this is an output prefix for a single input file, or an output
  // directory for directory input. The CLI writes both .cand and .out.
  std::optional<std::filesystem::path> candidate_output;
  bool overwrite_output = false;
  bool check_only = false;

  [[nodiscard]] double median_seconds() const noexcept {
    return running_median_seconds.value_or(5.0);
  }
};

Config parse_arguments(int argc, char** argv);
void print_usage(const char* program);
void validate_config(const Config& config);
std::string_view effective_preprocess(const Config& config);
const std::vector<int>& search_devices(const Config& config, Backend backend);

const char* backend_name(Backend backend) noexcept;
const char* window_mode_name(WindowMode mode) noexcept;

}  // namespace gaffa_search
