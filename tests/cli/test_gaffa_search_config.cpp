#include "config.h"

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

gaffa_search::Config parse(std::vector<std::string> arguments) {
  std::vector<char*> argv;
  argv.reserve(arguments.size());
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  return gaffa_search::parse_arguments(static_cast<int>(argv.size()),
                                       argv.data());
}

class TemporaryYaml {
 public:
  explicit TemporaryYaml(std::string contents) {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("gaffa-search-config-" + std::to_string(stamp) + ".yaml");
    std::ofstream output(path_);
    if (!output.good()) {
      throw std::runtime_error("failed to create temporary YAML file");
    }
    output << contents;
    if (!output.good()) {
      throw std::runtime_error("failed to write temporary YAML file");
    }
  }

  ~TemporaryYaml() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

using gaffa_search::Backend;
using gaffa_search::WindowMode;

const std::string base = R"(
version: 2
input: observation.fil
dm: [{low: 0, step: 0.5, count: 4}, {low: 2, step: 1, count: 2}]
)";

const std::string native = R"(
search:
  native-cuda:
    ranges:
      - {period: [18ms, 1s], bins: [180, 256]}
)";

gaffa_search::Config parse_yaml(const std::string& contents) {
  const TemporaryYaml yaml(contents);
  return parse({"gaffa_search", "--config", yaml.path().string()});
}

void expect_invalid(const std::string& contents, std::string_view message = {}) {
  try {
    (void)parse_yaml(contents);
    FAIL() << "Invalid configuration unexpectedly parsed";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string_view(error.what()).find(message), std::string_view::npos)
        << error.what();
  }
}

}  // namespace

TEST(GaffaSearchConfig, NativeCudaDefaultsAreUnchanged) {
  const auto config = parse_yaml(base + native);
  ASSERT_EQ(config.search_ranges.size(), 1U);
  const auto& range = config.search_ranges.front();
  EXPECT_EQ(range.backend, Backend::NativeCuda);
  EXPECT_DOUBLE_EQ(range.period_min, 0.018);
  EXPECT_DOUBLE_EQ(range.period_max, 1.0);
  EXPECT_EQ(range.bins_min, 180U);
  EXPECT_EQ(range.bins_max, 256U);
  EXPECT_EQ(range.snr_threshold, 7.5F);
  EXPECT_DOUBLE_EQ(range.duty_cycle_max, 0.20);
  EXPECT_DOUBLE_EQ(range.width_trial_spacing, 1.5);
  EXPECT_FALSE(range.reduction.enabled());
  EXPECT_EQ(gaffa_search::effective_preprocess(config), "presto");
  EXPECT_EQ(config.native_cuda_devices, (std::vector<int>{0}));
  EXPECT_EQ(config.dedispersion_device, 0);
  EXPECT_EQ(config.dm_tile_size, 16U);
  EXPECT_EQ(config.resources.native_cuda.max_peak_memory_bytes, 1024ULL * 1024 * 1024);
  EXPECT_EQ(config.limits.max_peaks_per_dm, 0U);
  EXPECT_EQ(config.limits.max_total_raw_peaks, 0U);
}

TEST(GaffaSearchConfig, ExplicitMedianKeepsRiptideEvenAtDefaultWidth) {
  const auto config = parse_yaml(base + native +
                                 "preprocess: {running_median_seconds: 5.0}\n");
  EXPECT_EQ(gaffa_search::effective_preprocess(config), "riptide");
  EXPECT_DOUBLE_EQ(config.median_seconds(), 5.0);
  expect_invalid(base + native + "preprocess: {kind: presto, running_median_seconds: 5.0}\n",
                 "running median");
}

TEST(GaffaSearchConfig, MixedFfaUsesRiptideAndLokiDefaultsToTruncate) {
  const auto yaml = base + native + R"(
  loki-cuda:
    ranges:
      - {period: [0.05, 2], bins: [64, 128]}
)";
  const auto config = parse_yaml(yaml);
  ASSERT_EQ(config.search_ranges.size(), 2U);
  EXPECT_EQ(config.search_ranges[1].backend, Backend::LokiCuda);
  EXPECT_EQ(config.search_ranges[1].window_mode, WindowMode::Truncate);
  EXPECT_EQ(gaffa_search::effective_preprocess(config), "riptide");
  expect_invalid(yaml + "preprocess: {kind: presto}\n", "requires only native-cuda");
}

TEST(GaffaSearchConfig, CoherentDoesNotAffectNativePrestoDefault) {
  const auto config = parse_yaml(base + native + R"(
  coherent-cuda:
    ranges:
      - {period: [25ms, 2s]}
execution:
  native-cuda: {max_preprocess_memory: 256MiB}
)");
  ASSERT_EQ(config.search_ranges.size(), 2U);
  EXPECT_EQ(config.search_ranges[1].backend, Backend::CoherentCuda);
  EXPECT_EQ(config.search_ranges[1].harmonics, 16);
  EXPECT_EQ(config.resources.coherent_frequency_chunk_size, 8192U);
  EXPECT_EQ(config.resources.native_cuda.max_preprocess_memory_bytes, 256U * 1024 * 1024);
  EXPECT_EQ(gaffa_search::effective_preprocess(config), "presto");
}

TEST(GaffaSearchConfig, ResolvesGroupedRangesAndExecutionResources) {
  const auto config = parse_yaml(base + R"(
search:
  snr_threshold: 8
  native-cuda:
    duty_cycle_max: 0.40
    width_trial_spacing: 1.25
    reduction: {top_k: 10, max_groups: 200, frequency_tolerance_hz: 0.02}
    ranges:
      - {period: [20ms, 0.1], bins: [64, 128]}
      - {period: [100ms, 2s], bins: [128, 256], duty_cycle_max: 0.25, reduction: {top_k: 0}}
  loki-cuda:
    window: zero-pad
    reduction: {top_k: 3, max_groups: 64, phase_tolerance_cycles: 0.05}
    ranges:
      - {period: [100ms, 2s], bins: [128, 256], accel: [-5, 5], jerk: [-0.2, 0.2]}
  coherent-cuda:
    snr_threshold: 10
    ranges:
      - {period: [100ms, 2s], harmonics: 32}
execution:
  dm_tile_size: 8
  devices: [2, 1]
  dedispersion: {subband_channels: 16, ndm_per_nominal: 4}
  native-cuda: {max_peak_memory: 4GiB}
  loki-cuda: {devices: [3]}
  coherent-cuda: {frequency_chunk_size: 1024, max_workspace_memory: 128MiB}
  limits: {max_peaks_per_dm: 32, max_total_raw_peaks: 100}
)");
  ASSERT_EQ(config.dm_ranges.size(), 2U);
  EXPECT_DOUBLE_EQ(config.dm_ranges[1].dm_step, 1.0);
  ASSERT_EQ(config.search_ranges.size(), 4U);
  const auto& ranges = config.search_ranges;
  EXPECT_EQ(ranges[0].snr_threshold, 8.0F);
  EXPECT_DOUBLE_EQ(ranges[0].width_trial_spacing, 1.25);
  EXPECT_DOUBLE_EQ(ranges[0].duty_cycle_max, 0.4);
  EXPECT_DOUBLE_EQ(ranges[0].reduction.frequency_tolerance_hz, 0.02);
  EXPECT_EQ(ranges[0].reduction.top_k_per_group, 10U);
  EXPECT_DOUBLE_EQ(ranges[1].duty_cycle_max, 0.25);
  EXPECT_EQ(ranges[1].reduction.max_groups_per_series, 0U);
  EXPECT_FALSE(ranges[1].reduction.enabled());
  EXPECT_EQ(ranges[2].window_mode, WindowMode::ZeroPad);
  EXPECT_DOUBLE_EQ(ranges[2].reduction.phase_tolerance_cycles, 0.05);
  ASSERT_TRUE(ranges[2].motion.accel);
  ASSERT_TRUE(ranges[2].motion.jerk);
  EXPECT_DOUBLE_EQ(ranges[2].motion.accel->minimum, -5.0);
  EXPECT_DOUBLE_EQ(ranges[2].motion.jerk->maximum, 0.2);
  EXPECT_EQ(ranges[3].harmonics, 32);
  EXPECT_EQ(ranges[3].snr_threshold, 10.0F);
  EXPECT_EQ(config.native_cuda_devices, (std::vector<int>{1, 2}));
  EXPECT_EQ(config.loki_cuda_devices, (std::vector<int>{3}));
  EXPECT_EQ(config.coherent_cuda_devices, (std::vector<int>{1, 2}));
  EXPECT_EQ(config.dedispersion_device, 0);
  EXPECT_EQ(config.subband_channels, 16U);
  EXPECT_EQ(config.ndm_per_nominal, 4U);
  EXPECT_EQ(config.dm_tile_size, 8U);
  EXPECT_EQ(config.resources.native_cuda.max_peak_memory_bytes, 4ULL * 1024 * 1024 * 1024);
  EXPECT_EQ(config.resources.coherent_workspace_bytes, 128U * 1024 * 1024);
  EXPECT_EQ(config.resources.coherent_frequency_chunk_size, 1024U);
  EXPECT_EQ(config.limits.max_peaks_per_dm, 32U);
  EXPECT_EQ(config.limits.max_total_raw_peaks, 100U);
}

TEST(GaffaSearchConfig, ResolvesPathsAndAppliesOnlyPathOverrides) {
  const TemporaryYaml yaml(base + native + R"(
output: {cand: results/example, print_candidates: 17, overwrite: true}
)");
  const auto configured = parse({"gaffa_search", "--config", yaml.path().string()});
  EXPECT_EQ(configured.input, yaml.path().parent_path() / "observation.fil");
  ASSERT_TRUE(configured.candidate_output);
  EXPECT_EQ(*configured.candidate_output, yaml.path().parent_path() / "results/example");
  EXPECT_EQ(configured.print_candidates, 17U);
  EXPECT_TRUE(configured.overwrite_output);
  const auto overridden = parse({"gaffa_search", "-f", "other.fil", "--check",
                                "--config", yaml.path().string(), "--cand", "other"});
  EXPECT_EQ(overridden.input, "other.fil");
  ASSERT_TRUE(overridden.candidate_output);
  EXPECT_EQ(*overridden.candidate_output, "other");
  EXPECT_TRUE(overridden.check_only);

  const TemporaryYaml no_input("version: 2\ndm: [{low: 0, step: 1, count: 1}]\n" + native);
  EXPECT_THROW(parse({"gaffa_search", "--config", no_input.path().string()}),
               std::invalid_argument);
  const auto supplied = parse({"gaffa_search", "--config", no_input.path().string(),
                               "--input", "supplied.fil"});
  EXPECT_EQ(supplied.input, "supplied.fil");
}

TEST(GaffaSearchConfig, RejectsOldSchemaAndFlags) {
  expect_invalid("version: 1\ndm_ranges: []\n", "expected version 2");
  expect_invalid(base + native + "resources: {}\n", "unknown key 'resources'");
  expect_invalid(base + native + "output: {prefix: result}\n", "unknown key 'prefix'");
  expect_invalid(base + native + "candidate: {detection: {snr_threshold: 10}}\n",
                 "unknown key 'detection'");
  const TemporaryYaml yaml(base + native);
  for (const auto* flag : {"--dm-range", "--search", "--native-devices", "--overwrite",
                           "--dump-config"}) {
    EXPECT_THROW(parse({"gaffa_search", "--config", yaml.path().string(), flag}),
                 std::invalid_argument);
  }
  EXPECT_THROW(parse({"gaffa_search", "-f", "only.fil"}), std::invalid_argument);
  EXPECT_THROW(parse({"gaffa_search", "--config", "--check"}), std::invalid_argument);
  EXPECT_THROW(parse({"gaffa_search", "--config", yaml.path().string(), "-f", "a",
                      "--input", "b"}), std::invalid_argument);
}

TEST(GaffaSearchConfig, RejectsInvalidKeysUnitsRangesAndResources) {
  expect_invalid(base + native + "execution: {dm_tile_size: 0}\n", "sizes must be > 0");
  expect_invalid(base + native + "execution: {devices: []}\n", "must not be empty");
  expect_invalid(base + native + "execution: {devices: [-1]}\n", "non-negative");
  expect_invalid(base + native + "execution: {devices: [0], devices: [1]}\n", "duplicate key");
  expect_invalid(base + native + "execution: {native-cuda: {max_peak_memory: 4}}\n",
                 "size suffix");
  expect_invalid(base + native + "output: {cand: ''}\n", "must not be empty");
  expect_invalid(base + native + "candidate: {selection: {max_candidates: -1}}\n",
                 "non-negative");
  for (const auto* fields : {"period: [7us, 2s], bins: [32, 64]",
                             "period: [20ms, 2s, 3s], bins: [32, 64]",
                             "period: [20ms, 2s], bins: [32, 64], window: truncate",
                             "period: [20ms, 2s], bins: [32, 64], harmonics: 16",
                             "period: [20ms, 2s], bins: [32, 64], snr_threshold: 8",
                             "period: [20ms, 2s], bins: [32, 64], reduction: {top_k: 1}"}) {
    expect_invalid(base + "search: {native-cuda: {ranges: [{" + fields + "}]}}\n");
  }
  expect_invalid(base + "search: {loki-cuda: {ranges: [{period: [1s, 2s], bins: [8, 8], jerk: [-1, 1]}]}}\n",
                 "requires accel");
  expect_invalid(base + "search: {coherent-cuda: {ranges: [{period: [1s, 2s], bins: [8, 8]}]}}\n",
                 "not valid");
  expect_invalid(base + "search: {coherent-cuda: {ranges: [{period: [1s, 2s], harmonics: 65}]}}\n",
                 "harmonics");
  expect_invalid("version: 2\ninput: test.fil\ndm: [{low: 0, step: 1, count: 2},"
                 " {low: 1, step: 1, count: 1}]\n" + native, "must not overlap");
}

TEST(GaffaSearchConfig, ParsesCandidateAnalysisIndependentlyOfDetection) {
  const auto config = parse_yaml(base + native + R"(
candidate:
  grouping: {max_phase_distance_cycles: 0.03, merge_widths: false}
  clustering: {max_phase_distance_cycles: 0.2, max_dm_distance: 2.5, merge_widths: false}
  harmonic: {max_harmonic: 12, denominator_max: 4, frequency_tolerance_bins: 0.75,
             use_snr_consistency: true}
  selection: {snr_min: 8, max_candidates: 4}
)");
  EXPECT_DOUBLE_EQ(config.candidate.grouping.max_phase_distance_cycles, 0.03);
  EXPECT_FALSE(config.candidate.grouping.merge_widths);
  EXPECT_DOUBLE_EQ(config.candidate.clustering.max_dm_distance, 2.5);
  EXPECT_FALSE(config.candidate.clustering.cluster_across_widths);
  EXPECT_EQ(config.candidate.harmonic.max_harmonic, 12U);
  EXPECT_EQ(config.candidate.harmonic.frequency_tolerance_bins, 0.75);
  EXPECT_TRUE(config.candidate.harmonic.use_snr_consistency);
  EXPECT_EQ(config.candidate.selection.max_candidates, 4U);
  EXPECT_EQ(config.search_ranges.front().snr_threshold, 7.5F);
}
