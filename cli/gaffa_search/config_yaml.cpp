#include "config_yaml.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace gaffa_search {
namespace {

void require_map(const YAML::Node& node, std::string_view path) {
  if (!node || !node.IsMap()) {
    throw std::invalid_argument(std::string(path) + " must be a mapping");
  }
}

void require_sequence(const YAML::Node& node, std::string_view path) {
  if (!node || !node.IsSequence()) {
    throw std::invalid_argument(std::string(path) + " must be a sequence");
  }
}

YAML::Node required_node(const YAML::Node& parent, const char* key,
                         std::string_view path) {
  const YAML::Node node = parent[key];
  if (!node) {
    throw std::invalid_argument(std::string(path) + " is required");
  }
  return node;
}

void reject_unknown_keys(const YAML::Node& node,
                         std::initializer_list<const char*> allowed,
                         std::string_view path) {
  std::unordered_set<std::string> keys;
  for (const auto& entry : node) {
    if (!entry.first.IsScalar()) {
      throw std::invalid_argument(std::string(path) + " contains a non-scalar key");
    }
    const std::string key = entry.first.as<std::string>();
    if (!keys.insert(key).second) {
      throw std::invalid_argument(std::string(path) + " contains duplicate key '" +
                                  key + "'");
    }
    const bool known = std::any_of(
        allowed.begin(), allowed.end(),
        [&key](const char* candidate) { return key == candidate; });
    if (!known) {
      throw std::invalid_argument(std::string(path) + " contains unknown key '" +
                                  key + "'");
    }
  }
}

template <typename T>
T scalar(const YAML::Node& node, std::string_view path) {
  if (!node || !node.IsScalar()) {
    throw std::invalid_argument(std::string(path) + " must be a scalar");
  }
  try {
    return node.as<T>();
  } catch (const YAML::Exception& error) {
    throw std::invalid_argument(std::string(path) + " has invalid value: " +
                                error.what());
  }
}

template <typename T>
T optional_scalar(const YAML::Node& parent, const char* key, T fallback,
                 std::string_view path) {
  const YAML::Node node = parent[key];
  return node ? scalar<T>(node, path) : fallback;
}

template <typename T>
std::optional<T> optional_nullable_scalar(const YAML::Node& parent,
                                          const char* key,
                                          std::string_view path) {
  const YAML::Node node = parent[key];
  if (!node || node.IsNull()) {
    return std::nullopt;
  }
  return scalar<T>(node, path);
}

std::size_t nonnegative_size(const YAML::Node& node, std::string_view path) {
  const long long value = scalar<long long>(node, path);
  if (value < 0) {
    throw std::invalid_argument(std::string(path) +
                                " must be a non-negative integer");
  }
  return static_cast<std::size_t>(value);
}

std::size_t byte_size(const YAML::Node& node, std::string_view path) {
  const std::string text = scalar<std::string>(node, path);
  struct Unit {
    std::string_view suffix;
    std::size_t multiplier;
  };
  constexpr std::array<Unit, 7> units = {{
      {"KiB", 1024ULL},
      {"MiB", 1024ULL * 1024ULL},
      {"GiB", 1024ULL * 1024ULL * 1024ULL},
      {"KB", 1000ULL},
      {"MB", 1000ULL * 1000ULL},
      {"GB", 1000ULL * 1000ULL * 1000ULL},
      {"B", 1ULL},
  }};

  const Unit* selected = nullptr;
  for (const Unit& unit : units) {
    if (text.size() >= unit.suffix.size() &&
        std::string_view(text).ends_with(unit.suffix)) {
      selected = &unit;
      break;
    }
  }
  if (selected == nullptr) {
    throw std::invalid_argument(std::string(path) +
                                " must use a size suffix (B, KB, MB, GB, "
                                "KiB, MiB, or GiB)");
  }

  const std::string_view number(
      text.data(), text.size() - selected->suffix.size());
  if (number.empty() ||
      !std::all_of(number.begin(), number.end(), [](unsigned char value) {
        return std::isdigit(value) != 0;
      })) {
    throw std::invalid_argument(std::string(path) + " has invalid size '" +
                                text + "'");
  }

  unsigned long long value = 0;
  try {
    std::size_t position = 0;
    value = std::stoull(std::string(number), &position);
    if (position != number.size()) {
      throw std::invalid_argument("trailing characters");
    }
  } catch (const std::exception& error) {
    throw std::invalid_argument(std::string(path) + " has invalid size '" +
                                text + "': " + error.what());
  }

  const unsigned long long multiplier = selected->multiplier;
  if (value > std::numeric_limits<std::size_t>::max() / multiplier) {
    throw std::invalid_argument(std::string(path) + " is too large");
  }
  const unsigned long long bytes = value * multiplier;
  if (bytes > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument(std::string(path) + " is too large");
  }
  return static_cast<std::size_t>(bytes);
}

std::filesystem::path resolve_path(const std::filesystem::path& config_path,
                                   std::string_view value) {
  const std::filesystem::path path(value);
  if (path.empty() || path.is_absolute()) {
    return path;
  }
  return config_path.parent_path() / path;
}

DedispersionBackend parse_dedispersion_backend_value(
    std::string_view value, std::string_view path) {
  if (value == "cpu-subband") {
    return DedispersionBackend::CpuSubband;
  }
  if (value == "cuda-subband") {
    return DedispersionBackend::CudaSubband;
  }
  throw std::invalid_argument(std::string(path) +
                              " has unknown dedispersion backend '" +
                              std::string(value) + "'");
}

WindowMode parse_window_value(std::string_view value, std::string_view path) {
  if (value == "truncate") {
    return WindowMode::Truncate;
  }
  if (value == "zero-pad") {
    return WindowMode::ZeroPad;
  }
  throw std::invalid_argument(std::string(path) + " has unknown window '" +
                              std::string(value) + "'");
}

std::vector<int> parse_devices(const YAML::Node& node, std::string_view path) {
  require_sequence(node, path);
  if (node.size() == 0) {
    throw std::invalid_argument(std::string(path) + " must not be empty");
  }
  std::vector<int> devices;
  devices.reserve(node.size());
  for (std::size_t index = 0; index < node.size(); ++index) {
    const std::string item_path =
        std::string(path) + "[" + std::to_string(index) + "]";
    const long long value = scalar<long long>(node[index], item_path);
    if (value < 0 || value > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(item_path + " must be a non-negative int");
    }
    devices.push_back(static_cast<int>(value));
  }
  std::sort(devices.begin(), devices.end());
  devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
  return devices;
}

DmRangeConfig parse_dm_range(const YAML::Node& node, std::size_t index) {
  const std::string path = "dm[" + std::to_string(index) + "]";
  require_map(node, path);
  reject_unknown_keys(node, {"low", "step", "count"}, path);
  return DmRangeConfig{
      .dm_low = scalar<double>(required_node(node, "low", path + ".low"),
                               path + ".low"),
      .dm_step = scalar<double>(required_node(node, "step", path + ".step"),
                                path + ".step"),
      .ndm = nonnegative_size(
          required_node(node, "count", path + ".count"), path + ".count"),
  };
}

double parse_seconds(const YAML::Node& node, std::string_view path) {
  const auto text = scalar<std::string>(node, path);
  std::string_view number = text;
  const bool milliseconds = number.ends_with("ms");
  if (milliseconds) number.remove_suffix(2);
  else if (number.ends_with('s')) number.remove_suffix(1);
  else return scalar<double>(node, path);

  double result = 0.0;
  const auto parsed = std::from_chars(number.data(), number.data() + number.size(),
                                      result);
  if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() ||
      !std::isfinite(result)) {
    throw std::invalid_argument(std::string(path) + " must be a period in s or ms");
  }
  return milliseconds ? result / 1000.0 : result;
}

void require_pair(const YAML::Node& node, std::string_view path) {
  if (!node.IsSequence() || node.size() != 2) {
    throw std::invalid_argument(std::string(path) + " must be [min, max]");
  }
}

gaffa::ValueRange parse_motion_range(const YAML::Node& node, const std::string& path) {
  require_pair(node, path);
  return {scalar<double>(node[0], path + "[0]"),
          scalar<double>(node[1], path + "[1]")};
}

gaffa::PeakReductionOptions parse_reduction(const YAML::Node& node,
                                            const std::string& path, Backend backend) {
  require_map(node, path);
  reject_unknown_keys(node, {"top_k", "max_groups", "frequency_tolerance_hz",
                              "phase_tolerance_cycles"}, path);
  const bool loki = backend == Backend::LokiCuda;
  if ((loki && node["frequency_tolerance_hz"]) ||
      (!loki && node["phase_tolerance_cycles"])) {
    throw std::invalid_argument(path + " has a tolerance for a different backend");
  }
  gaffa::PeakReductionOptions result;
  if (node["top_k"]) result.top_k_per_group = nonnegative_size(node["top_k"], path + ".top_k");
  if (node["max_groups"]) {
    result.max_groups_per_series = nonnegative_size(node["max_groups"], path + ".max_groups");
  }
  result.frequency_tolerance_hz = optional_scalar<double>(
      node, "frequency_tolerance_hz", 0.0, path + ".frequency_tolerance_hz");
  result.phase_tolerance_cycles = optional_scalar<double>(
      node, "phase_tolerance_cycles", 0.0, path + ".phase_tolerance_cycles");
  return result;
}

void apply_search_options(const YAML::Node& node, const std::string& path,
                          SearchRangeConfig& range, bool group) {
  require_map(node, path);
  if (group) {
    reject_unknown_keys(node, {"ranges", "snr_threshold", "duty_cycle_max",
                                "width_trial_spacing", "window", "reduction",
                                "harmonics"}, path);
  } else {
    reject_unknown_keys(node, {"period", "bins", "duty_cycle_max",
                                "width_trial_spacing", "window", "reduction",
                                "accel", "jerk", "harmonics"}, path);
  }
  const bool coherent = range.backend == Backend::CoherentCuda;
  const bool loki = range.backend == Backend::LokiCuda;
  const auto require_backend = [&](const char* key, bool applicable) {
    if (!applicable && node[key]) {
      throw std::invalid_argument(path + "." + key + " is not valid for " +
                                  backend_name(range.backend));
    }
  };
  for (const auto* key : {"width_trial_spacing", "reduction", "bins"}) {
    require_backend(key, !coherent);
  }
  for (const auto* key : {"window", "accel", "jerk"}) {
    require_backend(key, loki);
  }
  require_backend("harmonics", coherent);

  range.duty_cycle_max = optional_scalar<double>(
      node, "duty_cycle_max", range.duty_cycle_max, path + ".duty_cycle_max");
  range.width_trial_spacing = optional_scalar<double>(
      node, "width_trial_spacing", range.width_trial_spacing, path + ".width_trial_spacing");
  if (node["window"]) {
    range.window_mode = parse_window_value(
        scalar<std::string>(node["window"], path + ".window"), path + ".window");
  }
  if (node["reduction"]) range.reduction = parse_reduction(node["reduction"], path + ".reduction", range.backend);
  if (node["harmonics"]) range.harmonics = scalar<int>(node["harmonics"], path + ".harmonics");
  if (group) {
    range.snr_threshold = optional_scalar<float>(
        node, "snr_threshold", range.snr_threshold, path + ".snr_threshold");
    return;
  }

  const auto period = required_node(node, "period", path + ".period");
  require_pair(period, path + ".period");
  range.period_min = parse_seconds(period[0], path + ".period[0]");
  range.period_max = parse_seconds(period[1], path + ".period[1]");
  if (!coherent) {
    const auto bins = required_node(node, "bins", path + ".bins");
    require_pair(bins, path + ".bins");
    range.bins_min = nonnegative_size(bins[0], path + ".bins[0]");
    range.bins_max = nonnegative_size(bins[1], path + ".bins[1]");
  }
  if (node["accel"]) range.motion.accel = parse_motion_range(node["accel"], path + ".accel");
  if (node["jerk"]) range.motion.jerk = parse_motion_range(node["jerk"], path + ".jerk");
}

void parse_search(const YAML::Node& root, Config& config) {
  const YAML::Node search = required_node(root, "search", "search");
  require_map(search, "search");
  reject_unknown_keys(search, {"snr_threshold", "native-cpu", "native-cuda",
                               "loki-cuda", "coherent-cuda"}, "search");
  const float threshold = optional_scalar<float>(search, "snr_threshold", 7.5F, "search.snr_threshold");
  if (!std::isfinite(threshold)) {
    throw std::invalid_argument("search.snr_threshold must be finite");
  }
  for (const auto backend : kSearchBackendOrder) {
    const auto name = backend_name(backend);
    const auto node = search[name];
    if (!node) continue;
    const std::string path = std::string("search.") + name;
    SearchRangeConfig common{.backend = backend, .snr_threshold = threshold};
    apply_search_options(node, path, common, true);
    const auto ranges = required_node(node, "ranges", path + ".ranges");
    require_sequence(ranges, path + ".ranges");
    if (ranges.size() == 0) {
      throw std::invalid_argument(path + ".ranges must not be empty");
    }
    for (std::size_t index = 0; index < ranges.size(); ++index) {
      auto range = common;
      range.id = config.search_ranges.size();
      apply_search_options(ranges[index], path + ".ranges[" + std::to_string(index) + "]",
                           range, false);
      config.search_ranges.push_back(range);
    }
  }
}

void parse_dm_ranges(const YAML::Node& root, Config& config) {
  const auto dm = required_node(root, "dm", "dm");
  require_sequence(dm, "dm");
  config.dm_ranges.reserve(dm.size());
  for (std::size_t index = 0; index < dm.size(); ++index) {
    config.dm_ranges.push_back(parse_dm_range(dm[index], index));
  }
}

void parse_dedispersion(const YAML::Node& node, Config& config) {
  if (!node) return;
  const std::string path = "execution.dedispersion";
  require_map(node, path);
  reject_unknown_keys(node, {"backend", "device", "subband_channels", "ndm_per_nominal"},
                      path);
  if (node["backend"]) {
    config.dedispersion_backend = parse_dedispersion_backend_value(
        scalar<std::string>(node["backend"], path + ".backend"), path + ".backend");
  }
  config.dedispersion_device = optional_scalar<int>(
      node, "device", config.dedispersion_device, path + ".device");
  if (node["subband_channels"]) {
    config.subband_channels = nonnegative_size(node["subband_channels"], path + ".subband_channels");
  }
  if (node["ndm_per_nominal"]) {
    config.ndm_per_nominal = nonnegative_size(node["ndm_per_nominal"], path + ".ndm_per_nominal");
  }
}

void parse_execution(const YAML::Node& node, Config& config) {
  if (!node) return;
  const std::string path = "execution";
  require_map(node, path);
  reject_unknown_keys(node, {"devices", "dm_tile_size", "dedispersion", "native-cuda",
                             "loki-cuda", "coherent-cuda", "limits"}, path);
  if (node["devices"]) {
    const auto devices = parse_devices(node["devices"], path + ".devices");
    config.native_cuda_devices = devices;
    config.loki_cuda_devices = devices;
    config.coherent_cuda_devices = devices;
  }
  if (node["dm_tile_size"]) {
    config.dm_tile_size = nonnegative_size(node["dm_tile_size"], path + ".dm_tile_size");
  }
  parse_dedispersion(node["dedispersion"], config);

  const auto parse_backend_resources = [&](const char* name,
                                           std::vector<int>& devices,
                                           std::initializer_list<const char*> allowed) {
    const auto backend = node[name];
    if (backend) {
      const auto key = path + "." + name;
      require_map(backend, key);
      reject_unknown_keys(backend, allowed, key);
      if (backend["devices"]) devices = parse_devices(backend["devices"], key + ".devices");
    }
    return backend;
  };
  if (const auto native = parse_backend_resources(
          "native-cuda", config.native_cuda_devices,
          {"devices", "max_peak_memory", "max_preprocess_memory"})) {
    if (native["max_peak_memory"]) {
      config.resources.native_cuda.max_peak_memory_bytes =
          byte_size(native["max_peak_memory"], "execution.native-cuda.max_peak_memory");
    }
    if (native["max_preprocess_memory"]) {
      config.resources.native_cuda.max_preprocess_memory_bytes =
          byte_size(native["max_preprocess_memory"], "execution.native-cuda.max_preprocess_memory");
    }
  }
  parse_backend_resources("loki-cuda", config.loki_cuda_devices, {"devices"});
  if (const auto coherent = parse_backend_resources(
          "coherent-cuda", config.coherent_cuda_devices,
          {"devices", "max_workspace_memory", "frequency_chunk_size"})) {
    if (coherent["max_workspace_memory"]) {
      config.resources.coherent_workspace_bytes =
          byte_size(coherent["max_workspace_memory"], "execution.coherent-cuda.max_workspace_memory");
    }
    if (coherent["frequency_chunk_size"]) {
      config.resources.coherent_frequency_chunk_size =
          nonnegative_size(coherent["frequency_chunk_size"], "execution.coherent-cuda.frequency_chunk_size");
    }
  }
  if (const auto limits = node["limits"]) {
    const auto key = path + ".limits";
    require_map(limits, key);
    reject_unknown_keys(limits, {"max_peaks_per_dm", "max_total_raw_peaks"}, key);
    if (limits["max_peaks_per_dm"]) {
      config.limits.max_peaks_per_dm = nonnegative_size(limits["max_peaks_per_dm"], key + ".max_peaks_per_dm");
    }
    if (limits["max_total_raw_peaks"]) {
      config.limits.max_total_raw_peaks = nonnegative_size(limits["max_total_raw_peaks"], key + ".max_total_raw_peaks");
    }
  }
}

void parse_preprocess(const YAML::Node& root, Config& config) {
  const YAML::Node node = root["preprocess"];
  if (!node) {
    return;
  }
  require_map(node, "preprocess");
  reject_unknown_keys(node, {"kind", "running_median_seconds"},
                      "preprocess");
  config.preprocess = optional_scalar<std::string>(
      node, "kind", config.preprocess, "preprocess.kind");
  if (const auto median = node["running_median_seconds"]) {
    config.running_median_seconds =
        scalar<double>(median, "preprocess.running_median_seconds");
  }
}

void parse_candidate(const YAML::Node& root, Config& config) {
  const YAML::Node node = root["candidate"];
  if (!node) {
    return;
  }
  require_map(node, "candidate");
  reject_unknown_keys(node, {"grouping", "clustering", "harmonic", "selection"},
                      "candidate");

  const YAML::Node grouping = node["grouping"];
  if (grouping) {
    require_map(grouping, "candidate.grouping");
    reject_unknown_keys(grouping, {"max_phase_distance_cycles", "merge_widths"},
                        "candidate.grouping");
    config.candidate.grouping.max_phase_distance_cycles = optional_scalar<double>(
        grouping, "max_phase_distance_cycles",
        config.candidate.grouping.max_phase_distance_cycles,
        "candidate.grouping.max_phase_distance_cycles");
    config.candidate.grouping.merge_widths = optional_scalar<bool>(
        grouping, "merge_widths", config.candidate.grouping.merge_widths,
        "candidate.grouping.merge_widths");
  }

  const YAML::Node clustering = node["clustering"];
  if (clustering) {
    require_map(clustering, "candidate.clustering");
    reject_unknown_keys(clustering,
                        {"max_phase_distance_cycles", "max_dm_distance",
                         "merge_widths"},
                        "candidate.clustering");
    config.candidate.clustering.max_phase_distance_cycles = optional_scalar<double>(
        clustering, "max_phase_distance_cycles",
        config.candidate.clustering.max_phase_distance_cycles,
        "candidate.clustering.max_phase_distance_cycles");
    config.candidate.clustering.max_dm_distance = optional_scalar<double>(
        clustering, "max_dm_distance",
        config.candidate.clustering.max_dm_distance,
        "candidate.clustering.max_dm_distance");
    config.candidate.clustering.cluster_across_widths = optional_scalar<bool>(
        clustering, "merge_widths",
        config.candidate.clustering.cluster_across_widths,
        "candidate.clustering.merge_widths");
  }

  const YAML::Node harmonic = node["harmonic"];
  if (harmonic) {
    require_map(harmonic, "candidate.harmonic");
    reject_unknown_keys(harmonic,
                        {"max_harmonic", "denominator_max",
                         "frequency_tolerance_bins", "phase_distance_max",
                         "dm_distance_max", "use_snr_consistency",
                         "snr_distance_max"},
                        "candidate.harmonic");
    config.candidate.harmonic.max_harmonic = harmonic["max_harmonic"]
        ? nonnegative_size(harmonic["max_harmonic"], "candidate.harmonic.max_harmonic")
        : config.candidate.harmonic.max_harmonic;
    config.candidate.harmonic.denominator_max = harmonic["denominator_max"]
        ? nonnegative_size(harmonic["denominator_max"], "candidate.harmonic.denominator_max")
        : config.candidate.harmonic.denominator_max;
    config.candidate.harmonic.frequency_tolerance_bins =
        optional_nullable_scalar<double>(
            harmonic, "frequency_tolerance_bins",
            "candidate.harmonic.frequency_tolerance_bins");
    config.candidate.harmonic.phase_distance_max = optional_scalar<double>(
        harmonic, "phase_distance_max",
        config.candidate.harmonic.phase_distance_max,
        "candidate.harmonic.phase_distance_max");
    config.candidate.harmonic.dm_distance_max = optional_scalar<double>(
        harmonic, "dm_distance_max", config.candidate.harmonic.dm_distance_max,
        "candidate.harmonic.dm_distance_max");
    config.candidate.harmonic.use_snr_consistency = optional_scalar<bool>(
        harmonic, "use_snr_consistency",
        config.candidate.harmonic.use_snr_consistency,
        "candidate.harmonic.use_snr_consistency");
    config.candidate.harmonic.snr_distance_max = optional_scalar<double>(
        harmonic, "snr_distance_max",
        config.candidate.harmonic.snr_distance_max,
        "candidate.harmonic.snr_distance_max");
  }

  const YAML::Node selection = node["selection"];
  if (selection) {
    require_map(selection, "candidate.selection");
    reject_unknown_keys(selection, {"snr_min", "max_candidates"},
                        "candidate.selection");
    config.candidate.selection.snr_min = optional_scalar<float>(
        selection, "snr_min", config.candidate.selection.snr_min,
        "candidate.selection.snr_min");
    config.candidate.selection.max_candidates = selection["max_candidates"]
        ? nonnegative_size(selection["max_candidates"], "candidate.selection.max_candidates")
        : config.candidate.selection.max_candidates;
  }
}

void parse_output(const YAML::Node& root, const std::filesystem::path& path,
                  Config& config) {
  const YAML::Node node = root["output"];
  if (!node) {
    return;
  }
  require_map(node, "output");
  reject_unknown_keys(node, {"cand", "print_candidates", "overwrite"},
                      "output");
  if (node["cand"]) {
    config.candidate_output = resolve_path(
        path, scalar<std::string>(node["cand"], "output.cand"));
  }
  if (node["print_candidates"]) {
    config.print_candidates =
        nonnegative_size(node["print_candidates"], "output.print_candidates");
  }
  config.overwrite_output = optional_scalar<bool>(
      node, "overwrite", config.overwrite_output, "output.overwrite");
}

Config parse_yaml(const YAML::Node& root, const std::filesystem::path& path) {
  require_map(root, "root");
  const int version = scalar<int>(required_node(root, "version", "version"),
                                  "version");
  if (version != 2) {
    throw std::invalid_argument("unsupported YAML config version: " +
                                std::to_string(version) + "; expected version 2");
  }
  reject_unknown_keys(root, {"version", "input", "dm", "search", "execution",
                             "preprocess", "candidate", "output"}, "root");

  Config config;
  if (root["input"]) {
    config.input = resolve_path(path, scalar<std::string>(root["input"], "input"));
  }
  parse_dm_ranges(root, config);
  parse_search(root, config);
  parse_execution(root["execution"], config);
  parse_preprocess(root, config);
  parse_candidate(root, config);
  parse_output(root, path, config);
  return config;
}

}  // namespace

Config load_yaml_config(const std::filesystem::path& path) {
  try {
    return parse_yaml(YAML::LoadFile(path.string()), path);
  } catch (const YAML::Exception& error) {
    throw std::invalid_argument("invalid YAML config '" + path.string() +
                                "': " + error.what());
  }
}

}  // namespace gaffa_search
