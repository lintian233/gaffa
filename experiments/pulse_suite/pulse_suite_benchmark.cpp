#include "pulse_injection.h"
#include "pulse_suite.h"
#include "whitening_pipeline.h"

#include "gaffa/ffa_cuda.h"

#include <yaml-cpp/yaml.h>

#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string_view>

namespace {
namespace fs = std::filesystem;
namespace injection = gaffa_benchmark::injection;
namespace suite = gaffa_benchmark::suite;
using namespace gaffa_benchmark::whitening_experiment;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string hash_bytes(const void* data, std::size_t size) {
  std::uint64_t hash = 14695981039346656037ULL;
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 1099511628211ULL;
  std::ostringstream text;
  text << std::hex << std::setfill('0') << std::setw(16) << hash;
  return text.str();
}

void save_yaml(const fs::path& path, const YAML::Node& node) {
  fs::create_directories(path.parent_path());
  const auto temporary = path.string() + ".tmp";
  YAML::Emitter output;
  output.SetDoublePrecision(17);
  output << node;
  if (!output.good()) throw std::runtime_error("failed to serialize measurement");
  {
    std::ofstream stream(temporary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << output.c_str() << '\n';
  }
  fs::rename(temporary, path);
}

std::vector<float> load_input(const fs::path& path, std::size_t n) {
  if (fs::file_size(path) != n * sizeof(float)) throw std::runtime_error("input byte count mismatch");
  std::vector<float> result(n);
  std::ifstream stream(path, std::ios::binary);
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream.read(reinterpret_cast<char*>(result.data()), result.size() * sizeof(float));
  return result;
}

void save_input(const fs::path& path, std::span<const float> input) {
  fs::create_directories(path.parent_path());
  const auto temporary = path.string() + ".tmp";
  {
    std::ofstream stream(temporary, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.write(reinterpret_cast<const char*>(input.data()), input.size_bytes());
  }
  fs::rename(temporary, path);
}

injection::Pulse pulse(const YAML::Node& source) {
  return {.period = source["period"].as<double>(),
          .duty_fwhm = source["duty_fwhm"].as<double>(),
          .phase = source["phase"].as<double>(),
          .dm_true = source["dm_true"].as<double>(),
          .dm_trial = source["dm_trial"].as<double>(),
          .scatter_seconds = source["scatter_seconds"].as<double>(),
          .second_height = source["second_height"].as<double>(),
          .second_phase = source["second_phase"].as<double>()};
}

class Generator {
 public:
  explicit Generator(injection::Band band = {}) : profile_fft_(8192), band_(band) {}

  std::pair<std::vector<float>, YAML::Node> make(const YAML::Node& c) {
    const auto n = c["nsamples"].as<std::size_t>();
    const auto dt = c["tsamp"].as<double>();
    if (n != size_) {
      fft_ = std::make_unique<Fft>(n);
      size_ = n;
      family_.clear();
    }
    const auto family = c["family_id"].as<std::string>();
    if (family != family_) {
      white_ = noise(n, c["white_seed"].as<std::uint32_t>());
      signal_.assign(n, 0);
      source_stats_ = YAML::Node(YAML::NodeType::Sequence);
      for (const auto& source : c["sources"]) {
        auto waveform = render(source, dt, n);
        const auto norm = suite::center_template(waveform, source["snr"].as<double>());
        for (std::size_t i = 0; i < n; ++i) signal_[i] += waveform[i] * norm.amplitude;
        YAML::Node stats;
        stats["source_index"] = source["source_index"].as<int>();
        stats["removed_mean"] = norm.mean;
        stats["template_energy"] = norm.energy;
        stats["amplitude"] = norm.amplitude;
        stats["expected_white_snr"] = norm.amplitude * std::sqrt(norm.energy);
        source_stats_.push_back(stats);
      }
      family_ = family;
    }
    auto input = white_;
    const double knee = c["knee_hz"].as<double>();
    if (knee > 0) {
      auto spectrum = fft_->forward(noise(n, c["red_seed"].as<std::uint32_t>()));
      spectrum[0] = {};
      const double duration = n * dt;
      const double exponent = c["alpha"].as<double>() / 2;
      for (std::size_t i = 1; i < spectrum.size(); ++i) {
        spectrum[i] *= static_cast<float>(std::pow(knee * duration / i, exponent));
      }
      const auto red = fft_->inverse(spectrum);
      for (std::size_t i = 0; i < n; ++i) input[i] += red[i];
    }
    for (std::size_t i = 0; i < n; ++i) input[i] += signal_[i];
    return {std::move(input), YAML::Clone(source_stats_)};
  }

  std::vector<float> render(const YAML::Node& source, double dt, std::size_t n) {
    const auto p = pulse(source);
    const auto harmonics = injection::profile_harmonics(p, band_, dt, 4097);
    std::vector<std::complex<float>> spectrum(harmonics.size());
    for (std::size_t i = 0; i < spectrum.size(); ++i) spectrum[i] = harmonics[i] * 8192.0;
    spectrum.back() = {};
    return injection::render(profile_fft_.inverse(spectrum), p, dt, n);
  }

 private:
  static std::vector<float> noise(std::size_t n, std::uint32_t seed) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal;
    std::vector<float> result(n);
    for (auto& x : result) x = normal(random);
    return result;
  }

  Fft profile_fft_;
  injection::Band band_;
  std::unique_ptr<Fft> fft_;
  std::size_t size_ = 0;
  std::string family_;
  std::vector<float> white_, signal_;
  YAML::Node source_stats_;
};

class Search {
 public:
  Search(const YAML::Node& c, int device)
      : plan_(gaffa::make_riptide_ffa_plan(c["nsamples"].as<std::size_t>(), c["tsamp"].as<double>(),
            {.period_min = c["period_min"].as<double>(), .period_max = c["period_max"].as<double>(),
             .bins_min = c["bins_min"].as<std::size_t>(), .bins_max = c["bins_max"].as<std::size_t>()})),
        program_(plan_, {.device_id = device}, {.series_tile_size = 1,
            .initial_peak_buffer_bytes = 16ULL * 1024 * 1024,
            .max_peak_buffer_bytes = 512ULL * 1024 * 1024}),
        device_(c["nsamples"].as<std::size_t>()) {}

  YAML::Node run(std::span<const float> input, const YAML::Node& c, float floor, std::size_t tail) {
    const auto start = Clock::now();
    check(cudaMemcpy(device_.data(), input.data(), input.size_bytes(), cudaMemcpyHostToDevice));
    std::vector<suite::Peak> raw;
    {
      const auto result = gaffa::search_ffa_raw_batch_cuda(program_,
          {.data = device_.data(), .nseries = 1, .nsamples = input.size(), .device_id = program_.device_id()},
          {.snr_threshold = floor});
      if (!result.complete || !result.warnings.empty()) throw std::runtime_error("incomplete pulse suite search");
      raw.reserve(result.peaks.size());
      for (const auto& item : result.peaks) raw.push_back({item.peak.frequency, item.peak.snr});
    }
    const double search_seconds = seconds(start);
    const auto scoring = Clock::now();
    const auto raw_count = raw.size();
    const double duration = c["duration"].as<double>();
    const auto candidates = suite::group_peaks(std::move(raw), duration);
    YAML::Node output;
    output["raw_peaks"] = raw_count;
    output["grouped_candidates"] = candidates.size();
    output["search_seconds"] = search_seconds;
    output["collection_floor"] = floor;
    YAML::Node targets(YAML::NodeType::Sequence);
    std::vector<double> false_scores;
    std::vector<double> frequencies;
    for (const auto& source : c["sources"]) frequencies.push_back(1 / source["period"].as<double>());
    for (std::size_t index = 0; index < frequencies.size(); ++index) {
      YAML::Node target;
      target["source_index"] = index;
      const double frequency = frequencies[index];
      double fundamental = -INFINITY, harmonic = -INFINITY;
      std::array<double, 2> decoy{-INFINITY, -INFINITY};
      for (const auto& p : candidates) {
        if (suite::matches(p.frequency, frequency, duration)) fundamental = std::max(fundamental, p.snr);
        for (int order = 2; order <= 4; ++order) {
          if (suite::matches(p.frequency, order * frequency, duration) ||
              suite::matches(p.frequency, frequency / order, duration)) harmonic = std::max(harmonic, p.snr);
        }
        for (int side = 0; side < 2; ++side) {
          const double f = frequency + (side ? 5.0 : -5.0) / duration;
          if (suite::matches(p.frequency, f, duration)) decoy[side] = std::max(decoy[side], p.snr);
        }
      }
      if (std::isfinite(fundamental)) target["fundamental_snr"] = fundamental;
      else target["fundamental_snr"] = YAML::Null;
      if (std::isfinite(harmonic)) target["harmonic_snr"] = harmonic;
      else target["harmonic_snr"] = YAML::Null;
      for (int side = 0; side < 2; ++side) {
        const double f = frequency + (side ? 5.0 : -5.0) / duration;
        bool usable = f >= 1 / c["period_max"].as<double>() && f <= 1 / c["period_min"].as<double>();
        for (const double truth : frequencies) {
          usable &= std::abs(f - truth) > 1 / duration;
          for (int order = 2; order <= 4; ++order) {
            usable &= std::abs(f - order * truth) > 1 / duration &&
                      std::abs(f - truth / order) > 1 / duration;
          }
        }
        const std::string label = side ? "decoy_plus_snr" : "decoy_minus_snr";
        if (usable && std::isfinite(decoy[side])) target[label] = decoy[side];
        else target[label] = YAML::Null;
        target[label + "_usable"] = usable;
      }
      targets.push_back(target);
    }
    for (const auto& p : candidates) {
      bool associated = false;
      for (const double f : frequencies) {
        associated |= suite::matches(p.frequency, f, duration);
        for (int order = 2; order <= 4; ++order) {
          associated |= suite::matches(p.frequency, order * f, duration) ||
                        suite::matches(p.frequency, f / order, duration);
        }
      }
      if (!associated) false_scores.push_back(p.snr);
    }
    std::sort(false_scores.begin(), false_scores.end(), std::greater<>());
    output["false_total_above_floor"] = false_scores.size();
    output["false_tail_truncated"] = false_scores.size() > tail;
    if (false_scores.size() > tail) false_scores.resize(tail);
    YAML::Node scores(YAML::NodeType::Sequence);
    for (const double value : false_scores) scores.push_back(value);
    output["false_scores"] = scores;
    output["targets"] = targets;
    output["scoring_seconds"] = seconds(scoring);
    output["complete"] = true;
    return output;
  }

 private:
  gaffa::FfaSearchPlan plan_;
  gaffa::CudaFfaProgram program_;
  gaffa::CudaDeviceBuffer<float> device_;
};

struct Args {
  fs::path directory;
  std::string command;
  int tier = 10;
  int device = 0;
  bool resume = false;
  bool replace = false;
  std::size_t limit = 0;
  std::size_t shard = 0;
  std::size_t shards = 1;
};

std::size_t shard_number(std::string_view text) {
  std::size_t result = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument("invalid shard index or count");
  }
  return result;
}

Args arguments(int argc, char** argv) {
  if (argc < 5) throw std::invalid_argument(
      "usage: gaffa_pulse_suite_benchmark DIRECTORY generate|run TIER DEVICE [--resume] [--limit N] [--shard INDEX COUNT]");
  Args args{argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4])};
  if ((args.command != "generate" && args.command != "run") ||
      (args.tier != 10 && args.tier != 30 && args.tier != 100 && args.tier != 200)) {
    throw std::invalid_argument("invalid command or tier");
  }
  for (int i = 5; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--resume") args.resume = true;
    else if (option == "--replace") args.replace = true;
    else if (option == "--limit" && i + 1 < argc) args.limit = std::stoull(argv[++i]);
    else if (option == "--shard" && i + 2 < argc && args.shards == 1) {
      args.shard = shard_number(argv[++i]);
      args.shards = shard_number(argv[++i]);
      if (args.command != "run" || args.shards < 2 || args.shard >= args.shards) {
        throw std::invalid_argument("--shard requires run and 0 <= INDEX < COUNT, with COUNT >= 2");
      }
    } else {
      throw std::invalid_argument("unknown pulse suite argument");
    }
  }
  if (args.resume && args.replace) throw std::invalid_argument("resume and replace are mutually exclusive");
  return args;
}

void run(const Args& args) {
  if constexpr (std::endian::native != std::endian::little) {
    throw std::runtime_error("suite files require a little-endian host");
  }
  check(cudaSetDevice(args.device));
  const auto path = args.directory / "manifest.json";
  std::ifstream file(path);
  file.exceptions(std::ios::badbit);
  const std::string text((std::istreambuf_iterator<char>(file)), {});
  const auto token = hash_bytes(text.data(), text.size());
  const auto plan = YAML::Load(text);
  if (plan["version"].as<int>() != 1) throw std::runtime_error("unsupported suite schema");
  std::vector<YAML::Node> cases;
  std::map<std::string, YAML::Node> by_id;
  std::map<std::string, std::size_t> family_indices;
  std::uint64_t total_bytes = 0;
  std::uint64_t selected_bytes = 0;
  for (const auto& c : plan["cases"]) {
    const auto id = c["id"].as<std::string>();
    if (id.empty() || id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != std::string::npos ||
        c["input_file"].as<std::string>() != "inputs/" + id + ".f32" ||
        c["bytes"].as<std::uint64_t>() != 4 * c["nsamples"].as<std::uint64_t>()) {
      throw std::runtime_error("invalid observation path or shape");
    }
    if (!by_id.emplace(id, c).second) throw std::runtime_error("duplicate case identity");
    if (c["min_tier"].as<int>() <= args.tier) {
      const auto bytes = c["bytes"].as<std::uint64_t>();
      total_bytes += bytes;
      if (args.shards > 1) {
        const auto family = family_indices.try_emplace(c["family_id"].as<std::string>(), family_indices.size()).first;
        if (family->second % args.shards != args.shard) continue;
      }
      cases.push_back(c);
      selected_bytes += bytes;
    }
  }
  if (total_bytes >= std::uint64_t(args.tier) * 1000000000ULL) throw std::runtime_error("tier byte budget exceeded");
  if (args.shards > 1 && cases.empty()) throw std::runtime_error("shard selects no observations");
  std::cout << "phase=" << args.command << " tier=" << args.tier << " selected_files=" << cases.size()
            << " expected_bytes=" << selected_bytes << " manifest=" << token << std::endl;
  const auto band = plan["band"];
  Generator generator({.low_mhz = band["low_mhz"].as<double>(),
      .high_mhz = band["high_mhz"].as<double>(), .channels = band["channels"].as<std::size_t>(),
      .reference_mhz = band["reference_mhz"].as<double>(),
      .spectral_index = band["spectral_index"].as<double>()});
  std::unique_ptr<Fft> fft;
  std::unique_ptr<Search> search;
  std::string search_key;
  std::size_t completed = 0;
  const auto start = Clock::now();
  for (const auto& c : cases) {
    if (args.limit && completed >= args.limit) break;
    const auto id = c["id"].as<std::string>();
    const auto input_path = args.directory / c["input_file"].as<std::string>();
    const auto generated_path = args.directory / "generated" / (id + ".yaml");
    const auto n = c["nsamples"].as<std::size_t>();
    const auto case_start = Clock::now();
    if (args.command == "generate") {
      if (fs::exists(generated_path) && args.resume && !args.replace) {
        const auto metadata = YAML::LoadFile(generated_path.string());
        const auto data = load_input(input_path, n);
        if (metadata["manifest_token"].as<std::string>() != token ||
            metadata["input_fnv64"].as<std::string>() != hash_bytes(data.data(), data.size() * sizeof(float))) {
          throw std::runtime_error("cannot resume changed input or manifest");
        }
      } else {
        if (fs::exists(input_path) && !args.resume && !args.replace) throw std::runtime_error("input already exists; use --resume");
        std::vector<float> input;
        YAML::Node stats;
        if (c["parent_id"].as<std::string>().empty()) {
          auto result = generator.make(c);
          input = std::move(result.first);
          stats = result.second;
        } else {
          const auto parent = by_id.at(c["parent_id"].as<std::string>());
          const auto fine = load_input(args.directory / parent["input_file"].as<std::string>(),
                                       parent["nsamples"].as<std::size_t>());
          input = suite::integrate(fine, c["integration_factor"].as<std::size_t>());
          const auto parent_stats = YAML::LoadFile((args.directory / "generated" /
              (parent["id"].as<std::string>() + ".yaml")).string())["source_stats"];
          stats = YAML::Clone(parent_stats);
          for (std::size_t i = 0; i < c["sources"].size(); ++i) {
            auto signal = generator.render(c["sources"][i], parent["tsamp"].as<double>(), fine.size());
            suite::center_template(signal, c["sources"][i]["snr"].as<double>());
            const auto coarse = suite::integrate(signal, c["integration_factor"].as<std::size_t>());
            const double energy = injection::energy(coarse);
            stats[i]["template_energy"] = energy;
            stats[i]["expected_white_snr"] = stats[i]["amplitude"].as<double>() * std::sqrt(energy);
          }
        }
        if (input.size() != n) throw std::runtime_error("generated reference shape mismatch");
        YAML::Node metadata;
        metadata["case_id"] = id;
        metadata["manifest_token"] = token;
        metadata["input_fnv64"] = hash_bytes(input.data(), input.size() * sizeof(float));
        metadata["source_stats"] = stats;
        metadata["generation_seconds"] = seconds(case_start);
        save_input(input_path, input);
        save_yaml(generated_path, metadata);
      }
    } else {
      const auto input = load_input(input_path, n);
      const auto input_hash = hash_bytes(input.data(), input.size() * sizeof(float));
      const auto generated = YAML::LoadFile(generated_path.string());
      if (generated["manifest_token"].as<std::string>() != token ||
          generated["input_fnv64"].as<std::string>() != input_hash) throw std::runtime_error("input provenance mismatch");
      std::ostringstream key;
      key << c["bank"].as<std::string>() << ':' << n << ':' << c["bins_min"].as<int>() << ':' << c["bins_max"].as<int>();
      double build_seconds = 0;
      if (key.str() != search_key) {
        const auto build = Clock::now();
        search.reset();
        fft.reset();
        fft = std::make_unique<Fft>(n);
        search = std::make_unique<Search>(c, args.device);
        search_key = key.str();
        build_seconds = seconds(build);
      }
      for (int order = 0; order < 2; ++order) {
        const int method = (order + c["white_seed"].as<std::uint32_t>() % 2) % 2;
        const std::string name = method ? "presto" : "riptide";
        const auto result_path = args.directory / "measurements" / id / (name + ".yaml");
        if (fs::exists(result_path) && !args.replace) {
          const auto old = YAML::LoadFile(result_path.string());
          if (!args.resume || old["manifest_token"].as<std::string>() != token ||
              old["input_fnv64"].as<std::string>() != input_hash || !old["complete"].as<bool>()) {
            throw std::runtime_error("existing measurement is not resumable");
          }
          continue;
        }
        const auto prep = Clock::now();
        const auto prepared = preprocess(input, c["tsamp"].as<double>(), method != 0, *fft);
        const double preprocess_seconds = seconds(prep);
        auto output = search->run(prepared, c, plan["detection_floor"].as<float>(), plan["candidate_tail"].as<std::size_t>());
        output["preprocess_seconds"] = preprocess_seconds;
        output["plan_build_seconds"] = build_seconds;
        output["case_id"] = id;
        output["method"] = name;
        output["manifest_token"] = token;
        output["input_fnv64"] = input_hash;
        output["device_id"] = args.device;
        output["build_stamp"] = std::string(__DATE__) + " " + __TIME__;
        save_yaml(result_path, output);
        std::cout << "case=" << id << " method=" << name << " preprocess_seconds=" << preprocess_seconds
                  << " search_seconds=" << output["search_seconds"].as<double>()
                  << " raw_peaks=" << output["raw_peaks"].as<std::size_t>() << std::endl;
        build_seconds = 0;
      }
    }
    std::cout << "phase=" << args.command << " completed=" << ++completed << '/' << cases.size()
              << " case=" << id << " case_seconds=" << seconds(case_start)
              << " elapsed_seconds=" << seconds(start) << std::endl;
  }
  YAML::Node finished;
  finished["tier"] = args.tier;
  finished["manifest_token"] = token;
  finished["files"] = completed;
  finished["complete"] = completed == cases.size();
  finished["seconds"] = seconds(start);
  auto status = args.command + "-" + std::to_string(args.tier);
  if (args.shards > 1) {
    finished["shard_index"] = args.shard;
    finished["shard_count"] = args.shards;
    status += "-shard-" + std::to_string(args.shard) + "-of-" + std::to_string(args.shards);
  }
  save_yaml(args.directory / (status + ".yaml"), finished);
}

void self_test(int device) {
  check(cudaSetDevice(device));
  constexpr std::size_t count = 131072;
  YAML::Node c;
  c["nsamples"] = count;
  c["tsamp"] = 98.304e-6;
  c["duration"] = count * 98.304e-6;
  c["period_min"] = 0.01;
  c["period_max"] = 0.05;
  c["bins_min"] = 64;
  c["bins_max"] = 72;
  c["family_id"] = "self-test";
  c["white_seed"] = 7821;
  c["red_seed"] = 7822;
  c["knee_hz"] = 1.0;
  c["alpha"] = 2.0;
  YAML::Node source;
  source["source_index"] = 0;
  source["period"] = 0.0234567;
  source["duty_fwhm"] = 0.03;
  source["phase"] = 0.371;
  source["dm_true"] = 0.0;
  source["dm_trial"] = 0.0;
  source["scatter_seconds"] = 0.0;
  source["second_height"] = 0.0;
  source["second_phase"] = 0.5;
  source["snr"] = 20.0;
  c["sources"].push_back(source);
  Generator generator;
  const auto generated = generator.make(c);
  if (std::abs(generated.second[0]["expected_white_snr"].as<double>() - 20) > 1e-6) {
    throw std::runtime_error("self-test sampled-template SNR mismatch");
  }
  Fft fft(count);
  Search search(c, device);
  for (bool presto : {false, true}) {
    const auto prepared = preprocess(generated.first, c["tsamp"].as<double>(), presto, fft);
    const auto result = search.run(prepared, c, 5, 512);
    if (!result["complete"].as<bool>() || !result["targets"][0]["fundamental_snr"].IsScalar() ||
        result["targets"][0]["fundamental_snr"].as<double>() < 8) {
      throw std::runtime_error("self-test did not recover the strong injected source");
    }
  }
  std::cout << "pulse_suite_cuda_self_test=passed device=" << device << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << std::setprecision(10);
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
      if (argc > 3) throw std::invalid_argument("self-test accepts at most one device id");
      self_test(argc == 3 ? std::stoi(argv[2]) : 0);
    } else run(arguments(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
