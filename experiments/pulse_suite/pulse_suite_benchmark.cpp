#include "detection_probe.h"
#include "presto_cuda.h"
#include "profile_memory.h"
#include "pulse_injection.h"
#include "pulse_suite.h"
#include "random_walk.h"
#include "walk_probe.h"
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
#include <numbers>
#include <random>
#include <set>
#include <sstream>
#include <string_view>

namespace {
namespace fs = std::filesystem;
namespace injection = gaffa_benchmark::injection;
namespace suite = gaffa_benchmark::suite;
namespace walk = gaffa_benchmark::random_walk;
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
  explicit Generator(injection::Band band = {}, bool skip_zero_harmonics = false)
      : profile_fft_(8192), band_(band), skip_zero_harmonics_(skip_zero_harmonics) {}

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
    std::size_t count = 4097;
    if (skip_zero_harmonics_) {
      injection::validate(p, band_, dt);
      // Even after FFT scaling, exp(-140) is far below a float subnormal.
      const double sigma = p.duty_fwhm / std::sqrt(8.0 * std::log(2.0));
      count = static_cast<std::size_t>(std::min(
          4097.0, 1.0 + std::ceil(std::sqrt(280.0) / (2.0 * std::numbers::pi * sigma))));
    }
    const auto harmonics = injection::profile_harmonics(p, band_, dt, count);
    std::vector<std::complex<float>> spectrum(4097);
    for (std::size_t i = 0; i < count; ++i) spectrum[i] = harmonics[i] * 8192.0;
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
  bool skip_zero_harmonics_;
  std::unique_ptr<Fft> fft_;
  std::size_t size_ = 0;
  std::string family_;
  std::vector<float> white_, signal_;
  YAML::Node source_stats_;
};

gaffa::FfaSearchPlan native_plan(const YAML::Node& c) {
  return gaffa::make_riptide_ffa_plan(c["nsamples"].as<std::size_t>(), c["tsamp"].as<double>(),
      {.period_min = c["period_min"].as<double>(), .period_max = c["period_max"].as<double>(),
       .bins_min = c["bins_min"].as<std::size_t>(), .bins_max = c["bins_max"].as<std::size_t>()});
}

YAML::Node score_peaks(std::vector<suite::Peak> raw, const YAML::Node& c,
                       float floor, std::size_t tail, double search_seconds);

class Search {
 public:
  Search(const YAML::Node& c, int device)
      : plan_(native_plan(c)),
        program_(plan_, {.device_id = device}, {.series_tile_size = 1,
            .initial_peak_buffer_bytes = 16ULL * 1024 * 1024,
            .max_peak_buffer_bytes = 512ULL * 1024 * 1024}),
        device_(c["nsamples"].as<std::size_t>()) {}

  YAML::Node run(std::span<const float> input, const YAML::Node& c, float floor, std::size_t tail) {
    const auto start = Clock::now();
    upload(input);
    return run_uploaded(c, floor, tail, start);
  }

  void upload(std::span<const float> input) {
    if (input.size() != device_.size()) throw std::invalid_argument("pulse suite input length mismatch");
    check(cudaMemcpy(device_.data(), input.data(), input.size_bytes(), cudaMemcpyHostToDevice));
  }

  float* device_data() noexcept { return device_.data(); }

  void download(std::span<float> output) const {
    if (output.size() != device_.size()) throw std::invalid_argument("pulse suite output length mismatch");
    check(cudaMemcpy(output.data(), device_.data(), output.size_bytes(), cudaMemcpyDeviceToHost));
  }

  YAML::Node run_uploaded(const YAML::Node& c, float floor, std::size_t tail,
                          Clock::time_point start = Clock::now()) {
    std::vector<suite::Peak> raw;
    {
      const auto result = gaffa::search_ffa_raw_batch_cuda(program_,
          {.data = device_.data(), .nseries = 1, .nsamples = device_.size(), .device_id = program_.device_id()},
          {.snr_threshold = floor});
      if (!result.complete || !result.warnings.empty()) throw std::runtime_error("incomplete pulse suite search");
      raw.reserve(result.peaks.size());
      for (const auto& item : result.peaks) raw.push_back({item.peak.frequency, item.peak.snr});
    }
    return score_peaks(std::move(raw), c, floor, tail, seconds(start));
  }

 private:
  gaffa::FfaSearchPlan plan_;
  gaffa::CudaFfaProgram program_;
  gaffa::CudaDeviceBuffer<float> device_;
};

YAML::Node score_peaks(std::vector<suite::Peak> raw, const YAML::Node& c,
                       float floor, std::size_t tail, double search_seconds) {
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
  fs::path output;
  fs::path probes;
  fs::path prepared_output;
  fs::path coherent_peaks;
  std::string profile_method;
  std::set<std::string> case_ids;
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
      "usage: gaffa_pulse_suite_benchmark DIRECTORY generate|run|oracle|profile|walk-probe|detect-probe|score-coherent TIER DEVICE [--limit N]"
      " [--resume | --replace] [--shard INDEX COUNT] [--output PATH] [--case ID ...]"
      " [--method riptide|presto|presto-gpu|walk-fit|walk-innov] [--probes PATH]"
      " [--export-prepared PATH] [--coherent-peaks PATH]");
  Args args{argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4])};
  const bool profile = args.command == "profile";
  const bool probe = args.command == "walk-probe";
  const bool detect = args.command == "detect-probe";
  const bool coherent = args.command == "score-coherent";
  if ((!profile && !probe && !detect && !coherent && args.command != "generate" &&
       args.command != "run" && args.command != "oracle") ||
      (args.tier != 10 && args.tier != 30 && args.tier != 100 && args.tier != 200)) {
    throw std::invalid_argument("invalid command or tier");
  }
  for (int i = 5; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--resume") args.resume = true;
    else if (option == "--replace") args.replace = true;
    else if (option == "--limit" && i + 1 < argc) args.limit = std::stoull(argv[++i]);
    else if (option == "--output" && i + 1 < argc && (args.command == "oracle" || profile || probe || detect || coherent) &&
             args.output.empty()) args.output = argv[++i];
    else if (option == "--probes" && i + 1 < argc && (probe || detect) && args.probes.empty()) args.probes = argv[++i];
    else if (option == "--export-prepared" && i + 1 < argc && profile &&
             args.prepared_output.empty()) args.prepared_output = argv[++i];
    else if (option == "--coherent-peaks" && i + 1 < argc && coherent &&
             args.coherent_peaks.empty()) args.coherent_peaks = argv[++i];
    else if (option == "--method" && i + 1 < argc && (profile || detect) && args.profile_method.empty()) {
      args.profile_method = argv[++i];
    } else if (option == "--case" && i + 1 < argc && (args.command == "run" || profile || coherent)) {
      if (!args.case_ids.emplace(argv[++i]).second) throw std::invalid_argument("duplicate --case");
    } else if (option == "--shard" && i + 2 < argc && args.shards == 1) {
      args.shard = shard_number(argv[++i]);
      args.shards = shard_number(argv[++i]);
      if (args.shards < 2 || args.shard >= args.shards) {
        throw std::invalid_argument("--shard requires 0 <= INDEX < COUNT, with COUNT >= 2");
      }
    } else {
      throw std::invalid_argument("unknown pulse suite argument");
    }
  }
  if (args.resume && args.replace) throw std::invalid_argument("resume and replace are mutually exclusive");
  if (!args.case_ids.empty() && (args.limit || args.shards != 1)) {
    throw std::invalid_argument("--case cannot be combined with --limit or --shard");
  }
  if (args.command == "oracle" && (args.output.empty() || args.resume || args.replace)) {
    throw std::invalid_argument("oracle requires a new --output file and does not support resume or replace");
  }
  if (profile && (args.output.empty() ||
      (args.profile_method != "riptide" && args.profile_method != "presto" &&
       args.profile_method != "presto-gpu" && args.profile_method != "walk-fit" &&
       args.profile_method != "walk-innov"))) {
    throw std::invalid_argument("profile requires --output DIRECTORY and a valid --method");
  }
  if (probe && (args.output.empty() || args.probes.empty() || args.resume || args.replace || args.limit ||
                args.shards != 1)) {
    throw std::invalid_argument("walk-probe requires --probes and a new --output file");
  }
  if (detect && (args.output.empty() || args.probes.empty() || args.resume || args.replace || args.limit ||
                 args.shards != 1 || (args.profile_method != "presto" && args.profile_method != "walk-innov"))) {
    throw std::invalid_argument("detect-probe needs --probes, --output and --method presto|walk-innov");
  }
  if (!args.prepared_output.empty() && (args.profile_method != "presto-gpu" ||
      args.case_ids.empty() || args.resume || args.replace)) {
    throw std::invalid_argument("--export-prepared requires a fresh presto-gpu profile with explicit cases");
  }
  if (coherent && (args.output.empty() || args.coherent_peaks.empty() ||
      args.case_ids.empty() || args.resume || args.replace)) {
    throw std::invalid_argument("score-coherent requires --output, --coherent-peaks and explicit cases");
  }
  return args;
}

void write_oracle(const Args& args, const std::vector<YAML::Node>& cases,
                  Generator& generator, const std::string& token) {
  std::map<std::string, std::vector<YAML::Node>> families;
  for (const auto& c : cases) {
    if (c["role"].as<std::string>() == "injection-blind" &&
        c["kind"].as<std::string>() == "main") {
      families[c["family_id"].as<std::string>()].push_back(c);
    }
  }
  if (families.empty()) throw std::invalid_argument("oracle requires blind main injection cases");
  const fs::path temporary = args.output.string() + ".tmp";
  if (fs::exists(args.output) || fs::exists(temporary)) {
    throw std::invalid_argument("oracle output or temporary file already exists");
  }
  if (args.output.has_parent_path()) fs::create_directories(args.output.parent_path());
  std::ofstream output(temporary);
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output << std::setprecision(17)
         << "manifest_token,case_id,source_index,white_snr,oracle_snr,template_energy\n";

  struct Variant {
    std::string id;
    double knee;
    double alpha;
  };
  std::size_t fft_size = 0, completed = 0;
  std::unique_ptr<Fft> fft;
  const auto start = Clock::now();
  for (const auto& [family, variants] : families) {
    if (args.limit && completed >= args.limit) break;
    const auto reference = variants.front();
    const auto n = reference["nsamples"].as<std::size_t>();
    const auto dt = reference["tsamp"].as<double>();
    const auto sources = reference["sources"];
    const auto source_contract = YAML::Dump(sources);
    std::vector<Variant> models;
    for (const auto& c : variants) {
      if (n != c["nsamples"].as<std::size_t>() || dt != c["tsamp"].as<double>() ||
          source_contract != YAML::Dump(c["sources"]) || !c["parent_id"].as<std::string>().empty()) {
        throw std::runtime_error("oracle family does not share one original sampled waveform");
      }
      models.push_back({c["id"].as<std::string>(), c["knee_hz"].as<double>(), c["alpha"].as<double>()});
    }
    const bool needs_fft = std::any_of(models.begin(), models.end(), [](const auto& m) { return m.knee != 0; });
    if (needs_fft && n != fft_size) {
      fft.reset();
      fft = std::make_unique<Fft>(n);
      fft_size = n;
    }
    for (const auto& source : sources) {
      auto waveform = generator.render(source, dt, n);
      const auto norm = suite::center_template(waveform, source["snr"].as<double>());
      const double white = std::sqrt(norm.energy) * norm.amplitude;
      const auto spectrum = needs_fft ? fft->forward(waveform) : std::vector<std::complex<float>>{};
      for (const auto& model : models) {
        const double oracle = model.knee == 0.0 ? white
            : norm.amplitude * suite::oracle_snr(spectrum, n, dt, model.knee, model.alpha);
        output << token << ',' << model.id << ',' << source["source_index"].as<int>() << ','
               << white << ',' << oracle << ',' << norm.energy << '\n';
      }
    }
    ++completed;
    if (completed % 8 == 0 || completed == families.size() || completed == args.limit) {
      std::cout << "oracle_families=" << completed << '/' << families.size()
                << " last_family=" << family << " elapsed_seconds=" << seconds(start) << std::endl;
    }
  }
  output.close();
  fs::rename(temporary, args.output);
}

void write_walk_probe(const Args& args, const std::map<std::string, YAML::Node>& cases,
                      Generator& generator, const std::string& token) {
  const auto probes = YAML::LoadFile(args.probes.string());
  if (probes["manifest_token"].as<std::string>() != token || !probes["targets"].IsSequence() ||
      probes["targets"].size() == 0 || fs::exists(args.output)) {
    throw std::invalid_argument("invalid walk probe request or existing output");
  }
  const auto temporary = args.output.string() + ".tmp";
  std::ofstream output(temporary);
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output << "manifest_token,case_id,source_index,period_s,period_class,knee_hz,duration_s,"
            "oracle_snr,trial_frequency,trial_width,trial_bins,trial_phase,numerator,old_noise_sd,"
            "fitted_noise_sd,true_noise_sd,waveform_snr,fundamental_gain\n" << std::setprecision(17);
  std::size_t n = 0;
  std::unique_ptr<Fft> fft;
  std::set<std::pair<std::string, std::size_t>> seen;
  for (const auto& request : probes["targets"]) {
    const auto id = request["case_id"].as<std::string>();
    const auto& c = cases.at(id);
    const auto index = request["source_index"].as<std::size_t>();
    if (c["track"].as<std::string>() != "oracle-red" || c["alpha"].as<double>() != 2 ||
        index >= c["sources"].size() || !seen.emplace(id, index).second) {
      throw std::invalid_argument("walk probe expects unique v4 main-group sources");
    }
    const auto plan = native_plan(c);
    if (plan.observation.nsamples != n) {
      fft.reset();
      n = plan.observation.nsamples;
      fft = std::make_unique<Fft>(n);
    }
    const walk::WalkNoise model{request["white_variance"].as<double>(), request["step_variance"].as<double>()};
    double weighted_input_sd;
    {
      auto samples = load_input(args.directory / c["input_file"].as<std::string>(), n);
      if (hash_bytes(samples.data(), samples.size() * sizeof(float)) != request["input_fnv64"].as<std::string>()) {
        throw std::runtime_error("walk probe observation differs from the archived input");
      }
      walk::apply_walk_precision(samples, model, 8192);
      weighted_input_sd = gaffa::time_series_stats_cpu(samples).stddev;
    }
    const auto source = c["sources"][index];
    const auto label = c["oracle_sources"][index];
    auto signal = generator.render(source, plan.observation.tsamp_seconds, n);
    const auto norm = suite::center_template(signal, source["snr"].as<double>());
    const double reference_energy = label["template_energy"].as<double>();
    if (std::abs(norm.energy / reference_energy - 1) > 2e-6) {
      throw std::runtime_error("walk probe regenerated a different injection waveform");
    }
    for (float& visit : signal) visit *= norm.amplitude;
    const double period = source["period"].as<double>();
    const auto knee = c["knee_hz"].as<double>();
    const auto probe = suite::probe_walk(signal, plan, 1 / period, knee, weighted_input_sd, model, *fft);
    output << token << ',' << id << ',' << index << ',' << period << ',' << source["period_class"].as<int>()
           << ',' << knee << ',' << c["requested_duration"].as<int>() << ',' << label["oracle_snr"].as<double>()
           << ',' << probe.trial_frequency << ',' << probe.trial.width << ',' << probe.trial.task.bins
           << ',' << probe.trial.phase << ',' << probe.fold_response << ',' << probe.white_sd << ','
           << probe.fitted_sd << ',' << probe.true_sd << ',' << probe.waveform_snr << ','
           << probe.fundamental_gain << '\n';
    std::cout << "walk_probe completed=" << seen.size() << '/' << probes["targets"].size() << " case=" << id << std::endl;
  }
  output.close();
  fs::rename(temporary, args.output);
}

void run_detection_probe(const Args& args, const std::map<std::string, YAML::Node>& cases,
                         const YAML::Node& plan, const std::string& token) {
  const auto request = YAML::LoadFile(args.probes.string());
  if (plan["design"].as<std::string>("") != "oracle-stratified-v4" ||
      request["manifest_token"].as<std::string>() != token || !request["cases"].IsSequence() ||
      request["cases"].size() == 0) {
    throw std::invalid_argument("invalid v4 detector probe selection");
  }
  const auto output = args.output / args.profile_method;
  if (fs::exists(output)) throw std::invalid_argument("detector probe output already exists");
  const bool presto = args.profile_method == "presto";
  const auto floor = plan["detection_floor"].as<float>();
  const auto tail = plan["candidate_tail"].as<std::size_t>();
  std::size_t last_size = 0, completed = 0;
  std::unique_ptr<Fft> fft;
  std::unique_ptr<suite::DetectionProbe> probe;
  for (const auto& node : request["cases"]) {
    const auto id = node.as<std::string>();
    const auto& c = cases.at(id);
    if (c["bank"].as<std::string>() != "slow" || fs::exists(output / (id + ".yaml"))) {
      throw std::invalid_argument("expected unique slow-bank probe cases");
    }
    const auto n = c["nsamples"].as<std::size_t>();
    const auto dt = c["tsamp"].as<double>();
    const bool warmup = n != last_size;
    if (warmup) {
      fft.reset();
      probe.reset();
      if (presto) fft = std::make_unique<Fft>(n);
      probe = std::make_unique<suite::DetectionProbe>(native_plan(c), args.device);
      last_size = n;
    }
    auto input = load_input(args.directory / c["input_file"].as<std::string>(), n);
    const auto hash = hash_bytes(input.data(), input.size() * sizeof(float));
    const auto generated = YAML::LoadFile((args.directory / "generated" / (id + ".yaml")).string());
    if (generated["manifest_token"].as<std::string>() != token || generated["input_fnv64"].as<std::string>() != hash) {
      throw std::runtime_error("detector probe input provenance mismatch");
    }
    if (presto) {
      input = preprocess(input, dt, true, *fft);
    } else {
      walk::whiten_walk_inplace(input, walk::fit_walk_noise(input).noise);
      gaffa::normalise_inplace_cpu(input);
    }
    if (warmup) probe->run(input, floor);
    auto results = probe->run(input, floor);
    auto window = YAML::Clone(c);
    window["period_min"] = 5.0;
    window["period_max"] = 20.0;
    YAML::Node record;
    record["input_fnv64"] = hash;
    record["manifest_token"] = token;
    record["case_id"] = id;
    for (std::size_t i = 0; i < results.size(); ++i) {
      auto scored = score_peaks(std::move(results[i].peaks), window, floor, tail, 0);
      scored.remove("search_seconds");
      scored["detector_ms"] = results[i].kernel_ms;
      record[std::string(suite::detection_banks[i])] = scored;
    }
    save_yaml(output / (id + ".yaml"), record);
    std::cout << args.profile_method << " detect_probe=" << ++completed << '/' << request["cases"].size()
              << " last=" << id << std::endl;
  }
}

void profile(const Args& args, const std::vector<YAML::Node>& cases,
             const YAML::Node& plan, const std::string& token) {
  if (plan["design"].as<std::string>("") != "oracle-stratified-v4" ||
      fs::weakly_canonical(args.directory) == fs::weakly_canonical(args.output)) {
    throw std::invalid_argument("profile requires the v4 suite and a separate output directory");
  }
  if (!args.prepared_output.empty()) {
    const auto relative = fs::weakly_canonical(args.prepared_output)
        .lexically_relative(fs::weakly_canonical(args.directory));
    if (relative.empty() || *relative.begin() != "..") {
      throw std::invalid_argument("prepared output must be outside the input suite");
    }
  }
  constexpr std::size_t block_samples = 8192;
  const bool presto = args.profile_method == "presto";
  const bool presto_gpu = args.profile_method == "presto-gpu";
  const bool innovations = args.profile_method == "walk-innov";
  const bool walk_fit = args.profile_method == "walk-fit" || innovations;
  suite::DeviceMemoryPeak device_memory(args.device);
  std::unique_ptr<Fft> fft;
  std::unique_ptr<PrestoCuda> fft_gpu;
  std::unique_ptr<Search> search;
  std::pair<std::string, std::size_t> search_key;
  std::size_t fft_device_bytes = 0;
  std::size_t completed = 0;
  const auto start = Clock::now();
  for (const auto& c : cases) {
    if (args.limit && completed >= args.limit) break;
    const auto id = c["id"].as<std::string>();
    const auto n = c["nsamples"].as<std::size_t>();
    const auto dt = c["tsamp"].as<double>();
    const auto result_path = args.output / "measurements" / id / (args.profile_method + ".yaml");
    suite::reset_host_peak();
    device_memory.current(true);
    const auto read_start = Clock::now();
    auto input = load_input(args.directory / c["input_file"].as<std::string>(), n);
    const auto input_hash = hash_bytes(input.data(), input.size() * sizeof(float));
    const auto generated = YAML::LoadFile((args.directory / "generated" / (id + ".yaml")).string());
    if (generated["manifest_token"].as<std::string>() != token ||
        generated["input_fnv64"].as<std::string>() != input_hash) {
      throw std::runtime_error("profile input provenance mismatch");
    }
    const auto read_seconds = seconds(read_start);
    if (fs::exists(result_path) && !args.replace) {
      const auto old = YAML::LoadFile(result_path.string());
      if (!args.resume || !old["complete"].as<bool>() || old["profile_schema"].as<int>() != 1 ||
          old["manifest_token"].as<std::string>() != token || old["input_fnv64"].as<std::string>() != input_hash ||
          old["method"].as<std::string>() != args.profile_method) {
        throw std::runtime_error("existing profile is not resumable");
      }
    } else {
      const auto key = std::pair{c["bank"].as<std::string>(), n};
      double build_seconds = 0;
      if (key != search_key) {
        const auto build_start = Clock::now();
        search.reset();
        fft.reset();
        fft_gpu.reset();
        const auto before_fft = device_memory.current();
        if (presto) fft = std::make_unique<Fft>(n);
        if (presto_gpu) fft_gpu = std::make_unique<PrestoCuda>(n, 1, dt, args.device, nullptr);
        const auto after_fft = device_memory.current();
        fft_device_bytes = (presto || presto_gpu) && after_fft > before_fft ? after_fft - before_fft : 0;
        search = std::make_unique<Search>(c, args.device);
        search_key = key;
        build_seconds = seconds(build_start);
      }
      const auto before = suite::host_memory();
      suite::reset_host_peak();
      const auto prep_start = Clock::now();
      std::vector<float> prepared;
      std::span<const float> series;
      walk::NoiseFit fit;
      std::size_t solve_bytes = 0;
      if (presto_gpu) {
        search->upload(input);
        fft_gpu->enqueue(search->device_data());
        fft_gpu->wait();
      } else if (walk_fit) {
        fit = walk::fit_walk_noise(input);
        if (innovations) {
          walk::whiten_walk_inplace(input, fit.noise);
        } else {
          solve_bytes = walk::apply_walk_precision(input, fit.noise, block_samples);
        }
        gaffa::normalise_inplace_cpu(input);
        series = input;
      } else {
        prepared = presto ? preprocess(input, dt, true, *fft)
                          : gaffa::preprocess_time_series_cpu(input, gaffa::make_riptide_preprocess_plan(dt));
        series = prepared;
      }
      const auto prep_seconds = seconds(prep_start);
      const auto prep_memory = suite::host_memory();
      const auto floor = plan["detection_floor"].as<float>();
      const auto tail = plan["candidate_tail"].as<std::size_t>();
      auto output = presto_gpu ? search->run_uploaded(c, floor, tail) : search->run(series, c, floor, tail);
      const auto cpu_peak = std::max({before.peak, prep_memory.peak, suite::host_memory().peak});
      const auto gpu_peak = device_memory.peak();
      if (!args.prepared_output.empty()) {
        const auto target = args.prepared_output / (id + ".f32");
        if (fs::exists(target)) throw std::runtime_error("prepared output already exists");
        const auto export_start = Clock::now();
        search->download(input);
        save_input(target, input);
        output["prepared_fnv64"] = "fnv64-" + hash_bytes(input.data(), input.size() * sizeof(float));
        output["export_seconds"] = seconds(export_start);
      }
      output["preprocess_seconds"] = prep_seconds;
      output["read_seconds"] = read_seconds;
      output["plan_build_seconds"] = build_seconds;
      output["prep_rss_before_bytes"] = before.rss;
      output["prep_rss_peak_bytes"] = prep_memory.peak;
      output["peak_rss_bytes"] = cpu_peak;
      output["peak_device_bytes"] = gpu_peak;
      output["fft_device_resident_delta_bytes"] = fft_device_bytes;
      if (walk_fit) {
        output["walk_white_variance"] = fit.noise.white_variance;
        output["walk_step_variance"] = fit.noise.step_variance;
        output["walk_fit_log_error"] = fit.mean_abs_log_error;
        output["walk_fit_workspace_bytes"] = fit.workspace_bytes;
        output["walk_solve_workspace_bytes"] = solve_bytes;
        output["walk_block_samples"] = innovations ? 0 : block_samples;
      }
      output["profile_schema"] = 1;
      output["case_id"] = id;
      output["method"] = args.profile_method;
      output["manifest_token"] = token;
      output["input_fnv64"] = input_hash;
      output["device_id"] = args.device;
      output["build_stamp"] = std::string(__DATE__) + " " + __TIME__;
      save_yaml(result_path, output);
    }
    std::cout << "method=" << args.profile_method << " completed=" << ++completed << '/' << cases.size()
              << " case=" << id << " elapsed_seconds=" << seconds(start) << std::endl;
  }
  if (!args.case_ids.empty()) return;
  YAML::Node status;
  status["manifest_token"] = token;
  status["tier"] = args.tier;
  status["files"] = completed;
  status["complete"] = completed == cases.size();
  status["seconds"] = seconds(start);
  status["shard_index"] = args.shard;
  status["shard_count"] = args.shards;
  status["method"] = args.profile_method;
  save_yaml(args.output / ("profile-" + args.profile_method + "-" + std::to_string(args.shard) +
                          "-of-" + std::to_string(args.shards) + ".yaml"), status);
}

void score_coherent(const Args& args, const std::vector<YAML::Node>& cases,
                    const YAML::Node& plan, const std::string& token) {
  if (plan["design"].as<std::string>("") != "oracle-stratified-v4" ||
      fs::weakly_canonical(args.directory) == fs::weakly_canonical(args.output)) {
    throw std::invalid_argument("score-coherent requires v4 and a separate output directory");
  }
  for (const auto& c : cases) {
    const auto id = c["id"].as<std::string>();
    const auto source = args.coherent_peaks / (id + ".tsv");
    const auto destination = args.output / id / "coherent-fft.yaml";
    if (fs::exists(destination)) throw std::runtime_error("coherent measurement already exists");
    const auto generated = YAML::LoadFile((args.directory / "generated" / (id + ".yaml")).string());
    std::ifstream input(source);
    std::string case_id, manifest, original_hash, prepared_hash;
    double fft_seconds = 0, search_seconds = 0;
    float floor = 0;
    if (!(input >> case_id >> manifest >> original_hash >> prepared_hash >> floor >> fft_seconds >> search_seconds) ||
        case_id != id || manifest != token || generated["manifest_token"].as<std::string>() != token ||
        original_hash != generated["input_fnv64"].as<std::string>() ||
        prepared_hash.size() != 22 || !prepared_hash.starts_with("fnv64-") ||
        prepared_hash.find_first_not_of("0123456789abcdef", 6) != std::string::npos ||
        !std::isfinite(floor) || floor <= 0 || floor > plan["detection_floor"].as<float>() ||
        !std::isfinite(fft_seconds) || fft_seconds <= 0 ||
        !std::isfinite(search_seconds) || search_seconds <= 0) {
      throw std::runtime_error("invalid coherent search record: " + source.string());
    }
    const auto low = 1 / c["period_max"].as<double>();
    const auto high = 1 / c["period_min"].as<double>();
    std::vector<suite::Peak> raw;
    while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
      suite::Peak peak;
      if (!(input >> peak.frequency >> peak.snr) || !std::isfinite(peak.frequency) ||
          peak.frequency < low || peak.frequency > high ||
          !std::isfinite(peak.snr) || peak.snr < floor) {
        throw std::runtime_error("invalid coherent peak: " + source.string());
      }
      raw.push_back(peak);
    }
    if (input.bad()) throw std::runtime_error("failed to read coherent peaks");
    auto result = score_peaks(std::move(raw), c, floor, plan["candidate_tail"].as<std::size_t>(),
                              search_seconds);
    result["fft_seconds"] = fft_seconds;
    result["case_id"] = id;
    result["method"] = "coherent-fft";
    result["manifest_token"] = token;
    result["input_fnv64"] = original_hash;
    result["prepared_fnv64"] = prepared_hash;
    save_yaml(destination, result);
  }
}

void run(const Args& args) {
  if constexpr (std::endian::native != std::endian::little) {
    throw std::runtime_error("suite files require a little-endian host");
  }
  if (args.command != "score-coherent") check(cudaSetDevice(args.device));
  const auto path = args.directory / "manifest.json";
  std::ifstream file(path);
  file.exceptions(std::ios::badbit);
  const std::string text((std::istreambuf_iterator<char>(file)), {});
  const auto token = hash_bytes(text.data(), text.size());
  const auto plan = YAML::Load(text);
  if (plan["version"].as<int>() != 1) throw std::runtime_error("unsupported suite schema");
  const auto design = plan["design"].as<std::string>("");
  const bool oracle_draft = design == "oracle-stratified-v4-draft";
  const bool oracle_design = design == "oracle-stratified-v4";
  if (oracle_draft && args.command != "oracle") {
    throw std::invalid_argument("the oracle draft is not a materializable suite");
  }
  if (!oracle_draft && !oracle_design && args.shards > 1 && args.command != "run") {
    throw std::invalid_argument("only oracle suites support sharded generation or oracle research");
  }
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
      if (!args.case_ids.empty() && !args.case_ids.contains(id)) continue;
      if (args.shards > 1) {
        const auto family_key = (oracle_draft || oracle_design) ? "noise_family_id" : "family_id";
        const auto family =
            family_indices.try_emplace(c[family_key].as<std::string>(), family_indices.size()).first;
        if (family->second % args.shards != args.shard) continue;
      }
      cases.push_back(c);
      selected_bytes += bytes;
    }
  }
  if (!oracle_draft && total_bytes >= std::uint64_t(args.tier) * 1000000000ULL) {
    throw std::runtime_error("tier byte budget exceeded");
  }
  if (args.shards > 1 && cases.empty()) throw std::runtime_error("shard selects no observations");
  if (!args.case_ids.empty() && args.case_ids.size() != cases.size()) {
    throw std::invalid_argument("--case selects an unknown or out-of-tier observation");
  }
  std::cout << "phase=" << args.command << " tier=" << args.tier << " selected_files=" << cases.size()
            << " expected_bytes=" << selected_bytes << " manifest=" << token << std::endl;
  if (args.command == "profile") {
    profile(args, cases, plan, token);
    return;
  }
  if (args.command == "score-coherent") {
    score_coherent(args, cases, plan, token);
    return;
  }
  if (args.command == "detect-probe") {
    run_detection_probe(args, by_id, plan, token);
    return;
  }
  const auto band = plan["band"];
  Generator generator({.low_mhz = band["low_mhz"].as<double>(),
      .high_mhz = band["high_mhz"].as<double>(), .channels = band["channels"].as<std::size_t>(),
      .reference_mhz = band["reference_mhz"].as<double>(),
      .spectral_index = band["spectral_index"].as<double>()}, oracle_draft || oracle_design);
  if (args.command == "oracle") {
    write_oracle(args, cases, generator, token);
    return;
  }
  if (args.command == "walk-probe") {
    write_walk_probe(args, by_id, generator, token);
    return;
  }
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
  if (!args.case_ids.empty()) return;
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
      suite::test_detection_probe();
    } else run(arguments(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
