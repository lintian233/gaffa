#include "pulse_injection.h"
#include "whitening_pipeline.h"

#include "gaffa/ffa_cuda.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>

namespace {
namespace injection = gaffa_benchmark::injection;
using namespace gaffa_benchmark::whitening_experiment;
using Clock = std::chrono::steady_clock;
constexpr double tsamp = 98.304e-6;
constexpr std::size_t bins = 256;
constexpr float detection_floor = 4.0F;
constexpr std::array<const char*, 2> methods{"riptide", "presto"};

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Args {
  std::filesystem::path output;
  std::size_t groups = 50;
  int null_trials = 32;
  int repeats = 1;
  int device = 0;
};

Args arguments(int argc, char** argv) {
  if (argc < 2) throw std::invalid_argument(
      "usage: gaffa_pulse_injection_benchmark OUTPUT [--groups 50 "
      "--null-trials 32 --repeats 1 --device 0]");
  Args args{.output = argv[1]};
  for (int i = 2; i < argc; i += 2) {
    if (i + 1 == argc) throw std::invalid_argument("missing argument value");
    std::size_t end = 0;
    const std::string key = argv[i], value = argv[i + 1];
    const auto count = std::stoul(value, &end);
    if (end != value.size() || value.starts_with('-') || count > 1000) {
      throw std::invalid_argument("invalid injection experiment count");
    }
    if (key == "--groups") args.groups = count;
    else if (key == "--null-trials") args.null_trials = count;
    else if (key == "--repeats") args.repeats = count;
    else if (key == "--device") args.device = count;
    else throw std::invalid_argument("unknown injection argument: " + key);
  }
  if (args.groups < 1 || args.groups > 50 || args.null_trials < 16 ||
      args.repeats < 1 || args.repeats > 32 || args.output.empty()) {
    throw std::invalid_argument("invalid injection experiment options");
  }
  return args;
}

std::ofstream csv(const std::filesystem::path& path, const char* header) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path);
  out << std::setprecision(17) << header << '\n';
  return out;
}

void save(const std::filesystem::path& path, std::span<const float> data) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data.data()), data.size_bytes());
}

// Generate actual observations at nearby FFT-friendly lengths, never pad data.
std::size_t samples(double requested_duration) {
  auto n = static_cast<std::size_t>(std::ceil(requested_duration / tsamp));
  for (;; ++n) {
    auto remaining = n;
    for (const auto factor : {2, 3, 5, 7}) {
      while (remaining % factor == 0) remaining /= factor;
    }
    if (remaining == 1) return n;
  }
}

struct Case {
  std::size_t id;
  double duration;
  injection::Pulse pulse;
  bool red;
};

std::vector<Case> cases() {
  const std::array<double, 6> durations{16, 64, 300, 900, 1800, 3600};
  const std::array<std::vector<double>, 6> periods{{
      {0.06, 0.09, 0.14, 0.22, 0.34, 0.5, 0.68, 0.79},
      {0.08, 0.16, 0.32, 0.64, 1, 1.5, 2.4, 3.1},
      {0.07, 0.12, 0.2, 0.4, 0.8, 1.5, 3, 5, 9, 14},
      {0.09, 0.2, 0.5, 1, 2, 5, 10, 19},
      {0.06, 0.15, 0.4, 0.9, 2, 5, 10, 19.5},
      {0.07, 0.18, 0.45, 1, 2.5, 6, 12, 19.7}}};
  constexpr std::array<double, 10> dms{0, 10, 30, 100, 300, 600, 1000, 1500, 2000, 3000};
  constexpr std::array<double, 6> duties{0.005, 0.01, 0.03, 0.05, 0.1, 0.2};
  constexpr std::array<double, 7> scattering{0, 0.001, 0.01, 0.05, 0.1, 0.3, 1};
  std::vector<Case> result;
  for (std::size_t t = 0; t < durations.size(); ++t) {
    for (const auto period : periods[t]) {
      const auto id = result.size();
      const double dm = dms[(7 * id) % dms.size()];
      const double dm_step = dm < 300 ? 0.5 : dm < 1500 ? 1 : 2.5;
      const double jitter = 1.0 + 0.004 * std::sin(1.73 * (id + 1));
      result.push_back({id, durations[t], {
          .period = period * jitter,
          .duty_fwhm = duties[(5 * id + t) % duties.size()],
          .phase = std::fmod(0.137 + id * 0.6180339887498949, 1.0),
          .dm_true = dm,
          .dm_trial = dm + (id % 3) * 0.25 * dm_step,
          .scatter_seconds = period * jitter * scattering[(3 * id + t) % scattering.size()],
          .second_height = id % 3 == 0 ? 0.0 : id % 3 == 1 ? 0.6 : 0.9,
          .second_phase = id % 3 == 1 ? 0.18 : 0.5,
      }, (id / 2 + t) % 2 != 0});
    }
  }
  return result;
}

std::vector<float> background(std::size_t n, bool red, std::uint32_t seed, Fft& fft) {
  std::mt19937 generator(seed);
  std::normal_distribution<float> gaussian;
  std::vector<float> result(n);
  for (auto& x : result) x = gaussian(generator);
  if (!red) return result;
  auto spectrum = fft.forward(result);
  spectrum[0] = {};
  for (std::size_t h = 1; h < spectrum.size(); ++h) {
    const double frequency = h / (n * tsamp);
    spectrum[h] *= static_cast<float>(std::sqrt(1.0 + 1.0 / (frequency * frequency)));
  }
  return fft.inverse(spectrum);
}

struct Scores {
  double maximum = 0;
  double target = std::numeric_limits<double>::quiet_NaN();
  double harmonic = std::numeric_limits<double>::quiet_NaN();
};

class Search {
 public:
  Search(std::size_t n, int device)
      : plan(gaffa::make_riptide_ffa_plan(n, tsamp,
            {.period_min = 0.05, .period_max = std::min(20.0, n * tsamp / 20),
             .bins_min = bins, .bins_max = bins})),
        program_(plan, {.device_id = device}, {.series_tile_size = 1,
            .initial_peak_buffer_bytes = 16ULL * 1024 * 1024,
            .max_peak_buffer_bytes = 512ULL * 1024 * 1024}), device_(n) {}

  Scores run(std::span<const float> input, double target_period = 0) {
    check(cudaMemcpy(device_.data(), input.data(), input.size_bytes(), cudaMemcpyHostToDevice));
    const auto result = gaffa::search_ffa_raw_batch_cuda(program_,
        {.data = device_.data(), .nseries = 1, .nsamples = input.size(), .device_id = program_.device_id()},
        {.snr_threshold = detection_floor});
    if (!result.complete || !result.warnings.empty()) throw std::runtime_error("incomplete injection search");
    Scores scores;
    for (const auto& item : result.peaks) {
      scores.maximum = std::max(scores.maximum, double(item.peak.snr));
      if (target_period > 0 && std::abs(item.peak.frequency - 1.0 / target_period) <=
                                   0.5 / (input.size() * tsamp)) {
        if (!std::isfinite(scores.target) || item.peak.snr > scores.target) scores.target = item.peak.snr;
      }
      for (int order = 2; target_period > 0 && order <= 4; ++order) {
        if (std::abs(item.peak.frequency - order / target_period) <= 0.5 / (input.size() * tsamp) &&
            (!std::isfinite(scores.harmonic) || item.peak.snr > scores.harmonic)) {
          scores.harmonic = item.peak.snr;
        }
      }
    }
    return scores;
  }
  gaffa::FfaSearchPlan plan;
 private:
  gaffa::CudaFfaProgram program_;
  gaffa::CudaDeviceBuffer<float> device_;
};

using Thresholds = std::array<std::array<double, 2>, 2>;

Thresholds calibrate(std::size_t n, int trials, Fft& fft, Search& search,
                      std::ofstream& nulls, std::ofstream& calibration) {
  Thresholds thresholds{};
  for (int red = 0; red < 2; ++red) {
    std::array<std::vector<double>, 2> maxima;
    for (int trial = 0; trial < 2 * trials; ++trial) {
      const auto seed = static_cast<std::uint32_t>(100000 + red * 10000 + trial);
      const auto input = background(n, red, seed, fft);
      for (int order = 0; order < 2; ++order) {
        const auto method = (trial + order) % 2;
        const auto prepared = preprocess(input, tsamp, method != 0, fft);
        const auto scores = search.run(prepared);
        if (scores.maximum <= detection_floor) throw std::runtime_error("censored null maximum");
        maxima[method].push_back(scores.maximum);
        nulls << n << ',' << (red ? "red" : "white") << ','
              << (trial < trials ? "calibration" : "holdout") << ',' << seed << ','
              << methods[method] << ',' << scores.maximum << '\n';
      }
      if ((trial + 1) % 8 == 0) std::cout << "calibration duration=" << n * tsamp
          << " noise=" << (red ? "red" : "white") << " trial=" << trial + 1
          << '/' << 2 * trials << std::endl;
    }
    for (int method = 0; method < 2; ++method) {
      auto ordered = std::vector<double>(maxima[method].begin(), maxima[method].begin() + trials);
      std::sort(ordered.begin(), ordered.end());
      // Finite-sample order statistic: nominal 10% full-search false alarm.
      const auto rank = static_cast<std::size_t>(std::ceil((trials + 1) * 0.9));
      thresholds[red][method] = ordered.at(rank - 1);
      const auto failures = std::count_if(maxima[method].begin() + trials, maxima[method].end(),
          [&](double value) { return value > thresholds[red][method]; });
      calibration << n << ',' << n * tsamp << ',' << (red ? "red" : "white")
                  << ',' << methods[method] << ',' << trials << ',' << trials << ",0.1,"
                  << thresholds[red][method] << ',' << failures << ',' << double(failures) / trials << '\n';
    }
  }
  calibration.flush();
  nulls.flush();
  return thresholds;
}

std::vector<float> phase_profile(const injection::Pulse& pulse, std::size_t size) {
  const auto harmonics = injection::profile_harmonics(pulse, {}, tsamp, size / 2 + 1);
  std::vector<std::complex<float>> spectrum(harmonics.size());
  for (std::size_t h = 0; h < spectrum.size(); ++h) spectrum[h] = harmonics[h] * double(size);
  spectrum.back() = {};
  Fft fft(size);
  return fft.inverse(spectrum);
}

std::vector<float> add(std::span<const float> noise, std::span<const float> signal, double amplitude) {
  if (noise.size() != signal.size()) throw std::invalid_argument("injection size mismatch");
  std::vector<float> result(noise.size());
  for (std::size_t i = 0; i < result.size(); ++i) result[i] = noise[i] + amplitude * signal[i];
  return result;
}

void self_test() {
  for (const double dm : {0.0, 1000.0, 3000.0}) {
    const injection::Pulse pulse{.period = 0.1234567, .duty_fwhm = 0.005,
        .phase = 0.371, .dm_true = dm, .dm_trial = dm + 0.25,
        .scatter_seconds = dm == 0 ? 0.0 : 0.001};
    const auto coarse = injection::render(phase_profile(pulse, 8192), pulse, tsamp, 32768);
    const auto fine = injection::render(phase_profile(pulse, 16384), pulse, tsamp, coarse.size());
    double error = 0;
    for (std::size_t i = 0; i < coarse.size(); ++i) error += std::pow(coarse[i] - fine[i], 2);
    if (std::sqrt(error / injection::energy(fine)) > 0.005) {
      throw std::runtime_error("pulse profile grid did not converge");
    }
  }
  if (cases().size() != 50) throw std::runtime_error("injection suite must contain 50 cases");
  std::cout << "injection_pipeline_checks=passed" << std::endl;
}

void run(const Args& args) {
  check(cudaSetDevice(args.device));
  if (std::filesystem::exists(args.output) && !std::filesystem::is_empty(args.output)) {
    throw std::invalid_argument("output directory is not empty; use a new run directory");
  }
  std::filesystem::create_directories(args.output / "inputs");
  auto manifest = csv(args.output / "cases.csv",
      "case_id,requested_duration,nsamples,duration,tsamp,period,duty_fwhm,phase,dm_true,dm_trial,"
      "scatter_seconds,second_height,second_phase,noise,seed,nominal_amplitude,signal_energy,"
      "pilot_amplitude_low,pilot_amplitude_high,period_min,period_max,bins,input_file");
  auto metadata = csv(args.output / "metadata.csv", "key,value");
  metadata << "purpose,50-group exploratory sensitivity comparison\n"
      "data_format,native-endian IEEE float32\nnoise_white_sigma,1\n"
      "red_psd,1 + (1 Hz / f)^2\nband_low_mhz,1000\nband_high_mhz,1500\n"
      "channels,512\nspectral_index,-1.6\nscatter_index,4\n"
      "channel_smear,boxcar approximation\ndedispersion,ideal continuous channel-center shifts\n"
      "pulse_grid_samples,16384\nprofile_normalization,unit mean flux before DC removal\n"
      "amplitude,physical modulation multiplier without post-scattering renormalization\n"
      "null_trials_per_split," << args.null_trials << "\nrepeats," << args.repeats << '\n'
      << "groups," << args.groups << "\nnominal_full_search_fap,0.1\n"
      "null_thresholds,independently estimated for each method-duration-noise\n"
      "fold_score,truth-known diagnostic only\nmissing_raw_target,NaN means below detection floor\n"
      "pilot,independent noise; amplitudes bracket both truth-fold estimates\n"
      "source_recovery,fundamental within 0.5 / duration Hz above calibrated threshold\n"
      "harmonic_recovery,orders 2 through 4 within the same blind search range\n"
      "duration_comparison,stratified source cases; not a nested fixed-source growth curve\n"
      "preprocessing,riptide 5s running median versus PRESTO CPU whitening\n"
      "presto_commit,280e822d1ef8186eff04ef692ba385374435493e\n"
      "scope,synthetic white and red backgrounds; no actual DM kernel or candidate validation\n";
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, args.device));
  metadata << "cuda_device," << properties.name << '\n';
  metadata.flush();
  auto nulls = csv(args.output / "nulls.csv", "nsamples,noise,split,seed,method,max_snr");
  auto calibration = csv(args.output / "calibration.csv",
      "nsamples,duration,noise,method,calibration_trials,holdout_trials,nominal_fap,threshold,holdout_exceedances,holdout_fap");
  auto results = csv(args.output / "results.csv",
      "case_id,repeat,seed,level,method,amplitude,ideal_white_snr,threshold,target_snr,"
      "target_reported,recovered,harmonic_snr,recovered_any,truth_fold_snr,preprocess_seconds,search_seconds");
  auto baselines = csv(args.output / "baselines.csv", "case_id,repeat,method,truth_fold_snr");
  const auto suite = cases();
  const auto started = Clock::now();
  std::size_t completed = 0;
  for (const double duration : {16, 64, 300, 900, 1800, 3600}) {
    if (std::none_of(suite.begin(), suite.begin() + args.groups,
          [&](const Case& c) { return c.duration == duration; })) continue;
    const auto n = samples(duration);
    Fft fft(n);
    Search search(n, args.device);
    const auto thresholds = calibrate(n, args.null_trials, fft, search, nulls, calibration);
    for (std::size_t i = 0; i < args.groups; ++i) {
      const auto& c = suite[i];
      if (c.duration != duration) continue;
      const auto profile = phase_profile(c.pulse, 16384);
      const auto signal = injection::render(profile, c.pulse, tsamp, n);
      const double signal_energy = injection::energy(signal);
      if (!(signal_energy > 1e-8)) throw std::runtime_error("source has no resolvable modulation");
      const double probe = 12 / std::sqrt(signal_energy);
      std::array<double, 2> estimates{};
      {
        const auto pilot = background(n, c.red, 300000 + c.id, fft);
        const auto injected = add(pilot, signal, probe);
        for (int method = 0; method < 2; ++method) {
          const auto before = injection::fold_score(preprocess(pilot, tsamp, method != 0, fft),
              c.pulse.period, tsamp, bins, search.plan.width_trials);
          const auto after = injection::fold_score(preprocess(injected, tsamp, method != 0, fft),
              c.pulse.period, tsamp, bins, search.plan.width_trials);
          const double gain = std::max(0.1, after - before);
          estimates[method] = probe * std::clamp(
              (thresholds[c.red][method] - before) / gain, 0.125, 8.0);
        }
      }
      const double low = 0.5 * std::min(estimates[0], estimates[1]);
      const double high = 2.0 * std::max(estimates[0], estimates[1]);
      const double nominal = std::sqrt(estimates[0] * estimates[1]);
      for (int repeat = 0; repeat < args.repeats; ++repeat) {
        const auto seed = static_cast<std::uint32_t>(900000 + c.id * 100 + repeat);
        const auto noise = background(n, c.red, seed, fft);
        if (repeat == 0) {
          const auto filename = "inputs/case_" + std::to_string(c.id) + ".f32";
          save(args.output / filename, add(noise, signal, nominal));
          save(args.output / ("inputs/profile_" + std::to_string(c.id) + ".f32"), profile);
          manifest << c.id << ',' << duration << ',' << n << ',' << n * tsamp << ',' << tsamp
                   << ',' << c.pulse.period << ',' << c.pulse.duty_fwhm << ',' << c.pulse.phase
                   << ',' << c.pulse.dm_true << ',' << c.pulse.dm_trial << ',' << c.pulse.scatter_seconds
                   << ',' << c.pulse.second_height << ',' << c.pulse.second_phase << ','
                   << (c.red ? "red" : "white") << ',' << seed << ',' << nominal << ','
                   << signal_energy << ',' << low << ',' << high << ",0.05,"
                   << std::min(20.0, n * tsamp / 20) << ',' << bins << ',' << filename << '\n';
          manifest.flush();
        }
        for (int method = 0; method < 2; ++method) {
          const auto prepared = preprocess(noise, tsamp, method != 0, fft);
          baselines << c.id << ',' << repeat << ',' << methods[method] << ','
                    << injection::fold_score(prepared, c.pulse.period, tsamp, bins,
                                             search.plan.width_trials) << '\n';
        }
        for (int level = 0; level < 7; ++level) {
          const double amplitude = low * std::pow(high / low, level / 6.0);
          const auto input = add(noise, signal, amplitude);
          for (int order = 0; order < 2; ++order) {
            const auto method = (c.id + repeat + level + order) % 2;
            auto start = Clock::now();
            const auto prepared = preprocess(input, tsamp, method != 0, fft);
            const auto prep_seconds = elapsed(start);
            start = Clock::now();
            const auto score = search.run(prepared, c.pulse.period);
            const auto search_seconds = elapsed(start);
            const auto diagnostic = injection::fold_score(prepared, c.pulse.period, tsamp,
                                                           bins, search.plan.width_trials);
            const bool reported = std::isfinite(score.target);
            results << c.id << ',' << repeat << ',' << seed << ',' << level << ','
                    << methods[method] << ',' << amplitude << ',' << amplitude * std::sqrt(signal_energy)
                    << ',' << thresholds[c.red][method] << ',' << score.target << ',' << reported << ','
                    << (reported && score.target > thresholds[c.red][method]) << ',' << score.harmonic << ','
                    << ((reported && score.target > thresholds[c.red][method]) ||
                        (std::isfinite(score.harmonic) && score.harmonic > thresholds[c.red][method]))
                    << ',' << diagnostic << ','
                    << prep_seconds << ',' << search_seconds << '\n';
          }
        }
      }
      results.flush();
      baselines.flush();
      std::cout << "group=" << ++completed << '/' << args.groups << " id=" << c.id
                << " duration=" << n * tsamp << " period=" << c.pulse.period
                << " dm=" << c.pulse.dm_true << " noise=" << (c.red ? "red" : "white")
                << " elapsed_seconds=" << elapsed(started) << std::endl;
    }
  }
  metadata << "completed_groups," << completed << "\ntotal_seconds," << elapsed(started) << '\n';
  std::cout << "completed_groups=" << completed << " output=" << args.output
            << " total_seconds=" << elapsed(started) << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << std::setprecision(10);
    if (argc == 2 && std::string(argv[1]) == "--self-test") self_test();
    else run(arguments(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
