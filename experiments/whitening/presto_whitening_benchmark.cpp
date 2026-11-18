#include "whitening_pipeline.h"

#include "gaffa/cuda_memory.h"
#include "gaffa/dedispersion_cuda.h"
#include "gaffa/ffa_cuda.h"
#include "gaffa/filterbank.h"
#include "gaffa/filterbank_view.h"
#include "gaffa/preprocessing.h"
#include "gaffa/time_series.h"

#include <cufft.h>
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>

namespace {
namespace whitening = gaffa_benchmark::whitening;
using gaffa_benchmark::whitening_experiment::Fft;
using gaffa_benchmark::whitening_experiment::centered;
using gaffa_benchmark::whitening_experiment::check;
using gaffa_benchmark::whitening_experiment::preprocess;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Args {
  std::filesystem::path file;
  std::filesystem::path output = "reports/presto-whitening";
  double dm = 1032.0;
  double period_min = 0.06;
  double period_max = 1.0;
  std::size_t bins = 256;
  std::size_t max_samples = 0;
  std::size_t calibration_samples = 262144;
  int null_trials = 32;
  int iterations = 3;
  double fap = 0.1;
};

Args arguments(int argc, char** argv) {
  if (argc < 2) throw std::invalid_argument(
      "usage: gaffa_presto_whitening_benchmark FILE [--dm 1032 --bins 256 "
      "--period-min 0.06 --period-max 1 --max-samples 0 "
      "--calibration-samples 262144 --null-trials 32 --iterations 3 "
      "--fap 0.1 --output reports/presto-whitening]");
  Args args{.file = argv[1]};
  for (int i = 2; i < argc; i += 2) {
    if (i + 1 == argc) throw std::invalid_argument("missing argument value");
    const std::string key = argv[i], value = argv[i + 1];
    if (key == "--output") { args.output = value; continue; }
    std::size_t end = 0;
    const double number = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(number) || number < 0) {
      throw std::invalid_argument("invalid numeric argument: " + value);
    }
    if (key == "--dm") args.dm = number;
    else if (key == "--period-min") args.period_min = number;
    else if (key == "--period-max") args.period_max = number;
    else if (key == "--fap") args.fap = number;
    else {
      if (std::floor(number) != number || number > 1000000000) {
        throw std::invalid_argument("invalid count: " + value);
      }
      if (key == "--bins") args.bins = number;
      else if (key == "--max-samples") args.max_samples = number;
      else if (key == "--calibration-samples") args.calibration_samples = number;
      else if (key == "--null-trials") args.null_trials = number;
      else if (key == "--iterations") args.iterations = number;
      else throw std::invalid_argument("unknown option: " + key);
    }
  }
  if (args.bins < 2 || args.bins > 4096 || args.period_min <= 0 ||
      args.period_max <= args.period_min || args.calibration_samples < 1024 ||
      args.null_trials < 10 || args.null_trials > 1000 || args.iterations < 1 ||
      args.iterations > 100 || !(args.fap > 0 && args.fap < 0.5) ||
      args.fap * (args.null_trials + 1) < 1.0 || args.output.empty()) {
    throw std::invalid_argument("invalid whitening experiment arguments");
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

void validate_pipeline() {
  std::mt19937 generator(41);
  std::normal_distribution<float> gaussian;
  for (const std::size_t n : {512, 513, 1024, 1025}) {
    Fft fft(n);
    std::vector<float> input(n);
    for (auto& value : input) value = gaussian(generator);
    const auto original = input;
    const auto roundtrip = fft.inverse(fft.forward(input));
    for (std::size_t i = 0; i < n; ++i) {
      if (std::abs(roundtrip[i] - input[i]) > 2e-5) {
        throw std::runtime_error("FFT roundtrip check failed");
      }
    }
    const auto prepared = preprocess(input, 0.01, true, fft);
    const auto stats = gaffa::time_series_stats_cpu(prepared);
    if (std::abs(stats.mean) > 1e-6 || std::abs(stats.variance - 1.0) > 1e-6 ||
        input != original || prepared.size() != n) {
      throw std::runtime_error("whitening shape/normalisation check failed");
    }
    auto shifted = input;
    for (auto& value : shifted) value = value * 8 + 32;
    const auto invariant = preprocess(shifted, 0.01, true, fft);
    for (std::size_t i = 0; i < n; ++i) {
      if (std::abs(invariant[i] - prepared[i]) > 2e-5) {
        throw std::runtime_error("whitening offset/gain invariance check failed");
      }
    }
    if (n % 2 == 0) {
      const auto spectrum = fft.forward(prepared);
      if (std::abs(spectrum.back()) > 1e-3) {
        throw std::runtime_error("PRESTO Nyquist convention check failed");
      }
    }
    std::fill(input.begin(), input.end(), 1.0F);
    bool rejected = false;
    try { (void)preprocess(input, 0.01, true, fft); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("constant series was not rejected");
  }
  std::cout << "pipeline_checks=passed (odd/even FFT, scale, DC/Nyquist, constants)" << std::endl;
}

double quantile(std::vector<double> values, double probability) {
  std::sort(values.begin(), values.end());
  return values.at(static_cast<std::size_t>(std::ceil(probability * values.size())) - 1);
}

class Search {
 public:
  Search(std::size_t n, double tsamp, const Args& args)
      : plan(gaffa::make_riptide_ffa_plan(n, tsamp,
            {.period_min = args.period_min, .period_max = args.period_max,
             .bins_min = args.bins, .bins_max = args.bins})),
        program(plan, {}, {.series_tile_size = 1,
            .initial_peak_buffer_bytes = 16ULL * 1024 * 1024,
            .max_peak_buffer_bytes = 512ULL * 1024 * 1024}), device(n) {}
  gaffa::FfaBatchSearchResult run(std::span<const float> data, float threshold) {
    check(cudaMemcpy(device.data(), data.data(), data.size_bytes(), cudaMemcpyHostToDevice));
    auto result = gaffa::search_ffa_raw_batch_cuda(program,
        {.data = device.data(), .nseries = 1, .nsamples = data.size(), .device_id = 0},
        {.snr_threshold = threshold});
    if (!result.complete || !result.warnings.empty()) {
      throw std::runtime_error("incomplete experiment FFA search");
    }
    return result;
  }
  gaffa::FfaSearchPlan plan;
 private:
  gaffa::CudaFfaProgram program;
  gaffa::CudaDeviceBuffer<float> device;
};

double maximum(const gaffa::FfaBatchSearchResult& result) {
  double snr = 0;
  for (const auto& item : result.peaks) snr = std::max(snr, double(item.peak.snr));
  return snr;
}
double target_snr(const gaffa::FfaBatchSearchResult& result, double frequency, double duration) {
  double snr = 0;
  for (const auto& item : result.peaks) {
    if (std::abs(item.peak.frequency - frequency) <= 0.5 / duration) {
      snr = std::max(snr, double(item.peak.snr));
    }
  }
  return snr;
}

std::vector<float> noise(std::size_t n, double tsamp, bool red,
                          std::uint32_t seed, Fft& fft) {
  std::mt19937 generator(seed);
  std::normal_distribution<float> gaussian;
  std::vector<float> data(n);
  for (auto& value : data) value = gaussian(generator);
  if (!red) return data;
  auto spectrum = fft.forward(data);
  spectrum[0] = {};
  // PSD = 1 + (1 Hz / f)^2, with unit high-frequency white-noise level.
  for (std::size_t k = 1; k < spectrum.size(); ++k) {
    const double frequency = k / (n * tsamp);
    spectrum[k] *= static_cast<float>(std::sqrt(1.0 + 1.0 / (frequency * frequency)));
  }
  return fft.inverse(spectrum);
}

void inject(std::span<float> data, double tsamp, double period,
            double duty, double phase, double white_snr, double sigma) {
  std::vector<double> pulse(data.size());
  double mean = 0;
  for (std::size_t i = 0; i < data.size(); ++i) {
    const double distance = std::remainder(i * tsamp / period - phase, 1.0);
    pulse[i] = std::exp(-4.0 * std::log(2.0) * distance * distance / (duty * duty));
    mean += pulse[i];
  }
  mean /= data.size();
  double norm = 0;
  for (auto& value : pulse) { value -= mean; norm += value * value; }
  const double scale = white_snr * sigma / std::sqrt(norm);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] += scale * pulse[i];
}

void simulations(std::span<const float> real, double tsamp, const Args& args) {
  const auto n = std::min(real.size(), args.calibration_samples);
  Fft fft(n);
  Search search(n, tsamp, args);
  auto nulls = csv(args.output / "nulls.csv", "noise,split,trial,method,max_snr,raw_peaks_above_4");
  auto calibration = csv(args.output / "calibration.csv",
      "noise,method,calibration_trials,holdout_trials,target_fap,threshold,holdout_exceedances,holdout_fap");
  auto injections = csv(args.output / "injections.csv",
      "noise,trial,method,nsamples,period,duty_fwhm,phase,injected_white_snr,baseline_target_snr,target_snr,"
      "threshold,recovered,preprocess_seconds,search_seconds");
  std::array<std::array<double, 2>, 2> thresholds{};
  constexpr std::array<const char*, 2> methods{"riptide", "presto"};
  for (int kind = 0; kind < 2; ++kind) {
    const char* name = kind == 0 ? "white" : "red";
    std::array<std::vector<double>, 2> scores;
    for (int trial = 0; trial < 2 * args.null_trials; ++trial) {
      const auto input = noise(n, tsamp, kind != 0, 1000 + kind * 100000 + trial, fft);
      for (int order = 0; order < 2; ++order) {
        const int method = (trial + order) % 2;
        const auto prepared = preprocess(input, tsamp, method != 0, fft);
        const auto result = search.run(prepared, 4.0F);
        const double score = maximum(result);
        if (score <= 4.0) throw std::runtime_error("null maximum censored at detection floor");
        scores[method].push_back(score);
        nulls << name << ',' << (trial < args.null_trials ? "calibration" : "holdout")
              << ',' << trial << ',' << methods[method] << ',' << score << ',' << result.peaks.size() << '\n';
      }
    }
    for (int method = 0; method < 2; ++method) {
      const auto& values = scores[method];
      thresholds[kind][method] = quantile(
          {values.begin(), values.begin() + args.null_trials}, 1.0 - args.fap);
      const auto exceed = std::count_if(values.begin() + args.null_trials, values.end(),
          [&](double score) { return score > thresholds[kind][method]; });
      calibration << name << ',' << methods[method] << ',' << args.null_trials << ','
                  << args.null_trials << ',' << args.fap << ',' << thresholds[kind][method]
                  << ',' << exceed << ',' << double(exceed) / args.null_trials << '\n';
      std::cout << "null noise=" << name << " method=" << methods[method]
                << " threshold=" << thresholds[kind][method]
                << " holdout_fap=" << double(exceed) / args.null_trials << std::endl;
    }
  }
  // Independent injection noise; real-data injections are diagnostics, NOT
  // an empirical false-alarm calibration (the observation contains signals).
  for (int kind = 0; kind < 3; ++kind) {
    int trial = 0;
    for (const double fraction : {0.17, 0.47, 0.83}) {
      const double period = args.period_min * std::pow(args.period_max / args.period_min, fraction);
      for (const double duty : {0.01, 0.05, 0.15}) for (const double snr : {6.0, 8.0, 12.0}) {
        auto input = kind == 2 ? centered(real.first(n))
            : noise(n, tsamp, kind == 1, 900000 + kind * 10000 + trial, fft);
        double sigma = 1.0;
        if (kind == 2) {
          auto spectrum = fft.forward(input);
          std::vector<float> powers;
          for (std::size_t k = spectrum.size() / 4; k < 3 * spectrum.size() / 4; ++k) {
            powers.push_back(std::norm(spectrum[k]));
          }
          sigma = std::sqrt(whitening::median(powers) / (std::log(2.0) * n));
        }
        std::array<double, 2> before{};
        for (int method = 0; method < 2; ++method) {
          before[method] = target_snr(search.run(preprocess(input, tsamp, method != 0, fft), 4),
                                       1.0 / period, n * tsamp);
        }
        const double phase = std::fmod(0.137 + trial * 0.61803398875, 1.0);
        inject(input, tsamp, period, duty, phase, snr, sigma);
        for (int order = 0; order < 2; ++order) {
          const int method = (trial + order) % 2;
          auto start = Clock::now();
          const auto prepared = preprocess(input, tsamp, method != 0, fft);
          const double prep_seconds = seconds(start);
          start = Clock::now();
          const auto result = search.run(prepared, 4);
          const double search_seconds = seconds(start);
          const double score = target_snr(result, 1.0 / period, n * tsamp);
          const double threshold = kind < 2 ? thresholds[kind][method]
              : std::numeric_limits<double>::quiet_NaN();
          injections << (kind == 0 ? "white" : kind == 1 ? "red" : "real") << ','
                     << trial << ',' << methods[method] << ',' << n << ',' << period << ','
                     << duty << ',' << phase << ',' << snr << ',' << before[method] << ','
                     << score << ',' << threshold << ',';
          if (kind < 2) injections << (score > threshold);
          injections << ',' << prep_seconds << ',' << search_seconds << '\n';
        }
        ++trial;
      }
    }
    std::cout << "injections noise=" << (kind == 0 ? "white" : kind == 1 ? "red" : "real")
              << " cases=" << trial << std::endl;
  }
}

void run(const Args& args) {
  std::filesystem::create_directories(args.output);
  const auto read_start = Clock::now();
  const auto filterbank = gaffa::read_filterbank(args.file);
  const auto& header = filterbank.header;
  std::cout << "read_seconds=" << seconds(read_start) << std::endl;
  auto source = std::visit([&](const auto& samples) {
    using T = typename std::decay_t<decltype(samples)>::value_type;
    const auto result = gaffa::dedisperse_multi_dm_cuda(
        gaffa::sample_view<T>(filterbank), header.frequency_table,
        {.dm_low = args.dm, .dm_step = 0.5, .ndm = 1,
         .ref_frequency_mhz = header.frequency_table.back(), .tsamp = header.tsamp,
         .chan_begin = 0, .chan_end = static_cast<std::size_t>(header.nchans)});
    const auto n = args.max_samples ? std::min(args.max_samples, result.shape.nsamples)
                                    : result.shape.nsamples;
    const auto row = result.view().dm_series(0).first(n);
    return std::vector<float>(row.begin(), row.end());
  }, filterbank.samples);
  auto metadata = csv(args.output / "metadata.csv", "key,value");
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, 0));
  metadata << "file," << std::quoted(args.file.string(), '"', '"') << "\ndm," << args.dm
           << "\nnsamples," << source.size() << "\ntsamp," << header.tsamp
           << "\nduration_seconds," << source.size() * header.tsamp
           << "\ncuda_device," << properties.name
           << "\nnull_trials_per_split," << args.null_trials << "\ntarget_fap," << args.fap
           << "\niterations," << args.iterations
           << "\nperiod_min," << args.period_min << "\nperiod_max," << args.period_max
           << "\nbins," << args.bins << "\ncalibration_samples,"
           << std::min(source.size(), args.calibration_samples)
           << "\npresto_commit,280e822d1ef8186eff04ef692ba385374435493e\n"
              "fft_engine,cuFFT host roundtrip\nwhitening_engine,CPU experimental extraction\n"
              "real_detection_threshold,7.5\nnull_detection_floor,4\n"
              "real_injection_fap,not calibrated\n"
              "target_snr_zero,censored below detection floor\n"
              "injection_match_tolerance_hz,0.5 / duration\n"
              "null_red_psd,1 + (1 Hz / f)^2\n"
              "running_median_seconds,5\npresto_start_width,6\n"
              "presto_end_width,100\npresto_end_frequency,6\n";
  {
    Fft fft(source.size());
    Search search(source.size(), header.tsamp, args);
    metadata << "tasks," << search.plan.tasks.size() << '\n';
    auto timings = csv(args.output / "real.csv",
        "iteration,method,nsamples,preprocess_seconds,search_seconds,peaks_above_7_5,max_snr");
    auto peaks = csv(args.output / "peaks.csv", "method,rank,period,frequency,snr,width,bins");
    // Warm both paths and the shared immutable FFA program before timing.
    for (int method = 0; method < 2; ++method) {
      (void)search.run(preprocess(source, header.tsamp, method != 0, fft), 7.5F);
    }
    for (int iteration = 0; iteration < args.iterations; ++iteration) {
      for (int order = 0; order < 2; ++order) {
        const int method = (iteration + order) % 2;
        const char* name = method ? "presto" : "riptide";
        auto start = Clock::now();
        auto prepared = preprocess(source, header.tsamp, method != 0, fft);
        const double prep_seconds = seconds(start);
        start = Clock::now();
        auto result = search.run(prepared, 7.5F);
        const double search_seconds = seconds(start);
        timings << iteration << ',' << name << ',' << source.size() << ',' << prep_seconds
                << ',' << search_seconds << ',' << result.peaks.size() << ',' << maximum(result) << '\n';
        std::cout << "real method=" << name << " preprocess_seconds=" << prep_seconds
                  << " search_seconds=" << search_seconds << " peaks=" << result.peaks.size()
                  << " max_snr=" << maximum(result) << std::endl;
        if (iteration == 0) {
          std::sort(result.peaks.begin(), result.peaks.end(), [](const auto& a, const auto& b) {
            return gaffa::is_better_ffa_peak(a.peak, b.peak);
          });
          for (std::size_t i = 0; i < std::min<std::size_t>(100, result.peaks.size()); ++i) {
            const auto& peak = result.peaks[i].peak;
            peaks << name << ',' << i + 1 << ',' << peak.period << ',' << peak.frequency << ','
                  << peak.snr << ',' << peak.width << ',' << peak.bins << '\n';
          }
        }
      }
    }
  }
  simulations(source, header.tsamp, args);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << std::setprecision(10);
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
      validate_pipeline();
      return 0;
    }
    run(arguments(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
