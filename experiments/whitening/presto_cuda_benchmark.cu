#include "presto_cuda.h"
#include "gaffa/preprocessing_cuda.h"
#include "whitening_pipeline.h"

#include "../pulse_suite/profile_memory.h"

#include <cuda_profiler_api.h>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>

namespace wexp = gaffa_benchmark::whitening_experiment;
namespace whitening = gaffa_benchmark::whitening;

namespace {

using wexp::check;
using Clock = std::chrono::steady_clock;

struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
};

struct Events {
  wexp::PrestoCuda::Events handles{};
  Events() { for (auto& event : handles) check(cudaEventCreate(&event)); }
  ~Events() { for (auto event : handles) cudaEventDestroy(event); }
  double ms(int start, int end) const {
    float elapsed = 0;
    check(cudaEventElapsedTime(&elapsed, handles[start], handles[end]));
    return elapsed;
  }
};

template<class Operation>
bool rejected(Operation run) {
  try { run(); } catch (const std::invalid_argument&) { return true; }
  return false;
}

void test_production_program(int device, cudaStream_t stream) {
  constexpr double dt = 0.000196608;
  constexpr std::size_t rows = 3;
  std::mt19937 rng(2049);
  std::normal_distribution<float> random;
  double max_diff = 0;
  for (std::size_t n : {32, 33, 511, 512, 4097, 100003}) {
    wexp::Fft fft(n);
    std::vector<float> input(n * rows), actual(input.size());
    for (auto& x : input) x = 8192 + random(rng);
    gaffa::CudaDeviceBuffer<float> data(input.size());
    for (const bool normalise : {false, true}) {
      auto plan = gaffa::make_presto_preprocess_plan(dt);
      if (!normalise) plan.steps.pop_back();
      gaffa::CudaPreprocessProgram program(std::move(plan), {.device_id = device},
          {.series_tile_size = rows, .max_nsamples = n, .stream = stream});
      check(cudaMemcpyAsync(data.data(), input.data(), data.bytes(), cudaMemcpyHostToDevice,
                            stream));
      gaffa::preprocess_time_series_batch_inplace_cuda(program, {data.data(), rows, n, device});
      program.synchronize();
      check(cudaMemcpy(actual.data(), data.data(), data.bytes(), cudaMemcpyDeviceToHost));
      for (std::size_t row = 0; row < rows; ++row) {
        const auto src = std::span(input).subspan(row * n, n);
        auto spectrum = fft.forward(wexp::centered(src));
        whitening::whiten_spectrum(std::span(spectrum).first((n + 1) / 2), n * dt);
        if (n % 2 == 0) spectrum.back() = {};
        auto expected = fft.inverse(spectrum);
        if (normalise) expected = gaffa::normalise_cpu(expected);
        for (std::size_t i = 0; i < n; ++i) {
          const double diff = std::abs(double(actual[row * n + i]) - expected[i]);
          if (!(diff < 3e-5)) throw std::runtime_error("production PRESTO parity failed");
          max_diff = std::max(max_diff, diff);
        }
      }
    }
  }
  std::cout << "production PRESTO: 36 row-path checks, max_abs=" << max_diff << '\n';
}

void self_test(int device) {
  Stream stream;
  test_production_program(device, stream.value);
  std::mt19937 rng(1709);
  std::normal_distribution<float> random;
  double max_spectrum = 0, max_relative_rms = 0, max_time = 0;
  int spectra = 0, time_rows = 0, invalid = 0;
  for (const std::size_t n : {16, 17, 31, 32, 199, 200, 257, 259, 511, 512, 4097, 65536}) {
    const std::size_t m = n / 2 + 1;
    for (const auto options : std::array{whitening::Options{6, 100, 0.001}, whitening::Options{6, 100, 6},
                                        whitening::Options{3, 13, 0.3}}) {
      wexp::PrestoCuda plan(n, 2, 100.0 / n, device, stream.value, options);
      gaffa::CudaDeviceBuffer<cufftComplex> buffer(2 * m);
      std::vector<std::complex<float>> input(2 * m);
      for (auto& x : input) x = {10 + random(rng), random(rng)};
      auto reference = input;
      const bool reference_invalid = rejected([&] {
        for (int s = 0; s < 2; ++s) {
          auto bins = std::span(reference).subspan(s * m, m);
          whitening::whiten_spectrum(bins.first((n + 1) / 2), 100, options);
          if (n % 2 == 0) bins.back() = {};
        }
      });
      check(cudaMemcpyAsync(buffer.data(), input.data(), buffer.bytes(), cudaMemcpyHostToDevice, stream.value));
      plan.enqueue_spectrum(buffer.data());
      try {
        plan.wait();
      } catch (const std::invalid_argument& error) {
        if (!reference_invalid) {
          throw std::runtime_error("GPU rejected a valid spectrum: N=" + std::to_string(n) +
            " end_frequency=" + std::to_string(options.end_frequency) + " reason=" + error.what());
        }
        ++invalid;
        continue;
      }
      if (reference_invalid) throw std::runtime_error("GPU accepted a reference rejection: N=" + std::to_string(n) +
        " end_frequency=" + std::to_string(options.end_frequency));
      check(cudaMemcpy(input.data(), buffer.data(), buffer.bytes(), cudaMemcpyDeviceToHost));
      for (std::size_t i = 0; i < input.size(); ++i) {
        max_spectrum = std::max(max_spectrum, double(std::abs(input[i] - reference[i])));
      }
      spectra += 2;
    }
  }
  for (const std::size_t n : {32, 33, 127, 128, 511, 512, 1000, 1001, 4097, 100003}) {
    const double dt = 0.000196608;
    wexp::Fft reference(n);
    for (const int batch : {1, 4}) {
      wexp::PrestoCuda plan(n, batch, dt, device, stream.value);
      gaffa::CudaDeviceBuffer<float> buffer(n * batch);
      std::vector<float> input(n * batch), output(n * batch);
      for (std::size_t i = 0; i < input.size(); ++i) input[i] = 1000 + random(rng) + 0.4 * std::sin(i * .02);
      check(cudaMemcpyAsync(buffer.data(), input.data(), buffer.bytes(), cudaMemcpyHostToDevice, stream.value));
      plan.enqueue(buffer.data());
      plan.wait();
      check(cudaMemcpy(output.data(), buffer.data(), buffer.bytes(), cudaMemcpyDeviceToHost));
      for (int s = 0; s < batch; ++s) {
        const auto wanted = wexp::preprocess(std::span(input).subspan(s * n, n), dt, true, reference);
        double norm2 = 0, diff2 = 0;
        for (std::size_t i = 0; i < n; ++i) {
          const double diff = wanted[i] - double(output[s * n + i]);
          diff2 += diff * diff;
          norm2 += double(wanted[i]) * wanted[i];
          max_time = std::max(max_time, std::abs(diff));
        }
        max_relative_rms = std::max(max_relative_rms, std::sqrt(diff2 / norm2));
        ++time_rows;
      }
    }
  }
  {
    constexpr std::size_t n = 33;
    wexp::PrestoCuda plan(n, 1, 100.0 / n, device, stream.value);
    gaffa::CudaDeviceBuffer<cufftComplex> buffer(n / 2 + 1);
    std::vector<std::complex<float>> input(buffer.size(), {10, 0});
    auto verify_rejected = [&] {
      check(cudaMemcpyAsync(buffer.data(), input.data(), buffer.bytes(), cudaMemcpyHostToDevice, stream.value));
      plan.enqueue_spectrum(buffer.data());
      bool refused_reuse = false;
      try {
        plan.enqueue_spectrum(buffer.data());
      } catch (const std::logic_error&) {
        refused_reuse = true;
      }
      if (!refused_reuse) throw std::runtime_error("accepted reuse before wait()");
      if (!rejected([&] { plan.wait(); })) throw std::runtime_error("accepted invalid spectrum");
      ++invalid;
    };
    std::fill(input.begin() + 7, input.end(), std::complex<float>{0.01F, 0});
    verify_rejected();  // Negative tail extrapolation.
    std::fill(input.begin(), input.end(), std::complex<float>{});
    verify_rejected();
    std::fill(input.begin(), input.end(), std::complex<float>{1, 0});
    input[7] = {NAN, 0};
    verify_rejected();
    gaffa::CudaDeviceBuffer<float> real(n);
    std::vector<float> samples(n, 1000.0F);
    for (float x : {1000.0F, std::numeric_limits<float>::infinity()}) {
      samples.back() = x;
      check(cudaMemcpyAsync(real.data(), samples.data(), real.bytes(), cudaMemcpyHostToDevice, stream.value));
      plan.enqueue(real.data());
      if (!rejected([&] { plan.wait(); })) throw std::runtime_error("accepted invalid time series");
      ++invalid;
    }
  }
  std::cout << spectra << ',' << time_rows << ',' << invalid << ',' << max_spectrum << ','
            << max_time << ',' << max_relative_rms << '\n';
  if (!(max_spectrum < 3e-6 && max_time < 3e-4 && max_relative_rms < 3e-5)) {
    throw std::runtime_error("CPU/GPU PRESTO parity exceeded tolerance");
  }
}

__global__ void fill_input(float* data, std::size_t size, unsigned int seed) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  auto hash = static_cast<unsigned int>(i) ^ (0x9e3779b9U * seed);
  hash = (hash ^ (hash >> 16)) * 0x7feb352dU;
  hash = (hash ^ (hash >> 15)) * 0x846ca68bU;
  hash ^= hash >> 16;
  data[i] = 8192.0F + float(hash >> 8) * (32.0F / 16777216);
}

double median(std::vector<double> x) {
  std::ranges::sort(x);
  return (x[x.size() / 2] + x[(x.size() - 1) / 2]) / 2;
}

void run(std::size_t n, std::size_t b, double tsamp, int reps, int device) {
  if (reps < 1 || n < 16 || n > 100'000'000 || b < 1 || b > 8) {
    throw std::invalid_argument("invalid PRESTO throughput arguments");
  }
  Stream stream;
  gaffa_benchmark::suite::DeviceMemoryPeak memory(device);
  const auto baseline = memory.current(true);
  gaffa::CudaDeviceBuffer<float> input(n * b);
  const auto start = Clock::now();
  wexp::PrestoCuda plan(n, b, tsamp, device, stream.value);
  const double plan_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  const auto allocated = memory.current();
  Events marks;
  std::array<std::vector<double>, wexp::PrestoCuda::stages> stage;
  std::vector<double> total;
  const bool trace = std::getenv("GAFFA_PRESTO_CUDA_TRACE") != nullptr;
  for (int rep = -2; rep < reps; ++rep) {
    fill_input<<<(input.size() + 255) / 256, 256, 0, stream.value>>>(input.data(), input.size(), rep + 3);
    check(cudaGetLastError());
    if (trace && rep == 0) check(cudaProfilerStart());
    plan.enqueue(input.data(), &marks.handles);
    plan.wait();
    if (trace && rep == reps - 1) check(cudaProfilerStop());
    if (rep < 0) continue;
    total.push_back(marks.ms(0, stage.size()));
    for (int i = 0; i < static_cast<int>(stage.size()); ++i) stage[i].push_back(marks.ms(i, i + 1));
  }
  const auto peak = memory.peak();
  const auto bytes = plan.bytes();
  std::cout << n << ',' << tsamp << ',' << b << ',' << device << ',' << reps << ',' << plan_ms << ','
            << median(total) << ',' << *std::min_element(total.begin(), total.end()) << ','
            << *std::max_element(total.begin(), total.end()) << ',' << 1000 * n * double(b) / median(total) / 1e6;
  for (const auto& samples : stage) std::cout << ',' << median(samples);
  std::cout << ',' << input.bytes() << ',' << bytes.spectrum << ',' << bytes.fft_work << ',' << bytes.bands << ','
            << bytes.stats << ',' << baseline << ',' << allocated << ',' << peak << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << std::setprecision(12);
    if (argc == 3 && std::string_view(argv[1]) == "--self-test") {
      const int device = std::stoi(argv[2]);
      check(cudaSetDevice(device));
      self_test(device);
    } else if (argc == 6) {
      const int device = std::stoi(argv[5]);
      check(cudaSetDevice(device));
      run(std::stoull(argv[1]), std::stoull(argv[2]), std::stod(argv[3]), std::stoi(argv[4]), device);
    } else throw std::invalid_argument("usage: presto_cuda_benchmark N B TSAMP REPS DEVICE | --self-test DEVICE");
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
