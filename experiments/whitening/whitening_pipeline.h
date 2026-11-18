#pragma once

#include "presto_whitening.h"

#include "gaffa/cuda_memory.h"
#include "gaffa/preprocessing.h"
#include "gaffa/time_series.h"

#include <cufft.h>
#include <cuda_runtime.h>

#include <complex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaffa_benchmark::whitening_experiment {

inline void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline void check_fft(cufftResult status) {
  if (status != CUFFT_SUCCESS) {
    throw std::runtime_error("cuFFT error " + std::to_string(status));
  }
}

struct FftPlan {
  cufftHandle handle = 0;
  FftPlan(int size, cufftType type) { check_fft(cufftPlan1d(&handle, size, type, 1)); }
  ~FftPlan() { if (handle) cufftDestroy(handle); }
  FftPlan(const FftPlan&) = delete;
  FftPlan& operator=(const FftPlan&) = delete;
};

// FFT transport is shared by experiments; PRESTO whitening remains on the CPU.
class Fft {
 public:
  explicit Fft(std::size_t n)
      : n_(checked_size(n)), real_(n), complex_(n / 2 + 1),
        forward_(n_, CUFFT_R2C), inverse_(n_, CUFFT_C2R) {}
  std::vector<std::complex<float>> forward(std::span<const float> data) {
    if (data.size() != static_cast<std::size_t>(n_)) throw std::invalid_argument("FFT length");
    check(cudaMemcpy(real_.data(), data.data(), data.size_bytes(), cudaMemcpyHostToDevice));
    check_fft(cufftExecR2C(forward_.handle, real_.data(), complex_.data()));
    std::vector<std::complex<float>> result(complex_.size());
    static_assert(sizeof(std::complex<float>) == sizeof(cufftComplex));
    check(cudaMemcpy(result.data(), complex_.data(), result.size() * sizeof(result[0]),
                     cudaMemcpyDeviceToHost));
    return result;
  }
  std::vector<float> inverse(std::span<const std::complex<float>> data) {
    if (data.size() != complex_.size()) throw std::invalid_argument("FFT spectrum length");
    check(cudaMemcpy(complex_.data(), data.data(), data.size_bytes(), cudaMemcpyHostToDevice));
    check_fft(cufftExecC2R(inverse_.handle, complex_.data(), real_.data()));
    std::vector<float> result(n_);
    check(cudaMemcpy(result.data(), real_.data(), result.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    for (auto& value : result) value /= static_cast<float>(n_);
    return result;
  }
 private:
  static int checked_size(std::size_t n) {
    if (n < 16 || n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("unsupported experiment FFT size");
    }
    return static_cast<int>(n);
  }
  int n_;
  gaffa::CudaDeviceBuffer<float> real_;
  gaffa::CudaDeviceBuffer<cufftComplex> complex_;
  FftPlan forward_, inverse_;
};

inline std::vector<float> centered(std::span<const float> source) {
  if (source.empty()) throw std::invalid_argument("empty experiment time series");
  double mean = 0;
  for (const auto x : source) {
    if (!std::isfinite(x)) throw std::invalid_argument("nonfinite input sample");
    mean += x;
  }
  mean /= source.size();
  std::vector<float> result(source.size());
  for (std::size_t i = 0; i < result.size(); ++i) result[i] = source[i] - mean;
  return result;
}

inline std::vector<float> preprocess(std::span<const float> source, double tsamp,
                                     bool presto, Fft& fft) {
  if (!presto) return gaffa::preprocess_time_series_cpu(
      source, gaffa::make_riptide_preprocess_plan(tsamp));
  auto spectrum = fft.forward(centered(source));
  const bool has_nyquist = source.size() % 2 == 0;
  whitening::whiten_spectrum(std::span(spectrum).first(
      spectrum.size() - (has_nyquist ? 1 : 0)), source.size() * tsamp);
  if (has_nyquist) spectrum.back() = {};
  auto result = fft.inverse(spectrum);
  return gaffa::normalise_cpu(result);
}

}  // namespace gaffa_benchmark::whitening_experiment
