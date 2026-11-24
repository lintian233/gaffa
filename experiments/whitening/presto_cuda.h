#pragma once

#include "presto_whitening.h"

#include <cufft.h>
#include <cuda_runtime_api.h>

#include <array>
#include <memory>

namespace gaffa_benchmark::whitening_experiment {

struct PrestoCudaBytes {
  std::size_t spectrum, fft_work, bands, stats;
  std::size_t total() const { return spectrum + fft_work + bands + stats; }
};

// Fixed shape, one device and stream. Callers supply dense device rows and keep
// them alive until wait(). Only one operation may be pending. A failed in-place
// run does not restore the input.
class PrestoCuda {
 public:
  static constexpr std::size_t stages = 6;
  using Events = std::array<cudaEvent_t, stages + 1>;

  PrestoCuda(std::size_t samples, std::size_t batch, double tsamp, int device,
             cudaStream_t stream, const whitening::Options& options = {});
  ~PrestoCuda();
  PrestoCuda(const PrestoCuda&) = delete;
  PrestoCuda& operator=(const PrestoCuda&) = delete;

  // Input is batch x samples, aligned to cufftComplex on the even-N path.
  void enqueue(float* input, const Events* events = nullptr);
  // Spectrum-only primitive for comparing with the pinned CPU reference.
  void enqueue_spectrum(cufftComplex* spectrum);
  void wait();
  [[nodiscard]] PrestoCudaBytes bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaffa_benchmark::whitening_experiment
