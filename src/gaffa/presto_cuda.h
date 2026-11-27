#pragma once

#include <cuda_runtime_api.h>
#include <cufft.h>

#include <cstddef>
#include <memory>

namespace gaffa::detail {

enum class PreprocessStatus : int {
  Ok,
  NonFiniteInput,
  ConstantInput,
  InvalidPrestoPower,
};

enum class PrestoOutput { TimeSeries, Spectrum };

struct PrestoSpectrum {
  const cufftComplex* bins;
  const double* scale;
};

// A single-row FFT and whitening workspace. The caller owns the tile status
// and the stream, and selects the device before construction and enqueue.
class PrestoCuda {
 public:
  PrestoCuda(std::size_t n, double tsamp, int device, cudaStream_t stream,
             PrestoOutput output = PrestoOutput::TimeSeries);
  ~PrestoCuda();
  PrestoCuda(const PrestoCuda&) = delete;
  PrestoCuda& operator=(const PrestoCuda&) = delete;

  [[nodiscard]] std::size_t bytes() const;
  [[nodiscard]] std::size_t fft_work_bytes() const;
  void allocate();
  void enqueue(float* row, int* status);
  // Read-only input. Output is borrowed until the next enqueue; consume it on
  // the same stream. Multiply bins by *scale and exclude DC for unit variance.
  PrestoSpectrum enqueue_spectrum(const float* row, int* status);
  void mark_synchronized() noexcept;

 private:
  struct Impl;
  void enqueue_whitening(const float* row, float* fft_input, int* status);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaffa::detail
