#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>

namespace gaffa::detail {

enum class PreprocessStatus : int {
  Ok,
  NonFiniteInput,
  ConstantInput,
  InvalidPrestoPower,
};

// A single-row FFT and whitening workspace. The caller owns the tile status
// and the stream, and selects the device before construction and enqueue.
class PrestoCuda {
 public:
  PrestoCuda(std::size_t n, double tsamp, int device, cudaStream_t stream);
  ~PrestoCuda();
  PrestoCuda(const PrestoCuda&) = delete;
  PrestoCuda& operator=(const PrestoCuda&) = delete;

  [[nodiscard]] std::size_t bytes() const;
  [[nodiscard]] std::size_t fft_work_bytes() const;
  void allocate();
  void enqueue(float* row, int* status);
  void mark_synchronized() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaffa::detail
