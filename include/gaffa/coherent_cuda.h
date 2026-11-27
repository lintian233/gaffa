#pragma once

#include "gaffa/coherent_plan.h"
#include "gaffa/cuda_memory.h"
#include "gaffa/periodic_peak.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace gaffa {

struct CudaCoherentOptions {
  int device_id = 0;
  std::size_t frequency_chunk_size = 8192;
  // Zero leaves allocations bounded by available device memory.
  std::size_t workspace_bytes_limit = 0;
  // Borrowed stream on device_id. Input must be ready on this stream.
  cudaStream_t stream = nullptr;
};

// Called with the nonzero peak count of each chunk, before downloading or
// retaining its records. Throw to abort the search; reservations are not rolled back.
using CoherentPeakReservation = std::function<void(std::size_t)>;

// Device-affine workspace for frequency-only search of one dedispersed row.
// Each synchronous search whitens the read-only device input directly into a
// spectrum. A program is reusable but not safe for concurrent calls.
class CudaCoherentProgram {
 public:
  CudaCoherentProgram(std::size_t nsamples, double tsamp,
                      const CoherentSearchRange& range,
                      const CudaCoherentOptions& options = {});
  ~CudaCoherentProgram();
  CudaCoherentProgram(CudaCoherentProgram&&) noexcept;
  CudaCoherentProgram& operator=(CudaCoherentProgram&&) noexcept;

  [[nodiscard]] std::size_t workspace_bytes() const;

  // Returns all trials with analytic boxcar S/N strictly above the threshold,
  // in increasing frequency order. An engaged max_peaks is a hard limit.
  // No harmonic rejection or DM grouping.
  [[nodiscard]] std::vector<PeriodicPeak> search(
      CudaSpan<const float> series, float snr_threshold,
      std::optional<std::size_t> max_peaks = {},
      const CoherentPeakReservation& reserve_peaks = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaffa
