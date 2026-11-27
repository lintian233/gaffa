#pragma once

#include "config.h"

#include "gaffa/coherent_cuda.h"
#include "gaffa/periodic_peak.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gaffa_search {

struct CudaSearchResult {
  gaffa::DmPeaks peaks;
  bool complete = true;
  std::vector<std::string> warnings;
  std::size_t workspace_bytes = 0;
};

class CudaWorker {
 public:
  CudaWorker(int device_id, std::size_t tile_capacity);
  ~CudaWorker();

  CudaWorker(const CudaWorker&) = delete;
  CudaWorker& operator=(const CudaWorker&) = delete;
  CudaWorker(CudaWorker&&) noexcept;
  CudaWorker& operator=(CudaWorker&&) noexcept;

  [[nodiscard]] int device_id() const noexcept;

  void prepare_coherent(const SearchRangeConfig& search, std::size_t nsamples,
                        double tsamp, std::size_t max_peaks,
                        const ResourceConfig& resources, bool uint32_input);
  CudaSearchResult run_coherent(std::span<const std::uint32_t> tile,
                                std::span<const double> dms,
                                std::size_t first_dm,
                                const gaffa::CoherentPeakReservation& reserve_peaks);
  CudaSearchResult run_coherent(std::span<const float> tile,
                                std::span<const double> dms,
                                std::size_t first_dm,
                                const gaffa::CoherentPeakReservation& reserve_peaks);

  void prepare_native(const SearchRangeConfig& search,
                      std::size_t source_nsamples, double tsamp,
                      float snr_threshold, std::size_t max_peaks,
                      std::string_view preprocess,
                      double running_median_seconds,
                      const NativeCudaResourceConfig& resources,
                      const gaffa::PeakReductionOptions& reduction,
                      bool uint32_input);

  CudaSearchResult run_native(
      std::span<const std::uint32_t> tile, std::size_t nseries,
      std::size_t source_nsamples, std::span<const double> dm_values,
      std::size_t global_dm_index_begin);

  CudaSearchResult run_native(
      std::span<const float> tile, std::size_t nseries,
      std::size_t source_nsamples, std::span<const double> dm_values,
      std::size_t global_dm_index_begin);

#ifdef GAFFA_SEARCH_ENABLE_LOKI
  void prepare_loki(const SearchRangeConfig& search,
                    std::size_t source_nsamples, double tsamp,
                    float snr_threshold, std::size_t max_peaks,
                    std::string_view preprocess,
                    double running_median_seconds,
                    const gaffa::PeakReductionOptions& reduction);

  CudaSearchResult run_loki(
      std::span<const std::uint32_t> tile, std::size_t nseries,
      std::size_t source_nsamples, std::span<const double> dm_values,
      std::size_t global_dm_index_begin);

  CudaSearchResult run_loki(
      std::span<const float> tile, std::size_t nseries,
      std::size_t source_nsamples, std::span<const double> dm_values,
      std::size_t global_dm_index_begin);
#endif

  // Synchronizes and releases the active backend program. The worker remains
  // usable and can be prepared for a different backend afterwards.
  void reset();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaffa_search
