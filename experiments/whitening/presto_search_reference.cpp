#include "config.h"
#include "cuda_worker.h"
#include "output.h"
#include "whitening_pipeline.h"

#include "gaffa/dedispersion_cuda.h"
#include "gaffa/filterbank.h"
#include "gaffa/filterbank_view.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <optional>
#include <tuple>

namespace {

using Clock = std::chrono::steady_clock;
namespace cli = gaffa_search;
namespace reference = gaffa_benchmark::whitening_experiment;

std::vector<float> whiten_tile(std::span<const std::uint32_t> data,
                               std::size_t n, double tsamp, reference::Fft& fft) {
  std::vector<float> tile(data.size());
  std::vector<float> original(n);
  for (std::size_t offset = 0; offset < data.size(); offset += n) {
    std::copy_n(data.begin() + offset, n, original.begin());
    auto result = reference::preprocess(original, tsamp, true, fft);
    std::copy(result.begin(), result.end(), tile.begin() + offset);
  }
  return tile;
}

cli::Report run(const cli::Config& config) {
  const auto begin_time = Clock::now();
  const auto filterbank = gaffa::read_filterbank(config.input);
  const auto& header = filterbank.header;
  const auto& range = config.dm_ranges.front();
  const auto& search = config.search_ranges.front();
  const auto dedispersed = gaffa::dedisperse_subband_cuda(
      gaffa::sample_view<std::uint8_t>(filterbank), header.frequency_table,
      {.dm_low = range.dm_low, .dm_step = range.dm_step, .ndm = range.ndm,
       .ref_frequency_mhz = header.frequency_table.back(), .tsamp = header.tsamp,
       .chan_end = static_cast<std::size_t>(header.nchans)},
      {.subband_channels = config.subband_channels,
       .ndm_per_nominal = config.ndm_per_nominal},
      {.device_id = config.dedispersion_device, .threads_per_block = 256});
  const auto n = dedispersed.shape.nsamples;
  const auto device = config.native_cuda_devices.front();
  std::vector<double> dms(range.ndm);
  for (std::size_t i = 0; i < dms.size(); ++i) dms[i] = range.dm_low + i * range.dm_step;
  gaffa::DmPeaks peaks;
  double whiten_seconds = 0;
  {
    cli::CudaWorker worker(device, config.dm_tile_size);
    worker.prepare_native(search, n, header.tsamp,
                          config.candidate.detection.snr_threshold,
                          config.candidate.detection.max_peaks_per_dm,
                          "none", config.median_seconds(),
                          config.resources.native_cuda, search.reduction, false);
    reference::Fft fft(n);
    for (std::size_t i = 0; i < dms.size(); i += config.dm_tile_size) {
      const auto count = std::min(config.dm_tile_size, dms.size() - i);
      const auto start = Clock::now();
      const auto tile = whiten_tile(
          std::span(dedispersed.data).subspan(i * n, count * n), n, header.tsamp, fft);
      whiten_seconds += std::chrono::duration<double>(Clock::now() - start).count();
      auto result = worker.run_native(tile, count, n, std::span(dms).subspan(i, count), i);
      if (!result.complete) throw std::runtime_error("incomplete reference FFA");
      peaks.insert(peaks.end(), result.peaks.begin(), result.peaks.end());
    }
  }
  const auto key = [](const gaffa::DmPeak& peak) {
    return std::tuple(peak.dm_index, peak.peak.motion.frequency_hz, peak.peak.phase_bins,
                      peak.peak.boxcar_width_bins, peak.peak.phase_bin,
                      -peak.peak.snr, peak.dm);
  };
  std::sort(peaks.begin(), peaks.end(), [&](const auto& lhs, const auto& rhs) {
    return key(lhs) < key(rhs);
  });
  const auto [low, high] = std::minmax_element(header.frequency_table.begin(),
                                              header.frequency_table.end());
  const auto& options = config.candidate;
  cli::FileResult result{
      .input = config.input, .start_mjd = header.tstart,
      .observation_nsamples = static_cast<std::size_t>(header.nsamples),
      .tsamp_seconds = header.tsamp, .observation_seconds = header.nsamples * header.tsamp,
      .raw_peak_count = peaks.size(),
      .candidates = gaffa::make_candidates_cpu(
          peaks, {n * header.tsamp, *low, *high},
          {.grouping = options.grouping, .clustering = options.clustering,
           .harmonic = options.harmonic, .selection = options.selection}),
  };
  std::cout << "nsamples=" << n << " whiten_seconds=" << whiten_seconds
            << " total_seconds=" << std::chrono::duration<double>(Clock::now() - begin_time).count()
            << '\n';
  return cli::make_report(result);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto config = cli::parse_arguments(argc, argv);
    if (config.dm_ranges.size() != 1 || config.search_ranges.size() != 1 ||
        config.search_ranges[0].backend != cli::Backend::NativeCuda ||
        config.search_ranges[0].window_mode != cli::WindowMode::Truncate ||
        config.native_cuda_devices.size() != 1 ||
        config.dedispersion_backend != cli::DedispersionBackend::CudaSubband ||
        config.candidate.detection.max_total_raw_peaks != 0 || !config.candidate_output) {
      throw std::invalid_argument("reference requires one native-cuda range, one DM range, "
                                  "one GPU, CUDA subband dedispersion and --cand");
    }
    const auto report = run(config);
    cli::write_candidate_file(*config.candidate_output, report, config.overwrite_output);
    std::cout << "raw_peaks=" << report.raw_peak_count
              << " candidate_groups=" << report.candidate_count
              << " selected=" << report.selected_count << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
