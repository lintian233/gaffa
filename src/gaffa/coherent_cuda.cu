#include "gaffa/coherent_cuda.h"

#include "detail/coherent_plan.h"
#include "detail/cuda_stream.h"
#include "presto_cuda.h"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gaffa {
namespace {

using detail::coherent::Geometry;
using detail::coherent::InterpRow;
using detail::coherent::Width;
using detail::coherent::kCoherentFirstTap;
using detail::coherent::kCoherentTaps;

constexpr int kThreads = 256;

void check(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
  }
}

void check_fft(cufftResult error, const char* operation) {
  if (error != CUFFT_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuFFT error " +
                             std::to_string(error));
  }
}

class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    check(cudaGetDevice(&previous_), "get coherent CUDA device");
    if (previous_ != device) {
      check(cudaSetDevice(device), "set coherent CUDA device");
      changed_ = true;
    }
  }
  ~DeviceScope() { if (changed_) (void)cudaSetDevice(previous_); }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_ = 0;
  bool changed_ = false;
};

class ProfileFft {
 public:
  explicit ProfileFft(int device) : device_(device) {
    check_fft(cufftCreate(&handle_), "create coherent profile plan");
  }
  ~ProfileFft() {
    int previous = 0;
    const bool restore = cudaGetDevice(&previous) == cudaSuccess;
    if (cudaSetDevice(device_) == cudaSuccess) (void)cufftDestroy(handle_);
    if (restore) (void)cudaSetDevice(previous);
  }
  ProfileFft(const ProfileFft&) = delete;
  ProfileFft& operator=(const ProfileFft&) = delete;

  cufftHandle get() const { return handle_; }

 private:
  int device_;
  cufftHandle handle_ = 0;
};

__global__ void interpolate(detail::PrestoSpectrum spectrum, const InterpRow* weights,
                            const std::int64_t* starts, const int bins, std::uint64_t first,
                            std::uint64_t active, int count, int capacity,
                            cufftComplex* harmonics) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = bins / 2 + 1;
  if (idx >= capacity * stride) return;
  const int trial = idx / stride;
  const int h = idx % stride;
  cufftComplex result{};
  if (trial < count && h > 0 && (active & (std::uint64_t{1} << (h - 1)))) {
    const auto step = (first + trial) * h;
    const auto& row = weights[(h - 1) * bins + step % bins];
    const auto begin = starts[h - 1] + std::int64_t(step / bins) + row.carry + kCoherentFirstTap;
    float re = 0;
    float im = 0;
    for (int tap = 0; tap < kCoherentTaps; ++tap) {
      const auto a = spectrum.bins[begin + tap];
      re = fmaf(a.x, row.taps[tap], re);
      im = fmaf(a.y, row.taps[tap], im);
    }
    const float scale = static_cast<float>(*spectrum.scale);
    result.x = (re * row.factor.x - im * row.factor.y) * scale;
    // In an even-length C2R profile the Nyquist coefficient must be real.
    if (h != stride - 1) {
      result.y = (re * row.factor.y + im * row.factor.x) * scale;
    }
  }
  harmonics[idx] = result;
}

struct Best {
  float snr;
  int width;
  int phase;
};

struct SelectBest {
  __device__ Best operator()(Best a, Best b) const {
    if (b.snr > a.snr ||
        (b.snr == a.snr && (b.width < a.width ||
                           (b.width == a.width && b.phase < a.phase)))) {
      return b;
    }
    return a;
  }
};

struct DevicePeak {
  int trial;
  Best best;
};

template<int Threads>
__global__ void score_profiles(const float* profiles, int bins, const Width* widths,
                               int width_count, float threshold,
                               DevicePeak* peaks, unsigned* count) {
  using Scan = cub::BlockScan<float, Threads>;
  using Reduce = cub::BlockReduce<Best, Threads>;
  __shared__ typename Scan::TempStorage scan;
  __shared__ typename Reduce::TempStorage reduce;
  __shared__ float prefix[Threads + 1];
  const int phase = threadIdx.x;
  const auto* profile = profiles + std::size_t(blockIdx.x) * bins;
  float sum;
  Scan(scan).InclusiveSum(phase < bins ? profile[phase] : 0.0F, sum);
  prefix[phase + 1] = sum;
  if (phase == 0) prefix[0] = 0;
  __syncthreads();
  Best best{0, bins, phase};
  if (phase < bins) {
    const float total = prefix[bins];
    for (int i = 0; i < width_count; ++i) {
      const auto [width, inverse_noise] = widths[i];
      const int end = phase + width;
      const float box_sum = end <= bins ? prefix[end] - prefix[phase]
                                       : total - prefix[phase] + prefix[end - bins];
      best = SelectBest{}(best, {(box_sum - (float(width) / bins) * total) * inverse_noise,
                                width, phase});
    }
  }
  best = Reduce(reduce).Reduce(best, SelectBest{});
  if (phase == 0 && best.snr > threshold) {
    peaks[atomicAdd(count, 1u)] = {static_cast<int>(blockIdx.x), best};
  }
}

template<class T>
CudaDeviceBuffer<T> upload(const std::vector<T>& input) {
  CudaDeviceBuffer<T> output(input.size());
  check(cudaMemcpy(output.data(), input.data(), output.bytes(), cudaMemcpyHostToDevice),
        "upload coherent search metadata");
  return output;
}

}  // namespace

struct CudaCoherentProgram::Impl {
  Impl(std::size_t n, double tsamp, const CoherentSearchRange& range,
       const CudaCoherentOptions& options, Geometry geometry)
      : nsamples(n), bins(2 * range.harmonics), capacity(static_cast<int>(options.frequency_chunk_size)),
        device(options.device_id), stream(options.stream), grid(std::move(geometry)),
        presto(n, tsamp, device, stream, detail::PrestoOutput::Spectrum), fft(device) {
    int length = bins;
    int in = bins / 2 + 1;
    int out = bins;
    std::size_t fft_bytes = 0;
    check_fft(cufftSetAutoAllocation(fft.get(), 0), "disable coherent profile auto allocation");
    check_fft(cufftMakePlanMany(fft.get(), 1, &length, &in, 1, in, &out, 1, out,
                                CUFFT_C2R, capacity, &fft_bytes),
              "plan coherent profile inverse FFT");
    check_fft(cufftSetStream(fft.get(), stream), "bind coherent profile stream");
    const auto scratch = std::size_t(capacity) *
        (sizeof(cufftComplex) * in + sizeof(float) * out + sizeof(DevicePeak)) +
        sizeof(InterpRow) * grid.weights.size() + sizeof(Width) * grid.widths.size() +
        sizeof(std::int64_t) * grid.harmonic_starts.size() + sizeof(int) + sizeof(unsigned);
    const auto room = std::numeric_limits<std::size_t>::max() - scratch;
    if (presto.bytes() > room || fft_bytes > room - presto.bytes()) {
      throw std::overflow_error("coherent CUDA workspace size overflow");
    }
    total_bytes = scratch + fft_bytes + presto.bytes();
    std::size_t free_bytes = 0, device_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &device_bytes), "query coherent CUDA device memory");
    if (total_bytes > free_bytes ||
        (options.workspace_bytes_limit && total_bytes > options.workspace_bytes_limit)) {
      throw std::runtime_error("coherent CUDA workspace exceeds device memory budget: device=" +
                               std::to_string(device) + " required=" + std::to_string(total_bytes) +
                               " available=" + std::to_string(free_bytes) +
                               " configured_limit=" + std::to_string(options.workspace_bytes_limit));
    }
    presto.allocate();
    fft_work = CudaDeviceBuffer<std::byte>(fft_bytes);
    if (fft_bytes) {
      check_fft(cufftSetWorkArea(fft.get(), fft_work.data()), "bind coherent profile work area");
    }
    weights = upload(grid.weights);
    starts = upload(grid.harmonic_starts);
    widths = upload(grid.widths);
    harmonics = CudaDeviceBuffer<cufftComplex>(std::size_t(capacity) * in);
    profiles = CudaDeviceBuffer<float>(std::size_t(capacity) * out);
    peaks = CudaDeviceBuffer<DevicePeak>(capacity);
    count = CudaDeviceBuffer<unsigned>(1);
    status = CudaDeviceBuffer<int>(1);
  }

  std::vector<PeriodicPeak> run(CudaSpan<const float> series, float threshold,
                               std::optional<std::size_t> max_peaks,
                               const CoherentPeakReservation& reserve_peaks) {
    check(cudaMemsetAsync(status.data(), 0, sizeof(int), stream), "reset PRESTO status");
    const auto spectrum = presto.enqueue_spectrum(series.data, status.data());
    int preprocess_status = 0;
    check(cudaMemcpyAsync(&preprocess_status, status.data(), sizeof(int),
                          cudaMemcpyDeviceToHost, stream), "download PRESTO status");
    check(cudaStreamSynchronize(stream), "finish coherent PRESTO whitening");
    presto.mark_synchronized();
    if (preprocess_status != 0) {
      throw std::invalid_argument("coherent CUDA PRESTO encountered invalid spectral power");
    }

    std::vector<PeriodicPeak> out;
    for (std::size_t i = 0; i < grid.bands.size(); ++i) {
      const auto [begin, end, active] = grid.bands[i];
      const auto* bank = widths.data() + i * grid.width_count;
      for (auto first = begin; first < end;) {
        const int n = static_cast<int>(std::min(end - first, std::uint64_t(capacity)));
        const int elements = capacity * (bins / 2 + 1);
        interpolate<<<(elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            spectrum, weights.data(), starts.data(), bins, first, active,
            n, capacity, harmonics.data());
        check(cudaGetLastError(), "interpolate coherent harmonics");
        check_fft(cufftExecC2R(fft.get(), harmonics.data(), profiles.data()),
                  "reconstruct coherent profiles");
        check(cudaMemsetAsync(count.data(), 0, sizeof(unsigned), stream),
              "reset coherent peak count");
        const auto launch = [&]<int Threads>() {
          score_profiles<Threads><<<n, Threads, 0, stream>>>(
              profiles.data(), bins, bank, grid.width_count, threshold, peaks.data(), count.data());
        };
        if (bins <= 32) launch.template operator()<32>();
        else if (bins <= 64) launch.template operator()<64>();
        else launch.template operator()<128>();
        check(cudaGetLastError(), "score coherent profiles");
        unsigned hits = 0;
        check(cudaMemcpyAsync(&hits, count.data(), sizeof(hits), cudaMemcpyDeviceToHost, stream),
              "download coherent peak count");
        check(cudaStreamSynchronize(stream), "finish coherent frequency chunk");
        if (max_peaks && hits > *max_peaks - out.size()) {
          throw std::length_error("coherent CUDA raw peak limit exceeded");
        }
        if (hits) {
          if (reserve_peaks) reserve_peaks(hits);
          host_peaks.resize(hits);
          check(cudaMemcpyAsync(host_peaks.data(), peaks.data(), hits * sizeof(DevicePeak),
                                cudaMemcpyDeviceToHost, stream), "download coherent peaks");
          check(cudaStreamSynchronize(stream), "finish coherent peak download");
          std::ranges::sort(host_peaks, {}, &DevicePeak::trial);
          for (const auto& p : host_peaks) {
            const double r = grid.first_bin + double(first + p.trial) / bins;
            out.push_back({
                .motion = {.order = MotionOrder::Frequency,
                           .reference_time_seconds = grid.duration / 2,
                           .frequency_hz = r / grid.duration},
                .phase_bin = std::size_t(p.best.phase),
                .phase_bins = std::size_t(bins),
                .boxcar_width_bins = std::size_t(p.best.width),
                .duty_cycle = double(p.best.width) / bins,
                .snr = p.best.snr,
            });
          }
        }
        first += n;
      }
    }
    return out;
  }

  std::size_t nsamples;
  int bins, capacity, device;
  cudaStream_t stream;
  Geometry grid;
  std::size_t total_bytes = 0;
  bool failed = false;
  detail::PrestoCuda presto;
  CudaDeviceBuffer<std::byte> fft_work;
  ProfileFft fft;
  CudaDeviceBuffer<InterpRow> weights;
  CudaDeviceBuffer<std::int64_t> starts;
  CudaDeviceBuffer<int> status;
  CudaDeviceBuffer<Width> widths;
  CudaDeviceBuffer<cufftComplex> harmonics;
  CudaDeviceBuffer<float> profiles;
  CudaDeviceBuffer<DevicePeak> peaks;
  CudaDeviceBuffer<unsigned> count;
  std::vector<DevicePeak> host_peaks;
};

CudaCoherentProgram::CudaCoherentProgram(std::size_t nsamples, double tsamp,
                                         const CoherentSearchRange& range,
                                         const CudaCoherentOptions& options) {
  if (options.device_id < 0 || options.frequency_chunk_size == 0 ||
      options.frequency_chunk_size > 65536) {
    throw std::invalid_argument("invalid coherent CUDA options");
  }
  auto geometry = detail::coherent::make_coherent_geometry(nsamples, tsamp, range);
  DeviceScope device(options.device_id);
  if (!detail::stream_matches_current_context(options.stream)) {
    throw std::invalid_argument("coherent CUDA stream must belong to the program device");
  }
  impl_ = std::make_unique<Impl>(nsamples, tsamp, range, options, std::move(geometry));
}

CudaCoherentProgram::~CudaCoherentProgram() = default;
CudaCoherentProgram::CudaCoherentProgram(CudaCoherentProgram&&) noexcept = default;
CudaCoherentProgram& CudaCoherentProgram::operator=(CudaCoherentProgram&&) noexcept = default;

std::size_t CudaCoherentProgram::workspace_bytes() const {
  if (!impl_) throw std::logic_error("uninitialized coherent CUDA program");
  return impl_->total_bytes;
}

std::vector<PeriodicPeak> CudaCoherentProgram::search(
    CudaSpan<const float> series, float snr_threshold,
    std::optional<std::size_t> max_peaks,
    const CoherentPeakReservation& reserve_peaks) {
  if (!impl_ || impl_->failed) throw std::logic_error("unusable coherent CUDA program");
  auto& p = *impl_;
  if (series.empty() || series.count != p.nsamples || series.device_id != p.device ||
      !std::isfinite(snr_threshold) || snr_threshold < 0) {
    throw std::invalid_argument("invalid coherent CUDA input or threshold");
  }
  DeviceScope device(p.device);
  cudaPointerAttributes attributes{};
  check(cudaPointerGetAttributes(&attributes, series.data), "query coherent input storage");
  if (attributes.type != cudaMemoryTypeDevice || attributes.device != p.device) {
    throw std::invalid_argument("coherent CUDA input must reside on the program device");
  }
  try {
    return p.run(series, snr_threshold, max_peaks, reserve_peaks);
  } catch (const std::invalid_argument&) {
    throw;
  } catch (...) {
    p.failed = true;
    (void)cudaStreamSynchronize(p.stream);
    throw;
  }
}

}  // namespace gaffa
