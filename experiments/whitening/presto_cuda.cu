#include "presto_cuda.h"

#include "gaffa/cuda_memory.h"
#include "whitening_pipeline.h"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

#include <climits>

namespace gaffa_benchmark::whitening_experiment {
namespace {

constexpr unsigned int kMedianThreads = 128;
constexpr unsigned int kStatsThreads = 256;
constexpr unsigned int kStatsItems = 4096;

struct Band { int first, count; };
struct Span { int first, count, left, right, distance; };

struct Geometry {
  std::vector<Band> bands;
  std::vector<Span> spans;
};

Geometry make_geometry(std::size_t n, double tsamp, const whitening::Options& options) {
  const auto stop = (n + 1) / 2;
  const double duration = n * tsamp;
  if (!std::isfinite(duration) || !(duration > 0) ||
      duration > std::numeric_limits<float>::max() || static_cast<float>(duration) == 0 ||
      options.start_width < 2 || options.end_width < options.start_width ||
      options.end_width > static_cast<int>(kMedianThreads) || !(options.end_frequency > 0) ||
      !std::isfinite(options.end_frequency) || stop <= static_cast<std::size_t>(options.start_width)) {
    throw std::invalid_argument("unsupported CUDA PRESTO shape/options");
  }
  Geometry g;
  int width = options.start_width;
  for (int first = 1; first < static_cast<int>(stop);) {
    const int count = std::min(width, static_cast<int>(stop) - first);
    g.bands.push_back({first, count});
    first += count;
    width = g.bands.size() == 1 || static_cast<float>(first) / static_cast<float>(duration) < options.end_frequency
        ? static_cast<int>(std::min<double>(options.end_width, options.start_width * std::log(first)))
        : options.end_width;
  }
  g.spans.push_back({1, g.bands.front().count / 2, 0, 0, 1});
  for (int j = 1; j < static_cast<int>(g.bands.size()); ++j) {
    const auto [first, count] = g.bands[j - 1];
    const auto next = g.bands[j].count;
    g.spans.push_back({first + count / 2, count - count / 2 + next / 2, j - 1, j, count + next});
  }
  const auto [first, count] = g.bands.back();
  const int last = static_cast<int>(g.bands.size()) - 1;
  // The tail resets the intercept to the last band's power and keeps the previous slope.
  g.spans.push_back({first + count / 2, count - count / 2, last, -1,
                     last == 0 ? 1 : g.bands[last - 1].count + count});
  return g;
}

template<class T>
gaffa::CudaDeviceBuffer<T> upload(const std::vector<T>& source, cudaStream_t stream) {
  gaffa::CudaDeviceBuffer<T> device(source.size());
  check(cudaMemcpyAsync(device.data(), source.data(), device.bytes(), cudaMemcpyHostToDevice, stream));
  check(cudaStreamSynchronize(stream));
  return device;
}

struct FftHandle {
  cufftHandle value = 0;
  FftHandle() { check_fft(cufftCreate(&value)); }
  ~FftHandle() { if (value) cufftDestroy(value); }
  FftHandle(const FftHandle&) = delete;
  FftHandle& operator=(const FftHandle&) = delete;

  std::size_t prepare(cufftType type, long long n, long long batch, long long real_stride,
                      long long complex_stride, cudaStream_t stream) {
    const bool forward = type == CUFFT_R2C;
    long long isize = forward ? real_stride : complex_stride;
    long long osize = forward ? complex_stride : real_stride;
    std::size_t bytes = 0;
    check_fft(cufftSetAutoAllocation(value, 0));
    check_fft(cufftMakePlanMany64(value, 1, &n, &isize, 1, isize, &osize, 1, osize, type, batch, &bytes));
    check_fft(cufftSetStream(value, stream));
    return bytes;
  }
};

__global__ void estimate_bands(const cufftComplex* spectrum, int bins, const Band* bands,
                               float* means, int* status) {
  using Sort = cub::BlockRadixSort<float, kMedianThreads, 1>;
  __shared__ Sort::TempStorage temp;
  __shared__ float lower, upper;
  const auto band = bands[blockIdx.x];
  const auto* row = spectrum + std::size_t(blockIdx.y) * bins;
  const int lane = threadIdx.x;
  float keys[1] = {CUDART_INF_F};
  if (lane < band.count) {
    const auto x = row[band.first + lane];
    keys[0] = x.x * x.x + x.y * x.y;
    if (!isfinite(keys[0])) atomicCAS(status, 0, 2);
  }
  Sort(temp).Sort(keys);
  if (lane == (band.count - 1) / 2) lower = keys[0];
  if (lane == band.count / 2) upper = keys[0];
  __syncthreads();
  if (lane == 0) {
    const float median = static_cast<float>(0.5 * (double(lower) + upper));
    const float mean = static_cast<float>(median / 0.69314718055994530942);
    if (!(mean > 0) || !isfinite(mean)) atomicCAS(status, 0, 2);
    means[std::size_t(blockIdx.y) * gridDim.x + blockIdx.x] = mean;
  }
}

__global__ void scale_spectrum(cufftComplex* spectrum, int bins, bool even, const Span* spans,
                               const float* means, int nbands, int* status) {
  const auto span = spans[blockIdx.x];
  const int lane = threadIdx.x;
  auto* row = spectrum + std::size_t(blockIdx.y) * bins;
  const auto* power = means + std::size_t(blockIdx.y) * nbands;
  if (blockIdx.x == 0 && lane == 0) {
    if (!isfinite(row[0].x) || !isfinite(row[0].y)) atomicCAS(status, 0, 2);
    row[0] = {1, 0};
    if (even) row[bins - 1] = {0, 0};
  }
  if (lane >= span.count) return;
  const float mean = power[span.left];
  float slope = 0;
  if (span.right != span.left) {
    const float delta = span.right >= 0 ? power[span.right] - mean :
        span.left == 0 ? 0 : mean - power[span.left - 1];
    slope = span.right < 0 && span.left == 0 ? 1 :
        static_cast<float>(delta / (0.5 * span.distance));
  }
  const float noise = mean + slope * static_cast<float>(lane);
  if (!(noise > 0) || !isfinite(noise)) {
    atomicCAS(status, 0, 3);
    return;
  }
  const float y = __uint_as_float(0x5f3759dfU - (__float_as_uint(noise) >> 1));
  const float scale = y * (1.5F - 0.5F * noise * y * y);
  auto& x = row[span.first + lane];
  x.x *= scale;
  x.y *= scale;
}

struct Stats { double sum, squares; };
struct AddStats {
  __device__ Stats operator()(Stats a, Stats b) const { return {a.sum + b.sum, a.squares + b.squares}; }
};
struct Scale { double mean, inverse; };

template<bool Normalize>
__global__ void partial_stats(const float* data, int n, int stride, Stats* out, int* status) {
  using Reduce = cub::BlockReduce<Stats, kStatsThreads>;
  __shared__ typename Reduce::TempStorage temp;
  const auto* row = data + std::size_t(blockIdx.y) * stride;
  const auto first = std::size_t(blockIdx.x) * kStatsItems;
  Stats accum{};
  bool finite = true;
  for (auto i = first + threadIdx.x; i < first + kStatsItems && i < static_cast<std::size_t>(n); i += blockDim.x) {
    const float x = Normalize ? row[i] / static_cast<float>(n) : row[i];
    finite &= isfinite(x);
    accum.sum += x;
    if constexpr (Normalize) accum.squares += double(x) * x;
  }
  if (!finite) atomicCAS(status, 0, Normalize ? 4 : 1);
  const auto total = Reduce(temp).Reduce(accum, AddStats{});
  if (threadIdx.x == 0) out[std::size_t(blockIdx.y) * gridDim.x + blockIdx.x] = total;
}

template<bool Normalize>
__global__ void combine_stats(const Stats* parts, int nparts, int n, Scale* scales, int* status) {
  using Reduce = cub::BlockReduce<Stats, kStatsThreads>;
  __shared__ typename Reduce::TempStorage temp;
  const auto* row = parts + std::size_t(blockIdx.x) * nparts;
  Stats accum{};
  for (int i = threadIdx.x; i < nparts; i += blockDim.x) accum = AddStats{}(accum, row[i]);
  const auto total = Reduce(temp).Reduce(accum, AddStats{});
  if (threadIdx.x == 0) {
    const double mean = total.sum / n;
    double inverse = 1;
    if constexpr (Normalize) {
      const double variance = total.squares / n - mean * mean;
      if (!(variance > 0) || !isfinite(variance)) {
        atomicCAS(status, 0, 4);
        inverse = 0;
      } else inverse = 1 / sqrt(variance);
    }
    scales[blockIdx.x] = {mean, inverse};
  }
}

template<bool Normalize>
__global__ void apply_stats(const float* input, int istride, float* output, int ostride,
                            int n, const Scale* scales) {
  const auto* src = input + std::size_t(blockIdx.y) * istride;
  auto* dst = output + std::size_t(blockIdx.y) * ostride;
  const auto scale = scales[blockIdx.y];
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(n)) return;
  const float x = Normalize ? src[i] / static_cast<float>(n) : src[i];
  dst[i] = static_cast<float>((x - scale.mean) * scale.inverse);
}

}  // namespace

struct PrestoCuda::Impl {
  Impl(int samples, int count, double tsamp, int device_id, cudaStream_t stream,
       const whitening::Options& options)
      : n(samples), batch(count), device(device_id), bins(n / 2 + 1), stride(n % 2 ? bins * 2 : n),
        nparts((std::size_t(n) + kStatsItems - 1) / kStatsItems), stream(stream) {
    const auto g = make_geometry(n, tsamp, options);
    const auto fw = forward.prepare(CUFFT_R2C, n, batch, stride, bins, stream);
    const auto bw = inverse.prepare(CUFFT_C2R, n, batch, stride, bins, stream);
    work = gaffa::CudaDeviceBuffer<std::byte>(std::max(fw, bw));
    if (work.size()) {
      check_fft(cufftSetWorkArea(forward.value, work.data()));
      check_fft(cufftSetWorkArea(inverse.value, work.data()));
    }
    spectrum = gaffa::CudaDeviceBuffer<cufftComplex>(std::size_t(bins) * batch);
    bands = upload(g.bands, stream);
    spans = upload(g.spans, stream);
    means = gaffa::CudaDeviceBuffer<float>(bands.size() * batch);
    parts = gaffa::CudaDeviceBuffer<Stats>(std::size_t(nparts) * batch);
    scales = gaffa::CudaDeviceBuffer<Scale>(batch);
    status = gaffa::CudaDeviceBuffer<int>(1);
  }

  void begin() {
    if (pending) {
      throw std::logic_error("CUDA PRESTO already has an active run; call wait()");
    }
    check(cudaSetDevice(device));
    check(cudaMemsetAsync(status.data(), 0, sizeof(int), stream));
    pending = true;
  }

  void estimate(cufftComplex* data) {
    estimate_bands<<<dim3(bands.size(), batch), kMedianThreads, 0, stream>>>(
        data, bins, bands.data(), means.data(), status.data());
    check(cudaGetLastError());
  }
  void scale(cufftComplex* data) {
    scale_spectrum<<<dim3(spans.size(), batch), kMedianThreads, 0, stream>>>(
        data, bins, n % 2 == 0, spans.data(), means.data(), bands.size(), status.data());
    check(cudaGetLastError());
  }

  template<bool Normalize>
  void apply(const float* src, int istride, float* dst, int ostride) {
    partial_stats<Normalize><<<dim3(nparts, batch), kStatsThreads, 0, stream>>>(
        src, n, istride, parts.data(), status.data());
    check(cudaGetLastError());
    combine_stats<Normalize><<<batch, kStatsThreads, 0, stream>>>(parts.data(), nparts, n, scales.data(), status.data());
    check(cudaGetLastError());
    apply_stats<Normalize><<<dim3((std::size_t(n) + kStatsThreads - 1) / kStatsThreads, batch), kStatsThreads, 0, stream>>>(
        src, istride, dst, ostride, n, scales.data());
    check(cudaGetLastError());
  }

  int n, batch, device, bins, stride, nparts;
  cudaStream_t stream;
  gaffa::CudaDeviceBuffer<std::byte> work;
  FftHandle forward, inverse;
  gaffa::CudaDeviceBuffer<cufftComplex> spectrum;
  gaffa::CudaDeviceBuffer<Band> bands;
  gaffa::CudaDeviceBuffer<Span> spans;
  gaffa::CudaDeviceBuffer<float> means;
  gaffa::CudaDeviceBuffer<Stats> parts;
  gaffa::CudaDeviceBuffer<Scale> scales;
  gaffa::CudaDeviceBuffer<int> status;
  bool pending = false;
};

PrestoCuda::PrestoCuda(std::size_t n, std::size_t batch, double tsamp, int device,
                     cudaStream_t stream, const whitening::Options& options) {
  if (n < 16 || n >= INT_MAX - 1 || batch == 0 || batch > 65535) {
    throw std::invalid_argument("invalid CUDA PRESTO transform extent");
  }
  check(cudaSetDevice(device));
  impl_ = std::make_unique<Impl>(n, batch, tsamp, device, stream, options);
}

PrestoCuda::~PrestoCuda() {
  if (!impl_) return;
  int previous = 0;
  const bool restore = cudaGetDevice(&previous) == cudaSuccess;
  if (cudaSetDevice(impl_->device) == cudaSuccess) (void)cudaStreamSynchronize(impl_->stream);
  impl_.reset();
  if (restore) (void)cudaSetDevice(previous);
}

void PrestoCuda::enqueue(float* data, const Events* events) {
  auto& s = *impl_;
  if (!data || (s.stride == s.n && reinterpret_cast<std::uintptr_t>(data) % alignof(cufftComplex))) {
    throw std::invalid_argument("invalid CUDA PRESTO input alignment/pointer");
  }
  auto record = [&](int i) { if (events) check(cudaEventRecord((*events)[i], s.stream)); };
  s.begin();
  record(0);
  auto* spec = s.spectrum.data();
  auto* real = s.stride == s.n ? data : reinterpret_cast<float*>(spec);
  s.apply<false>(data, s.n, real, s.stride);
  record(1);
  check_fft(cufftExecR2C(s.forward.value, real, spec));
  record(2);
  s.estimate(spec);
  record(3);
  s.scale(spec);
  record(4);
  check_fft(cufftExecC2R(s.inverse.value, spec, real));
  record(5);
  s.apply<true>(real, s.stride, data, s.n);
  record(6);
}

void PrestoCuda::enqueue_spectrum(cufftComplex* data) {
  if (!data) throw std::invalid_argument("missing CUDA PRESTO spectrum");
  auto& s = *impl_;
  s.begin();
  s.estimate(data);
  s.scale(data);
}

void PrestoCuda::wait() {
  auto& s = *impl_;
  if (!s.pending) return;
  check(cudaSetDevice(s.device));
  check(cudaStreamSynchronize(s.stream));
  int status = 0;
  check(cudaMemcpy(&status, s.status.data(), sizeof(status), cudaMemcpyDeviceToHost));
  s.pending = false;
  switch (status) {
    case 0: return;
    case 1: throw std::invalid_argument("nonfinite CUDA PRESTO input");
    case 2: throw std::invalid_argument("invalid CUDA PRESTO band power");
    case 3: throw std::invalid_argument("invalid CUDA PRESTO interpolated power");
    case 4: throw std::invalid_argument("invalid CUDA PRESTO normalisation");
  }
  throw std::runtime_error("unexpected CUDA PRESTO status");
}

PrestoCudaBytes PrestoCuda::bytes() const {
  const auto& s = *impl_;
  return {s.spectrum.bytes(), s.work.bytes(), s.bands.bytes() + s.spans.bytes() + s.means.bytes(),
          s.parts.bytes() + s.scales.bytes() + s.status.bytes()};
}

}  // namespace gaffa_benchmark::whitening_experiment
