#include "presto_cuda.h"

#include "gaffa/cuda_memory.h"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cufft.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaffa::detail {
namespace {

constexpr int kBandThreads = 128;
constexpr int kThreads = 256;
constexpr int kItems = 4096;

struct Band { int first, count; };
struct Span { int first, count, left, right, distance; };
struct Geometry {
  std::vector<Band> bands;
  std::vector<Span> spans;
};

void check(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(error));
  }
}

void check_fft(cufftResult result, const char* operation) {
  if (result != CUFFT_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuFFT error " +
                             std::to_string(result));
  }
}

// PRESTO deredden: exclude DC and, for even lengths, the Nyquist bin.
Geometry make_geometry(std::size_t n, double tsamp) {
  const double duration = n * tsamp;
  if (n < 16 || n >= std::numeric_limits<int>::max() - 1 ||
      !std::isfinite(duration) || !(duration > 0) ||
      duration > std::numeric_limits<float>::max() ||
      static_cast<float>(duration) == 0) {
    throw std::invalid_argument("unsupported CUDA PRESTO length or tsamp");
  }
  const int stop = static_cast<int>((n + 1) / 2);
  Geometry g;
  int width = 6;
  for (int first = 1; first < stop;) {
    const int count = std::min(width, stop - first);
    g.bands.push_back({first, count});
    first += count;
    width = g.bands.size() == 1 ||
                    static_cast<float>(first) / static_cast<float>(duration) < 6.0F
                ? static_cast<int>(std::min(100.0, 6.0 * std::log(first)))
                : 100;
  }
  g.spans.push_back({1, g.bands.front().count / 2, 0, 0, 1});
  for (int j = 1; j < static_cast<int>(g.bands.size()); ++j) {
    const auto [first, count] = g.bands[j - 1];
    const int next = g.bands[j].count;
    g.spans.push_back(
        {first + count / 2, count - count / 2 + next / 2, j - 1, j, count + next});
  }
  const auto [first, count] = g.bands.back();
  const int last = static_cast<int>(g.bands.size()) - 1;
  // PRESTO restarts at the last band's power and extrapolates its incoming slope.
  g.spans.push_back({first + count / 2, count - count / 2, last, -1,
                     last == 0 ? 1 : g.bands[last - 1].count + count});
  return g;
}

struct FftHandle {
  cufftHandle value = 0;
  FftHandle() { check_fft(cufftCreate(&value), "create PRESTO FFT plan"); }
  ~FftHandle() { if (value) cufftDestroy(value); }
  FftHandle(const FftHandle&) = delete;
  FftHandle& operator=(const FftHandle&) = delete;

  std::size_t prepare(cufftType type, long long n, long long stride,
                      long long bins, cudaStream_t stream) {
    long long in = type == CUFFT_R2C ? stride : bins;
    long long out = type == CUFFT_R2C ? bins : stride;
    std::size_t bytes = 0;
    check_fft(cufftSetAutoAllocation(value, 0), "disable PRESTO FFT auto allocation");
    check_fft(cufftMakePlanMany64(value, 1, &n, &in, 1, in, &out, 1, out,
                                 type, 1, &bytes),
              "plan PRESTO FFT");
    check_fft(cufftSetStream(value, stream), "bind PRESTO FFT stream");
    return bytes;
  }
};

__global__ void estimate_bands(const cufftComplex* spectrum, const Band* bands,
                               float* powers, int* status) {
  using Sort = cub::BlockRadixSort<float, kBandThreads, 1>;
  __shared__ Sort::TempStorage temp;
  __shared__ float lower, upper;
  const auto band = bands[blockIdx.x];
  const int lane = threadIdx.x;
  float key[1] = {CUDART_INF_F};
  if (lane < band.count) {
    const auto x = spectrum[band.first + lane];
    key[0] = x.x * x.x + x.y * x.y;
    if (!isfinite(key[0])) {
      atomicCAS(status, 0, static_cast<int>(PreprocessStatus::InvalidPrestoPower));
    }
  }
  Sort(temp).Sort(key);
  if (lane == (band.count - 1) / 2) lower = key[0];
  if (lane == band.count / 2) upper = key[0];
  __syncthreads();
  if (lane == 0) {
    const float median = static_cast<float>(0.5 * (double(lower) + upper));
    const float power = static_cast<float>(median / 0.69314718055994530942);
    if (!(power > 0) || !isfinite(power)) {
      atomicCAS(status, 0, static_cast<int>(PreprocessStatus::InvalidPrestoPower));
    }
    powers[blockIdx.x] = power;
  }
}

__global__ void scale_spectrum(cufftComplex* spectrum, int n, const Span* spans,
                               const float* powers, int* status) {
  const auto span = spans[blockIdx.x];
  const int lane = threadIdx.x;
  if (blockIdx.x == 0 && lane == 0) {
    if (!isfinite(spectrum[0].x) || !isfinite(spectrum[0].y)) {
      atomicCAS(status, 0, static_cast<int>(PreprocessStatus::InvalidPrestoPower));
    }
    spectrum[0] = {1, 0};
    if (n % 2 == 0) spectrum[n / 2] = {0, 0};
  }
  if (lane >= span.count) return;
  const float power = powers[span.left];
  float slope = 0;
  if (span.right != span.left) {
    const float delta = span.right >= 0 ? powers[span.right] - power
        : span.left == 0 ? 0 : power - powers[span.left - 1];
    slope = span.right < 0 && span.left == 0 ? 1
        : static_cast<float>(delta / (0.5 * span.distance));
  }
  const float noise = power + slope * static_cast<float>(lane);
  if (!(noise > 0) || !isfinite(noise)) {
    atomicCAS(status, 0, static_cast<int>(PreprocessStatus::InvalidPrestoPower));
    return;
  }
  // Match the reciprocal-square-root approximation in PRESTO.
  const float y = __uint_as_float(0x5f3759dfU - (__float_as_uint(noise) >> 1));
  const float scale = y * (1.5F - 0.5F * noise * y * y);
  auto& x = spectrum[span.first + lane];
  x.x *= scale;
  x.y *= scale;
}

__global__ void sum_parts(const float* data, int n, double* parts) {
  using Reduce = cub::BlockReduce<double, kThreads>;
  __shared__ Reduce::TempStorage temp;
  const auto first = std::size_t(blockIdx.x) * kItems;
  double sum = 0;
  for (auto i = first + threadIdx.x; i < first + kItems &&
       i < static_cast<std::size_t>(n); i += blockDim.x) {
    sum += data[i];
  }
  const auto total = Reduce(temp).Sum(sum);
  if (threadIdx.x == 0) parts[blockIdx.x] = total;
}

__global__ void reduce_mean(const double* parts, int count, int n, double* mean) {
  using Reduce = cub::BlockReduce<double, kThreads>;
  __shared__ Reduce::TempStorage temp;
  double sum = 0;
  for (int i = threadIdx.x; i < count; i += blockDim.x) sum += parts[i];
  const auto total = Reduce(temp).Sum(sum);
  if (threadIdx.x == 0) *mean = total / n;
}

__global__ void sum_spectral_power(const cufftComplex* spectrum, int bins,
                                    double* parts) {
  using Reduce = cub::BlockReduce<double, kThreads>;
  __shared__ Reduce::TempStorage temp;
  const auto first = std::size_t(blockIdx.x) * kItems + 1;
  double sum = 0;
  for (auto i = first + threadIdx.x; i < first + kItems &&
       i < static_cast<std::size_t>(bins); i += blockDim.x) {
    const auto a = spectrum[i];
    sum += double(a.x) * a.x + double(a.y) * a.y;
  }
  const auto total = Reduce(temp).Sum(sum);
  if (threadIdx.x == 0) parts[blockIdx.x] = total;
}

__global__ void set_spectral_scale(cufftComplex* spectrum, const double* parts,
                                    int count, int n, double* scale, int* status) {
  using Reduce = cub::BlockReduce<double, kThreads>;
  __shared__ Reduce::TempStorage temp;
  double sum = 0;
  for (int i = threadIdx.x; i < count; i += blockDim.x) sum += parts[i];
  const auto total = Reduce(temp).Sum(sum);
  if (threadIdx.x == 0) {
    spectrum[0] = {0, 0};
    // Parseval for C2R/N, time-domain unit variance, then R2C/sqrt(N).
    // Both DC and the (already zeroed) even Nyquist bin have no power here.
    const double power = 2 * total / n;
    if (!(power > 0) || !isfinite(power)) {
      atomicCAS(status, 0, static_cast<int>(PreprocessStatus::InvalidPrestoPower));
      *scale = 0;
    } else {
      *scale = 1 / sqrt(power);
    }
  }
}

__global__ void demean(const float* src, float* dst, int n, const double* mean) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(n)) dst[i] = static_cast<float>(src[i] - *mean);
}

__global__ void restore(const float* src, float* dst, int n, int* status) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(n)) return;
  const float x = src[i] / static_cast<float>(n);
  if (!isfinite(x)) {
    atomicCAS(status, 0, static_cast<int>(PreprocessStatus::InvalidPrestoPower));
  }
  dst[i] = x;
}

template<class T>
void upload(CudaDeviceBuffer<T>& device, const std::vector<T>& source) {
  device = CudaDeviceBuffer<T>(source.size());
  check(cudaMemcpy(device.data(), source.data(), device.bytes(), cudaMemcpyHostToDevice),
        "upload PRESTO metadata");
}

}  // namespace

struct PrestoCuda::Impl {
  Impl(std::size_t samples, double tsamp, int device_id, cudaStream_t queue,
       PrestoOutput output)
      : geometry(make_geometry(samples, tsamp)), n(static_cast<int>(samples)),
        bins(n / 2 + 1), nparts((n - 1) / kItems + 1), device(device_id),
        stream(queue) {
    const bool time_series = output == PrestoOutput::TimeSeries;
    const int stride = time_series && n % 2 == 0 ? n : 2 * bins;
    work_bytes = forward.prepare(CUFFT_R2C, n, stride, bins, stream);
    if (time_series) {
      inverse = std::make_unique<FftHandle>();
      work_bytes = std::max(work_bytes,
                            inverse->prepare(CUFFT_C2R, n, stride, bins, stream));
    }
    const std::size_t buffers = sizeof(cufftComplex) * bins +
        (sizeof(Band) + sizeof(float)) * geometry.bands.size() +
        sizeof(Span) * geometry.spans.size() + sizeof(double) * (nparts + 1);
    if (work_bytes > std::numeric_limits<std::size_t>::max() - buffers) {
      throw std::overflow_error("CUDA PRESTO workspace size overflow");
    }
    total_bytes = work_bytes + buffers;
  }

  Geometry geometry;
  int n, bins, nparts, device;
  cudaStream_t stream;
  std::size_t work_bytes = 0;
  std::size_t total_bytes = 0;
  CudaDeviceBuffer<std::byte> work;
  FftHandle forward;
  std::unique_ptr<FftHandle> inverse;
  CudaDeviceBuffer<cufftComplex> spectrum;
  CudaDeviceBuffer<Band> bands;
  CudaDeviceBuffer<Span> spans;
  CudaDeviceBuffer<float> powers;
  CudaDeviceBuffer<double> parts, mean;
  bool submitted = false;
};

PrestoCuda::PrestoCuda(std::size_t n, double tsamp, int device, cudaStream_t stream,
                       PrestoOutput output)
    : impl_(std::make_unique<Impl>(n, tsamp, device, stream, output)) {}

PrestoCuda::~PrestoCuda() {
  int previous = 0;
  const bool restore_device = cudaGetDevice(&previous) == cudaSuccess;
  if (cudaSetDevice(impl_->device) == cudaSuccess && impl_->submitted) {
    (void)cudaStreamSynchronize(impl_->stream);
  }
  impl_.reset();
  if (restore_device) (void)cudaSetDevice(previous);
}

std::size_t PrestoCuda::bytes() const { return impl_->total_bytes; }

std::size_t PrestoCuda::fft_work_bytes() const { return impl_->work_bytes; }

void PrestoCuda::allocate() {
  auto& s = *impl_;
  s.work = CudaDeviceBuffer<std::byte>(s.work_bytes);
  if (s.work.size() != 0) {
    check_fft(cufftSetWorkArea(s.forward.value, s.work.data()), "bind PRESTO R2C work area");
    if (s.inverse) {
      check_fft(cufftSetWorkArea(s.inverse->value, s.work.data()), "bind PRESTO C2R work area");
    }
  }
  s.spectrum = CudaDeviceBuffer<cufftComplex>(s.bins);
  upload(s.bands, s.geometry.bands);
  upload(s.spans, s.geometry.spans);
  s.powers = CudaDeviceBuffer<float>(s.bands.size());
  s.parts = CudaDeviceBuffer<double>(s.nparts);
  s.mean = CudaDeviceBuffer<double>(1);
  s.geometry = {};
}

void PrestoCuda::enqueue_whitening(const float* row, float* fft_input, int* status) {
  auto& s = *impl_;
  s.submitted = true;
  auto* spec = s.spectrum.data();
  const int blocks = (s.n - 1) / kThreads + 1;
  sum_parts<<<s.nparts, kThreads, 0, s.stream>>>(row, s.n, s.parts.data());
  check(cudaGetLastError(), "PRESTO partial sums");
  reduce_mean<<<1, kThreads, 0, s.stream>>>(s.parts.data(), s.nparts, s.n, s.mean.data());
  check(cudaGetLastError(), "PRESTO mean");
  demean<<<blocks, kThreads, 0, s.stream>>>(row, fft_input, s.n, s.mean.data());
  check(cudaGetLastError(), "PRESTO demean");
  check_fft(cufftExecR2C(s.forward.value, fft_input, spec), "execute PRESTO R2C");
  estimate_bands<<<s.bands.size(), kBandThreads, 0, s.stream>>>(
      spec, s.bands.data(), s.powers.data(), status);
  check(cudaGetLastError(), "PRESTO band powers");
  scale_spectrum<<<s.spans.size(), kBandThreads, 0, s.stream>>>(
      spec, s.n, s.spans.data(), s.powers.data(), status);
  check(cudaGetLastError(), "PRESTO spectrum scale");
}

void PrestoCuda::enqueue(float* row, int* status) {
  auto& s = *impl_;
  if (!s.inverse) throw std::logic_error("PRESTO was prepared for spectrum output");
  auto* spec = s.spectrum.data();
  auto* real = s.n % 2 == 0 ? row : reinterpret_cast<float*>(spec);
  enqueue_whitening(row, real, status);
  check_fft(cufftExecC2R(s.inverse->value, spec, real), "execute PRESTO C2R");
  const int blocks = (s.n - 1) / kThreads + 1;
  restore<<<blocks, kThreads, 0, s.stream>>>(real, row, s.n, status);
  check(cudaGetLastError(), "PRESTO inverse scale");
}

PrestoSpectrum PrestoCuda::enqueue_spectrum(const float* row, int* status) {
  auto& s = *impl_;
  if (s.inverse) throw std::logic_error("PRESTO was prepared for time-series output");
  auto* spec = s.spectrum.data();
  enqueue_whitening(row, reinterpret_cast<float*>(spec), status);
  const int parts = (s.bins - 2) / kItems + 1;
  sum_spectral_power<<<parts, kThreads, 0, s.stream>>>(spec, s.bins, s.parts.data());
  check(cudaGetLastError(), "PRESTO spectral power");
  set_spectral_scale<<<1, kThreads, 0, s.stream>>>(
      spec, s.parts.data(), parts, s.n, s.mean.data(), status);
  check(cudaGetLastError(), "PRESTO spectral normalisation");
  return {spec, s.mean.data()};
}

void PrestoCuda::mark_synchronized() noexcept { impl_->submitted = false; }

}  // namespace gaffa::detail
