#pragma once

#include "gaffa/cuda_memory.h"
#include "gaffa/ffa.h"
#include "gaffa/ffa_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaffa_benchmark::tiling {

inline void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

inline std::size_t checked_product(std::size_t a, std::size_t b) {
  if (a == 0 || b == 0 || b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::invalid_argument("invalid FFA tiling shape");
  }
  return a * b;
}

inline gaffa::FfaSearchPlan make_plan(gaffa::FfaTransformShape shape) {
  const auto elements = checked_product(shape.rows, shape.bins);
  return {
      .observation = {.nsamples = elements, .tsamp_seconds = 1.0},
      .tasks = {{
          .downsample_factor = 1.0,
          .effective_tsamp = 1.0,
          .prepared_nsamples = elements,
          .bins = shape.bins,
          .rows = shape.rows,
          .rows_eval = shape.rows,
          .period_begin = static_cast<double>(shape.bins),
          .period_end = static_cast<double>(shape.bins) + 1.0,
      }},
      .width_trials = {1},
  };
}

inline int current_device() {
  int result = 0;
  check_cuda(cudaGetDevice(&result), "cudaGetDevice");
  return result;
}

class Stream {
 public:
  Stream() {
    check_cuda(cudaStreamCreateWithFlags(&value_, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");
  }
  ~Stream() { cudaStreamDestroy(value_); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  cudaStream_t get() const noexcept { return value_; }

 private:
  cudaStream_t value_ = nullptr;
};

// Keep the allocation and input fixed so the comparison only changes scheduling.
class Batch {
 public:
  Batch(gaffa::FfaTransformShape shape, std::size_t nseries,
        std::span<const float> input)
      : shape_(shape),
        nseries_(nseries),
        stride_(checked_product(shape.rows, shape.bins)),
        elements_(checked_product(stride_, nseries)),
        program_(make_plan(shape), {.device_id = current_device()},
                 {.series_tile_size = 1}),
        input_(elements_), scratch_(elements_), output_(elements_) {
    if (input.size() != elements_) {
      throw std::invalid_argument("FFA tiling input size mismatch");
    }
    check_cuda(cudaMemcpyAsync(input_.data(), input.data(), input.size_bytes(),
                               cudaMemcpyHostToDevice, stream()),
               "FFA tiling input H2D");
    check_cuda(cudaStreamSynchronize(stream()), "FFA tiling synchronize input");
  }

  cudaStream_t stream() const noexcept { return stream_.get(); }

  void enqueue(std::size_t compute_series) {
    const auto tile = compute_series == 0 ? nseries_ : compute_series;
    const int device = program_.device_id();
    // Scratch is shared by successive tiles, ordered on one stream.
    for (std::size_t begin = 0; begin < nseries_;) {
      const auto count = std::min(tile, nseries_ - begin);
      gaffa::ffa_transform_block_cuda(
          program_, 0, 0,
          {.data = input_.data() + begin * stride_, .nseries = count,
           .nsamples = stride_, .stride = stride_, .shape = shape_,
           .device_id = device},
          {.data = scratch_.data(), .nseries = count, .stride = stride_,
           .shape = shape_, .device_id = device},
          {.data = output_.data() + begin * stride_, .nseries = count,
           .stride = stride_, .shape = shape_, .device_id = device},
          {.device_id = device, .stream = stream(),
           .synchronize_after_call = false});
      begin += count;
    }
  }

  std::vector<float> download() {
    std::vector<float> output(elements_);
    check_cuda(cudaMemcpyAsync(output.data(), output_.data(),
                               elements_ * sizeof(float),
                               cudaMemcpyDeviceToHost, stream()),
               "FFA tiling output D2H");
    check_cuda(cudaStreamSynchronize(stream()), "FFA tiling synchronize output");
    return output;
  }

 private:
  gaffa::FfaTransformShape shape_;
  std::size_t nseries_;
  std::size_t stride_;
  std::size_t elements_;
  gaffa::CudaFfaProgram program_;
  gaffa::CudaDeviceBuffer<float> input_, scratch_, output_;
  Stream stream_;
};

inline std::vector<float> transform_cpu(std::span<const float> input,
                                        gaffa::FfaTransformShape shape) {
  const auto stride = checked_product(shape.rows, shape.bins);
  if (input.empty() || input.size() % stride != 0) {
    throw std::invalid_argument("FFA tiling input size mismatch");
  }
  std::vector<float> result(input.size());
  std::vector<float> scratch(stride);
  for (std::size_t offset = 0; offset < input.size(); offset += stride) {
    gaffa::ffa_transform_block_cpu(input.subspan(offset, stride), shape, scratch,
                                   std::span(result).subspan(offset, stride));
  }
  return result;
}

}  // namespace gaffa_benchmark::tiling
