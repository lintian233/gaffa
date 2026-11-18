#include "series_tiling.h"

#include <charconv>
#include <iostream>
#include <string_view>

namespace {
namespace tiling = gaffa_benchmark::tiling;

std::size_t parse_count(std::string_view text) {
  std::size_t result = 0;
  const auto [end, error] = std::from_chars(text.begin(), text.end(), result);
  if (error != std::errc{} || end != text.end()) {
    throw std::invalid_argument("expected a nonnegative integer: " +
                                std::string(text));
  }
  return result;
}

class Event {
 public:
  Event() { tiling::check_cuda(cudaEventCreate(&value), "cudaEventCreate"); }
  ~Event() { cudaEventDestroy(value); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  cudaEvent_t value = nullptr;
};

float time_ms(tiling::Batch& batch, std::size_t tile, const Event& start,
              const Event& stop) {
  tiling::check_cuda(cudaEventRecord(start.value, batch.stream()), "record start");
  batch.enqueue(tile);
  tiling::check_cuda(cudaEventRecord(stop.value, batch.stream()), "record stop");
  tiling::check_cuda(cudaEventSynchronize(stop.value), "synchronize stop");
  float elapsed = 0;
  tiling::check_cuda(cudaEventElapsedTime(&elapsed, start.value, stop.value),
                     "measure FFA tiling");
  return elapsed;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 8) {
      throw std::invalid_argument(
          "usage: gaffa_ffa_tiling_benchmark ROWS BINS NSERIES COMPUTE_SERIES "
          "ITERATIONS WARMUP validate|no-validate");
    }
    const gaffa::FfaTransformShape shape{
        .rows = parse_count(argv[1]), .bins = parse_count(argv[2])};
    const auto nseries = parse_count(argv[3]);
    const auto tile = parse_count(argv[4]);
    const auto iterations = parse_count(argv[5]);
    const auto warmup = parse_count(argv[6]);
    const std::string_view mode = argv[7];
    if (iterations == 0 || (mode != "validate" && mode != "no-validate")) {
      throw std::invalid_argument("invalid iterations or validation mode");
    }
    const auto size = tiling::checked_product(
        tiling::checked_product(shape.rows, shape.bins), nseries);
    std::vector<float> input(size);
    for (std::size_t i = 0; i < size; ++i) {
      input[i] = static_cast<float>(static_cast<int>((i * 17 + 3) % 257) - 128) *
                 0.125F;
    }
    tiling::Batch batch(shape, nseries, input);
    const Event start, stop;
    if (mode == "validate") {
      const auto expected = tiling::transform_cpu(input, shape);
      for (const auto count : {std::size_t{0}, tile}) {
        batch.enqueue(count);
        if (batch.download() != expected) {
          throw std::runtime_error("FFA tiling result differs from CPU transform");
        }
      }
    }
    std::cout << "rows=" << shape.rows << " bins=" << shape.bins
              << " nseries=" << nseries << " compute_series=" << tile << '\n';
    for (std::size_t i = 0; i < warmup; ++i) {
      (void)time_ms(batch, 0, start, stop);
      (void)time_ms(batch, tile, start, stop);
    }
    for (std::size_t i = 0; i < iterations; ++i) {
      const auto full_ms = time_ms(batch, 0, start, stop);
      const auto tiled_ms = time_ms(batch, tile, start, stop);
      std::cout << "iteration=" << i << " full_ms=" << full_ms
                << " tiled_ms=" << tiled_ms << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
