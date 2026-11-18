#include "series_tiling.h"

#include <gtest/gtest.h>

namespace {
namespace tiling = gaffa_benchmark::tiling;

TEST(ExperimentFfaTiling, MicrobatchesMatchFullBatchAndCpu) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "CUDA device is not visible";
  }
  constexpr std::size_t nseries = 7;
  for (const auto shape : {gaffa::FfaTransformShape{.rows = 17, .bins = 31},
                           gaffa::FfaTransformShape{.rows = 97, .bins = 180},
                           gaffa::FfaTransformShape{.rows = 128, .bins = 256},
                           gaffa::FfaTransformShape{.rows = 137, .bins = 511}}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << shape.rows
                                     << " bins=" << shape.bins);
    std::vector<float> input(nseries * shape.rows * shape.bins);
    for (std::size_t i = 0; i < input.size(); ++i) {
      input[i] = static_cast<float>((i * 19 + 5) % 37) - 18.0F;
    }
    const auto expected = tiling::transform_cpu(input, shape);
    tiling::Batch batch(shape, nseries, input);
    batch.enqueue(0);
    const auto baseline = batch.download();
    ASSERT_EQ(baseline, expected);
    for (const auto count : {1U, 2U, 3U, 7U, 8U}) {
      SCOPED_TRACE(::testing::Message() << "compute_series=" << count);
      batch.enqueue(count);
      EXPECT_EQ(batch.download(), baseline);
    }
  }
}
}  // namespace
