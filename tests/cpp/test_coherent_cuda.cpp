#include "gaffa/coherent_cuda.h"
#include "gaffa/preprocessing_cuda.h"
#include "gaffa/vector_add.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr double kTsamp = 0.01;
constexpr double kFrequency = 1.073;
constexpr gaffa::CoherentSearchRange kRange{1 / 1.09, 1 / 1.05, 16, 0.20};

TEST(CoherentCuda, RejectsInvalidGeometryBeforePlanning) {
  EXPECT_THROW(gaffa::CudaCoherentProgram(16384, 0, kRange), std::invalid_argument);
  EXPECT_THROW(gaffa::CudaCoherentProgram(15, kTsamp, kRange), std::invalid_argument);
  auto range = kRange;
  range.period_min = kTsamp;
  EXPECT_THROW(gaffa::CudaCoherentProgram(16384, kTsamp, range), std::invalid_argument);
  range = kRange;
  range.harmonics = 65;
  EXPECT_THROW(gaffa::CudaCoherentProgram(16384, kTsamp, range), std::invalid_argument);
  const gaffa::CoherentSearchRange outside{1 / 49.9, 1 / 49.5, 16, 0.2};
  EXPECT_THROW(gaffa::CudaCoherentProgram(17, kTsamp, outside), std::invalid_argument);
}

TEST(CoherentCuda, HostPlannerEnforcesMinimumRepresentableDutyCycle) {
  constexpr std::size_t n = 16384;
  for (const int harmonics : {2, 16, 49, 64}) {
    SCOPED_TRACE(harmonics);
    auto range = kRange;
    range.harmonics = harmonics;
    range.duty_cycle_max = 1.0 / (2 * harmonics);
    EXPECT_NO_THROW(gaffa::validate_coherent_search_geometry(n, kTsamp, range));
    range.duty_cycle_max = std::nextafter(range.duty_cycle_max, 0.0);
    EXPECT_THROW(gaffa::validate_coherent_search_geometry(n, kTsamp, range),
                 std::invalid_argument);
    EXPECT_THROW(gaffa::CudaCoherentProgram(n, kTsamp, range), std::invalid_argument);
  }
}

TEST(CoherentCuda, MatchesCpuBoxcarWithComplexHighestHarmonic) {
  if (!gaffa::cuda_device_count()) GTEST_SKIP();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  constexpr std::size_t n = 2048;
  constexpr double tsamp = 1.0 / 128;
  constexpr double frequency = 4.0;
  constexpr int harmonics = 8;
  constexpr int bins = 2 * harmonics;
  constexpr double pi = std::numbers::pi;
  constexpr gaffa::CoherentSearchRange range{1.0 / 4.001, 1.0 / frequency,
                                              harmonics, 0.20};
  std::mt19937 rng(12);
  std::normal_distribution<float> noise;
  std::vector<float> row(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double phase = i * tsamp * frequency;
    row[i] = noise(rng) + static_cast<float>(0.7 * std::sin(2 * pi * harmonics * phase + 0.5) +
        (std::fmod(phase + 0.08, 1.0) < 0.125 ? 1.8 : 0.0));
  }
  gaffa::CudaDeviceBuffer<float> device(n);
  ASSERT_EQ(cudaMemcpy(device.data(), row.data(), device.bytes(), cudaMemcpyHostToDevice),
            cudaSuccess);
  gaffa::CudaCoherentProgram program(n, tsamp, range, {.frequency_chunk_size = 2});
  const auto peaks = program.search({device.data(), n, 0}, 0);
  ASSERT_EQ(peaks.size(), 1U);
  EXPECT_DOUBLE_EQ(peaks[0].motion.frequency_hz, frequency);

  // Use the independent time-domain PRESTO path, then compute the harmonic
  // DFT, real folded profile and boxcar scores on the CPU without cuFFT.
  gaffa::CudaPreprocessProgram preprocess(gaffa::make_presto_preprocess_plan(tsamp),
                                          {}, {.series_tile_size = 1, .max_nsamples = n});
  gaffa::preprocess_time_series_batch_inplace_cuda(preprocess, {device.data(), 1, n, 0});
  preprocess.synchronize();
  ASSERT_EQ(cudaMemcpy(row.data(), device.data(), device.bytes(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  std::array<std::complex<double>, harmonics + 1> coefficients{};
  for (int h = 1; h <= harmonics; ++h) {
    for (std::size_t i = 0; i < n; ++i) {
      coefficients[h] += static_cast<double>(row[i]) *
                         std::polar(1.0, -2 * pi * h * i * tsamp * frequency);
    }
    coefficients[h] /= std::sqrt(static_cast<double>(n));
  }
  ASSERT_GT(std::abs(coefficients[harmonics].imag()), 1.0);
  std::array<double, bins> profile{};
  for (int phase = 0; phase < bins; ++phase) {
    profile[phase] = (phase % 2 == 0 ? 1 : -1) * coefficients[harmonics].real();
    for (int h = 1; h < harmonics; ++h) {
      profile[phase] += 2 * std::real(coefficients[h] * std::polar(1.0, 2 * pi * h * phase / bins));
    }
  }
  double best_score = 0.0;
  std::size_t best_width = 0;
  std::size_t best_phase = 0;
  for (int width = 1; width <= 3; ++width) {
    double variance = width % 2 ? 0.5 : 0.0;
    for (int h = 1; h < harmonics; ++h) {
      std::complex<double> response{};
      for (int offset = 0; offset < width; ++offset) {
        response += std::polar(1.0, 2 * pi * h * offset / bins);
      }
      variance += 2 * std::norm(response);
    }
    for (int phase = 0; phase < bins; ++phase) {
      double score = 0.0;
      for (int offset = 0; offset < width; ++offset) score += profile[(phase + offset) % bins];
      score /= std::sqrt(variance);
      if (score > best_score) {
        best_score = score;
        best_width = width;
        best_phase = phase;
      }
    }
  }
  EXPECT_NEAR(peaks[0].snr, best_score, 1e-4);
  EXPECT_EQ(peaks[0].boxcar_width_bins, best_width);
  EXPECT_EQ(peaks[0].phase_bin, best_phase);
}

TEST(CoherentCuda, RecoversOffGridPulseAndPreservesInputAcrossChunkSizes) {
  if (!gaffa::cuda_device_count()) GTEST_SKIP();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  for (const std::size_t n : {16384, 16385}) {
    SCOPED_TRACE(n);
    std::mt19937 rng(13);
    std::normal_distribution<float> noise;
    std::vector<float> input(n);
    for (std::size_t i = 0; i < n; ++i) {
      input[i] = noise(rng) + (std::fmod(i * kTsamp * kFrequency + 0.04, 1) < 0.12 ? 0.8F : 0);
    }
    gaffa::CudaDeviceBuffer<float> device(n);
    ASSERT_EQ(cudaMemcpy(device.data(), input.data(), device.bytes(), cudaMemcpyHostToDevice),
              cudaSuccess);
    const gaffa::CudaSpan<const float> row{device.data(), n, 0};
    gaffa::CudaCoherentProgram a(n, kTsamp, kRange, {.frequency_chunk_size = 37});
    gaffa::CudaCoherentProgram b(n, kTsamp, kRange, {.frequency_chunk_size = 512});
    EXPECT_LT(a.workspace_bytes(), b.workspace_bytes());
    const auto peaks = a.search(row, 6);
    const auto other = b.search(row, 6);
    const auto repeat = a.search(row, 6);
    ASSERT_FALSE(peaks.empty());
    ASSERT_EQ(peaks.size(), other.size());
    ASSERT_EQ(peaks.size(), repeat.size());
    const auto strongest = std::ranges::max_element(peaks, {}, &gaffa::PeriodicPeak::snr);
    EXPECT_NEAR(strongest->motion.frequency_hz, kFrequency, 0.5 / (n * kTsamp));
    EXPECT_GT(strongest->snr, 15);
    EXPECT_NEAR(strongest->duty_cycle, 0.12, 0.05);
    EXPECT_TRUE(a.search(row, 1000).empty());
    for (std::size_t i = 0; i < peaks.size(); ++i) {
      const auto& p = peaks[i];
      EXPECT_EQ(p.motion.order, gaffa::MotionOrder::Frequency);
      EXPECT_EQ(p.motion.reference_time_seconds, n * kTsamp / 2);
      EXPECT_DOUBLE_EQ(p.motion.frequency_hz, other[i].motion.frequency_hz);
      EXPECT_FLOAT_EQ(p.snr, repeat[i].snr);
      EXPECT_NEAR(p.snr, other[i].snr, 3e-5);
      EXPECT_EQ(p.boxcar_width_bins, other[i].boxcar_width_bins);
      ASSERT_TRUE(p.phase_bin.has_value());
      EXPECT_LT(*p.phase_bin, p.phase_bins);
      EXPECT_EQ(p.phase_bins, 32u);
      EXPECT_DOUBLE_EQ(p.duty_cycle, double(p.boxcar_width_bins) / p.phase_bins);
      if (i) EXPECT_LT(peaks[i - 1].motion.frequency_hz, p.motion.frequency_hz);
    }
    std::vector<float> readback(n);
    ASSERT_EQ(cudaMemcpy(readback.data(), device.data(), device.bytes(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(input, readback);
  }
}

TEST(CoherentCuda, ChecksBudgetAndRecoversFromBadRows) {
  if (!gaffa::cuda_device_count()) GTEST_SKIP();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  constexpr std::size_t n = 2048;
  EXPECT_THROW(gaffa::CudaCoherentProgram(n, kTsamp, kRange, {.workspace_bytes_limit = 1}),
               std::runtime_error);
  gaffa::CudaCoherentProgram program(n, kTsamp, kRange, {.frequency_chunk_size = 31});
  gaffa::CudaDeviceBuffer<float> data(n);
  std::vector<float> row(n);
  EXPECT_THROW(program.search({row.data(), n, 0}, 6), std::invalid_argument);
  EXPECT_THROW(program.search({data.data(), n - 1, 0}, 6), std::invalid_argument);
  EXPECT_THROW(program.search({data.data(), n, 0}, std::numeric_limits<float>::quiet_NaN()),
               std::invalid_argument);
  ASSERT_EQ(cudaMemset(data.data(), 0, data.bytes()), cudaSuccess);
  EXPECT_THROW(program.search({data.data(), n, 0}, 6), std::invalid_argument);
  std::mt19937 rng(26);
  std::normal_distribution<float> noise;
  for (auto& sample : row) sample = noise(rng);
  row.back() = std::numeric_limits<float>::infinity();
  ASSERT_EQ(cudaMemcpy(data.data(), row.data(), data.bytes(), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_THROW(program.search({data.data(), n, 0}, 6), std::invalid_argument);
  row.back() = 0;
  ASSERT_EQ(cudaMemcpy(data.data(), row.data(), data.bytes(), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_TRUE(program.search({data.data(), n, 0}, 100).empty());
}

TEST(CoherentCuda, SelectsOwningDeviceAndRejectsForeignStream) {
  if (gaffa::cuda_device_count() < 2) GTEST_SKIP();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  constexpr std::size_t n = 2048;
  {
    gaffa::CudaCoherentProgram program(n, kTsamp, kRange, {.stream = stream});
    gaffa::CudaDeviceBuffer<float> data(n);
    ASSERT_EQ(cudaMemsetAsync(data.data(), 0, data.bytes(), stream), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    EXPECT_THROW(program.search({data.data(), n, 0}, 6), std::invalid_argument);
    int device = -1;
    EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
    EXPECT_EQ(device, 1);
    EXPECT_THROW(gaffa::CudaCoherentProgram(n, kTsamp, kRange, {.device_id = 1, .stream = stream}),
                 std::invalid_argument);
  }
  int device = -1;
  EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
  EXPECT_EQ(device, 1);
  EXPECT_EQ(cudaSetDevice(0), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

}  // namespace
