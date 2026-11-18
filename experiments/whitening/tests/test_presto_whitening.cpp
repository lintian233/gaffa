#include "presto_whitening.h"

#include <gtest/gtest.h>

#include <random>

namespace whitening = gaffa_benchmark::whitening;

std::vector<std::complex<float>> presto_reference(
    std::span<const std::complex<float>>, double, int, int, double);

TEST(PrestoWhitening, MatchesPinnedUpstreamAcrossWindowsAndTailLengths) {
  std::mt19937 generator(591);
  std::normal_distribution<float> noise;
  for (const auto size : {7, 8, 9, 13, 16, 17, 31, 99, 100, 101, 103,
                          255, 256, 257, 1024, 4097, 65537}) {
    for (const double end_frequency : {0.001, 6.0, 1000.0}) {
      SCOPED_TRACE(::testing::Message() << size << ", " << end_frequency);
      std::vector<std::complex<float>> spectrum(size);
      for (auto& value : spectrum) value = {10.0F + noise(generator), noise(generator)};
      const auto expected = presto_reference(spectrum, 3600.0, 6, 100, end_frequency);
      whitening::whiten_spectrum(spectrum, 3600.0, {6, 100, end_frequency});
      for (std::size_t i = 0; i < spectrum.size(); ++i) {
        EXPECT_NEAR(spectrum[i].real(), expected[i].real(), 2e-6);
        EXPECT_NEAR(spectrum[i].imag(), expected[i].imag(), 2e-6);
      }
    }
  }
}

TEST(PrestoWhitening, SupportsCustomOddWindowsAndFrequencyTransition) {
  for (int size = 12; size < 500; ++size) {
    std::vector<std::complex<float>> values(size);
    for (int i = 0; i < size; ++i) {
      values[i] = {2.0F + i * 0.01F, 1.0F + std::sin(static_cast<float>(i))};
    }
    auto expected = presto_reference(values, 100, 3, 13, 0.3);
    whitening::whiten_spectrum(values, 100, {3, 13, 0.3});
    for (int i = 0; i < size; ++i) EXPECT_LT(std::abs(values[i] - expected[i]), 3e-6);
  }
}

TEST(PrestoWhitening, PreservesPhasesAndNormalisesNoisePower) {
  std::mt19937 generator(77);
  std::normal_distribution<float> noise;
  std::vector<std::complex<float>> values(100001);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float amplitude = 1.0F + 100.0F / (1.0F + i / 100.0F);
    values[i] = amplitude * std::complex<float>(noise(generator), noise(generator));
  }
  const auto original = values;
  whitening::whiten_spectrum(values, 1000);
  double sum = 0.0;
  for (std::size_t i = 1000; i < values.size() - 100; ++i) {
    sum += std::norm(values[i]);
    EXPECT_NEAR(std::arg(values[i] / original[i]), 0.0, 1e-6);
  }
  EXPECT_NEAR(sum / (values.size() - 1100), 1.0, 0.06);
  EXPECT_EQ(values[0], std::complex<float>(1.0F, 0.0F));
}

TEST(PrestoWhitening, RejectsInvalidInputsWithoutChangingTheSpectrum) {
  std::vector<std::complex<float>> values(100, {2.0F, 1.0F});
  const auto original = values;
  EXPECT_THROW(whitening::whiten_spectrum(values, 0), std::invalid_argument);
  EXPECT_THROW(whitening::whiten_spectrum(values, INFINITY), std::invalid_argument);
  EXPECT_THROW(whitening::whiten_spectrum(values, 1, {1, 100, 6}), std::invalid_argument);
  EXPECT_THROW(whitening::whiten_spectrum(values, 1, {6, 5, 6}), std::invalid_argument);
  EXPECT_THROW(whitening::whiten_spectrum(values, 1, {6, 100, NAN}), std::invalid_argument);
  EXPECT_EQ(values, original);
  EXPECT_THROW(whitening::whiten_spectrum(std::span(values).first(6), 1),
               std::invalid_argument);
  values[30] = {NAN, 0};
  EXPECT_THROW(whitening::whiten_spectrum(values, 1), std::invalid_argument);
  EXPECT_EQ(values[0], original[0]);
  std::fill(values.begin(), values.end(), std::complex<float>{});
  EXPECT_THROW(whitening::whiten_spectrum(values, 1), std::invalid_argument);
}

TEST(PrestoWhitening, ReportsUnsafeUpstreamTailExtrapolation) {
  std::vector<std::complex<float>> values(17, {10, 0});
  std::fill(values.begin() + 7, values.end(), std::complex<float>(0.01F, 0));
  const auto original = values;
  EXPECT_THROW(whitening::whiten_spectrum(values, 100), std::invalid_argument);
  EXPECT_EQ(values, original);
}
