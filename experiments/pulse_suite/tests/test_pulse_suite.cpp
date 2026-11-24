#include "pulse_suite.h"

#include <gtest/gtest.h>

#include <numeric>

namespace suite = gaffa_benchmark::suite;

TEST(PulseSuite, UsesFiniteObservationMeanAndExactWhiteReferenceEnergy) {
  std::vector<float> values{5, 5, 5, 9, 9};
  const auto result = suite::center_template(values, 8);
  EXPECT_NEAR(result.mean, 6.6, 1e-12);
  EXPECT_NEAR(std::accumulate(values.begin(), values.end(), 0.0), 0, 1e-6);
  double score = 0;
  for (const auto x : values) score += result.amplitude * double(x) * x;
  EXPECT_NEAR(score / std::sqrt(result.energy), 8, 1e-12);
}

TEST(PulseSuite, RejectsUnobservableOrNonfiniteTemplates) {
  std::vector<float> constant(4, 3);
  EXPECT_THROW(suite::center_template(constant, 8), std::invalid_argument);
  std::vector<float> invalid{0, std::numeric_limits<float>::infinity()};
  EXPECT_THROW(suite::center_template(invalid, 8), std::invalid_argument);
}

TEST(PulseSuite, OracleSnrUsesColoredNoisePowerAndIgnoresDc) {
  std::vector<std::complex<float>> spectrum(5);
  spectrum.front() = {100, 0};
  spectrum[2] = {4, 3};
  EXPECT_NEAR(suite::oracle_snr(spectrum, 8, 1, 0, 2), 2.5, 1e-12);
  EXPECT_NEAR(suite::oracle_snr(spectrum, 8, 1, 0.25, 2), 2.5 / std::sqrt(2.0), 1e-12);
  EXPECT_NEAR(suite::oracle_snr(spectrum, 8, 1, 0.5, 1), 2.5 / std::sqrt(3.0), 1e-12);
}

TEST(PulseSuite, OracleSnrCountsEvenAndOddSpectrumEndpoints) {
  std::vector<std::complex<float>> spectrum(5);
  spectrum.back() = {8, 0};
  EXPECT_NEAR(suite::oracle_snr(spectrum, 8, 1, 0, 2), std::sqrt(8.0), 1e-12);
  EXPECT_NEAR(suite::oracle_snr(spectrum, 9, 1, 0, 2), std::sqrt(128.0 / 9), 1e-12);
  EXPECT_THROW(suite::oracle_snr(spectrum, 10, 1, 0, 2), std::invalid_argument);
  EXPECT_THROW(suite::oracle_snr(spectrum, 8, 1, -1, 2), std::invalid_argument);
}

TEST(PulseSuite, IntegratesSameSignalWithoutRestoringLostModulation) {
  const std::vector<float> signal{1, -1, 1, -1, 0, 0, 0, 0};
  const auto coarse = suite::integrate(signal, 4);
  EXPECT_EQ(coarse, (std::vector<float>{0, 0}));
  EXPECT_THROW(suite::integrate(signal, 3), std::invalid_argument);
}

TEST(PulseSuite, IntegrationPreservesUnitWhiteNoiseVarianceInExpectation) {
  // Columns of a complete orthogonal +/-1 design have identity covariance.
  double second_moment = 0;
  for (int mask = 0; mask < 16; ++mask) {
    std::vector<float> values;
    for (int bit = 0; bit < 4; ++bit) values.push_back(mask & (1 << bit) ? 1 : -1);
    const double value = suite::integrate(values, 4)[0];
    second_moment += value * value;
  }
  EXPECT_NEAR(second_moment / 16, 1, 1e-12);
}

TEST(PulseSuite, FourierCellsDoNotDependOnFaintBridgesOrMergeChains) {
  const auto grouped = suite::group_peaks({{1.01, 8}, {1.04, 10}, {1.09, 6}, {1.11, 9}}, 10);
  ASSERT_EQ(grouped.size(), 2);
  EXPECT_DOUBLE_EQ(grouped[0].frequency, 1.04);
  EXPECT_DOUBLE_EQ(grouped[0].snr, 10);
  EXPECT_DOUBLE_EQ(grouped[1].snr, 9);
  const auto without_faint = suite::group_peaks({{1.01, 8}, {1.04, 10}, {1.11, 9}}, 10);
  EXPECT_EQ(without_faint.size(), grouped.size());
  EXPECT_DOUBLE_EQ(without_faint[0].frequency, grouped[0].frequency);
}

TEST(PulseSuite, MatchingUsesActualObservationDuration) {
  EXPECT_TRUE(suite::matches(100 + 0.49 / 1800, 100, 1800));
  EXPECT_FALSE(suite::matches(100 + 0.51 / 1800, 100, 1800));
  EXPECT_THROW(suite::group_peaks({{1, 8}}, 0), std::invalid_argument);
}
