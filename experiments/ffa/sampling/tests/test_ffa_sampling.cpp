#include "ffa_sampling.h"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

namespace sampling = gaffa_benchmark::sampling;

TEST(FfaSampling, FindsCheapestCompleteCoverInsteadOfGreedyEdge) {
  const std::vector<sampling::Edge> edges{
      {0, 1, 1.0, 0.98}, {1, 3, 8.0, 0.98},
      {0, 2, 3.0, 0.98}, {2, 3, 2.0, 0.98},
      {0, 3, 7.0, 0.98}};
  EXPECT_EQ(sampling::cheapest_cover(4, edges, 0.95),
            (std::vector<std::size_t>{2, 3}));
}

TEST(FfaSampling, ExcludesConfigurationsOutsideResponseBudget) {
  const std::vector<sampling::Edge> edges{
      {0, 2, 1.0, 0.89}, {0, 1, 2.0, 0.90}, {1, 2, 2.0, 0.95}};
  EXPECT_EQ(sampling::cheapest_cover(3, edges, 0.90),
            (std::vector<std::size_t>{1, 2}));
}

TEST(FfaSampling, RejectsUncoveredFrequencyRange) {
  const std::vector<sampling::Edge> edges{{0, 1, 1.0, 1.0}};
  EXPECT_THROW(sampling::cheapest_cover(3, edges, 0.9), std::runtime_error);
}

TEST(FfaSampling, ReplansWhenCalibrationRejectsTheCheapestEdge) {
  std::vector<sampling::Edge> edges{
      {0, 2, 1.0, 0.95}, {0, 1, 2.0, 0.95}, {1, 2, 2.0, 0.95}};
  EXPECT_EQ(sampling::cheapest_cover(3, edges, 0.9),
            (std::vector<std::size_t>{0}));
  edges[0].retention = 0.8;
  EXPECT_EQ(sampling::cheapest_cover(3, edges, 0.9),
            (std::vector<std::size_t>{1, 2}));
}

TEST(FfaSampling, RejectsMalformedOptimizationInputs) {
  EXPECT_THROW(sampling::cheapest_cover(1, {}, 0.9), std::invalid_argument);
  const std::vector<sampling::Edge> reversed{{1, 0, 1.0, 1.0}};
  EXPECT_THROW(sampling::cheapest_cover(2, reversed, 0.9),
               std::invalid_argument);
  const std::vector<sampling::Edge> bad_cost{
      {0, 1, std::numeric_limits<double>::quiet_NaN(), 1.0}};
  EXPECT_THROW(sampling::cheapest_cover(2, bad_cost, 0.9),
               std::invalid_argument);
  const std::vector<sampling::Edge> bad_response{{0, 1, 1.0, -0.1}};
  EXPECT_THROW(sampling::cheapest_cover(2, bad_response, 0.9),
               std::invalid_argument);
}

TEST(FfaSampling, GaussianResponseIsPeriodicInPulsePhase) {
  EXPECT_NEAR(sampling::gaussian_boxcar_response(0.023, 0.03, -0.01, 0.0),
              sampling::gaussian_boxcar_response(0.023, 0.03, 0.99, 0.0),
              1.0e-12);
}

TEST(FfaSampling, ResponseModelExposesLossOfNarrowPulseResolution) {
  const std::vector<std::size_t> widths{1, 2, 3, 4, 6, 9, 13, 19, 28};
  const double coarse = sampling::gaussian_retention(32, widths, 0.01);
  const double fine = sampling::gaussian_retention(180, widths, 0.01);
  EXPECT_GT(coarse, 0.0);
  EXPECT_LT(coarse, fine);
  EXPECT_LE(fine, 1.0 + 1.0e-12);
  EXPECT_GT(fine, 0.9);
}

TEST(FfaSampling, RejectsInvalidResponseModelInputs) {
  EXPECT_THROW(sampling::gaussian_retention(0, {}, 0.02),
               std::invalid_argument);
  const std::vector<std::size_t> widths{1};
  EXPECT_THROW(sampling::gaussian_retention(32, widths, 0.0),
               std::invalid_argument);
}
