#include "random_walk.h"
#include "trial_score.h"

#include "gaffa/ffa.h"
#include "gaffa/time_series.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace walk = gaffa_benchmark::random_walk;
namespace {

std::vector<double> dense_precision(std::span<const float> input,
                                    walk::WalkNoise noise) {
  // Independent dense Cholesky reference, for short fixtures only.
  const auto m = input.size() - 1;
  std::vector<double> lower(m * m);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double x = i == j ? noise.step_variance + 2 * noise.white_variance
                        : i == j + 1 ? -noise.white_variance : 0;
      for (std::size_t k = 0; k < j; ++k) x -= lower[i * m + k] * lower[j * m + k];
      lower[i * m + j] = i == j ? std::sqrt(x) : x / lower[j * m + j];
    }
  }
  std::vector<double> u(m);
  for (std::size_t i = 0; i < m; ++i) {
    double x = static_cast<double>(input[i + 1]) - input[i];
    for (std::size_t j = 0; j < i; ++j) x -= lower[i * m + j] * u[j];
    u[i] = x / lower[i * m + i];
  }
  for (std::size_t i = m; i-- > 0;) {
    double x = u[i];
    for (std::size_t j = i + 1; j < m; ++j) x -= lower[j * m + i] * u[j];
    u[i] = x / lower[i * m + i];
  }

  std::vector<double> weighted(input.size());
  for (std::size_t i = 0; i < m; ++i) {
    weighted[i] -= u[i];
    weighted[i + 1] += u[i];
  }
  return weighted;
}

walk::BoxcarTrial make_trial(std::size_t n, std::size_t rows, std::size_t bins,
                            double factor, std::size_t shift,
                            std::size_t width, std::size_t phase) {
  return {.task = {.downsample_factor = factor,
                   .prepared_nsamples = factor == 1.0 ? n : gaffa::downsampled_size(n, factor),
                   .bins = bins,
                   .rows = rows,
                   .rows_eval = rows},
          .shift = shift, .width = width, .phase = phase};
}

double fold_response(std::span<const float> input, const walk::BoxcarTrial& trial) {
  const auto& task = trial.task;
  std::vector<float> downsampled;
  if (task.downsample_factor > 1.0) {
    downsampled = gaffa::downsample_weighted_sum_cpu(input, task.downsample_factor);
    input = downsampled;
  }
  const auto count = task.rows * task.bins;
  std::vector<float> scratch(count), output(count);
  gaffa::ffa_transform_block_cpu(input.first(count), {task.rows, task.bins}, scratch, output);
  const auto profile = std::span(output).subspan(trial.shift * task.bins, task.bins);
  double on = 0.0;
  for (std::size_t i = 0; i < trial.width; ++i) on += profile[(trial.phase + i) % task.bins];
  return on - (static_cast<double>(trial.width) / task.bins) *
                  std::accumulate(profile.begin(), profile.end(), 0.0);
}

std::vector<float> model_noise(std::size_t size, walk::WalkNoise noise) {
  std::vector<float> input(size);
  std::mt19937 random(137);
  std::normal_distribution<double> normal;
  double drift = 0;
  for (auto& sample : input) {
    sample = static_cast<float>(drift + std::sqrt(noise.white_variance) * normal(random));
    drift += std::sqrt(noise.step_variance) * normal(random);
  }
  return input;
}

TEST(RandomWalk, BlockedPrecisionMatchesDenseSolve) {
  for (const std::size_t n : {2, 5, 37, 137}) {
    const auto input = model_noise(n, {2.25, 0.0225});
    for (double q : {0.0, 1e-12, 1e-4, 0.0225, 1.0, 1e4}) {
      const walk::WalkNoise noise{2.25, q};
      const auto expected = dense_precision(input, noise);
      for (const std::size_t block : {1, 2, 9, 16, 32, 256}) {
        SCOPED_TRACE(::testing::Message() << "N=" << n << " q=" << q << " block=" << block);
        auto actual = input;
        walk::apply_walk_precision(actual, noise, block);
        for (std::size_t i = 0; i < n; ++i) EXPECT_NEAR(actual[i], expected[i], 2e-7);
      }
    }
  }
}

TEST(RandomWalk, WorkspaceLimitAndNonfiniteInputDoNotModifySeries) {
  auto input = model_noise(4098, {1.0, 0.01});
  const auto original = input;
  EXPECT_THROW(walk::apply_walk_precision(input, {1.0, 0.01}, 128, 32), std::invalid_argument);
  EXPECT_EQ(input, original);
  const auto bytes = walk::apply_walk_precision(input, {1.0, 0.01}, 128, 4096);
  EXPECT_GT(bytes, 0);
  EXPECT_LE(bytes, 4096);
  input = original;
  input.back() = std::numeric_limits<float>::infinity();
  EXPECT_THROW(walk::apply_walk_precision(input, {1.0, 0.01}, 128), std::invalid_argument);
  EXPECT_EQ(input.front(), original.front());
}

TEST(RandomWalk, WhiteBranchNeedsNoScratchAndRejectsInvalidModel) {
  std::vector<float> input{512, 514, 516, 520};
  EXPECT_EQ(walk::apply_walk_precision(input, {2.0, 0.0}, 4, 0), 0);
  EXPECT_EQ(input, (std::vector<float>{-1.75F, -0.75F, 0.25F, 2.25F}));
  EXPECT_THROW(walk::apply_walk_precision(input, {0.0, 0.0}), std::invalid_argument);
  EXPECT_THROW(walk::apply_walk_precision(input, {1.0, -1.0}), std::invalid_argument);
  EXPECT_THROW(walk::apply_walk_precision(input, {1.0, 1.0}, 0), std::invalid_argument);
}

TEST(RandomWalk, InnovationsFactorTheSamePrecision) {
  for (const std::size_t n : {2, 5, 137}) {
    const auto x = model_noise(n, {0.7, 0.02});
    const auto y = model_noise(n, {2.3, 0.003});
    for (double q : {0.0, 1e-12, 1e-4, 0.2, 1e3}) {
      const walk::WalkNoise model{0.8, q};
      const auto qy = dense_precision(y, model);
      const auto expected = std::inner_product(x.begin(), x.end(), qy.begin(), 0.0);
      auto wx = x;
      auto wy = y;
      walk::whiten_walk_inplace(wx, model);
      walk::whiten_walk_inplace(wy, model);
      const auto actual = std::inner_product(wx.begin(), wx.end(), wy.begin(), 0.0,
          std::plus<>(), [](float a, float b) { return static_cast<double>(a) * b; });
      EXPECT_NEAR(actual, expected, 2e-7 * std::max(1.0, std::abs(expected)));
    }
  }
  std::vector<float> input{1.0F, 5.0F, std::numeric_limits<float>::infinity()};
  EXPECT_THROW(walk::whiten_walk_inplace(input, {1.0, 0.1}), std::invalid_argument);
  EXPECT_EQ(input.front(), 1.0F);
}

TEST(RandomWalk, FitSeparatesWhiteFloorAndRandomWalk) {
  for (const double q : {0.0, 0.000025, 0.001, 0.02}) {
    SCOPED_TRACE(q);
    const auto observation = model_noise(1 << 20, {1.44, q});
    const auto fit = walk::fit_walk_noise(observation);
    EXPECT_NEAR(fit.noise.white_variance, 1.44, 0.19);
    EXPECT_NEAR(fit.noise.step_variance, q, q * 0.22 + 0.000002);
    EXPECT_LT(fit.mean_abs_log_error, 0.14);
    EXPECT_LT(fit.workspace_bytes, 256 * 1024);
  }
}

TEST(RandomWalk, FitRejectsConstantAndShortInput) {
  std::vector<float> input(2048, 17.0F);
  EXPECT_THROW(walk::fit_walk_noise(input), std::invalid_argument);
  EXPECT_THROW(walk::fit_walk_noise(std::span(input).first(127)), std::invalid_argument);
  input.back() = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(walk::fit_walk_noise(input), std::invalid_argument);
}

TEST(RandomWalk, TrialNumeratorMatchesNativeFoldAndEnergyMatchesDenseOracle) {
  for (const std::size_t rows : {1, 2, 3, 8, 9}) {
    for (const double factor : {1.0, 1.25, 2.0, 3.53}) {
      const auto n = static_cast<std::size_t>(std::ceil(rows * 7 * factor)) + 2;
      const auto input = model_noise(n, {0.9, 0.036});
      for (const double q : {0.0, 1e-12, 0.036, 1.0}) {
        const walk::WalkNoise noise{0.9, q};
        auto weighted = input;
        walk::apply_walk_precision(weighted, noise, 11);
        for (const auto shift : {std::size_t{0}, rows / 2, rows - 1}) {
          for (const std::size_t phase : {0, 1, 6}) {
            SCOPED_TRACE(::testing::Message() << "rows=" << rows << " factor=" << factor
                         << " q=" << q << " shift=" << shift << " phase=" << phase);
            const auto trial = make_trial(n, rows, 7, factor, shift, 2, phase);
            const auto score = walk::score_walk_trial(weighted, trial, noise);
            EXPECT_NEAR(score.numerator, fold_response(weighted, trial), 4e-6);
            const auto profile = walk::fold_trial_profile(weighted, trial.task, shift);
            const double on = profile[phase] + profile[(phase + 1) % profile.size()];
            EXPECT_NEAR(score.numerator, on - (2.0 / 7) *
                std::accumulate(profile.begin(), profile.end(), 0.0), 4e-6);

            std::vector<float> h(n);
            walk::add_trial_boxcar(h, trial, 1.0);
            const auto qh = dense_precision(h, noise);
            const double expected = std::inner_product(h.begin(), h.end(), qh.begin(), 0.0);
            EXPECT_NEAR(score.variance, expected, 2e-7 * expected);
          }
        }
      }
    }
  }
}

TEST(RandomWalk, FractionalDownsampleVarianceIsPhaseDependent) {
  const std::vector<float> zeros(2560);
  const auto at = [&](std::size_t phase) {
    return walk::score_walk_trial(zeros, make_trial(2560, 32, 64, 1.25, 0, 1, phase), {});
  };
  EXPECT_DOUBLE_EQ(at(0).variance, 33.375);
  EXPECT_DOUBLE_EQ(at(1).variance, 25.375);
  EXPECT_THROW(at(64), std::invalid_argument);
}

TEST(RandomWalk, TrialAtLastSampleMatchesNativeDownsample) {
  for (const double factor : {1.0, 1.25, 2.0}) {
    const auto n = static_cast<std::size_t>(7 * 8 * factor);
    const auto input = model_noise(n, {});
    const auto trial = make_trial(n, 7, 8, factor, 6, 3, 7);
    EXPECT_NEAR(walk::score_walk_trial(input, trial, {}).numerator,
                fold_response(input, trial), 1e-6);
  }
}

}  // namespace
