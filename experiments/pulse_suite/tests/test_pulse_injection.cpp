#include "pulse_injection.h"

#include <gtest/gtest.h>

namespace injection = gaffa_benchmark::injection;

TEST(PulseInjection, PreservesMeanFluxForAllBroadeningModels) {
  for (const auto dm : {0.0, 300.0, 3000.0}) {
    for (const auto tau : {0.0, 0.01, 1.0}) {
      const auto h = injection::profile_harmonics(
          {.dm_true = dm, .dm_trial = dm + 0.5, .scatter_seconds = tau,
           .second_height = 0.7, .second_phase = 0.5}, {}, 0.0001, 32);
      EXPECT_NEAR(h[0].real(), 1.0, 2e-14);
      EXPECT_NEAR(h[0].imag(), 0.0, 2e-14);
    }
  }
}

TEST(PulseInjection, ZeroDmAndScatteringMatchIntrinsicSampleIntegratedPulse) {
  const injection::Pulse p{.period = 0.2, .duty_fwhm = 0.05};
  const auto values = injection::profile_harmonics(p, {}, 0.0001, 50);
  for (std::size_t h = 0; h < values.size(); ++h) {
    const auto expected = injection::intrinsic_harmonic(p, h) *
        injection::sinc(std::numbers::pi * h * 0.0001 / p.period);
    EXPECT_LT(std::abs(values[h] - expected), 2e-14);
  }
}

TEST(PulseInjection, PeriodicExponentialHasAnalyticTransferWithoutTruncatedTails) {
  const injection::Pulse p{.period = 0.1, .scatter_seconds = 0.3};
  const injection::Band band{.low_mhz = 1499.999999, .high_mhz = 1500.000001, .channels = 1};
  const auto actual = injection::profile_harmonics(p, band, 0.0001, 10);
  for (std::size_t h = 1; h < actual.size(); ++h) {
    const double omega = 2 * std::numbers::pi * h / p.period;
    const auto expected = injection::intrinsic_harmonic(p, h) *
        injection::sinc(omega * 0.0001 / 2) / std::complex<double>(1, omega * 0.3);
    EXPECT_LT(std::abs(actual[h] - expected), 2e-14);
  }
}

TEST(PulseInjection, ScatteringMatchesIndependentWrappedTimeDomainIntegral) {
  constexpr double period = 0.1;
  constexpr std::size_t intervals = 65536;
  const injection::Band band{.low_mhz = 1499.999999, .high_mhz = 1500.000001, .channels = 1};
  for (const double tau : {0.001, 0.03, 0.3}) {
    const injection::Pulse p{.period = period, .scatter_seconds = tau};
    const auto actual = injection::profile_harmonics(p, band, 1e-8, 8);
    const double dt = period / intervals;
    const double normalization = tau * -std::expm1(-period / tau);
    for (std::size_t h = 1; h < actual.size(); ++h) {
      std::complex<double> integral{};
      for (std::size_t i = 0; i < intervals; ++i) {
        const double t = (i + 0.5) * dt;
        const double density = std::exp(-t / tau) / normalization;
        integral += density * dt * std::polar(1.0, -2 * std::numbers::pi * h * t / period);
      }
      const auto response = actual[h] / injection::intrinsic_harmonic(p, h) /
          injection::sinc(std::numbers::pi * h * 1e-8 / period);
      EXPECT_LT(std::abs(response - integral), 2e-6);
    }
  }
}

TEST(PulseInjection, AbsoluteDmBroadensEvenWhenTrialDmIsCorrect) {
  const auto intrinsic = injection::profile_harmonics({}, {}, 0.0001, 100);
  const auto broadened = injection::profile_harmonics(
      {.dm_true = 3000, .dm_trial = 3000}, {}, 0.0001, 100);
  double original_power = 0, broadened_power = 0;
  for (std::size_t h = 1; h < intrinsic.size(); ++h) {
    original_power += std::norm(intrinsic[h]);
    broadened_power += std::norm(broadened[h]);
  }
  EXPECT_LT(broadened_power, original_power);
}

TEST(PulseInjection, BroadeningNeverRestoresLostHarmonicAmplitude) {
  for (const double dm : {0.0, 1000.0, 3000.0}) {
    for (const double tau : {0.0, 0.01, 1.0}) {
      const injection::Pulse p{.period = 0.1, .duty_fwhm = 0.005,
          .dm_true = dm, .dm_trial = dm + 0.5, .scatter_seconds = tau};
      const auto actual = injection::profile_harmonics(p, {}, 0.0001, 128);
      for (std::size_t h = 1; h < actual.size(); ++h) {
        const double intrinsic = std::abs(injection::intrinsic_harmonic(p, h) *
            injection::sinc(std::numbers::pi * h * 0.0001 / p.period));
        EXPECT_LE(std::abs(actual[h]), intrinsic + 1e-13);
      }
    }
  }
}

TEST(PulseInjection, ResidualDmProducesExpectedChannelDelaySign) {
  injection::Pulse p{.period = 0.2, .dm_true = 100, .dm_trial = 90};
  const injection::Band band{.low_mhz = 1199.999999, .high_mhz = 1200.000001, .channels = 1};
  const auto actual = injection::profile_harmonics(p, band, 0.0001, 10);
  const double delay = 4148.808 * 10 * (1.0 / (1200 * 1200) - 1.0 / (1500 * 1500));
  for (std::size_t h = 1; h < actual.size(); ++h) {
    const double omega = 2 * std::numbers::pi * h / p.period;
    const auto expected = injection::intrinsic_harmonic(p, h) *
        injection::sinc(omega * 0.0001 / 2) * std::polar(1.0, -omega * delay);
    EXPECT_LT(std::abs(actual[h] - expected), 1e-12);
  }
}

TEST(PulseInjection, EqualInterpulseCancelsOddHarmonics) {
  const injection::Pulse p{.second_height = 1, .second_phase = 0.5};
  for (std::size_t h = 1; h < 20; h += 2) EXPECT_LT(std::abs(injection::intrinsic_harmonic(p, h)), 1e-14);
  EXPECT_GT(std::abs(injection::intrinsic_harmonic(p, 2)), 0.9);
}

TEST(PulseInjection, RenderRemovesOnlyDcAndPreservesPeriodicPhase) {
  const std::vector<float> flat(128, 1.0F);
  const auto zero = injection::render(flat, {}, 0.01, 1000);
  EXPECT_EQ(injection::energy(zero), 0);
  std::vector<float> profile(128);
  for (std::size_t i = 0; i < profile.size(); ++i) {
    profile[i] = 1 + 0.5 * std::cos(2 * std::numbers::pi * i / profile.size());
  }
  const auto data = injection::render(profile, {.period = 1, .phase = 0.371}, 1.0 / 128, 512);
  for (std::size_t i = 128; i < data.size(); ++i) EXPECT_FLOAT_EQ(data[i], data[i - 128]);
  const double location = (0.5 / 128 - 0.371 + 1) * 128;
  const double fraction = location - std::floor(location);
  const double interpolation_power = 1 - 2 * fraction * (1 - fraction) *
      (1 - std::cos(2 * std::numbers::pi / 128));
  EXPECT_NEAR(injection::energy(data), 64 * interpolation_power, 1e-5);
}

TEST(PulseInjection, DiagnosticFoldIsUncensoredAndOffsetInvariant) {
  std::vector<float> data(128, 2.0F);
  for (std::size_t i = 0; i < data.size(); i += 32) data[i] += 0.1F;
  const std::vector<std::size_t> widths{1};
  const double expected = 0.1 * std::sqrt(4.0 * (1 - 1.0 / 32));
  EXPECT_NEAR(injection::fold_score(data, 0.032, 0.001, 32, widths), expected, 1e-6);
  for (auto& x : data) x += 20;
  EXPECT_NEAR(injection::fold_score(data, 0.032, 0.001, 32, widths), expected, 1e-5);
}

TEST(PulseInjection, RejectsInvalidModelAndRenderInputs) {
  EXPECT_THROW(injection::profile_harmonics({.dm_true = -1}, {}, 0.001, 32), std::invalid_argument);
  EXPECT_THROW(injection::profile_harmonics({.scatter_seconds = -1}, {}, 0.001, 32), std::invalid_argument);
  EXPECT_THROW(injection::profile_harmonics({.period = NAN}, {}, 0.001, 32), std::invalid_argument);
  EXPECT_THROW(injection::profile_harmonics({}, {.channels = 0}, 0.001, 32), std::invalid_argument);
  EXPECT_THROW(injection::profile_harmonics({}, {}, 0, 32), std::invalid_argument);
  EXPECT_THROW(injection::profile_harmonics({}, {}, 0.001, 1), std::invalid_argument);
  EXPECT_THROW(injection::render({}, {}, 0.001, 128), std::invalid_argument);
  const std::vector<float> invalid(32, NAN);
  EXPECT_THROW(injection::render(invalid, {}, 0.001, 128), std::invalid_argument);
}
