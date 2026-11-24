#pragma once

#include "pulse_suite.h"

#include "gaffa/ffa_plan.h"

#include <array>
#include <memory>
#include <span>
#include <string_view>

namespace gaffa_benchmark::suite {

inline constexpr std::array<std::string_view, 3> detection_banks{"boxcar", "extra-widths", "extra-tails"};

struct DetectionSample {
  std::vector<Peak> peaks;
  double kernel_ms = 0;
};

class DetectionProbe {
 public:
  DetectionProbe(const gaffa::FfaSearchPlan& plan, int device);
  ~DetectionProbe();
  std::array<DetectionSample, detection_banks.size()> run(std::span<const float> input, float floor);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

void test_detection_probe();

}  // namespace gaffa_benchmark::suite
