#pragma once

#include "random_walk.h"

#include "gaffa/ffa_plan.h"

#include <vector>

namespace gaffa_benchmark::random_walk {

struct BoxcarTrial {
  gaffa::FfaSearchTask task;
  std::size_t shift;
  std::size_t width;
  std::size_t phase;
};

struct TrialScore {
  double numerator;
  double variance;
  std::size_t template_edges;

  [[nodiscard]] double snr() const;
};

// Scores a single trial on precision-weighted samples. Uses the finite
// original sample window and never materializes a full template or profile.
TrialScore score_walk_trial(std::span<const float> weighted,
                           const BoxcarTrial& trial, WalkNoise noise);

// Computes one trial profile for a targeted probe, without the full transform.
std::vector<float> fold_trial_profile(std::span<const float> input,
                                     const gaffa::FfaSearchTask& task, std::size_t shift);

// Controlled injection of the actual sampled boxcar for a reference trial.
void add_trial_boxcar(std::span<float> data, const BoxcarTrial& trial,
                      double amplitude);

}  // namespace gaffa_benchmark::random_walk
