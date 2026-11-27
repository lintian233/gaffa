#pragma once

#include <cstddef>

namespace gaffa {

struct CoherentSearchRange {
  double period_min = 0.0;
  double period_max = 0.0;
  // One fold depth: 2 * harmonics phase bins. Supported range: [2, 64].
  int harmonics = 16;
  // Must fit at least one phase bin: duty_cycle_max >= 1 / (2 * harmonics).
  double duty_cycle_max = 0.20;
};

// Validates the actual frequency/width grid, including harmonic coverage.
// No CUDA device, stream, or workspace is needed.
void validate_coherent_search_geometry(std::size_t nsamples, double tsamp,
                                       const CoherentSearchRange& range);

}  // namespace gaffa
