#pragma once

#include "gaffa/coherent_plan.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gaffa::detail::coherent {

inline constexpr int kCoherentTaps = 16;
inline constexpr int kCoherentFirstTap = 1 - kCoherentTaps / 2;

struct InterpRow {
  int carry = 0;
  struct alignas(8) {
    float x;
    float y;
  } factor{};
  float taps[kCoherentTaps]{};
};

struct Width {
  int bins;
  float inverse_noise;
};

struct FrequencyBand {
  std::uint64_t begin;
  std::uint64_t end;
  std::uint64_t active;
};

struct Geometry {
  double duration;
  double first_bin;
  std::vector<std::int64_t> harmonic_starts;
  std::vector<InterpRow> weights;
  std::vector<FrequencyBand> bands;
  std::vector<Width> widths;
  int width_count;
};

Geometry make_coherent_geometry(std::size_t n, double tsamp,
                                const CoherentSearchRange& range);

}  // namespace gaffa::detail::coherent
