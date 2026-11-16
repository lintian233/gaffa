#pragma once

#include "gaffa/periodic_peak.h"

#include <stdexcept>
#include <utility>

namespace gaffa::detail {

inline void publish_search_diagnostics(SearchDiagnostics value,
                                       SearchDiagnostics* destination) {
  if (destination != nullptr) {
    *destination = std::move(value);
  } else if (!value.complete) {
    throw std::runtime_error(
        value.warnings.empty() ? "Search returned an incomplete result"
                               : value.warnings.front());
  }
}

}  // namespace gaffa::detail
