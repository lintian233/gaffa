#pragma once

#include "config.h"

#include <filesystem>

namespace gaffa_search {

// Parses the v2 document; validate the effective configuration after applying
// CLI path overrides. YAML paths are relative to the document directory.
Config load_yaml_config(const std::filesystem::path& path);

}  // namespace gaffa_search
