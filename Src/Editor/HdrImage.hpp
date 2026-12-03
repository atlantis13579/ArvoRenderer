#pragma once

#include "Editor/Types.hpp"
#include <filesystem>
#include <memory>

namespace Arvo::Editor
{
// Radiance RGBE and PFM are stored as linear RGBA; RGBA8 is display-only.
[[nodiscard]] std::shared_ptr<const ImageAsset> LoadFloatingPointImage(const std::filesystem::path& path);
}
