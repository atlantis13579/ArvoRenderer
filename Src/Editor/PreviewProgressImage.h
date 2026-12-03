#pragma once

#include "Editor/Types.hpp"

#include <cstdint>
#include <string_view>

namespace Arvo::Editor
{
Image BuildPreviewProgressImage(const Image& previous, std::uint32_t width, std::uint32_t height,
                                std::string_view status, bool active, std::uint32_t animationPhase);
}
