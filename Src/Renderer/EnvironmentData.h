#pragma once
#include "Renderer/RayTracing.h"

namespace Arvo::RayTracing
{
// Immutable sampling tables. Native backends independently invert and evaluate
// these distributions; the host packs the same radiometric input for all devices.
struct EnvironmentDistribution
{
    EnvironmentLight Light;
    std::vector<float> Rows;
    std::vector<float> Columns;
};

Float3 EnvironmentImageTexel(const RayTexture& image, uint32_t x, uint32_t y);
EnvironmentDistribution PrepareEnvironmentDistribution(const EnvironmentLight& light);
bool EnvironmentHasRadiance(const EnvironmentLight& light);

// The texture atlas ends with one reserved environment descriptor. TextureCount
// continues to count material textures. An absent image has a zero-size descriptor.
// Four words immediately before its RGBA32F pixels contain rotation, intensity,
// the row-CDF word offset and the conditional-column-CDF word offset.
inline constexpr uint32_t EnvironmentHeaderWords = 4;
namespace Detail
{
struct PackedRayTextureAtlas;
bool AppendEnvironmentTexture(const EnvironmentLight&, PackedRayTextureAtlas&, std::string& error);
}
}
