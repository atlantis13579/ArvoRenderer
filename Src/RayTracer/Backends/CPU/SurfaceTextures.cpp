#include "SurfaceTextures.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace Arvo::RayTracing::Cpu
{
namespace
{
std::array<float, 4> DataTexture(const Scene& scene, uint32_t index, Float2 uv, bool radiance = false)
{
    if (index >= scene.Textures.size() || !scene.Textures[index].IsValid() ||
        !std::isfinite(uv.X) || !std::isfinite(uv.Y))
    {
        return {1, 1, 1, 1};
    }
    const RayTexture& texture = scene.Textures[index];
    const float u = uv.X - std::floor(uv.X), v = 1 - uv.Y - std::floor(1 - uv.Y);
    const float x = u * texture.Width - 0.5f, y = v * texture.Height - 0.5f;
    const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    const float tx = x - std::floor(x), ty = y - std::floor(y);
    std::array<float, 4> result{};
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            const uint32_t px = uint32_t((x0 + column + int(texture.Width)) % int(texture.Width));
            const uint32_t py = uint32_t((y0 + row + int(texture.Height)) % int(texture.Height));
            const size_t pixel = (size_t(py) * texture.Width + px) * 4;
            const float weight = (column ? tx : 1 - tx) * (row ? ty : 1 - ty);
            for (unsigned component = 0; component < 4; ++component)
            {
                float value = texture.PixelsRGBA32F ? (*texture.PixelsRGBA32F)[pixel + component]
                                                              : (*texture.PixelsRGBA8)[pixel + component] / 255.f;
                if (radiance && component < 3)
                {
                    value = texture.PixelsRGBA32F ? std::max(0.f, value) :
                        (value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f));
                }
                result[component] += value * weight;
            }
        }
    }
    return result;
}
} // namespace

Float3 SurfaceEmissionTexture(const Scene& scene, uint32_t texture, Float2 uv)
{
    const std::array<float, 4> value = DataTexture(scene, texture, uv, true);
    return {value[0], value[1], value[2]};
}
Float3 SurfaceEmissionValue(const Scene& scene, const Material& material, Float2 uv, bool hasTexCoord)
{
    return hasTexCoord ? Multiply(material.Emission, SurfaceEmissionTexture(scene, material.EmissionTextureIndex, uv))
                       : material.Emission;
}

Material ApplyEmissionTexture(const Scene& scene, Material material, const SurfaceHit& hit)
{
    material.Emission = SurfaceEmissionValue(scene, material, hit.TexCoord, hit.HasTexCoord);
    return material;
}

float SurfaceRoughness(const Scene& scene, const Material& material, const SurfaceHit& hit)
{
    if (!hit.HasTexCoord || material.RoughnessTextureIndex >= scene.Textures.size())
    {
        return material.MicrofacetSlope;
    }
    const float scale = std::clamp(DataTexture(scene, material.RoughnessTextureIndex, hit.TexCoord)[0], 0.f, 1.f);
    const float slope = material.MicrofacetSlope * scale;
    // Keep exact zero as a delta lobe and positive mapped slopes representable.
    return slope > 0 ? std::max(MinimumMicrofacetSlope, slope) : 0;
}

float SurfaceOpacity(const Scene& scene, const Material& material, Float2 uv)
{
    const float alpha = std::clamp(material.Opacity * DataTexture(scene, material.DiffuseTextureIndex, uv)[3] *
                                   DataTexture(scene, material.OpacityTextureIndex, uv)[0], 0.f, 1.f);
    return material.AlphaCutoff > 0 ? float(alpha >= material.AlphaCutoff) : alpha;
}

bool AcceptSurfaceOpacity(const Scene& scene, const Material& material, Float2 uv, const Ray& ray, float distance)
{
    const float alpha = SurfaceOpacity(scene, material, uv);
    if (alpha >= 1)
    {
        return true;
    }
    if (!(alpha > 0))
    {
        return false;
    }
    // Hash the quantized surface-intrinsic hit position and UV so forward and
    // reverse connections between two vertices evaluate identical visibility.
    const Float3 hitPosition = ray.Origin + ray.Direction * distance;
    const float quantized[5] = {
        std::floor(hitPosition.X * 65536.0f + 0.5f),
        std::floor(hitPosition.Y * 65536.0f + 0.5f),
        std::floor(hitPosition.Z * 65536.0f + 0.5f),
        std::floor(uv.X * 1048576.0f + 0.5f),
        std::floor(uv.Y * 1048576.0f + 0.5f)};
    uint32_t hash = 2166136261u;
    for (float value : quantized)
    {
        uint32_t bits = 0u;
        if (value == 0.0f)
        {
            value = 0.0f;
        }
        std::memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 16777619u;
    }
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16;
    return float(hash & 0xffffffu) * (1.0f / 16777216) < alpha;
}

Float3 TextureNormal(const Scene& scene, const Material& material, Float2 uv, Float3 normal,
                     Float3 tangent, Float3 bitangent)
{
    if (material.NormalTextureIndex >= scene.Textures.size() ||
        !scene.Textures[material.NormalTextureIndex].IsValid())
    {
        return normal;
    }
    tangent = tangent - normal * Dot(normal, tangent);
    if (Dot(tangent, tangent) <= 1.0e-20f)
    {
        return normal;
    }
    tangent = Normalize(tangent);
    const float orientation = Dot(Cross(normal, tangent), bitangent) < 0 ? -1.f : 1.f;
    bitangent = Cross(normal, tangent) * orientation;
    const std::array<float, 4> texel = DataTexture(scene, material.NormalTextureIndex, uv);
    const Float3 mapped = tangent * ((2 * texel[0] - 1) * material.NormalScale) +
                          bitangent * ((2 * texel[1] - 1) * material.NormalScale) +
                          normal * (2 * texel[2] - 1);
    return Dot(mapped, mapped) > 1.0e-20f ? Normalize(mapped) : normal;
}
} // namespace Arvo::RayTracing::Cpu
