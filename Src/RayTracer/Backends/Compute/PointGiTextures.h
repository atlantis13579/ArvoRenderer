#pragma once
#include "Renderer/RayTracing.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace Arvo::RayTracing::ComputePointGi
{
// Host-side texture quadrature for this backend's surface cache.
inline std::array<float, 4> DataTexture(const Scene& scene, uint32_t index, Float2 uv)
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
                const float value = texture.PixelsRGBA32F ? (*texture.PixelsRGBA32F)[pixel + component]
                                                              : (*texture.PixelsRGBA8)[pixel + component] / 255.f;
                result[component] += value * weight;
            }
        }
    }
    return result;
}
inline float SurfaceOpacity(const Scene& scene, const Material& material, Float2 uv)
{
    const float alpha = std::clamp(material.Opacity * DataTexture(scene, material.DiffuseTextureIndex, uv)[3] *
                                   DataTexture(scene, material.OpacityTextureIndex, uv)[0], 0.f, 1.f);
    return material.AlphaCutoff > 0 ? float(alpha >= material.AlphaCutoff) : alpha;
}

inline Float3 TextureNormal(const Scene& scene, const Material& material, Float2 uv, Float3 normal,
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

inline Float3 TriangleTextureNormal(const Scene& scene, const Triangle& triangle, Float2 uv,
                                    float a, float b, float c)
{
    const Float3 edge1 = triangle.Position1 - triangle.Position0;
    const Float3 edge2 = triangle.Position2 - triangle.Position0;
    const Float3 geometry = Normalize(Cross(edge1, edge2));
    const Float3 smooth = triangle.Normal0 * a + triangle.Normal1 * b + triangle.Normal2 * c;
    Float3 normal = triangle.SmoothNormals && Dot(smooth, smooth) > 1.0e-20f ? Normalize(smooth) : geometry;
    const Float2 uv1{triangle.TexCoord1.X - triangle.TexCoord0.X, triangle.TexCoord1.Y - triangle.TexCoord0.Y};
    const Float2 uv2{triangle.TexCoord2.X - triangle.TexCoord0.X, triangle.TexCoord2.Y - triangle.TexCoord0.Y};
    const float determinant = uv1.X * uv2.Y - uv1.Y * uv2.X;
    if (std::abs(determinant) > 1.0e-20f)
    {
        normal = TextureNormal(scene, scene.Materials[triangle.MaterialIndex], uv, normal,
            (edge1 * uv2.Y - edge2 * uv1.Y) / determinant,
            (edge2 * uv1.X - edge1 * uv2.X) / determinant);
    }
    return Dot(normal, geometry) < 0 ? -normal : normal;
}
inline Float2 SphereTextureCoordinates(Float3 normal)
{
    constexpr float pi = 3.14159265358979323846f;
    return {0.5f + std::atan2(normal.Z, normal.X) / (2 * pi),
            1 - std::acos(std::clamp(normal.Y, -1.f, 1.f)) / pi};
}
inline Float3 SphereTextureNormal(const Scene& scene, const Sphere& sphere, Float2 uv, Float3 normal)
{
    const Float3 tangent{-normal.Z, 0, normal.X};
    return TextureNormal(scene, scene.Materials[sphere.MaterialIndex], uv, normal,
                         tangent, Cross(tangent, normal));
}
} // namespace Arvo::RayTracing::ComputePointGi
