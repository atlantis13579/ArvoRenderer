#pragma once
#include "CpuTransport.h"
#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
Float3 SurfaceEmissionTexture(const Scene&, uint32_t texture, Float2 uv);
Float3 SurfaceEmissionValue(const Scene&, const Material&, Float2 uv, bool hasTexCoord);
Material ApplyEmissionTexture(const Scene&, Material, const SurfaceHit&);
float SurfaceRoughness(const Scene&, const Material&, const SurfaceHit&);
float SurfaceOpacity(const Scene&, const Material&, Float2 uv);
bool AcceptSurfaceOpacity(const Scene&, const Material&, Float2 uv, const Ray&, float distance);
Float3 TextureNormal(const Scene&, const Material&, Float2 uv, Float3 normal,
                     Float3 tangent, Float3 bitangent);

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
} // namespace Arvo::RayTracing::Cpu
