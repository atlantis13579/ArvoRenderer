#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "SurfaceTextures.h"
#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
// Moller-Trumbore barycentrics preserve the original ray parameter.
// Scale the parallel threshold with direction length: affine instance rays
// must remain unnormalized so their t agrees with world-space traversal.
// https://pbr-book.org/4ed/Shapes/Triangle_Meshes
constexpr float MinimumTriangleDeterminant = 1.0e-8f;
bool IntersectTriangle(const Scene& scene, const Triangle &triangle, uint32_t primitiveIndex, const Ray &ray, SurfaceHit &hit)
{
    const Float3 edge1 = triangle.Position1 - triangle.Position0;
    const Float3 edge2 = triangle.Position2 - triangle.Position0;
    const float directionScale =
        std::max({std::abs(ray.Direction.X), std::abs(ray.Direction.Y), std::abs(ray.Direction.Z)});
    if (directionScale == 0.0f)
        return false;
    const Float3 direction = ray.Direction / directionScale;
    const Float3 p = Cross(direction, edge2);
    const float determinant = Dot(edge1, p);
    if (std::abs(determinant) < MinimumTriangleDeterminant * std::sqrt(LengthSquared(direction)))
        return false;
    const float inverseDeterminant = 1.0f / determinant;
    const Float3 t = ray.Origin - triangle.Position0;
    const float barycentric1 = Dot(t, p) * inverseDeterminant;
    if (barycentric1 < 0.0f || barycentric1 > 1.0f)
        return false;
    const Float3 q = Cross(t, edge1);
    const float barycentric2 = Dot(direction, q) * inverseDeterminant;
    if (barycentric2 < 0.0f || barycentric1 + barycentric2 > 1.0f)
        return false;
    const float distance = (Dot(edge2, q) * inverseDeterminant) / directionScale;
    if (!std::isfinite(distance) || distance <= ray.MinDistance || distance >= ray.MaxDistance ||
        distance > hit.Distance || (distance == hit.Distance && primitiveIndex >= hit.PrimitiveIndex))
        return false;

    const Float3 geometricNormal = Normalize(Cross(edge1, edge2));
    Float3 normal = geometricNormal;
    if (triangle.SmoothNormals)
    {
        const float barycentric0 = 1.0f - barycentric1 - barycentric2;
        const Float3 smoothNormal = triangle.Normal0 * barycentric0 + triangle.Normal1 * barycentric1 +
                                    triangle.Normal2 * barycentric2;
        if (LengthSquared(smoothNormal) > MinimumDirectionLengthSquared)
            normal = Normalize(smoothNormal);
    }
    const float barycentric0 = 1.0f - barycentric1 - barycentric2;
    const Float2 uv{triangle.TexCoord0.X * barycentric0 + triangle.TexCoord1.X * barycentric1 + triangle.TexCoord2.X * barycentric2,
                    triangle.TexCoord0.Y * barycentric0 + triangle.TexCoord1.Y * barycentric1 + triangle.TexCoord2.Y * barycentric2};
    if (triangle.MaterialIndex < scene.Materials.size())
    {
        const Material& material = scene.Materials[triangle.MaterialIndex];
        if (!AcceptSurfaceOpacity(scene, material, uv, ray, distance))
        {
            return false;
        }
        const Float2 uv1{triangle.TexCoord1.X - triangle.TexCoord0.X, triangle.TexCoord1.Y - triangle.TexCoord0.Y};
        const Float2 uv2{triangle.TexCoord2.X - triangle.TexCoord0.X, triangle.TexCoord2.Y - triangle.TexCoord0.Y};
        const float uvDeterminant = uv1.X * uv2.Y - uv1.Y * uv2.X;
        if (std::abs(uvDeterminant) > 1.0e-20f)
        {
            normal = TextureNormal(scene, material, uv, normal,
                (edge1 * uv2.Y - edge2 * uv1.Y) / uvDeterminant,
                (edge2 * uv1.X - edge1 * uv2.X) / uvDeterminant);
        }
    }
    const bool frontFace = Dot(geometricNormal, direction) < 0.0f;
    const Float3 outwardGeometric = frontFace ? geometricNormal : -geometricNormal;
    if (Dot(normal, outwardGeometric) < 0.0f)
    {
        normal = -normal;
    }
    const Float3 viewDirection = Normalize(-ray.Direction);
    const float viewCosine = Dot(normal, viewDirection);
    if (viewCosine <= 0.0f)
    {
        const Float3 bent = normal - viewDirection * (viewCosine - 1.0e-4f);
        if (LengthSquared(bent) > MinimumDirectionLengthSquared)
        {
            const Float3 candidate = Normalize(bent);
            normal = Dot(candidate, outwardGeometric) > 0.0f ? candidate : outwardGeometric;
        }
        else
        {
            normal = outwardGeometric;
        }
    }
    hit.Distance = distance;
    hit.PrimitiveIndex = primitiveIndex;
    hit.Normal = normal;
    hit.GeometricNormal = geometricNormal;
    hit.FrontFace = frontFace;
    hit.Color =
        triangle.Color0 * barycentric0 + triangle.Color1 * barycentric1 + triangle.Color2 * barycentric2;
    hit.TexCoord = uv;
    hit.MaterialIndex = triangle.MaterialIndex;
    hit.SourceTriangle = &triangle;
    hit.Barycentric = {barycentric1, barycentric2};
    hit.HasTexCoord = true;
    return true;
}

} // namespace Arvo::RayTracing::Cpu
