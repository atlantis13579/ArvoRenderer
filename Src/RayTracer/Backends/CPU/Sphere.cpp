#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "SurfaceTextures.h"
#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
// The full quadratic a*t*t + 2*halfB*t + c = 0 is required for
// affine ray instancing: normalizing a transformed direction changes t.
// https://pbr-book.org/4ed/Shapes/Spheres
bool IntersectSphere(const Scene& scene, const Sphere &sphere, uint32_t primitiveIndex, const Ray &ray, SurfaceHit &hit)
{
    const Float3 offset = ray.Origin - sphere.Center;
    const float directionScale =
        std::max({std::abs(ray.Direction.X), std::abs(ray.Direction.Y), std::abs(ray.Direction.Z)});
    if (directionScale == 0.0f)
        return false;
    const Float3 direction = ray.Direction / directionScale;
    const float directionLengthSquared = Dot(direction, direction);
    const float halfB = Dot(offset, direction);
    const float c = Dot(offset, offset) - sphere.Radius * sphere.Radius;
    const float discriminant = halfB * halfB - directionLengthSquared * c;
    if (discriminant < 0.0f)
        return false;
    const float root = std::sqrt(discriminant);
    // Choose the non-cancelling root, then recover the other from their product.
    const float stableRoot = -halfB - std::copysign(root, halfB);
    float nearRoot = stableRoot / directionLengthSquared;
    float farRoot = stableRoot == 0.0f ? nearRoot : c / stableRoot;
    if (nearRoot > farRoot)
        std::swap(nearRoot, farRoot);
    for (float candidate : {nearRoot, farRoot})
    {
        const float distance = candidate / directionScale;
        if (!std::isfinite(distance) || distance <= ray.MinDistance || distance >= ray.MaxDistance ||
            distance > hit.Distance || (distance == hit.Distance && primitiveIndex >= hit.PrimitiveIndex))
        {
            continue;
        }
        const Float3 position = ray.Origin + ray.Direction * distance;
        const Float3 geometricNormal = Normalize(position - sphere.Center);
        const Float2 uv{0.5f + std::atan2(geometricNormal.Z, geometricNormal.X) / (2 * Pi),
                        1 - std::acos(std::clamp(geometricNormal.Y, -1.f, 1.f)) / Pi};
        Float3 normal = geometricNormal;
        if (sphere.MaterialIndex < scene.Materials.size())
        {
            const Material& material = scene.Materials[sphere.MaterialIndex];
            if (!AcceptSurfaceOpacity(scene, material, uv, ray, distance))
            {
                continue;
            }
            const Float3 tangent{-geometricNormal.Z, 0, geometricNormal.X};
            normal = TextureNormal(scene, material, uv, normal, tangent, Cross(tangent, normal));
        }
        if (Dot(normal, ray.Direction) > 0.0f)
        {
            normal = -normal;
        }
        hit.Distance = distance;
        hit.PrimitiveIndex = primitiveIndex;
        hit.Normal = normal;
        hit.GeometricNormal = geometricNormal;
        hit.FrontFace = Dot(geometricNormal, direction) < 0.0f;
        hit.Color = Float3(1.0f, 1.0f, 1.0f);
        hit.TexCoord = uv;
        hit.HasTexCoord = true;
        hit.SourceTriangle = nullptr;
        hit.Barycentric = {};
        hit.MaterialIndex = sphere.MaterialIndex;
        return true;
    }
    return false;
}

} // namespace Arvo::RayTracing::Cpu
