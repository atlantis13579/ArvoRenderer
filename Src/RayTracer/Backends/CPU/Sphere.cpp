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
    // Compute the half chord in the local frame. Squaring the distance to
    // the origin first can round a small sphere to a zero-radius point.
    const double x = double(ray.Origin.X) - sphere.Center.X;
    const double y = double(ray.Origin.Y) - sphere.Center.Y;
    const double z = double(ray.Origin.Z) - sphere.Center.Z;
    const double dx = ray.Direction.X, dy = ray.Direction.Y, dz = ray.Direction.Z;
    const double a = dx * dx + dy * dy + dz * dz;
    if (!(a > 0))
    {
        return false;
    }
    const double middle = -(x * dx + y * dy + z * dz) / a;
    const double px = x + middle * dx, py = y + middle * dy, pz = z + middle * dz;
    const double chord = double(sphere.Radius) * sphere.Radius - (px * px + py * py + pz * pz);
    if (!(chord >= 0))
    {
        return false;
    }
    const double halfSpan = std::sqrt(chord / a);
    for (const double delta : {-halfSpan, halfSpan})
    {
        const float distance = float(middle + delta);
        if (!std::isfinite(distance) || distance <= ray.MinDistance || distance >= ray.MaxDistance ||
            distance > hit.Distance || (distance == hit.Distance && primitiveIndex >= hit.PrimitiveIndex))
        {
            continue;
        }
        const Float3 geometricNormal = Normalize(Float3(float((px + delta * dx) / sphere.Radius),
            float((py + delta * dy) / sphere.Radius), float((pz + delta * dz) / sphere.Radius)));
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
        const bool frontFace = delta < 0;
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
