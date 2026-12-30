#pragma once

#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "Renderer/EmitterData.h"

#include <cmath>

namespace Arvo::RayTracing::Cpu
{
// Analytic area lights block paths on both sides so forward and bidirectional
// integrators agree on back-face occlusion; emission remains one-sided.
inline const RectAreaLight* IntersectRectLights(const Scene& scene, const Ray& ray, float& distance,
                                                bool* outFrontFace = nullptr)
{
    const RectAreaLight* nearest = nullptr;
    bool nearestFront = false;
    for (const RectAreaLight& light : scene.RectAreaLights)
    {
        if (light.Intensity <= 0 || light.Size.X <= 0 || light.Size.Y <= 0)
        {
            continue;
        }
        const Float3 normal = Normalize(light.Direction);
        const float denominator = Dot(normal, ray.Direction);
        if (denominator == 0.0f)
        {
            continue;
        }
        const float t = Dot(light.Position - ray.Origin, normal) / denominator;
        if (!(t > ray.MinDistance && t < ray.MaxDistance && t < distance))
        {
            continue;
        }
        const Float3 offset = ray.Origin + ray.Direction * t - light.Position;
        Float3 tangent;
        Float3 bitangent;
        BuildOrthonormalBasis(normal, tangent, bitangent);
        if (std::abs(Dot(offset, tangent)) <= light.Size.X * 0.5f &&
            std::abs(Dot(offset, bitangent)) <= light.Size.Y * 0.5f)
        {
            distance = t;
            nearest = &light;
            nearestFront = denominator < 0.0f;
        }
    }
    if (outFrontFace != nullptr)
    {
        *outFrontFace = nearestFront;
    }
    return nearest;
}

inline bool OccludedRectLights(const Scene& scene, const Ray& ray, uint64_t& tests)
{
    float limit = ray.MaxDistance;
    for (const RectAreaLight& light : scene.RectAreaLights)
    {
        if (!light.CastShadows || light.Intensity <= 0 || light.Size.X <= 0 || light.Size.Y <= 0)
        {
            continue;
        }
        ++tests;
        const Float3 normal = Normalize(light.Direction);
        const float denominator = Dot(normal, ray.Direction);
        if (denominator == 0.0f)
        {
            continue;
        }
        const float t = Dot(light.Position - ray.Origin, normal) / denominator;
        if (!(t > ray.MinDistance && t < limit))
        {
            continue;
        }
        const Float3 offset = ray.Origin + ray.Direction * t - light.Position;
        Float3 tangent;
        Float3 bitangent;
        BuildOrthonormalBasis(normal, tangent, bitangent);
        if (std::abs(Dot(offset, tangent)) <= light.Size.X * 0.5f &&
            std::abs(Dot(offset, bitangent)) <= light.Size.Y * 0.5f)
        {
            return true;
        }
    }
    return false;
}

// Packed area lights block paths on both sides. Only the radiance evaluation
// is one-sided. Keep a tie with a sampled emitter's proxy surface.
inline bool IntersectRectangle(const PackedEmitter& source, const Ray& ray, float& nearest)
{
    const float denominator = Dot(source.Direction, ray.Direction);
    if (denominator == 0)
    {
        return false;
    }
    const float distance = Dot(source.Direction, source.Origin - ray.Origin) / denominator;
    if (!(distance > ray.MinDistance && distance < ray.MaxDistance && distance <= nearest))
    {
        return false;
    }
    const Float3 axis = std::abs(source.Direction.Y) < BasisParallelThreshold ? Float3(0, 1, 0) : Float3(1, 0, 0);
    const Float3 tangent = Normalize(Cross(axis, source.Direction));
    const Float3 offset = ray.Origin + ray.Direction * distance - source.Origin;
    if (std::abs(Dot(offset, tangent)) > source.Width / 2 ||
        std::abs(Dot(offset, Cross(source.Direction, tangent))) > source.Height / 2)
    {
        return false;
    }
    nearest = distance;
    return true;
}

inline uint32_t ClosestRectangle(const PreparedEmissionScene& emitters, const Ray& ray,
                                 float& nearest, uint64_t& tests)
{
    const std::vector<PackedEmitter>& sources = emitters.Sources;
    const uint32_t end = EmitterGroupBegin(sources, EmitterKind::Environment);
    uint32_t result = InvalidEmitterIndex;
    for (uint32_t i = EmitterGroupBegin(sources, EmitterKind::Rectangle); i < end; ++i)
    {
        ++tests;
        if (IntersectRectangle(sources[i], ray, nearest))
        {
            result = i;
        }
    }
    return result;
}

inline bool OccludedScene(const SceneAccelerator& accelerator, const PreparedEmissionScene& emitters,
                          const Ray& ray, AtomicStatistics& statistics)
{
    uint64_t tests = 0;
    bool blocked = accelerator.Occluded(ray, tests);
    if (!blocked)
    {
        float nearest = ray.MaxDistance;
        for (const PackedEmitter& source : RectangleEmitterRange{emitters.Sources})
        {
            ++tests;
            if (IntersectRectangle(source, ray, nearest))
            {
                blocked = true;
                break;
            }
        }
    }
    statistics.PrimitiveTests.fetch_add(tests, std::memory_order_relaxed);
    return blocked;
}
} // namespace Arvo::RayTracing::Cpu
