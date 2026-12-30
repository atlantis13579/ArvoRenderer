#include "SurfaceTextures.h"
#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "EnvironmentMap.h"
#include "RayTracer/Backends/CPU/SurfaceScattering.h"
#include "RayTracer/Backends/CPU/InteriorAbsorption.h"
#include "RayTracer/Backends/CPU/GeometricDirectLighting.h"
#include "RectLightIntersection.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace Arvo::RayTracing::Cpu
{
namespace
{
bool IsBlack(Float3 value)
{
    return value.X == 0 && value.Y == 0 && value.Z == 0;
}
// Whitted's direct term uses deterministic area quadrature. Ideal events instead
// connect each specular direction to a rectangle with its discrete branch weight.
// These connections own registered emitter hits after physical continuations.
Float3 PhysicalDirect(const Scene &scene, const SceneAccelerator &accelerator, Float3 position,
                      const SurfaceBsdf &bsdf, const std::array<SurfaceSample, 2> &branches,
                      const RenderSettings &settings, AtomicStatistics &statistics,
                      const CancellationProbe &cancellation, const SampleContext& samples, uint32_t depth,
                      Float3 currentAbsorption)
{
    Float3 result;
    struct VisibleCallable
    {
        const Scene& scene;
        const RenderSettings& settings;
        const SurfaceBsdf& bsdf;
        Float3& position;
        const SceneAccelerator& accelerator;
        AtomicStatistics& statistics;

        float operator()(Float3 direction, const Float3 *endpoint, bool shadows) const
        {
            if (!shadows || !settings.ShadowsEnabled || settings.ShadowStrength <= 0)
            {
                return 1.0f;
            }
            Ray shadow;
            shadow.Origin = bsdf.Offset(position, direction);
            shadow.Direction = direction;
            shadow.MinDistance = RayEpsilon;
            shadow.MaxDistance = MaximumRayDistance;
            if (endpoint)
            {
                const Float3 offset = *endpoint - shadow.Origin;
                const float distance = std::sqrt(Dot(offset, offset));
                shadow.MaxDistance = distance - RayEpsilon;
                if (shadow.MaxDistance <= shadow.MinDistance)
                {
                    return 1.0f;
                }
                shadow.Direction = offset / distance;
            }
            uint64_t tests = 0;
            const bool blocked = accelerator.Occluded(shadow, tests) ||
                                 OccludedRectLights(scene, shadow, tests);
            statistics.ShadowRays.fetch_add(1, std::memory_order_relaxed);
            statistics.PrimitiveTests.fetch_add(tests, std::memory_order_relaxed);
            return blocked ? 1 - std::clamp(settings.ShadowStrength, 0.0f, 1.0f) : 1;
        }
    };
    const VisibleCallable visible{scene, settings, bsdf, position, accelerator, statistics};
    struct AccumulateCallable
    {
        const SurfaceBsdf& bsdf;
        Float3& result;
        const VisibleCallable& visible;
        Float3 currentAbsorption;
        Float3 position;

        void operator()(Float3 direction, Float3 radiance, const Float3 *endpoint, bool shadows,
                                    float weight) const
        {
            const Arvo::RayTracing::Cpu::SurfaceEvaluation evaluation = bsdf.Evaluate(direction, true);
            if (IsBlack(evaluation.Value))
            {
                return;
            }
            const float solidDistance = endpoint
                ? std::sqrt(Dot(*endpoint - position, *endpoint - position))
                : 0.0f;
            radiance = Multiply(radiance, InteriorTransmittance(
                bsdf.ConnectionAbsorption(direction, currentAbsorption), solidDistance));
            result = result + Multiply(evaluation.Value, radiance) *
                                  (bsdf.Cosine(direction) * weight * visible(direction, endpoint, shadows));
        }
    };
    const AccumulateCallable accumulate{bsdf, result, visible, currentAbsorption, position};
    for (const Arvo::RayTracing::DirectionalLight &light : scene.DirectionalLights)
    {
        if (cancellation && cancellation())
            return result;
        accumulate(Normalize(light.DirectionToLight), light.Color * light.Intensity, nullptr,
                   light.CastShadows, 1);
    }
    for (const Arvo::RayTracing::PointLight &light : scene.PointLights)
    {
        if (cancellation && cancellation())
            return result;
        const Float3 offset = light.Position - position;
        const float squaredDistance = Dot(offset, offset);
        if (squaredDistance <= RayEpsilon * RayEpsilon)
            continue;
        accumulate(offset / std::sqrt(squaredDistance), light.Color * (light.Intensity / squaredDistance),
                   &light.Position, light.CastShadows, 1);
    }
    for (const Arvo::RayTracing::RectAreaLight &light : scene.RectAreaLights)
    {
        if (cancellation && cancellation())
            return result;
        const float area = light.Size.X * light.Size.Y;
        if (area <= 0 || light.Intensity <= 0)
            continue;
        const Float3 normal = Normalize(light.Direction);
        const Float3 helper = std::abs(normal.Y) < BasisParallelThreshold ? Float3(0, 1, 0) : Float3(1, 0, 0);
        const Float3 tangent = Normalize(Cross(helper, normal)), bitangent = Cross(normal, tangent);
        const Float3 radiance = light.Color * (light.Intensity / area);
        if (bsdf.IsDelta())
        {
            for (const Arvo::RayTracing::Cpu::SurfaceSample &branch : branches)
            {
                if (branch.Event == ScatteringNone || branch.Pdf <= 0)
                    continue;
                const float emitterCosine = Dot(normal, -branch.Direction);
                if (emitterCosine <= 0)
                    continue;
                const float distance = Dot(position - light.Position, normal) / emitterCosine;
                if (distance <= RayEpsilon)
                    continue;
                const Float3 endpoint = position + branch.Direction * distance;
                const Float3 offset = endpoint - light.Position;
                if (std::abs(Dot(offset, tangent)) > light.Size.X * 0.5f ||
                    std::abs(Dot(offset, bitangent)) > light.Size.Y * 0.5f)
                    continue;
                const Float3 beam = InteriorTransmittance(
                    bsdf.ConnectionAbsorption(branch.Direction, currentAbsorption), distance);
                result = result + Multiply(branch.Weight, Multiply(radiance, beam)) *
                                      (branch.Pdf * visible(branch.Direction, &endpoint, light.CastShadows));
            }
            continue;
        }
        for (uint32_t index = 0; index < AreaLightSamples; ++index)
        {
            const float u = (float(index % AreaLightStrataPerAxis) + 0.5f) / AreaLightStrataPerAxis - 0.5f;
            const float v = (float(index / AreaLightStrataPerAxis) + 0.5f) / AreaLightStrataPerAxis - 0.5f;
            const Float3 endpoint =
                light.Position + tangent * (u * light.Size.X) + bitangent * (v * light.Size.Y);
            const Float3 offset = endpoint - position;
            const float squaredDistance = Dot(offset, offset);
            if (squaredDistance <= RayEpsilon * RayEpsilon)
                continue;
            const Float3 direction = offset / std::sqrt(squaredDistance);
            const float emitterCosine = Dot(normal, -direction);
            if (emitterCosine > 0)
                accumulate(direction, radiance, &endpoint, light.CastShadows,
                           area * emitterCosine / (AreaLightSamples * squaredDistance));
        }
    }
    if (samples.Environment && scene.Environment.Image.IsValid())
    {
        if (bsdf.IsDelta())
        {
            for (const SurfaceSample& branch : branches)
            {
                if (branch.Event != ScatteringNone && branch.Pdf > 0)
                {
                    result = result + Multiply(branch.Weight,
                        EnvironmentRadiance(scene.Environment, branch.Direction)) *
                        (branch.Pdf * visible(branch.Direction, nullptr, true));
                }
            }
        }
        else
        {
            float pdf = 0;
            const Float3 direction = SampleEnvironment(*samples.Environment,
                Sample2D(samples, (depth + 1u) * BounceSeedMultiplier ^ 0x454e564cu), pdf);
            if (pdf > 0)
            {
                accumulate(direction, EnvironmentRadiance(scene.Environment, direction), nullptr, true, 1 / pdf);
            }
        }
    }
    if (!bsdf.IsDelta())
    {
        const UnregisteredGeometricCatalog geomCatalog =
            InspectUnregisteredGeometricEmitters(scene, samples.Emitters);
        if (geomCatalog.Count > 0)
        {
            for (size_t i = geomCatalog.Begin; i < samples.Emitters->Sources.size(); ++i)
            {
                const PackedEmitter& source = samples.Emitters->Sources[i];
                if (!IsUnregisteredGeometricEmitter(scene, source) || !(source.SelectionProbability > 0.0f))
                {
                    continue;
                }
                const uint32_t quadratureCount = geomCatalog.Count <= 4u ? AreaLightSamples : 1u;
                for (uint32_t s = 0; s < quadratureCount; ++s)
                {
                    const Float2 uv = quadratureCount > 1u
                        ? Float2((float(s % AreaLightStrataPerAxis) + 0.5f) / AreaLightStrataPerAxis,
                                 (float(s / AreaLightStrataPerAxis) + 0.5f) / AreaLightStrataPerAxis)
                        : Float2(0.375f, 0.625f);
                    const GeometricDirectSample geomSample =
                        EvaluateGeometricEmitterProposal(scene, source, 1.0, uv, position, nullptr);
                    if (!geomSample.Valid)
                    {
                        continue;
                    }
                    const Float3 dir = Normalize(geomSample.Position - position);
                    accumulate(dir, geomSample.Radiance, &geomSample.Position, geomSample.CastsShadows,
                               1.0f / (static_cast<float>(quadratureCount) * geomSample.SolidAnglePdf));
                }
            }
        }
    }
    return result;
}
struct Branch
{
    Ray RayValue;
    Float3 Throughput;
    uint32_t Depth;
    bool IncludeRegisteredEmission;
    uint32_t InteriorMaterial, ParentLayer;
};
} // namespace

// Whitted (1980), "An Improved Illumination Model for Shaded Display".
// A depth-first stack splits ideal dielectric reflection AND transmission.
// Each branch keeps its Fresnel mass: there is no stochastic lobe selection,
// diffuse indirect continuation or roulette. Stack storage grows with depth;
// the number of traced specular branches can still grow exponentially.
Float3 Whitted(const Scene &scene, const SceneAccelerator &accelerator, Ray ray,
               const RenderSettings &settings, AtomicStatistics &statistics,
               const CancellationProbe &cancellation, const SampleContext &samples)
{
    Float3 radiance;
    InteriorLayers layers;
    std::vector<Branch> pending;
    pending.reserve(static_cast<size_t>(settings.MaxReflectionBounces) + 1);
    pending.push_back({ray, {1, 1, 1}, 0, true, samples.CameraInterior, 0});
    while (!pending.empty())
    {
        if (cancellation && cancellation())
            break;
        const Branch branch = pending.back();
        pending.pop_back();
        ray = branch.RayValue;
        SurfaceHit hit;
        uint64_t tests = 0;
        const bool found = accelerator.Intersect(ray, hit, tests);
        float segmentEnd = found ? hit.Distance : ray.MaxDistance;
        bool rectangleFront = false;
        const RectAreaLight* rectangle = IntersectRectLights(scene, ray, segmentEnd, &rectangleFront);
        statistics.PrimitiveTests.fetch_add(tests, std::memory_order_relaxed);
        uint32_t interiorMaterial = branch.InteriorMaterial;
        if (interiorMaterial == ~0u && found && !hit.FrontFace && HasMaterialInterior(scene.Materials[hit.MaterialIndex]))
        {
            interiorMaterial = hit.MaterialIndex;
        }
        const Float3 currentAbsorption = interiorMaterial == InvalidRayPrimitiveIndex ? Float3() :
            scene.Materials[interiorMaterial].InteriorAbsorption;
        const float solidSegment = (found || rectangle != nullptr) ? segmentEnd : 0.0f;
        const Float3 throughput = Multiply(branch.Throughput,
            InteriorTransmittance(currentAbsorption, solidSegment));
        if (rectangle)
        {
            if (rectangleFront && branch.IncludeRegisteredEmission)
            {
                const Float3 color = rectangle->Color;
                const float scale = rectangle->Intensity / (rectangle->Size.X * rectangle->Size.Y);
                radiance = radiance + Multiply(throughput, color * scale);
            }
            continue;
        }
        if (!found)
        {
            if (branch.IncludeRegisteredEmission || !scene.Environment.Image.IsValid())
            {
                radiance = radiance + Multiply(throughput, Background(scene, ray));
            }
            continue;
        }
        const Material material = ApplyEmissionTexture(scene, scene.Materials[hit.MaterialIndex], hit);
        const Float3 surface =
            hit.HasTexCoord
                ? Multiply(hit.Color, SampleDiffuseTexture(scene, material.DiffuseTextureIndex, hit.TexCoord))
                : hit.Color;
        const Float3 position = ray.Origin + ray.Direction * hit.Distance;
        if (material.Model != MaterialModel::Legacy)
        {
            const uint32_t exterior = material.Model == MaterialModel::Dielectric && !hit.FrontFace ?
                CameraParent(layers, branch.ParentLayer, samples.CameraParents) : interiorMaterial;
            const Float3 exteriorAbsorption = exterior == ~0u ? Float3{} :
                scene.Materials[exterior].InteriorAbsorption;
            const SurfaceBsdf bsdf(scene, material, hit, -ray.Direction, surface);
            const std::array<SurfaceSample, 2> events = bsdf.DeltaBranches();
            const Float3 emission =
                branch.IncludeRegisteredEmission || !material.SampledEmitter ? material.Emission : Float3();
            radiance =
                radiance + Multiply(throughput,
                                    emission + PhysicalDirect(scene, accelerator, position, bsdf, events,
                                                              settings, statistics, cancellation, samples, branch.Depth,
                                                              exteriorAbsorption));
            if (branch.Depth == settings.MaxReflectionBounces)
                continue;
            for (const Arvo::RayTracing::Cpu::SurfaceSample &event : events)
            {
                if (event.Event == ScatteringNone || event.Pdf <= 0)
                    continue;
                const Float3 nextThroughput = Multiply(throughput, event.Weight) * event.Pdf;
                if (IsBlack(nextThroughput))
                    continue;
                Ray continuation;
                continuation.Origin = bsdf.Offset(position, event.Direction);
                continuation.Direction = event.Direction;
                continuation.MinDistance = RayEpsilon;
                continuation.MaxDistance = MaximumRayDistance;
                uint32_t nextInterior = interiorMaterial;
                uint32_t nextParent = branch.ParentLayer;
                if ((event.Event & ScatteringTransmission) != 0)
                {
                    CrossCameraInterior(layers, nextInterior, nextParent,
                                        branch.Depth, hit.FrontFace != 0, hit.MaterialIndex, samples.CameraParents);
                }
                pending.push_back({continuation, nextThroughput, branch.Depth + 1, false, nextInterior, nextParent});
                statistics.ReflectionRays.fetch_add(1, std::memory_order_relaxed);
            }
            continue;
        }
        // Preserve the existing demo's Blinn-Phong/mirror convention.
        Float3 direct =
            DirectLighting(scene, accelerator, ray, hit, surface, settings, statistics, cancellation, samples,
                           branch.Depth, DirectLightingModel::LegacyBlinnPhong);
        if (!branch.IncludeRegisteredEmission && material.SampledEmitter)
            direct = direct - material.Emission;
        const float reflectivity = std::clamp(material.Reflectivity, 0.0f, 1.0f);
        radiance = radiance + Multiply(throughput, direct) * (1 - reflectivity);
        if (reflectivity <= 0 || branch.Depth == settings.MaxReflectionBounces)
            continue;
        const Float3 outwardGeometric = hit.FrontFace ? hit.GeometricNormal : -hit.GeometricNormal;
        ray.Direction = Normalize(Reflect(ray.Direction, hit.Normal));
        if (Dot(ray.Direction, outwardGeometric) <= 0.0f)
        {
            continue;
        }
        ray.Origin = position + outwardGeometric * RayEpsilon;
        ray.MinDistance = RayEpsilon;
        ray.MaxDistance = MaximumRayDistance;
        pending.push_back({ray, throughput * reflectivity, branch.Depth + 1, true, interiorMaterial, branch.ParentLayer});
        statistics.ReflectionRays.fetch_add(1, std::memory_order_relaxed);
    }
    return radiance;
}
} // namespace Arvo::RayTracing::Cpu
