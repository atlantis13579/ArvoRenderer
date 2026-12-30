#pragma once

#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "RayTracer/Backends/CPU/EmitterEndpoint.h"
#include "RayTracer/Backends/CPU/SpectralTransport.h"
#include "RayTracer/Backends/CPU/SurfaceEmission.h"
#include "Renderer/EmitterData.h"

#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
struct UnregisteredGeometricCatalog
{
    uint32_t Begin = 0;
    uint32_t Count = 0;
    double TotalSelectionProbability = 0.0;
};

inline bool IsUnregisteredGeometricEmitter(const Scene& scene, const PackedEmitter& source)
{
    if (source.Kind != EmitterKind::Triangle && source.Kind != EmitterKind::Sphere)
    {
        return false;
    }
    if (source.MaterialIndex >= scene.Materials.size())
    {
        return false;
    }
    return !scene.Materials[source.MaterialIndex].SampledEmitter;
}

inline UnregisteredGeometricCatalog InspectUnregisteredGeometricEmitters(
    const Scene& scene, const PreparedEmissionScene* emitters)
{
    UnregisteredGeometricCatalog catalog{};
    if (emitters == nullptr || emitters->Sources.empty())
    {
        return catalog;
    }
    catalog.Begin = EmitterGroupBegin(emitters->Sources, EmitterKind::Triangle);
    for (size_t i = catalog.Begin; i < emitters->Sources.size(); ++i)
    {
        const PackedEmitter& source = emitters->Sources[i];
        if (IsUnregisteredGeometricEmitter(scene, source) && source.SelectionProbability > 0.0f)
        {
            ++catalog.Count;
            catalog.TotalSelectionProbability += static_cast<double>(source.SelectionProbability);
        }
    }
    return catalog;
}

inline SurfaceEmitter MakeGeometricSurfaceEmitter(const PackedEmitter& source)
{
    return {
        source.Kind == EmitterKind::Triangle ? SurfaceEmitterKind::Triangle : SurfaceEmitterKind::Ellipsoid,
        source.Origin,
        source.AxisX,
        source.AxisY,
        source.AxisZ,
        source.Strength};
}

inline float EffectiveGeometricEmitterSolidAnglePdf(
    const Scene& scene,
    const PreparedEmissionScene* emitters,
    uint32_t primitiveIndex,
    Float3 geometricNormal,
    Float3 origin,
    Float3 target)
{
    if (emitters == nullptr || primitiveIndex == InvalidRayPrimitiveIndex)
    {
        return 0.0f;
    }
    const uint32_t index = LookupEmitter(emitters->Sources, false, primitiveIndex);
    if (index == InvalidEmitterIndex)
    {
        return 0.0f;
    }
    const PackedEmitter& source = emitters->Sources[index];
    if (!IsUnregisteredGeometricEmitter(scene, source) || !(source.SelectionProbability > 0.0f))
    {
        return 0.0f;
    }
    const Float3 offset = target - origin;
    const float distanceSquared = LengthSquared(offset);
    if (!(distanceSquared > RayEpsilon * RayEpsilon) || !std::isfinite(distanceSquared))
    {
        return 0.0f;
    }
    const Float3 direction = offset / std::sqrt(distanceSquared);
    const float emitterCosine = std::abs(Dot(geometricNormal, -direction));
    if (!(emitterCosine > 0.0f))
    {
        return 0.0f;
    }
    const float areaPdf = SurfaceEmissionPdf(MakeGeometricSurfaceEmitter(source), geometricNormal, -direction).Position;
    if (!(areaPdf > 0.0f) || !std::isfinite(areaPdf))
    {
        return 0.0f;
    }
    const UnregisteredGeometricCatalog catalog = InspectUnregisteredGeometricEmitters(scene, emitters);
    if (catalog.Count == 0 || !(catalog.TotalSelectionProbability > 0.0))
    {
        return 0.0f;
    }
    const double selectionFactor = catalog.Count <= 4u
        ? 1.0
        : static_cast<double>(source.SelectionProbability) / catalog.TotalSelectionProbability;
    const double solidAnglePdf = selectionFactor * static_cast<double>(areaPdf) *
        static_cast<double>(distanceSquared) / static_cast<double>(emitterCosine);
    return std::isfinite(solidAnglePdf) && solidAnglePdf > 0.0 ? static_cast<float>(solidAnglePdf) : 0.0f;
}

struct GeometricDirectSample
{
    Float3 Position;
    Float3 Normal;
    Float3 Radiance;
    float SolidAnglePdf = 0.0f;
    bool CastsShadows = true;
    bool Valid = false;
};

inline GeometricDirectSample EvaluateGeometricEmitterProposal(
    const Scene& scene,
    const PackedEmitter& source,
    double selectionProbability,
    Float2 positionVariates,
    Float3 receiverPosition,
    const SpectralPath* spectral)
{
    GeometricDirectSample sample{};
    if (!(selectionProbability > 0.0))
    {
        return sample;
    }
    const float coverage = EmitterOpacity(scene, source, positionVariates);
    if (!(coverage > 0.0f))
    {
        return sample;
    }
    const EmissionSample point = SampleSurfaceEmission(
        MakeGeometricSurfaceEmitter(source), positionVariates, {0.5f, 0.5f});
    if ((point.Flags & EmissionValid) == 0u || !(point.PositionPdf > 0.0f) || !std::isfinite(point.PositionPdf))
    {
        return sample;
    }
    const Float3 offset = point.Origin - receiverPosition;
    const float distanceSquared = LengthSquared(offset);
    if (!(distanceSquared > RayEpsilon * RayEpsilon) || !std::isfinite(distanceSquared))
    {
        return sample;
    }
    const Float3 direction = offset / std::sqrt(distanceSquared);
    const float emitterCosine = std::abs(Dot(point.Normal, -direction));
    if (!(emitterCosine > 0.0f))
    {
        return sample;
    }
    const double solidAnglePdf = selectionProbability * static_cast<double>(point.PositionPdf) *
        static_cast<double>(distanceSquared) / static_cast<double>(emitterCosine);
    if (!(solidAnglePdf > 0.0) || !std::isfinite(solidAnglePdf))
    {
        return sample;
    }
    const Float2 uv = EmitterTexCoord(source, positionVariates);
    const Float3 emitted = spectral != nullptr
        ? spectral->GeometricEmitterRadiance(scene, source, uv)
        : EmitterHitValue(scene, source, uv, true);
    sample.Position = point.Origin;
    sample.Normal = point.Normal;
    sample.Radiance = emitted * coverage;
    sample.SolidAnglePdf = static_cast<float>(solidAnglePdf);
    sample.CastsShadows = (source.Flags & EmitterCastsShadows) != 0u;
    sample.Valid = true;
    return sample;
}

inline bool HasSubmergedEmitter(const PreparedEmissionScene* emitters, uint32_t interiorMaterial)
{
    if (emitters == nullptr || interiorMaterial == InvalidRayPrimitiveIndex)
    {
        return false;
    }
    for (const PackedEmitter& source : emitters->Sources)
    {
        if ((source.Kind == EmitterKind::Point || source.Kind == EmitterKind::Rectangle) &&
            source.MaterialIndex == interiorMaterial)
        {
            return true;
        }
    }
    for (const PreparedEmissionScene::InteriorLink& link : emitters->Enclosing)
    {
        if (link.MaterialIndex == interiorMaterial)
        {
            return true;
        }
    }
    return false;
}
} // namespace Arvo::RayTracing::Cpu
