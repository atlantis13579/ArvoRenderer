#pragma once
#include "Renderer/EmissionCatalog.h"
#include "Renderer/EnvironmentData.h"
#include <algorithm>
#include <cstddef>

namespace Arvo::RayTracing
{
// Shared upload schema and radiometric preparation; native backends own sampling.
// Each row is a 16-byte lane. MSL uses packed_float3; CUDA/HLSL use float3.
inline constexpr uint32_t EmitterCastsShadows = 1, EmitterTwoSided = 2;
struct alignas(16) PackedEmitter
{
    Float3 Origin;
    EmitterKind Kind = EmitterKind::Point;
    Float3 Direction;
    float Width = 0;
    // Analytic Color*Intensity, or material radiance for geometric emitters.
    Float3 Strength;
    float Height = 0;
    Float3 BackgroundTop;
    uint32_t Primitive = InvalidRayPrimitiveIndex;
    Float3 BackgroundBottom;
    uint32_t SourceIndex = 0;
    Float3 AxisX;
    // Geometry instance, or the first enclosing layer for a finite analytic light.
    uint32_t Instance = InvalidEmitterIndex;
    Float3 AxisY;
    uint32_t Flags = 0;
    Float3 AxisZ;
    float SelectionCdf = 0;
    Float2 TexCoord0, TexCoord1, TexCoord2;
    // Surface appearance for geometric emitters, initial medium for finite analytic lights.
    uint32_t MaterialIndex = InvalidRayPrimitiveIndex;
    float SelectionProbability = 0;
};
inline constexpr size_t EmitterLaneBytes = 4 * sizeof(float), EmitterLaneCount = 10;
static_assert(sizeof(PackedEmitter) == EmitterLaneCount * EmitterLaneBytes);
static_assert(offsetof(PackedEmitter, Direction) == EmitterLaneBytes);
static_assert(offsetof(PackedEmitter, Strength) == 2 * EmitterLaneBytes);
static_assert(offsetof(PackedEmitter, BackgroundTop) == 3 * EmitterLaneBytes);
static_assert(offsetof(PackedEmitter, BackgroundBottom) == 4 * EmitterLaneBytes);
static_assert(offsetof(PackedEmitter, AxisX) == 5 * EmitterLaneBytes);
static_assert(offsetof(PackedEmitter, AxisY) == 6 * EmitterLaneBytes);
static_assert(offsetof(PackedEmitter, AxisZ) == 7 * EmitterLaneBytes);

// Analytic groups precede the optional environment. The geometry suffix is
// ordered by virtual primitive ID even across instances and mixed shape types.
inline uint32_t EmitterGroupBegin(const std::vector<PackedEmitter>& sources, EmitterKind group)
{
    const auto it = std::lower_bound(sources.begin(), sources.end(), group,
        [](const PackedEmitter& source, EmitterKind kind) { return source.Kind < kind; });
    return uint32_t(it - sources.begin());
}

inline uint32_t LookupEmitter(const std::vector<PackedEmitter>& sources, bool environment, uint32_t primitive)
{
    if (environment)
    {
        const uint32_t index = EmitterGroupBegin(sources, EmitterKind::Environment);
        return index < sources.size() && sources[index].Kind == EmitterKind::Environment
            ? index : InvalidEmitterIndex;
    }
    if (primitive == InvalidRayPrimitiveIndex)
    {
        return InvalidEmitterIndex;
    }
    // Analytic and environment sources have no primitive and precede every geometry ID.
    const auto it = std::lower_bound(sources.begin(), sources.end(), primitive,
        [](const PackedEmitter& source, uint32_t id) {
            return source.Primitive == InvalidRayPrimitiveIndex || source.Primitive < id;
        });
    return it != sources.end() && it->Primitive == primitive ? uint32_t(it - sources.begin()) : InvalidEmitterIndex;
}

struct RectangleEmitterRange
{
    const std::vector<PackedEmitter>& Sources;

    std::vector<PackedEmitter>::const_iterator begin() const
    {
        return Sources.begin() + EmitterGroupBegin(Sources, EmitterKind::Rectangle);
    }
    std::vector<PackedEmitter>::const_iterator end() const
    {
        return Sources.begin() + EmitterGroupBegin(Sources, EmitterKind::Environment);
    }
};

struct PreparedEmissionScene
{
    Float3 Center;
    float Radius = 0;
    std::vector<PackedEmitter> Sources;
    std::shared_ptr<const EnvironmentDistribution> Environment;

    struct InteriorLink
    {
        uint32_t MaterialIndex, Next;
    };
    std::vector<InteriorLink> Enclosing;
    std::vector<uint32_t> EmitterEnclosingMaterial;

    // Indexing and selection always use Sources.size(). Only the photon
    // upload contains the optional links following the last emitter.
    const std::vector<PackedEmitter>& PhotonRows(std::vector<PackedEmitter>& storage) const;
};
// Populate a power-weighted, quantized CDF without changing catalog order.
void PrepareEmitterDistribution(const Scene& scene, PreparedEmissionScene& prepared);

// Prepare from the same immutable scene snapshot as traversal/material uploads.
// Returned source slots retain catalog order; Primitive is the traversal ID.
namespace Cpu
{
PreparedEmissionScene PrepareEmitters(const Scene& scene,
                                      std::shared_ptr<const EnvironmentDistribution> environment = {});
EmitterSelection SelectEmitter(const std::vector<PackedEmitter>& sources, float variate);
float EmitterProbability(const std::vector<PackedEmitter>& sources, uint32_t index);
}
namespace ComputeEmission
{
PreparedEmissionScene PrepareEmitters(const Scene& scene);
}
namespace CudaEmissionHost
{
PreparedEmissionScene PrepareEmitters(const Scene& scene);
}
namespace DxrEmission
{
PreparedEmissionScene PrepareEmitters(const Scene& scene);
}
namespace MetalEmission
{
PreparedEmissionScene PrepareEmitters(const Scene& scene);
}
} // namespace Arvo::RayTracing
