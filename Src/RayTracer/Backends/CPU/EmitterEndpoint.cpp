#include "RayTracer/Backends/CPU/EmitterEndpoint.h"
#include "RayTracer/Backends/CPU/SurfaceEmission.h"
#include "SurfaceTextures.h"
#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
// The endpoint combines discrete source selection with this backend's analytic
// or geometric emitted-ray distribution. A null sample consumes its probability;
// never retry another source, which would change the catalog's discrete PMF.
namespace
{
EmissionSource Analytic(const PackedEmitter& value, const EnvironmentDistribution* environment)
{
    EmissionSource source;
    source.Kind = static_cast<EmissionKind>(value.Kind);
    source.Position = value.Origin;
    source.Direction = value.Direction;
    source.Strength = value.Strength;
    source.BackgroundTop = value.BackgroundTop;
    source.BackgroundBottom = value.BackgroundBottom;
    source.Size = {value.Width, value.Height};
    source.Environment = environment;
    return source;
}
SurfaceEmitter Surface(const PackedEmitter& value)
{
    return {value.Kind == EmitterKind::Triangle ? SurfaceEmitterKind::Triangle
                                                : SurfaceEmitterKind::Ellipsoid,
            value.Origin,
            value.AxisX,
            value.AxisY,
            value.AxisZ,
            value.Strength};
}
static_assert(uint32_t(EmitterKind::Environment) == uint32_t(EmissionKind::Environment));
} // namespace
Float2 EmitterTexCoord(const PackedEmitter& source, Float2 variates)
{
    Float2 uv;
    if (source.Kind == EmitterKind::Triangle)
    {
        const float root = std::sqrt(variates.X), a = 1 - root, b = root * (1 - variates.Y), c = root * variates.Y;
        uv = {source.TexCoord0.X * a + source.TexCoord1.X * b + source.TexCoord2.X * c,
              source.TexCoord0.Y * a + source.TexCoord1.Y * b + source.TexCoord2.Y * c};
    }
    else
    {
        uv = {0.5f + variates.Y, 1 - std::acos(std::clamp(1 - 2 * variates.X, -1.f, 1.f)) / 3.14159265358979323846f};
    }
    return uv;
}
float EmitterOpacity(const Scene& appearance, const PackedEmitter& source, Float2 variates)
{
    return source.MaterialIndex < appearance.Materials.size() ?
        SurfaceOpacity(appearance, appearance.Materials[source.MaterialIndex], EmitterTexCoord(source, variates)) : 1;
}
Float3 EmitterTextureScale(const Scene& appearance, const PackedEmitter& source, Float2 variates)
{
    return source.MaterialIndex < appearance.Materials.size() ?
        SurfaceEmissionTexture(appearance, appearance.Materials[source.MaterialIndex].EmissionTextureIndex,
                               EmitterTexCoord(source, variates)) : Float3(1, 1, 1);
}
Float3 EmitterHitValue(const Scene& appearance, const PackedEmitter& source, Float2 uv, bool hasTexCoord)
{
    return hasTexCoord && source.MaterialIndex < appearance.Materials.size() ?
        Multiply(source.Strength, SurfaceEmissionTexture(appearance,
            appearance.Materials[source.MaterialIndex].EmissionTextureIndex, uv)) : source.Strength;
}
EmitterEndpoint SampleEmitterEndpoint(const Scene& appearance, const PreparedEmissionScene& scene, float sourceVariate,
                                      Float2 positionVariates, Float2 directionVariates)
{
    EmitterEndpoint endpoint;
    if (scene.Sources.size() > MaximumUniformEmitters)
        return endpoint;
    const Arvo::RayTracing::EmitterSelection selection = SelectEmitter(scene.Sources, sourceVariate);
    if (!(selection.Probability > 0))
        return endpoint;
    const Arvo::RayTracing::PackedEmitter& source = scene.Sources[selection.Index];
    endpoint.EmitterIndex = selection.Index;
    endpoint.Primitive = source.Primitive;
    endpoint.SelectionProbability = selection.Probability;
    if (source.Kind == EmitterKind::Triangle || source.Kind == EmitterKind::Sphere)
    {
        const float coverage = EmitterOpacity(appearance, source, positionVariates);
        if (!(coverage > 0))
        {
            return endpoint;
        }
        endpoint.Emission = SampleSurfaceEmission(Surface(source), positionVariates, directionVariates);
        const Float3 scale = EmitterTextureScale(appearance, source, positionVariates) * coverage;
        endpoint.Emission.Value = Multiply(endpoint.Emission.Value, scale);
        endpoint.Emission.Weight = Multiply(endpoint.Emission.Weight, scale);
    }
    else
        endpoint.Emission = SampleLightEmission(Analytic(source, scene.Environment.get()), {scene.Center, scene.Radius},
                                                positionVariates, directionVariates);
    endpoint.Emission.Weight = endpoint.Emission.Weight / selection.Probability;
    return endpoint;
}
EmitterEndpointDensity EmitterEndpointPdf(const PreparedEmissionScene& scene, uint32_t index,
                                          Float3 geometricNormal, Float3 direction)
{
    EmitterEndpointDensity density;
    if (scene.Sources.size() > MaximumUniformEmitters)
        return density;
    density.SelectionProbability = EmitterProbability(scene.Sources, index);
    if (!(density.SelectionProbability > 0))
        return density;
    const Arvo::RayTracing::PackedEmitter& source = scene.Sources[index];
    EmissionDensity conditional;
    if (source.Kind == EmitterKind::Triangle || source.Kind == EmitterKind::Sphere)
        conditional = SurfaceEmissionPdf(Surface(source), geometricNormal, direction);
    else
        conditional = LightEmissionPdf(Analytic(source, scene.Environment.get()), {scene.Center, scene.Radius}, direction);
    density.Position = conditional.Position;
    density.Direction = conditional.Direction;
    switch (source.Kind)
    {
    case EmitterKind::Point:
        density.Flags = EmissionValid | EmissionDeltaPosition;
        break;
    case EmitterKind::Directional:
        density.Flags =
            conditional.Position > 0 ? EmissionValid | EmissionDeltaDirection | EmissionInfinite : 0;
        break;
    case EmitterKind::Environment:
        density.Flags = conditional.Position > 0 ? EmissionValid | EmissionInfinite : 0;
        break;
    case EmitterKind::Rectangle:
    case EmitterKind::Triangle:
    case EmitterKind::Sphere:
        density.Flags = conditional.Position > 0 ? EmissionValid : 0;
        break;
    }
    return density;
}
} // namespace Arvo::RayTracing::Cpu
