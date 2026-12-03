#define ARVO_PREVIEW_SUBSURFACE_ONLY 1
#include "../../../Renderer/DX11SubsurfaceScattering.hlsl"
#undef ARVO_PREVIEW_SUBSURFACE_ONLY

// DragonDemo.cpp authors these waves in meters and scales the room by ten.
// The preview animates the optical normal on the resident water mesh, keeping
// its silhouette and acceleration structures fixed. Offline water is displaced.
float3 PreviewWaterNormal(float3 position, float seconds)
{
    static const float4 waves[5] = {
        float4(.94f, .34f, .013f, 13.1f), float4(-.48f, .88f, .010f, 19.7f),
        float4(.17f, -.98f, .008f, 26.4f), float4(.72f, -.69f, .006f, 34.2f),
        float4(-.86f, -.51f, .004f, 41.5f)};
    static const float speeds[5] = {1.7f, 2.3f, 3.1f, 3.8f, 4.6f};
    float2 slope = 0;
    [loop]
    for (uint index = 0; index < 5; ++index)
    {
        const float4 wave = waves[index];
        const float phase = Random01(0x93ad6b57u ^ ((index + 1u) * 0x9e3779b9u)) * 2 * Pi;
        slope += wave.xy * (wave.z * wave.w * cos(wave.w * dot(wave.xy, position.xz * .1f)
            - speeds[index] * seconds + phase));
    }
    return normalize(float3(-slope.x, 1, -slope.y));
}

WhittedEvents PreviewEvents(SurfaceBsdf original, Payload hit, uint depth)
{
    SurfaceBsdf ideal = original;
    ideal.Material.Optical.x = 0;
    WhittedEvents events = SplitIdealSurface(ideal);
    const bool subsurface = original.Material.Optical.w > 0;
    [loop]
    for (uint index = 0; index < 2; ++index)
    {
        if ((events.Values[index].Event & ScatteringTransmission) == 0)
        {
            continue;
        }
        if (subsurface)
        {
            // The volume response accounts for transmitted energy; its Fresnel
            // reflection remains a traced branch instead of a diffuse substitute.
            events.Values[index] = (SurfaceSample)0;
        }
    }
    return events;
}

float3 PreviewRoughDirection(SurfaceBsdf surface, float3 direction, uint tap)
{
    const float3 helper = abs(direction.y) < .99f ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 tangent = normalize(cross(helper, direction));
    const float3 bitangent = cross(direction, tangent);
    const float angle = (tap + .5f) * (2 * Pi / 3);
    const float3 blurred = normalize(direction + surface.Material.Optical.x *
        (tangent * cos(angle) + bitangent * sin(angle)));
    return dot(blurred, surface.GeometricNormal) < 0 ? blurred : direction;
}

float3 PreviewRectangleArc(float3 a, float3 b)
{
    const float3 axis = cross(a, b);
    const float sine = length(axis);
    return sine > 1.0e-6f ? axis * (atan2(sine, dot(a, b)) / sine) : 0;
}
float PreviewRectangleIrradiance(float3 position, float3 normal, LightData light, bool solidAngle = false)
{
    const float3 helper = abs(light.Direction.y) < .999f ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 tangent = normalize(cross(helper, light.Direction));
    const float3 bitangent = cross(light.Direction, tangent);
    const float3 center = light.Position - position;
    if (dot(normal, center) <= 0)
    {
        return 0;
    }
    const float3 x = tangent * (.5f * light.Width), y = bitangent * (.5f * light.Height);
    const float3 a = NormalizeSafe(center - x - y, normal);
    const float3 b = NormalizeSafe(center + x - y, normal);
    const float3 c = NormalizeSafe(center + x + y, normal);
    const float3 d = NormalizeSafe(center - x + y, normal);
    if (solidAngle)
    {
        return 2 * (atan2(abs(dot(a, cross(b, c))), 1 + dot(a, b) + dot(a, c) + dot(b, c)) +
                    atan2(abs(dot(a, cross(c, d))), 1 + dot(a, c) + dot(a, d) + dot(c, d)));
    }
    // Exact when the emitter lies above the receiver's horizon (the demo's
    // walls and floor). Horizon-crossing receivers use the center-side bound.
    // Four explicit arcs avoid dynamic polygon arrays in the raygen branch stack.
    const float3 integral = PreviewRectangleArc(a, b) + PreviewRectangleArc(b, c) +
        PreviewRectangleArc(c, d) + PreviewRectangleArc(d, a);
    return min(Pi, .5f * abs(dot(normal, integral)));
}

float PreviewThickness(SurfaceBsdf surface, Payload hit, float3 position, inout uint2 rays)
{
    const float fallback = 2 * surface.Material.Optical.w;
    const float3 inward = -surface.Normal;
    IncrementLocalCounter(rays);
    const Payload exit = CastRay(SurfaceOffset(surface, position, inward), inward,
        RayEpsilon, max(fallback * 4, .001f));
    return (exit.Flags & SurfaceHitFlag) != 0 && exit.MaterialIndex == hit.MaterialIndex
        ? max(.001f, asfloat(exit.DistanceBits)) : fallback;
}

float3 PreviewDirect(SurfaceBsdf surface, float3 position, float3 view, float thickness,
                     bool visibilityEnabled, inout uint2 rays)
{
    const bool subsurface = surface.Material.Optical.w > 0;
    const float fresnel = subsurface ? DielectricFresnel(surface.View.z,
        surface.IncidentIndex, surface.TransmittedIndex) : 0;
    float3 result = 0;
    [loop]
    for (uint index = 0; index < LightCount; ++index)
    {
        const LightData light = Lights[index];
        const float3 offset = light.Position - position;
        const float distanceSquared = max(dot(offset, offset), .0001f);
        const float3 direction = light.Type == DirectionalLightType ? light.Direction : offset * rsqrt(distanceSquared);
        float3 incident = light.Color * light.Intensity;
        float projected = max(0, dot(surface.Normal, direction));
        if (light.Type == RectAreaLightType)
        {
            if (dot(light.Direction, position - light.Position) <= 0)
            {
                continue;
            }
            incident /= max(.0001f, light.Width * light.Height);
            if (!subsurface)
            {
                projected = PreviewRectangleIrradiance(position, surface.Normal, light);
            }
            else
            {
                // Integrate the emitter's solid-angle scale at its central
                // direction; wrapping supplies front and back response below.
                incident *= PreviewRectangleIrradiance(position, direction, light, true);
            }
        }
        else if (light.Type == PointLightType)
        {
            incident /= distanceSquared;
        }
        float visible = visibilityEnabled ? WhittedVisibility(surface, position, direction, light.Position,
            light.Type != DirectionalLightType, light.CastShadows != 0, rays) : 1;
        if (subsurface)
        {
            // Finite thickness accounts for the body's own backlit shadow.
            visible = lerp(visible, 1, saturate(-dot(surface.Normal, direction)));
            result += incident * visible * PreviewSubsurfaceResponse(surface.Reflectance *
                surface.Material.ConductorExtinction.w, surface.Material.Optical.w, thickness,
                surface.Material.ConductorIndex.w, dot(surface.Normal, direction), dot(view, direction), fresnel);
        }
        else
        {
            result += surface.Reflectance * incident * (visible * projected / Pi);
        }
    }
    return result;
}

float3 PreviewIndirect(SurfaceBsdf surface, float3 position, inout uint2 rays)
{
    const uint first = (LensPadding1 >> 16) - 1u;
    if (first >= MaterialCount || MaterialCount - first < 6)
    {
        return surface.Reflectance * Background(surface.Normal);
    }
    const float3 n = surface.Normal;
    float3 irradiance = 0;
    irradiance += Materials[first + 0].Specular.xyz * (1 + n.x) * (1 + n.x);
    irradiance += Materials[first + 1].Specular.xyz * (1 - n.x) * (1 - n.x);
    irradiance += Materials[first + 2].Specular.xyz * (1 + n.y) * (1 + n.y);
    irradiance += Materials[first + 3].Specular.xyz * (1 - n.y) * (1 - n.y);
    irradiance += Materials[first + 4].Specular.xyz * (1 + n.z) * (1 + n.z);
    irradiance += Materials[first + 5].Specular.xyz * (1 - n.z) * (1 - n.z);
    return surface.Reflectance * irradiance / 8;
}

float PreviewWaterCaustic(float3 position)
{
    // Both wave shading and focusing use the pool's undeformed local X.
    position.x -= LensRadius;
    if ((LensPadding1 & 0xffffu) == 0 || position.y > 6.8f || abs(position.x) > 11 || position.z < 10.5f || position.z > 27.5f)
    {
        return 1;
    }
    // Approximate refractive focusing with the wave-normal map's local area
    // compression. This moves with the same wave phases as the water shading.
    const float h = .08f;
    const float3 nx0 = PreviewWaterNormal(position - float3(h, 0, 0), FocusDistance);
    const float3 nx1 = PreviewWaterNormal(position + float3(h, 0, 0), FocusDistance);
    const float3 nz0 = PreviewWaterNormal(position - float3(0, 0, h), FocusDistance);
    const float3 nz1 = PreviewWaterNormal(position + float3(0, 0, h), FocusDistance);
    const float depth = max(0, 6.8f - position.y) * .25f;
    const float2 dx = (nx1.xz - nx0.xz) * (depth / (2 * h));
    const float2 dz = (nz1.xz - nz0.xz) * (depth / (2 * h));
    const float determinant = (1 + dx.x) * (1 + dz.y) - dx.y * dz.x;
    return clamp(.65f / max(.15f, abs(determinant)), .4f, 4);
}

float3 PreviewLighting(SurfaceBsdf original, SurfaceBsdf ideal, WhittedEvents events,
    Payload hit, float3 position, float3 view, inout uint2 rays, SampleContext samples,
    uint depth, float3 absorption)
{
    const bool subsurface = original.Material.Optical.w > 0;
    if (original.Material.Model == MaterialDiffuse && all(original.Reflectance == 0))
    {
        return 0;
    }
    if (original.Material.Model != MaterialDiffuse && !subsurface)
    {
        return WhittedPhysicalLighting(ideal, events, position, rays, samples, depth, absorption);
    }
    const float thickness = subsurface ? PreviewThickness(original, hit, position, rays) : 0;
    float3 result = PreviewDirect(original, position, view, thickness, true, rays) * PreviewWaterCaustic(position);
    result += PreviewIndirect(original, position, rays) * (subsurface ? .6f : 1);
    if (subsurface)
    {
        result += WhittedPhysicalLighting(ideal, events, position, rays, samples, depth, absorption);
    }
    return result;
}
