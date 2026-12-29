// Cook, Porter and Carpenter (1984), "Distributed Ray Tracing".
// Stochastic area-light quadrature and normalized Phong glossy continuation.
// f=rho*(n+2)/(2*pi)*cos(alpha)^n and p=(n+1)/(2*pi)*cos(alpha)^n;
// the continuation weight is f*cos(theta)/p. Below-surface samples are zero.
// Physical surfaces use this backend's Lambertian and GGX/Fresnel models.
// Diffuse indirect continuation is absent. This is not network distribution.
// Closed dielectric interiors use sampled free flights and HG phase events.
static const uint DirectionalLightType = 0u;
static const uint PointLightType = 1u;
static const uint RectAreaLightType = 2u;
static const float RayEpsilon = 1.0e-4f;


static const float Pi = 3.14159265358979323846f;
static const float MaximumRayDistance = 1.0e30f;
static const float BasisParallelThreshold = 0.999f;
static const uint ThreadsPerGroup = 256;
static const uint AreaLightSamples = 4;
static const uint AreaLightStrataPerAxis = 2;
static const uint ImportanceBit = 1u << 0;
static const uint PixelSeedMultiplier = 9781u;
static const uint SampleSeedMultiplier = 6271u;
static const uint BounceSeedMultiplier = 0x9e3779b9u;
static const uint LightSeedMultiplier = 0x85ebca6bu;
static const uint LightSampleSeedMultiplier = 0xc2b2ae35u;
static const uint SecondDimensionScramble = 0x68bc21ebu;
static const uint LobeSelectionScramble = 0xa511e9b3u;
static const uint DirectBsdfScramble = 0xd1b54a35u;
static const uint NeeBit = 1u << 1;
static const uint MisShift = 3, MisMask = 3, NoMis = 0, PowerMis = 2;

static const uint AvalancheMultiplierA = 0x7feb352du;
static const uint AvalancheMultiplierB = 0x846ca68bu;
static const uint RandomMantissaMask = 0x00ffffffu;
static const float RandomMantissaRange = 16777216.0f;
static const float MinimumDirectionLengthSquared = 1.0e-12f;

#include "Types.hlsl"

#include "MaterialTypes.hlsl"
#include "HomogeneousMedium.hlsl"
#include "SubsurfaceScattering.hlsl"
#define ARVO_PARTICIPATING_MEDIA
#include "ShutterSampling.hlsl"
#include "MotionInterpolation.hlsl"
#include "CameraMotion.hlsl"
cbuffer MediumBlock : register(b1)
{
    MediumParameters ParticipatingMedium;
    MotionExposure CameraExposure;
}

struct PackedTextureDescriptor
{
    uint OffsetTexels;
    uint Width;
    uint Height;
    uint Format;
};

struct PackedLight
{
    float3 Position;
    uint Type;
    float3 Direction;
    float Intensity;
    float3 Color;
    uint CastShadows;
    float Width;
    float Height;
    uint Padding0;
    uint Padding1;
};

ByteAddressBuffer Nodes : register(t0);
StructuredBuffer<uint> PrimitiveRefs : register(t1);
StructuredBuffer<PackedTriangle> Triangles : register(t2);
StructuredBuffer<PackedSphere> Spheres : register(t3);
StructuredBuffer<PackedMaterial> Materials : register(t4);
StructuredBuffer<PackedLight> Lights : register(t5);
StructuredBuffer<PackedTextureDescriptor> Textures : register(t6);
StructuredBuffer<uint> TextureTexels : register(t7);
RWStructuredBuffer<float4> Accumulation : register(u0);
RWStructuredBuffer<uint> SampleCounts : register(u1);
RWStructuredBuffer<uint> OutputPixels : register(u2);
RWByteAddressBuffer Statistics : register(u3);
RWStructuredBuffer<uint> SampleTargets : register(u4);

cbuffer Globals : register(b0)
{
    float3 CameraPosition;
    uint Width;
    float3 CameraForward;
    uint Height;
    float3 CameraRight;
    uint TotalSamples;
    float3 CameraUp;
    uint MaxReflectionBounces;
    float HalfWidth;
    float HalfHeight;
    uint MaterialCount;
    uint LightCount;
    float3 BackgroundTop;
    float AmbientIntensity;
    float3 BackgroundBottom;
    uint NodeCount;
    uint PrimitiveRefCount;
    uint TriangleCount;
    uint SphereCount;
    float ShadowStrength;
    uint PixelBegin;
    uint PixelCount;
    uint SampleBegin;
    uint SampleCount;
    uint GammaCorrection;
    uint GroupCount;
    uint TextureCount;
    uint TextureTexelCount;
    uint FullWidth;
    uint FullHeight;
    uint TileX;
    uint TileY;
    uint Integrator;
    uint TransportFlags;
    uint RouletteStartDepth;
    uint SamplingSequence;
    uint AdaptiveEnabled;
    uint AdaptivePilotSamples;
    uint AdaptiveMinimumSamples;
    uint AdaptivePhase;
    float AdaptiveRelativeError;
    float AdaptiveAbsoluteError;
    uint Acceleration;
    uint InstanceNodeCount;
    float LensRadius;
    float FocusDistance;
    uint SamplingSeed;
    uint CameraInterior;
    uint4 CameraParents[8];
};

uint Hash(uint value)
{
    value ^= value >> 16;
    value *= AvalancheMultiplierA;
    value ^= value >> 15;
    value *= AvalancheMultiplierB;
    value ^= value >> 16;
    return value;
}

float Random01(uint seed)
{
    return float(Hash(seed) & RandomMantissaMask) / RandomMantissaRange;
}

#include "Sequence.hlsl"
#include "InteriorLayers.hlsl"
#include "RectLightIntersection.hlsl"
#include "FilmMoments.hlsl"
#include "Adaptive.hlsl"
#include "ThinLens.hlsl"


int WrapTextureCoordinate(int value, uint size)
{
    const int signedSize = int(size);
    const int wrapped = value % signedSize;
    return wrapped < 0 ? wrapped + signedSize : wrapped;
}

float3 LoadDiffuseTexel(PackedTextureDescriptor descriptor, int x, int y)
{
    const uint offset = descriptor.OffsetTexels +
        (uint(WrapTextureCoordinate(y, descriptor.Height)) * descriptor.Width
        + uint(WrapTextureCoordinate(x, descriptor.Width))) * TextureWordStride(descriptor.Format);
    return TextureReadReflectance(TextureTexels, offset, descriptor.Format);
}

float3 SampleDiffuse(uint textureIndex, float2 texCoord, uint hasTexCoord)
{
    if (hasTexCoord == 0u || textureIndex >= TextureCount)
    {
        return 1.0f.xxx;
    }
    const PackedTextureDescriptor descriptor = Textures[textureIndex];
    if (descriptor.Width == 0u || descriptor.Height == 0u)
    {
        return 1.0f.xxx;
    }
    if (descriptor.Height > TextureTexelCount / descriptor.Width)
    {
        return 1.0f.xxx;
    }
    const uint pixelCount = descriptor.Width * descriptor.Height;
    if (descriptor.OffsetTexels > TextureTexelCount
        || pixelCount > (TextureTexelCount - descriptor.OffsetTexels) / TextureWordStride(descriptor.Format))
    {
        return 1.0f.xxx;
    }
    const float x = frac(texCoord.x) * float(descriptor.Width) - 0.5f;
    const float y = frac(1.0f - texCoord.y) * float(descriptor.Height) - 0.5f;
    const int x0 = int(floor(x));
    const int y0 = int(floor(y));
    const float amountX = x - floor(x);
    const float amountY = y - floor(y);
    const float3 top = lerp(
        LoadDiffuseTexel(descriptor, x0, y0),
        LoadDiffuseTexel(descriptor, x0 + 1, y0),
        amountX);
    const float3 bottom = lerp(
        LoadDiffuseTexel(descriptor, x0, y0 + 1),
        LoadDiffuseTexel(descriptor, x0 + 1, y0 + 1),
        amountX);
    return lerp(top, bottom, amountY);
}

void IncrementCounter(inout uint2 counter)
{
    const uint previousLow = counter.x;
    counter.x += 1u;
    if (counter.x < previousLow)
        counter.y += 1u;
}

uint2 AddCounter(uint2 left, uint2 right)
{
    const uint low = left.x + right.x;
    return uint2(low, left.y + right.y + (low < left.x ? 1u : 0u));
}

void AtomicAddCounter(uint byteOffset, uint2 value)
{
    uint previousLow;
    Statistics.InterlockedAdd(byteOffset, value.x, previousLow);
    const uint carry = previousLow + value.x < previousLow ? 1u : 0u;
    uint ignored;
    Statistics.InterlockedAdd(byteOffset + 4u, value.y + carry, ignored);
}

#include "Bounds.hlsl"
#include "Triangle.hlsl"
#include "Sphere.hlsl"
#include "Traversal.hlsl"
#include "BsdfTypes.hlsl"
#include "Fresnel.hlsl"
#include "Ggx.hlsl"
#include "Diffuse.hlsl"
#include "Conductor.hlsl"
#include "Dielectric.hlsl"
#include "SurfaceScattering.hlsl"
#include "MultipleImportance.hlsl"
#include "Importance.hlsl"
#include "EnvironmentLighting.hlsl"
#include "DirectLighting.hlsl"
#include "VolumeLighting.hlsl"

float3 Background(float3 direction)
{
    const float blend = saturate(direction.y * 0.5f + 0.5f);
    return EnvironmentRadiance(BackgroundBottom, BackgroundTop, direction);
}

float3 LinearToSRGB(float3 color)
{
    color = saturate(color);
    const float3 low = color * 12.92f;
    const float3 high = 1.055f * pow(color, 1.0f / 2.4f) - 0.055f;
    return float3(
        color.r <= 0.0031308f ? low.r : high.r,
        color.g <= 0.0031308f ? low.g : high.g,
        color.b <= 0.0031308f ? low.b : high.b);
}

void AccumulateLightSample(
    float3 lightDirection,
    float3 radiance,
    float visibility,
    float3 surfaceNormal,
    float3 viewDirection,
    float3 diffuse,
    float3 specular,
    float shininess,
    inout float3 direct)
{
    const float directionLengthSquared = dot(lightDirection, lightDirection);
    if (!isfinite(directionLengthSquared) || directionLengthSquared <= MinimumDirectionLengthSquared)
    {
        return;
    }
    const float3 direction = lightDirection * rsqrt(directionLengthSquared);
    const float normalToLight = max(dot(surfaceNormal, direction), 0.0f);
    if (normalToLight <= 0.0f)
    {
        return;
    }
    const float3 visibleRadiance = radiance * saturate(visibility);
    direct += diffuse * visibleRadiance * normalToLight;
    const float3 halfVector = normalize(direction + viewDirection);
    const float specularAmount = pow(
        max(dot(surfaceNormal, halfVector), 0.0f),
        max(shininess, 1.0f));
    direct += specular * visibleRadiance * specularAmount;
}

void AccumulateFiniteLight(
    PackedLight light,
    float3 lightPosition,
    float emitterWeight,
    bool areaEmitter,
    float3 position,
    float3 surfaceNormal,
    float3 viewDirection,
    float3 diffuse,
    float3 specular,
    float shininess,
    inout float3 direct,
    inout uint2 shadowRays,
    inout uint2 primitiveTests, float sceneTime)
{
    if (light.Intensity <= 0.0f || emitterWeight <= 0.0f)
    {
        return;
    }
    const float3 toLight = lightPosition - position;
    const float distanceSquared = dot(toLight, toLight);
    if (!isfinite(distanceSquared)
        || distanceSquared <= RayEpsilon * RayEpsilon)
    {
        return;
    }
    const float distance = sqrt(distanceSquared);
    const float3 directionToLight = toLight / distance;
    const float surfaceCosine =
        max(dot(surfaceNormal, directionToLight), 0.0f);
    if (surfaceCosine <= 0.0f)
    {
        return;
    }
    float emitterCosine = 1.0f;
    if (areaEmitter)
    {
        emitterCosine =
            max(dot(light.Direction, -directionToLight), 0.0f);
        if (emitterCosine <= 0.0f)
        {
            return;
        }
    }

    float visibility = 1.0f;
    if (ShadowStrength > 0.0f && light.CastShadows != 0u)
    {
        RayData shadowRay;
        shadowRay.Origin = position + surfaceNormal * RayEpsilon;
        // Visibility follows the offset-origin segment, excluding the emitter endpoint.
        const float3 shadowOffset = lightPosition - shadowRay.Origin;
        const float shadowDistance = length(shadowOffset);
        shadowRay.MinimumDistance = RayEpsilon;
        shadowRay.MaximumDistance = shadowDistance - RayEpsilon;
        if (shadowRay.MaximumDistance > shadowRay.MinimumDistance)
        {
            shadowRay.Direction = shadowOffset / shadowDistance;
            IncrementCounter(shadowRays);
            HitData shadowHit = (HitData)0;
            shadowHit.Distance = shadowRay.MaximumDistance;
            shadowHit.PrimitiveIndex = InvalidPrimitiveIndex;
            shadowHit.Normal = 0.0f.xxx;
            shadowHit.Color = 1.0f.xxx;
            shadowHit.MaterialIndex = 0u;
            if (IntersectScene(
                    shadowRay,
                    true,
                    shadowHit,
                    primitiveTests, sceneTime))
            {
                visibility = 1.0f - ShadowStrength;
            }
        }
    }
    const float attenuation =
        light.Intensity * emitterCosine * emitterWeight / distanceSquared;
    AccumulateLightSample(
        directionToLight,
        light.Color * attenuation,
        visibility,
        surfaceNormal,
        viewDirection,
        diffuse,
        specular,
        shininess,
        direct);
}

groupshared uint2 PrimaryShared[ThreadsPerGroup];
groupshared uint2 ShadowShared[ThreadsPerGroup];
groupshared uint2 ReflectionShared[ThreadsPerGroup];
groupshared uint2 PrimitiveShared[ThreadsPerGroup];

MediumParameters SubsurfaceInterior(PackedMaterial material)
{
    MediumParameters medium = (MediumParameters)0;
    medium.Enabled = 1;
    medium.Minimum = float3(-MaximumRayDistance, -MaximumRayDistance, -MaximumRayDistance);
    medium.Maximum = float3(MaximumRayDistance, MaximumRayDistance, MaximumRayDistance);
    medium.Anisotropy = material.ConductorIndex.w;
    const float3 albedo = material.AlbedoReflectivity.xyz * material.ConductorExtinction.w;
    medium.Scattering = albedo / material.Optical.w;
    medium.Absorption = (1 - albedo) / material.Optical.w + material.InteriorAbsorption.xyz;
    return medium;
}

[numthreads(ThreadsPerGroup, 1, 1)]
void TracePixelsKernel(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex)
{
    uint2 primaryRays = uint2(0, 0);
    uint2 shadowRays = uint2(0, 0);
    uint2 reflectionRays = uint2(0, 0);
    uint2 primitiveTests = uint2(0, 0);
    if (dispatchThreadId.x < PixelCount)
    {
        const uint pixelIndex = PixelBegin + dispatchThreadId.x;
        const uint x = pixelIndex % Width;
        const uint y = pixelIndex / Width;
        float4 moments = Accumulation[pixelIndex];
        uint completedSamples = SampleCounts[pixelIndex];
        const bool pilot = AdaptiveEnabled != 0u && AdaptivePhase == AdaptivePilotPhase;
        const uint targetSamples = pilot ? AdaptivePilotSamples : SampleTargets[pixelIndex];
        [loop]
        for (uint sampleOffset = 0; sampleOffset < SampleCount; ++sampleOffset)
        {
            const uint sample = SampleBegin + sampleOffset;
            if (sample >= targetSamples)
                break;
            IncrementCounter(primaryRays);
            const SampleContext samples = AdaptiveSamples(x + TileX, y + TileY, sample, targetSamples, pilot);
            float jitterX = 0.5f;
            float jitterY = 0.5f;
            if (targetSamples > 1u || SamplingSequence != IndependentSequence || SamplingSeed != 0)
            {
                const float2 pixelSample = Sample2D(samples, 0u);
                jitterX = pixelSample.x;
                jitterY = pixelSample.y;
            }
            const float u = (float(x + TileX) + jitterX) / float(FullWidth);
            const float v = (float(y + TileY) + jitterY) / float(FullHeight);
            const float screenX = (2.0f * u - 1.0f) * HalfWidth;
            const float screenY = (1.0f - 2.0f * v) * HalfHeight;
            RayData ray;
            ray.Origin = CameraPosition;
            ray.Direction = normalize(CameraForward + CameraRight * screenX + CameraUp * screenY);
            if (LensRadius > 0)
                ApplyThinLens(ray, Sample2D(samples, LensSampleDimension));
            // Cook et al. (1984): sample time independently of film and lens,
            // then freeze that scene observation for glossy and shadow rays.
            float sceneTime = 0;
            if (CameraExposure.Enabled != 0 || CameraExposure.SceneEnabled != 0)
            {
                const float timeSample = CameraExposure.Open == CameraExposure.Close
                    ? 0 : Sample2D(samples, TimeSampleDimension).x;
                const MotionCameraRay exposed = SampleCameraMotion(
                    ray.Origin, ray.Direction, CameraPosition, CameraExposure, timeSample);
                ray.Origin = exposed.Origin;
                ray.Direction = exposed.Direction;
                sceneTime = exposed.SceneTime;
            }
            ray.MinimumDistance = RayEpsilon;
            ray.MaximumDistance = MaximumRayDistance;
            float3 radiance = 0.0f.xxx;
            float3 throughput = 1.0f.xxx;
            bool includeRegisteredEmission = true;
            InteriorLayers layers = (InteriorLayers)0;
            uint parentLayer = 0;
            uint interiorMaterial = CameraInterior;
            [loop]
            for (uint bounce = 0; bounce <= MaxReflectionBounces; ++bounce)
            {
                HitData hit = (HitData)0;
                hit.Distance = ray.MaximumDistance;
                hit.PrimitiveIndex = InvalidPrimitiveIndex;
                hit.Normal = 0.0f.xxx;
                hit.Color = 1.0f.xxx;
                hit.MaterialIndex = 0;
                hit.TexCoord = 0.0f.xx;
                hit.HasTexCoord = 0u;
                const bool found = IntersectScene(ray, false, hit, primitiveTests, sceneTime);
                float segmentEnd = found ? hit.Distance : ray.MaximumDistance;
                const uint rectangle = IntersectRectLights(ray.Origin, ray.Direction, ray.MinimumDistance, segmentEnd);
                if (interiorMaterial == ~0u && found && hit.FrontFace == 0 &&
                    (Materials[hit.MaterialIndex].Optical.w > 0 ||
                     any(Materials[hit.MaterialIndex].InteriorAbsorption.xyz > 0)))
                    interiorMaterial = hit.MaterialIndex;
                if (interiorMaterial != InvalidPrimitiveIndex)
                {
                    const uint FreeFlightScramble = 0x7a4d2e91u, PhaseScramble = 0x3c6ef372u;
                    const uint domain = (bounce + 1u) * BounceSeedMultiplier;
                    const PackedMaterial interior = Materials[interiorMaterial];
                    MediumParameters medium = (MediumParameters)0;
                    SubsurfaceFlight flight;
                    if (interior.Optical.w > 0)
                    {
                        medium = SubsurfaceInterior(interior);
                        flight = SubsurfaceFreeFlight(interior.Optical.w,
                            interior.AlbedoReflectivity.xyz * interior.ConductorExtinction.w,
                            ray.Direction, segmentEnd,
                            Sample2D(samples, domain ^ FreeFlightScramble).x);
                    }
                    else
                    {
                        flight.Weight = 1.0f.xxx;
                        flight.Distance = segmentEnd;
                        flight.Scattered = 0;
                    }
                    throughput *= flight.Weight * exp(-interior.InteriorAbsorption.xyz * flight.Distance);
                    if (all(throughput == 0))
                        break;
                    if (flight.Scattered != 0)
                    {
                        const float3 position = ray.Origin + ray.Direction * flight.Distance;
                        radiance += throughput * VolumeDirectLighting(float3(0, 0, 0), medium, position, ray.Direction,
                            samples, bounce, shadowRays, primitiveTests, 0, sceneTime);
                        if (bounce == MaxReflectionBounces)
                            break;
                        const SubsurfaceDirection phase = SubsurfaceSampleDirection(ray.Direction,
                            medium.Anisotropy, Sample2D(samples, domain ^ PhaseScramble),
                            (TransportFlags & ImportanceBit) != 0);
                        throughput *= phase.Weight;
                        ray.Origin = position;
                        ray.Direction = phase.Direction;
                        ray.MinimumDistance = RayEpsilon;
                        ray.MaximumDistance = MaximumRayDistance;
                        includeRegisteredEmission = false;
                        IncrementCounter(reflectionRays);
                        continue;
                    }
                }
                if (rectangle != ~0u)
                {
                    if (includeRegisteredEmission)
                    {
                        const PackedLight source = Lights[rectangle];
                        const float scale = source.Intensity / (source.Width * source.Height);
                        radiance += throughput * source.Color * scale;
                    }
                    break;
                }
                if (!found)
                {
                    if (includeRegisteredEmission || !HasEnvironmentMap())
                    {
                        radiance += throughput * Background(ray.Direction);
                    }
                    break;
                }
                const PackedMaterial material = ApplyEmissionTexture(Materials[
                    hit.MaterialIndex < MaterialCount ? hit.MaterialIndex : 0], hit.TexCoord, hit.HasTexCoord);
                const float3 surface = hit.Color * SampleDiffuse(
                        material.DiffuseTextureIndex,
                        hit.TexCoord,
                        hit.HasTexCoord);
                const float3 diffuse = surface * material.AlbedoReflectivity.xyz;
                const float3 position = ray.Origin + ray.Direction * hit.Distance;
                const float3 viewDirection = normalize(-ray.Direction);
                if (material.Model != MaterialLegacy)
                {
                    const uint exterior = material.Model == MaterialDielectric && !hit.FrontFace ?
                        CameraParent(layers, parentLayer) : interiorMaterial;
                    const float3 exteriorAbsorption = exterior == ~0u ? 0.0f.xxx :
                        Materials[exterior].InteriorAbsorption.xyz;
                    const SurfaceBsdf surfaceBsdf = MakeSurfaceBsdf(material, hit, viewDirection, surface);
                    const float3 emission = includeRegisteredEmission || material.SampledEmitter == 0u
                        ? material.Emission.xyz : 0.0f.xxx;
                    radiance += throughput * (emission + PhysicalDirectLighting(surfaceBsdf, position,
                        samples, bounce, shadowRays, primitiveTests, 0, sceneTime,
                        interiorMaterial == InvalidPrimitiveIndex ? 0 : Materials[interiorMaterial].Optical.w,
                        exteriorAbsorption));
                    // This estimator has no diffuse indirect continuation or roulette.
                    // Visible-normal/Fresnel sampling chooses one glossy/ideal event.
                    if (material.Model == MaterialDiffuse || bounce == MaxReflectionBounces)
                        break;
                    const uint dimension = (bounce + 1u) * BounceSeedMultiplier;
                    const SurfaceSample continuation = SampleSurface(surfaceBsdf, Sample2D(samples, dimension),
                        Sample2D(samples, dimension ^ LobeSelectionScramble).x);
                    if (continuation.Event == 0u || continuation.Pdf <= 0)
                        break;
                    throughput *= continuation.Weight;
                    if (all(throughput == 0))
                        break;
                    ray.Origin = SurfaceOffset(surfaceBsdf, position, continuation.Direction);
                    ray.Direction = continuation.Direction;
                    ray.MinimumDistance = RayEpsilon;
                    ray.MaximumDistance = MaximumRayDistance;
                    if ((continuation.Event & ScatteringTransmission) != 0)
                    {
                        CrossCameraInterior(layers, interiorMaterial, parentLayer, bounce,
                                            hit.FrontFace != 0, hit.MaterialIndex);
                    }
                    includeRegisteredEmission = false;
                    IncrementCounter(reflectionRays);
                    continue;
                }
                float3 direct = material.Emission.xyz
                    + surface * material.AmbientShininess.xyz
                        * max(0.0f, AmbientIntensity);
                [loop]
                for (uint lightIndex = 0; lightIndex < LightCount; ++lightIndex)
                {
                    const PackedLight light = Lights[lightIndex];
                    if (light.Type == DirectionalLightType)
                    {
                        const float3 directionToLight = light.Direction;
                        const float cosine =
                            max(0.0f, dot(hit.Normal, directionToLight));
                        if (cosine <= 0.0f || light.Intensity <= 0.0f)
                        {
                            continue;
                        }
                        float visibility = 1.0f;
                        if (ShadowStrength > 0.0f && light.CastShadows != 0u)
                        {
                            IncrementCounter(shadowRays);
                            RayData shadowRay;
                            const float3 shadowNormal =
                                dot(hit.Normal, directionToLight) >= 0.0f
                                    ? hit.Normal
                                    : -hit.Normal;
                            shadowRay.Origin =
                                position + shadowNormal * RayEpsilon;
                            shadowRay.Direction = directionToLight;
                            shadowRay.MinimumDistance = RayEpsilon;
                            shadowRay.MaximumDistance = MaximumRayDistance;
                            HitData shadowHit = (HitData)0;
                            shadowHit.Distance = shadowRay.MaximumDistance;
                            shadowHit.PrimitiveIndex = InvalidPrimitiveIndex;
                            shadowHit.Normal = 0.0f.xxx;
                            shadowHit.Color = 1.0f.xxx;
                            shadowHit.MaterialIndex = 0u;
                            if (IntersectScene(
                                    shadowRay,
                                    true,
                                    shadowHit,
                                    primitiveTests, sceneTime))
                            {
                                visibility = 1.0f - ShadowStrength;
                            }
                        }
                        AccumulateLightSample(
                            directionToLight,
                            light.Color * light.Intensity,
                            visibility,
                            hit.Normal,
                            viewDirection,
                            diffuse,
                            material.Specular.xyz,
                            material.AmbientShininess.w,
                            direct);
                    }
                    else if (light.Type == PointLightType)
                    {
                        AccumulateFiniteLight(
                            light,
                            light.Position,
                            1.0f,
                            false,
                            position,
                            hit.Normal,
                            viewDirection,
                            diffuse,
                            material.Specular.xyz,
                            material.AmbientShininess.w,
                            direct,
                            shadowRays,
                            primitiveTests, sceneTime);
                    }
                    else if (light.Type == RectAreaLightType)
                    {
                        const float3 emissionDirection = light.Direction;
                        const float3 helper =
                            abs(emissionDirection.y) < BasisParallelThreshold
                            ? float3(0.0f, 1.0f, 0.0f)
                            : float3(1.0f, 0.0f, 0.0f);
                        const float3 tangent =
                            normalize(cross(helper, emissionDirection));
                        const float3 bitangent =
                            normalize(cross(emissionDirection, tangent));
                        [unroll]
                        for (uint sampleIndex = 0u; sampleIndex < AreaLightSamples; ++sampleIndex)
                        {
                            const uint lightDimension = ((bounce + 1u) * BounceSeedMultiplier)
                                ^ ((lightIndex + 1u) * LightSeedMultiplier) ^ ((sampleIndex + 1u) * LightSampleSeedMultiplier);
                            const float2 lightSample = Sample2D(samples, lightDimension);
                            const float offsetX = (float(sampleIndex & 1u) + lightSample.x) * 0.5f - 0.5f;
                            const float offsetY = (float(sampleIndex >> 1u) + lightSample.y) * 0.5f - 0.5f;

                            const float3 samplePosition =
                                light.Position
                                + tangent * (offsetX * light.Width)
                                + bitangent * (offsetY * light.Height);
                            AccumulateFiniteLight(
                                light,
                                samplePosition,
                                (1.0f / AreaLightSamples),
                                true,
                                position,
                                hit.Normal,
                                viewDirection,
                                diffuse,
                                material.Specular.xyz,
                                material.AmbientShininess.w,
                                direct,
                                shadowRays,
                                primitiveTests, sceneTime);
                        }
                    }
                }
                if (!includeRegisteredEmission && material.SampledEmitter != 0u)
                    direct -= material.Emission.xyz;
                direct += LegacyEnvironmentLighting(position, hit.Normal, viewDirection, diffuse,
                    material.Specular.xyz, material.AmbientShininess.w, false, samples, bounce, shadowRays, primitiveTests, 0, sceneTime);
                const float reflectivity = saturate(material.AlbedoReflectivity.w);

                radiance += throughput * direct * (1.0f - reflectivity);
                if (reflectivity <= 0.0f || bounce == MaxReflectionBounces)
                    break;
                const float exponent = max(material.AmbientShininess.w, 1.0f);
                const uint dimension = ((bounce + 1u) * BounceSeedMultiplier);
                const float2 reflectionSample = Sample2D(samples, dimension);
                const float lobeCosine = pow(reflectionSample.x, 1.0f / (exponent + 1.0f));
                const float lobeSine = sqrt(max(0.0f, 1.0f - lobeCosine * lobeCosine));
                const float azimuth = 2.0f * Pi * reflectionSample.y;
                const float3 reflection = normalize(reflect(ray.Direction, hit.Normal));
                const float3 helper = abs(reflection.y) < BasisParallelThreshold
                    ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
                const float3 tangent = normalize(cross(helper, reflection));
                const float3 bitangent = cross(reflection, tangent);
                const float3 outgoing = normalize(tangent * (lobeSine * cos(azimuth))
                    + bitangent * (lobeSine * sin(azimuth)) + reflection * lobeCosine);
                const float surfaceCosine = max(0.0f, dot(hit.Normal, outgoing));
                if (surfaceCosine <= 0.0f)
                    break;
                throughput *= reflectivity * (exponent + 2.0f) / (exponent + 1.0f) * surfaceCosine;
                ray.Origin = position + hit.Normal * RayEpsilon;
                ray.Direction = outgoing;
                includeRegisteredEmission = true;
                IncrementCounter(reflectionRays);
            }
            AccumulateFilmSample(moments, completedSamples, radiance);
            if (pilot && completedSamples == AdaptivePilotSamples)
            {
                SampleTargets[pixelIndex] = AdaptiveSampleBudget(moments, completedSamples);
                moments = 0.0f.xxxx;
                completedSamples = 0u;
            }
        }
        Accumulation[pixelIndex] = moments;
        SampleCounts[pixelIndex] = completedSamples;
    }

    PrimaryShared[groupIndex] = primaryRays;
    ShadowShared[groupIndex] = shadowRays;
    ReflectionShared[groupIndex] = reflectionRays;
    PrimitiveShared[groupIndex] = primitiveTests;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = ThreadsPerGroup / 2; stride != 0; stride >>= 1)
    {
        if (groupIndex < stride)
        {
            PrimaryShared[groupIndex] = AddCounter(
                PrimaryShared[groupIndex], PrimaryShared[groupIndex + stride]);
            ShadowShared[groupIndex] = AddCounter(
                ShadowShared[groupIndex], ShadowShared[groupIndex + stride]);
            ReflectionShared[groupIndex] = AddCounter(
                ReflectionShared[groupIndex], ReflectionShared[groupIndex + stride]);
            PrimitiveShared[groupIndex] = AddCounter(
                PrimitiveShared[groupIndex], PrimitiveShared[groupIndex + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (groupIndex == 0)
    {
        AtomicAddCounter(0, PrimaryShared[0]);
        AtomicAddCounter(8, ShadowShared[0]);
        AtomicAddCounter(16, ReflectionShared[0]);
        AtomicAddCounter(24, PrimitiveShared[0]);
    }
}


#include "QueryRays.hlsl"
