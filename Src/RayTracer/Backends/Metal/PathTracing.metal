// Kajiya (1986), "The Rendering Equation". Independent native Metal path walk.
// Physical materials use Metal-owned BSDFs, independent direct samples and
// eta-aware roulette. Legacy Lambert/mirror surfaces retain their original walk.
#include <metal_stdlib>
using namespace metal;
#define ARVO_SPECTRAL_TRANSPORT
#include "SurfaceTypes.metal"
#include "HomogeneousMedium.metal"
#include "SubsurfaceScattering.metal"
#include "ShutterSampling.metal"
#include "MotionInterpolation.metal"
#include "CameraMotion.metal"
#define ARVO_PARTICIPATING_MEDIA

constant uint LightTypeDirectional = 0u;
constant uint LightTypePoint = 1u;
constant uint LightTypeRectArea = 2u;
constant float RayEpsilon = 1.0e-4f;

constant float Pi = 3.14159265358979323846f;
constant float MaximumRayDistance = 1.0e30f;
constant float BasisParallelThreshold = 0.999f;
constant uint ThreadsPerGroup = 256;
constant uint AreaLightSamples = 4;
constant uint PixelSeedMultiplier = 9781u;
constant uint SampleSeedMultiplier = 6271u;
constant uint BounceSeedMultiplier = 0x9e3779b9u;
constant uint LightSeedMultiplier = 0x85ebca6bu;
constant uint LightSampleSeedMultiplier = 0xc2b2ae35u;
constant uint SecondDimensionScramble = 0x68bc21ebu;
constant uint LobeSelectionScramble = 0xa511e9b3u;
constant uint DirectBsdfScramble = 0xd1b54a35u;
constant uint RouletteScramble = 0x94d049bbu;
constant uint ImportanceBit = 1u << 0;
constant uint NeeBit = 1u << 1;
constant uint RouletteBit = 1u << 2;
constant uint MisShift = 3u;
constant uint MisMask = 3u;
constant uint NoMis = 0u;
constant uint PowerMis = 2u;
constant uint AvalancheMultiplierA = 0x7feb352du;
constant uint AvalancheMultiplierB = 0x846ca68bu;
constant uint RandomMantissaMask = 0x00ffffffu;
constant float RandomMantissaRange = 16777216.0f;

#include "ShadingTypes.metal"

struct FrameConstants
{
    packed_float3 CameraPosition;
    uint Width;
    packed_float3 CameraForward;
    uint Height;
    packed_float3 CameraRight;
    uint TotalSamples;
    packed_float3 CameraUp;
    uint MaxReflectionBounces;
    float HalfWidth;
    float HalfHeight;
    uint MaterialCount;
    uint LightCount;
    packed_float3 BackgroundTop;
    float AmbientIntensity;
    packed_float3 BackgroundBottom;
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
    uint CameraParents[32];
};

struct Counter64Parts
{
    uint Low;
    uint High;
};

struct GroupStatistics
{
    Counter64Parts PrimaryRays;
    Counter64Parts ShadowRays;
    Counter64Parts ReflectionRays;
    Counter64Parts PrimitiveTests;
};

#include "Hash.metal"

#include "Sequence.metal"
#include "InteriorLayers.metal"
#include "RectLightIntersection.metal"
#include "FilmMoments.metal"
#include "Adaptive.metal"
#include "ThinLens.metal"

float SRGBToLinear(float value)
{
    return value <= 0.04045f
        ? value / 12.92f
        : pow((value + 0.055f) / 1.055f, 2.4f);
}

int WrapTextureCoordinate(int value, uint size)
{
    const int signedSize = int(size);
    const int wrapped = value % signedSize;
    return wrapped < 0 ? wrapped + signedSize : wrapped;
}

float3 LoadDiffuseTexel(
    device const uint* textureTexels,
    PackedTextureDescriptor descriptor,
    int x,
    int y)
{
    const uint offset = descriptor.OffsetTexels +
        (uint(WrapTextureCoordinate(y, descriptor.Height)) * descriptor.Width
        + uint(WrapTextureCoordinate(x, descriptor.Width))) * TextureWordStride(descriptor.Format);
    return TextureReadReflectance(textureTexels, offset, descriptor.Format);
}

float3 SampleDiffuse(
    device const PackedTextureDescriptor* textures,
    device const uint* textureTexels,
    constant FrameConstants& constants,
    uint textureIndex,
    float2 texCoord,
    uint hasTexCoord)
{
    if (hasTexCoord == 0u || textureIndex >= constants.TextureCount)
    {
        return float3(1.0f);
    }
    const PackedTextureDescriptor descriptor = textures[textureIndex];
    if (descriptor.Width == 0u || descriptor.Height == 0u
        || descriptor.OffsetTexels >= constants.TextureTexelCount)
    {
        return float3(1.0f);
    }
    const uint availableTexels =
        (constants.TextureTexelCount - descriptor.OffsetTexels) / TextureWordStride(descriptor.Format);
    if (descriptor.Height > availableTexels / descriptor.Width)
    {
        return float3(1.0f);
    }

    const float x = fract(texCoord.x) * float(descriptor.Width) - 0.5f;
    const float y = fract(1.0f - texCoord.y) * float(descriptor.Height) - 0.5f;
    const float floorX = floor(x);
    const float floorY = floor(y);
    const int x0 = int(floorX);
    const int y0 = int(floorY);
    const float amountX = x - floorX;
    const float amountY = y - floorY;
    const float3 top = mix(
        LoadDiffuseTexel(textureTexels, descriptor, x0, y0),
        LoadDiffuseTexel(textureTexels, descriptor, x0 + 1, y0),
        amountX);
    const float3 bottom = mix(
        LoadDiffuseTexel(textureTexels, descriptor, x0, y0 + 1),
        LoadDiffuseTexel(textureTexels, descriptor, x0 + 1, y0 + 1),
        amountX);
    return mix(top, bottom, amountY);
}

void IncrementCounter(thread uint2& counter)
{
    const uint previousLow = counter.x;
    counter.x += 1u;
    if (counter.x < previousLow)
    {
        counter.y += 1u;
    }
}

uint2 AddCounter(uint2 left, uint2 right)
{
    const uint low = left.x + right.x;
    return uint2(low, left.y + right.y + (low < left.x ? 1u : 0u));
}

#include "ExtendedFloat.metal"
#include "TraversalTypes.metal"
#include "SurfaceTextures.metal"
#include "Triangle.metal"
#include "Sphere.metal"
#include "Bvh.metal"
#include "KdTree.metal"
#include "Bih.metal"
#include "Dispatch.metal"

bool IsLightVisible(
    SceneGeometryBuffers geometry,
    float3 origin,
    float3 direction,
    float maximumDistance,
    thread uint2& primitiveTests)
{
    RayData shadowRay;
    shadowRay.Origin = origin;
    shadowRay.Direction = direction;
    shadowRay.MinimumDistance = RayEpsilon;
    shadowRay.MaximumDistance = maximumDistance;
    HitData shadowHit;
    shadowHit.Distance = maximumDistance;
    shadowHit.Normal = float3(0.0f);
    shadowHit.Color = float3(1.0f);
    shadowHit.MaterialIndex = 0u;
    shadowHit.TexCoord = float2(0.0f);
    shadowHit.HasTexCoord = 0u;
    return !IntersectScene(
        geometry,
        shadowRay,
        true,
        shadowHit,
        primitiveTests);
}

float3 Background(EnvironmentMapData environment, constant FrameConstants& constants, float3 direction)
{
    return EnvironmentRadiance(environment, float3(constants.BackgroundBottom), float3(constants.BackgroundTop), direction);
}

float3 NormalizeSafe(float3 value, float3 fallback)
{
    const float lengthSquared = dot(value, value);
    return lengthSquared > MinimumDirectionLengthSquared
        ? value * rsqrt(lengthSquared)
        : fallback;
}

// MIS uses n*p in solid angle (Veach, 1997). Direct BSDF and continuation
// samples are independent; only the direct estimator owns diffuse emitter hits.
#include "WavelengthSampling.metal"
#include "SpectralColor.metal"
#include "RgbSpectrum.metal"
#include "SpectralFiltering.metal"
#include "SpectralTransport.metal"

#include "MultipleImportance.metal"
#include "Importance.metal"
#include "RussianRoulette.metal"
#include "BsdfTypes.metal"
#include "Fresnel.metal"
#include "Ggx.metal"
#include "Diffuse.metal"
#include "Conductor.metal"
#include "Dielectric.metal"
#include "SurfaceScattering.metal"
#include "LightConnection.metal"
#include "EnvironmentLighting.metal"
#include "DirectLighting.metal"
#include "VolumeLighting.metal"
MediumParameters SubsurfaceInterior(PackedMaterial material)
{
    MediumParameters result{};
    result.Enabled = 1;
    result.Minimum = packed_float3(float3(-MaximumRayDistance));
    result.Maximum = packed_float3(float3(MaximumRayDistance));
    result.Anisotropy = material.ConductorIndex.w;
    const float3 albedo = material.AlbedoReflectivity.xyz * material.ConductorExtinction.w;
    result.Scattering = packed_float3(albedo / material.Optical.w);
    result.Absorption = packed_float3((float3(1) - albedo) / material.Optical.w + material.InteriorAbsorption.xyz);
    return result;
}
bool BsdfEmitterSample(PackedLight light, float3 position, float3 normal, float2 variates, uint flags,
    float3 tangent, float3 bitangent, thread float3& samplePosition, thread float& weight)
{
    const float3 direction = SampleDiffuseDirection(normal,variates,flags);
    const float emitterCosine = dot(float3(light.Direction),-direction);
    if (emitterCosine <= 0.0f)
        return false;
    const float distance = dot(position-float3(light.Position),float3(light.Direction))/emitterCosine;
    samplePosition = position + direction*distance;
    const float3 offset = samplePosition-float3(light.Position);
    const float bsdfPdf = DiffusePdf(dot(normal,direction),flags);
    if (distance <= RayEpsilon || bsdfPdf <= 0.0f || abs(dot(offset,tangent)) > light.Width*0.5f
        || abs(dot(offset,bitangent)) > light.Height*0.5f)
        return false;
    const float lightPdf = distance*distance/(light.Width*light.Height*emitterCosine);
    weight = lightPdf/bsdfPdf * MisWeight(bsdfPdf,AreaLightSamples*lightPdf,flags);
    return true;
}

void AccumulateLightSample(
    float3 lightDirection,
    float3 incidentRadiance,
    float visibility,
    float3 surfaceNormal,
    float3 viewDirection,
    float shininess,
    thread float3& diffuseLight,
    thread float3& specularLight)
{
    const float directionLengthSquared = dot(lightDirection, lightDirection);
    if (directionLengthSquared <= MinimumDirectionLengthSquared)
    {
        return;
    }
    const float3 direction = lightDirection * rsqrt(directionLengthSquared);
    const float normalToLight = max(dot(surfaceNormal, direction), 0.0f);
    if (normalToLight <= 0.0f)
    {
        return;
    }
    const float3 visibleRadiance = incidentRadiance * visibility;
    diffuseLight += visibleRadiance * normalToLight;
    const float3 halfVector = NormalizeSafe(
        direction + viewDirection,
        surfaceNormal);
    const float specularAmount = pow(
        max(dot(surfaceNormal, halfVector), 0.0f),
        max(shininess, 1.0f));
    specularLight += visibleRadiance * specularAmount;
}

float3 LinearToSRGB(float3 color)
{
    color = clamp(color, float3(0.0f), float3(1.0f));
    const float3 low = color * 12.92f;
    const float3 high = 1.055f * pow(color, float3(1.0f / 2.4f)) - 0.055f;
    return select(high, low, color <= float3(0.0031308f));
}

kernel void ArvoTracePixels(
    device const PackedAccelerationNode* nodes [[buffer(0)]], device const uint* primitiveRefs [[buffer(1)]],
    device const PackedTriangle* triangles [[buffer(2)]], device const PackedSphere* spheres [[buffer(3)]],
    device const PackedMaterial* materials [[buffer(4)]], device const PackedLight* lights [[buffer(5)]],
    constant FrameConstants& constants [[buffer(6)]], device float4* accumulation [[buffer(7)]],
    device uint* sampleCounts [[buffer(8)]], device GroupStatistics* groupStatistics [[buffer(9)]],
    device const PackedTextureDescriptor* textures [[buffer(10)]],
    device const uint* textureTexels [[buffer(11)]], device uint* sampleTargets [[buffer(12)]],
    ARVO_RT_ARGUMENT device const InstanceRecord* instances [[buffer(13)]],
    device const InstanceNode* instanceNodes [[buffer(14)]], device atomic_uint* instanceError [[buffer(15)]],
    constant MediumParameters& sourceMedium [[buffer(16)]],
    device const RgbSpectrum* spectralCoefficients [[buffer(17)]],
    device const uint* spectralReferences [[buffer(18)]],
    constant MotionExposure& cameraExposure [[buffer(19)]],
    uint gridIndex [[thread_position_in_grid]],
    uint localIndex [[thread_index_in_threadgroup]], uint groupPosition [[threadgroup_position_in_grid]])
{
    SceneGeometryBuffers geometry = {{nodes, primitiveRefs, triangles, spheres,
        constants.NodeCount, constants.TriangleCount, constants.Acceleration, 0,
            {materials, textures, textureTexels, constants.MaterialCount, constants.TextureCount} ARVO_RT_GEOMETRY},
        instances, instanceNodes, instanceError, constants.InstanceNodeCount};
    uint2 primaryRays = uint2(0u);
    uint2 shadowRays = uint2(0u);
    uint2 reflectionRays = uint2(0u);
    uint2 primitiveTests = uint2(0u);
    if (gridIndex < constants.PixelCount)
    {
        const uint pixelIndex = constants.PixelBegin + gridIndex;
        const uint x = pixelIndex % constants.Width;
        const uint y = pixelIndex / constants.Width;
        float4 moments = accumulation[pixelIndex];
        uint completedSamples = sampleCounts[pixelIndex];
        const bool pilot = constants.AdaptiveEnabled != 0u && constants.AdaptivePhase == AdaptivePilotPhase;
        if (constants.AdaptiveEnabled == 0u && constants.SampleBegin == 0u)
            sampleTargets[pixelIndex] = constants.TotalSamples;
        const uint target = pilot ? constants.AdaptivePilotSamples : sampleTargets[pixelIndex];
        for (uint sampleOffset = 0u;
             sampleOffset < constants.SampleCount;
             ++sampleOffset)
        {
            const uint sample = constants.SampleBegin + sampleOffset;
            if (sample >= target)
                break;
            IncrementCounter(primaryRays);
            const SampleContext samples = AdaptiveSampleContext(x + constants.TileX, y + constants.TileY, sample, target, constants);
            float jitterX = 0.5f;
            float jitterY = 0.5f;
            if (samples.SampleCount > 1u || samples.Sequence != IndependentSequence || samples.SamplingSeed != 0)
            {
                const float2 pixelSample = Sample2D(samples, 0u);
                jitterX = pixelSample.x;
                jitterY = pixelSample.y;
            }
            const float u = (float(x + constants.TileX) + jitterX) / float(constants.FullWidth);
            const float v = (float(y + constants.TileY) + jitterY) / float(constants.FullHeight);
            const float screenX = (2.0f * u - 1.0f) * constants.HalfWidth;
            const float screenY = (1.0f - 2.0f * v) * constants.HalfHeight;
            RayData ray;
            ray.Origin = float3(constants.CameraPosition);
            ray.Direction = normalize(
                float3(constants.CameraForward)
                + float3(constants.CameraRight) * screenX
                + float3(constants.CameraUp) * screenY);
            if (constants.LensRadius > 0)
                ApplyThinLens(ray, constants, Sample2D(samples, LensSampleDimension));
            geometry.Object.SceneTime = 0;
            if (cameraExposure.Enabled || cameraExposure.SceneEnabled)
            {
                float timeVariate = cameraExposure.Open == cameraExposure.Close
                                        ? 0
                                        : Sample2D(samples, TimeSampleDimension).x;
                MotionCameraRay moved = SampleCameraMotion(
                    ray.Origin, ray.Direction, float3(constants.CameraPosition), cameraExposure, timeVariate);
                ray.Origin = moved.Origin;
                ray.Direction = moved.Direction;
                geometry.Object.SceneTime = moved.SceneTime;
            }
            ray.MinimumDistance = RayEpsilon;
            ray.MaximumDistance = MaximumRayDistance;
            const WavelengthPacket wavelengths = BeginSpectralPath(samples, constants.TransportFlags);
            const SpectralPathContext spectral{spectralCoefficients, spectralReferences, wavelengths.Lambda[0]};
            const MediumParameters exteriorMedium = SpectralMedium(spectral, sourceMedium);
            const uint NoSubsurfaceInterior = ~0u;
            InteriorLayers layers;
            uint parentLayer = 0;
            uint interiorMaterial = constants.CameraInterior;
            const DirectLightContext directContext{geometry, lights, constants.LightCount,
                constants.TransportFlags, constants.ShadowStrength, exteriorMedium, spectral};
            float3 radiance = float3(0.0f);
            float3 throughput = float3(1.0f);
            float etaScale = 1;
            bool includeRegisteredEmission = true;
            // The final BSDF sample may see the procedural sky. It cannot start another scattering event.
            const bool proceduralSky = !HasEnvironmentMap(DirectEnvironmentMap(directContext));
            for (uint bounce = 0u;
                 bounce <= constants.MaxReflectionBounces + 1u;
                 ++bounce)
            {
                HitData hit;
                hit.Distance = ray.MaximumDistance;
                hit.Normal = float3(0.0f);
                hit.Color = float3(1.0f);
                hit.MaterialIndex = 0u;
                hit.TexCoord = float2(0.0f);
                hit.HasTexCoord = 0u;
                const bool found = IntersectScene(
                        geometry,
                        ray,
                        false,
                        hit,
                        primitiveTests);
                float segmentEnd = found ? hit.Distance : ray.MaximumDistance;
                const uint rectangle = IntersectRectLights(lights, constants.LightCount, ray.Origin, ray.Direction, ray.MinimumDistance, segmentEnd);
                if (interiorMaterial == ~0u && found && hit.FrontFace == 0 &&
                    (materials[hit.MaterialIndex].Optical.w > 0 ||
                     any(materials[hit.MaterialIndex].InteriorAbsorption.xyz > float3(0))))
                    interiorMaterial = hit.MaterialIndex;
                MediumParameters medium = exteriorMedium;
                PackedMaterial interior{};
                if (interiorMaterial != NoSubsurfaceInterior)
                {
                    interior = SpectralMaterial(spectral, materials[interiorMaterial], interiorMaterial);
                    if (interior.Optical.w > 0)
                        medium = SubsurfaceInterior(interior);
                }
                if (medium.Enabled != 0)
                {
                    const uint FreeFlightScramble = 0x7a4d2e91u, PhaseScramble = 0x3c6ef372u;
                    const uint domain = (bounce + 1) * BounceSeedMultiplier;
                    MediumFlight flight;
                    const float2 freeFlight = Sample2D(samples, domain ^ FreeFlightScramble);
                    if (interior.Optical.w > 0)
                    {
                        const SubsurfaceFlight event = SubsurfaceFreeFlight(interior.Optical.w,
                            interior.AlbedoReflectivity.xyz * interior.ConductorExtinction.w, ray.Direction,
                            segmentEnd, freeFlight.x);
                        flight = {event.Weight, event.Distance, event.Scattered};
                    }
                    else
                        flight = MediumFreeFlight(
                        medium, ray.Origin, ray.Direction, 0, segmentEnd, freeFlight);
                    throughput *= flight.Weight;
                    // The fog interval can end before the solid boundary.
                    const float solidDistance = flight.Scattered ? flight.Distance : segmentEnd;
                    throughput *= exp(-interior.InteriorAbsorption.xyz * solidDistance);
                    if (all(throughput == float3(0)))
                        break;
                    if (flight.Scattered)
                    {
                        if (bounce > constants.MaxReflectionBounces)
                        {
                            break;
                        }
                        const float3 position = ray.Origin + ray.Direction * flight.Distance;
                        DirectLightContext volumeContext = directContext;
                        volumeContext.Medium = medium;
                        radiance +=
                            throughput * VolumeDirectLighting(
                                interior.Optical.w > 0 ? float3(0) : interior.InteriorAbsorption.xyz,
                                volumeContext, position, ray.Direction, samples,
                                                              bounce, shadowRays, primitiveTests);
                        if (bounce == constants.MaxReflectionBounces && !proceduralSky)
                            break;
                        float3 direction;
                        if (interior.Optical.w > 0)
                        {
                            const SubsurfaceDirection phase = SubsurfaceSampleDirection(ray.Direction, medium.Anisotropy,
                                Sample2D(samples, domain ^ PhaseScramble), (constants.TransportFlags & ImportanceBit) != 0);
                            direction = phase.Direction; throughput *= phase.Weight;
                        }
                        else
                        {
                            float pdf;
                            direction = MediumSampleDirection(
                                ray.Direction, medium.Anisotropy, Sample2D(samples, domain ^ PhaseScramble),
                                (constants.TransportFlags & ImportanceBit) != 0, pdf);
                            throughput *= MediumPhase(dot(ray.Direction, direction), medium.Anisotropy) / pdf;
                        }
                        if (bounce < constants.MaxReflectionBounces && (constants.TransportFlags & RouletteBit) != 0 &&
                            bounce + 1 >= constants.RouletteStartDepth)
                        {
                            const float survival = RouletteProbability(throughput * etaScale);
                            if (Sample2D(samples, domain ^ RouletteScramble).x >= survival)
                                break;
                            throughput /= survival;
                        }
                        ray.Origin = position;
                        ray.Direction = direction;
                        ray.MinimumDistance = RayEpsilon;
                        ray.MaximumDistance = MaximumRayDistance;
                        includeRegisteredEmission = false;
                        IncrementCounter(reflectionRays);
                        continue;
                    }
                }
                else if (interiorMaterial != NoSubsurfaceInterior)
                {
                    throughput *= exp(-interior.InteriorAbsorption.xyz *
                        segmentEnd);
                }
                if (bounce > constants.MaxReflectionBounces && (found || rectangle != ~0u))
                {
                    break;
                }
                if (rectangle != ~0u)
                {
                    if (includeRegisteredEmission)
                    {
                        const PackedLight source = lights[rectangle];
                        const float scale = source.Intensity / (source.Width * source.Height);
                        radiance += throughput * SpectralLight(spectral, float3(source.Color), rectangle) * scale;
                    }
                    break;
                }
                if (!found)
                {
                    if (includeRegisteredEmission || proceduralSky)
                    {
                        radiance += throughput * SpectralBackground(ReadEnvironmentMap(textures, textureTexels, constants.TextureCount), spectral, constants, ray.Direction);
                    }
                    break;
                }
                const uint materialIndex = min(hit.MaterialIndex, constants.MaterialCount - 1u);
                const PackedMaterial material = SpectralSurfaceMaterial(geometry.Object.Surface, spectral, materials[materialIndex], materialIndex, hit);
                const float3 surface = SpectralSurface(spectral, hit, material.DiffuseTextureIndex,
                                                       textures, textureTexels, constants);
                const float3 position = ray.Origin + ray.Direction * hit.Distance;
                const float3 viewDirection = NormalizeSafe(-ray.Direction, hit.Normal);
                if (material.Model != MaterialLegacy)
                {
                    const uint exterior = material.Model == MaterialDielectric && !hit.FrontFace ?
                        CameraParent(layers, parentLayer, constants.CameraParents) : interiorMaterial;
                    const float3 exteriorAbsorption = exterior == interiorMaterial ? interior.InteriorAbsorption.xyz :
                        (exterior == ~0u ? float3(0) : SpectralMaterial(spectral, materials[exterior], exterior).InteriorAbsorption.xyz);
                    const SurfaceBsdf scattering = MakeSurfaceBsdf(geometry.Object.Surface, material, hit, viewDirection, surface,
                                                                   constants.TransportFlags);
                    const float3 emission = includeRegisteredEmission || material.SampledEmitter == 0u
                        ? material.Emission.xyz : float3(0);
                    radiance += throughput * (emission + PhysicalDirectLighting(directContext, scattering,
                        position, samples, bounce, shadowRays, primitiveTests, interior.Optical.w,
                        exteriorAbsorption));
                    if (bounce == constants.MaxReflectionBounces && !proceduralSky)
                        break;
                    const uint dimension = (bounce + 1u) * BounceSeedMultiplier;
                    const SurfaceSample continuation = SampleSurface(scattering, Sample2D(samples, dimension),
                        Sample2D(samples, dimension ^ LobeSelectionScramble).x);
                    if (continuation.Event == 0u || continuation.Pdf <= 0)
                        break;
                    throughput *= continuation.Weight;
                    if (all(throughput == float3(0)))
                        break;
                    // Refractive radiance scaling is physical; remove it only
                    // from the roulette decision, then reweight surviving paths.
                    etaScale *= continuation.RelativeIndex * continuation.RelativeIndex;
                    if (bounce < constants.MaxReflectionBounces && (constants.TransportFlags & RouletteBit) != 0u && bounce + 1u >= constants.RouletteStartDepth)
                    {
                        const float survival = RouletteProbability(throughput * etaScale);
                        if (Sample2D(samples, dimension ^ RouletteScramble).x >= survival)
                            break;
                        throughput /= survival;
                    }
                    ray.Origin = SurfaceOffset(scattering, position, continuation.Direction);
                    ray.Direction = continuation.Direction;
                    if ((continuation.Event & ScatteringTransmission) != 0)
                    {
                        CrossCameraInterior(layers, interiorMaterial, parentLayer, bounce,
                                            hit.FrontFace != 0, materialIndex, constants.CameraParents);
                    }
                    includeRegisteredEmission = false;
                    IncrementCounter(reflectionRays);
                    continue;
                }
                float3 diffuseLight = float3(0.0f);
                float3 specularLight = float3(0.0f);
                for (uint lightIndex = 0u;
                     lightIndex < constants.LightCount;
                     ++lightIndex)
                {
                    const PackedLight light = lights[lightIndex];
                    if (light.Intensity <= 0.0f)
                    {
                        continue;
                    }
                    const float3 lightColor = SpectralLight(spectral, float3(light.Color), lightIndex);
                    if (light.Type == LightTypeDirectional)
                    {
                        const float3 directionToLight =
                            normalize(float3(light.Direction));
                        const float cosine =
                            max(0.0f, dot(hit.Normal, directionToLight));
                        if (cosine <= 0.0f)
                        {
                            continue;
                        }
                        float visibility = 1.0f;
                        if (constants.ShadowStrength > 0.0f
                            && light.CastShadows != 0u)
                        {
                            IncrementCounter(shadowRays);
                            const float3 shadowNormal =
                                dot(hit.Normal, directionToLight) >= 0.0f
                                    ? hit.Normal
                                    : -hit.Normal;
                            const bool visible = IsLightVisible(
                                geometry,
                                position + shadowNormal * RayEpsilon,
                                directionToLight,
                                MaximumRayDistance,
                                primitiveTests);
                            if (!visible)
                            {
                                visibility = 1.0f - constants.ShadowStrength;
                            }
                        }
                        AccumulateLightSample(
                            directionToLight,
                            max(lightColor, float3(0.0f)) * max(light.Intensity, 0.0f) *
                                MediumTransmission(medium, position, directionToLight, 0, MaximumRayDistance),
                            visibility,
                            hit.Normal,
                            viewDirection,
                            material.AmbientShininess.w,
                            diffuseLight,
                            specularLight);
                        continue;
                    }
                    if (light.Type != LightTypePoint
                        && light.Type != LightTypeRectArea)
                    {
                        continue;
                    }

                    const bool isArea = light.Type == LightTypeRectArea;
                    float3 emissionDirection = float3(0.0f);
                    float3 tangent = float3(0.0f);
                    float3 bitangent = float3(0.0f);
                    uint finiteSampleCount = 1u;
                    uint firstFiniteSample = 0u;
                    if (isArea)
                    {
                        emissionDirection = normalize(float3(light.Direction));
                        const float3 helper = fabs(emissionDirection.y) < BasisParallelThreshold
                            ? float3(0.0f, 1.0f, 0.0f)
                            : float3(1.0f, 0.0f, 0.0f);
                        tangent = normalize(cross(helper, emissionDirection));
                        bitangent =
                            normalize(cross(emissionDirection, tangent));
                        finiteSampleCount = AreaLightSamples;
                        const bool nee = (constants.TransportFlags & NeeBit) != 0u;
                        const bool mis = ((constants.TransportFlags >> MisShift) & MisMask) != NoMis;
                        if (!nee)
                            firstFiniteSample = AreaLightSamples;
                        if (!nee || mis)
                            ++finiteSampleCount;
                    }
                    for (uint finiteSample = firstFiniteSample;
                         finiteSample < finiteSampleCount;
                         ++finiteSample)
                    {
                        float3 samplePosition = float3(light.Position);
                        float sampleWeight = 1.0f;
                        const bool bsdfSample = isArea && finiteSample == AreaLightSamples;
                        if (bsdfSample)
                        {
                            const uint bsdfDimension = ((bounce+1u)*BounceSeedMultiplier)
                                ^ ((lightIndex+1u)*LightSeedMultiplier) ^ DirectBsdfScramble;
                            if (!BsdfEmitterSample(light,position,hit.Normal,Sample2D(samples, bsdfDimension),constants.TransportFlags,
                                tangent,bitangent,samplePosition,sampleWeight))
                                continue;
                        }
                        else if (isArea)
                        {

                            const uint lightDimension = ((bounce + 1u) * BounceSeedMultiplier)
                                ^ ((lightIndex + 1u) * LightSeedMultiplier) ^ ((finiteSample + 1u) * LightSampleSeedMultiplier);
                            const float2 lightSample = Sample2D(samples, lightDimension);
                            const float offsetX = (float(finiteSample & 1u) + lightSample.x) * 0.5f - 0.5f;
                            const float offsetY = (float(finiteSample >> 1u) + lightSample.y) * 0.5f - 0.5f;

                            samplePosition += tangent * (offsetX * light.Width)
                                + bitangent * (offsetY * light.Height);
                            sampleWeight = (1.0f / AreaLightSamples);
                        }
                        const float3 toLight = samplePosition - position;
                        const float distanceSquared = dot(toLight, toLight);
                        if (!isfinite(distanceSquared)
                            || distanceSquared <= RayEpsilon * RayEpsilon)
                        {
                            continue;
                        }
                        const float distance = sqrt(distanceSquared);
                        const float3 directionToLight = toLight / distance;
                        const float surfaceCosine =
                            max(0.0f, dot(hit.Normal, directionToLight));
                        if (surfaceCosine <= 0.0f)
                        {
                            continue;
                        }
                        float emitterCosine = 1.0f;
                        if (isArea)
                        {
                            emitterCosine = max(
                                0.0f,
                                dot(emissionDirection, -directionToLight));
                            if (emitterCosine <= 0.0f)
                            {
                                continue;
                            }
                            if (!bsdfSample)
                            {
                                const float lightPdf = distanceSquared/(light.Width*light.Height*emitterCosine);
                                sampleWeight *= MisWeight(AreaLightSamples*lightPdf,
                                    DiffusePdf(surfaceCosine,constants.TransportFlags),constants.TransportFlags);
                            }
                        }

                        float visibility = 1.0f;
                        // Reconnect the offset origin to the light sample before tracing visibility.
                        const float3 shadowOrigin = position + hit.Normal * RayEpsilon;
                        const float3 shadowOffset = samplePosition - shadowOrigin;
                        const float shadowDistance = length(shadowOffset);
                        const float shadowMaximumDistance = shadowDistance - RayEpsilon;
                        if (constants.ShadowStrength > 0.0f
                            && light.CastShadows != 0u
                            && shadowMaximumDistance > RayEpsilon)
                        {
                            IncrementCounter(shadowRays);
                            const bool visible = IsLightVisible(
                                geometry,
                                shadowOrigin,
                                shadowOffset / shadowDistance,
                                shadowMaximumDistance,
                                primitiveTests);
                            if (!visible)
                            {
                                visibility = 1.0f - constants.ShadowStrength;
                            }
                        }
                        const float3 incidentRadiance =
                            max(lightColor, float3(0.0f))
                            * (max(light.Intensity, 0.0f)
                                * emitterCosine
                                * sampleWeight
                                / distanceSquared);
                        AccumulateLightSample(
                            directionToLight,
                            incidentRadiance * MediumTransmission(medium, position, directionToLight, 0, distance),
                            visibility,
                            hit.Normal,
                            viewDirection,
                            material.AmbientShininess.w,
                            diffuseLight,
                            specularLight);
                    }
                }
                float3 direct = max(material.Emission.xyz, float3(0.0f))
                    + surface * max(material.AlbedoReflectivity.xyz, float3(0.0f)) * diffuseLight / Pi;
                direct += LegacyEnvironmentLighting(directContext, position, hit.Normal, viewDirection,
                    surface * max(material.AlbedoReflectivity.xyz, float3(0)), material.Specular.xyz,
                    material.AmbientShininess.w, true, samples, bounce, shadowRays, primitiveTests);
                const float reflectivity =
                    clamp(material.AlbedoReflectivity.w, 0.0f, 1.0f);

                radiance += throughput * ((includeRegisteredEmission || material.SampledEmitter == 0u
                    ? material.Emission.xyz : float3(0.0f, 0.0f, 0.0f))
                    + (direct - material.Emission.xyz) * (1.0f - reflectivity));
                if (bounce == constants.MaxReflectionBounces && !proceduralSky)
                    break;
                const uint dimension = ((bounce + 1u) * BounceSeedMultiplier);
                float3 outgoing;
                includeRegisteredEmission = Sample2D(samples, dimension ^ LobeSelectionScramble).x < reflectivity;
                if (bounce == constants.MaxReflectionBounces && includeRegisteredEmission)
                {
                    break;
                }
                if (includeRegisteredEmission)
                {
                    outgoing = normalize(reflect(ray.Direction, hit.Normal));
                }
                else
                {
                    outgoing = SampleDiffuseDirection(hit.Normal,Sample2D(samples, dimension),constants.TransportFlags);
                    throughput *= clamp(surface * material.AlbedoReflectivity.xyz, 0.0f, 1.0f);
                    if ((constants.TransportFlags & ImportanceBit) == 0u)
                        throughput *= 2.0f * max(0.0f,dot(hit.Normal,outgoing));
                }
                if (bounce < constants.MaxReflectionBounces && (constants.TransportFlags & RouletteBit) != 0u && bounce+1u >= constants.RouletteStartDepth)
                {
                    const float survival = RouletteProbability(throughput * etaScale);
                    if (Sample2D(samples, dimension ^ RouletteScramble).x >= survival)
                        break;
                    throughput /= survival;
                }
                ray.Origin = position + hit.Normal * RayEpsilon;
                ray.Direction = outgoing;
                IncrementCounter(reflectionRays);
                continue;

            }
            const float3 filmSample = SpectralFilm(wavelengths, radiance);
            AccumulateFilmSample(moments, completedSamples, filmSample);
        }
        if (pilot && completedSamples == constants.AdaptivePilotSamples)
        {
            sampleTargets[pixelIndex] = AdaptiveSampleBudget(moments, completedSamples, constants);
            moments = float4(0.0f);
            completedSamples = 0u;
        }
        accumulation[pixelIndex] = moments;
        sampleCounts[pixelIndex] = completedSamples;
    }

    threadgroup uint2 primaryShared[ThreadsPerGroup];
    threadgroup uint2 shadowShared[ThreadsPerGroup];
    threadgroup uint2 reflectionShared[ThreadsPerGroup];
    threadgroup uint2 primitiveShared[ThreadsPerGroup];
    primaryShared[localIndex] = primaryRays;
    shadowShared[localIndex] = shadowRays;
    reflectionShared[localIndex] = reflectionRays;
    primitiveShared[localIndex] = primitiveTests;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = ThreadsPerGroup / 2; stride != 0u; stride >>= 1u)
    {
        if (localIndex < stride)
        {
            primaryShared[localIndex] = AddCounter(
                primaryShared[localIndex],
                primaryShared[localIndex + stride]);
            shadowShared[localIndex] = AddCounter(
                shadowShared[localIndex],
                shadowShared[localIndex + stride]);
            reflectionShared[localIndex] = AddCounter(
                reflectionShared[localIndex],
                reflectionShared[localIndex + stride]);
            primitiveShared[localIndex] = AddCounter(
                primitiveShared[localIndex],
                primitiveShared[localIndex + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (localIndex == 0u)
    {
        GroupStatistics value;
        value.PrimaryRays.Low = primaryShared[0].x;
        value.PrimaryRays.High = primaryShared[0].y;
        value.ShadowRays.Low = shadowShared[0].x;
        value.ShadowRays.High = shadowShared[0].y;
        value.ReflectionRays.Low = reflectionShared[0].x;
        value.ReflectionRays.High = reflectionShared[0].y;
        value.PrimitiveTests.Low = primitiveShared[0].x;
        value.PrimitiveTests.High = primitiveShared[0].y;
        groupStatistics[groupPosition] = value;
    }
}

#include "QueryRays.metal"

#undef ARVO_PARTICIPATING_MEDIA
