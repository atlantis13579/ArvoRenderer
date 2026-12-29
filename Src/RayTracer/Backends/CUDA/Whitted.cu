// Whitted (1980), "An Improved Illumination Model for Shaded Display".
// Independent CUDA direct quadrature and deterministic specular branching.
// Legacy Blinn-Phong materials preserve the current Cornell/Sponza appearance.
#include <cuda_runtime.h>
#include "Transport.cuh"
#include "TextureTexels.cuh"
#include "EnvironmentMap.cuh"
#include <math_constants.h>
#include <cfloat>
#include "InstanceLayout.h"
#include "Limits.h"
#include "BsdfTypes.cuh"
#include "Fresnel.cu"
#include "Ggx.cu"
#include "Diffuse.cu"
#include "Conductor.cu"
#include "Dielectric.cu"

namespace
{
    constexpr unsigned int SphereBit = 0x80000000u;
    constexpr unsigned int InvalidPrimitiveIndex = 0xffffffffu;
    constexpr unsigned int DirectionalLightType = 0u;
    constexpr unsigned int PointLightType = 1u;
    constexpr unsigned int RectAreaLightType = 2u;
    constexpr float RayEpsilon = 1.0e-4f;


    constexpr float Pi = 3.14159265358979323846f;
    constexpr float MaximumRayDistance = 1.0e30f;
    constexpr float BasisParallelThreshold = 0.999f;
    constexpr unsigned int ThreadsPerBlock = 256;
    constexpr unsigned int AreaLightSamples = 4;
    constexpr unsigned int PixelSeedMultiplier = 9781u;
    constexpr unsigned int SampleSeedMultiplier = 6271u;
    constexpr unsigned int SecondDimensionScramble = 0x68bc21ebu;
    constexpr unsigned int AvalancheMultiplierA = 0x7feb352du;
    constexpr unsigned int AvalancheMultiplierB = 0x846ca68bu;
    constexpr unsigned int RandomMantissaMask = 0x00ffffffu;
    constexpr float RandomMantissaRange = 16777216.0f;
    constexpr float MinimumDirectionLengthSquared = 1.0e-12f;
    constexpr float MinimumTriangleDeterminant = 1.0e-8f;

    struct Vec3
    {
        float X;
        float Y;
        float Z;
    };

    struct __align__(16) Vec4
    {
        float X;
        float Y;
        float Z;
        float W;
    };

    struct __align__(16) PackedAccelerationNode
    {
        float MinX;
        float MinY;
        float MinZ;
        unsigned int FirstOrEscape;
        float MaxX;
        float MaxY;
        float MaxZ;
        unsigned int PrimitiveCount;
        float SplitPosition;
        unsigned int SplitAxis;
        unsigned int AboveChild;
        float SecondPlane;
    };

    struct PackedPrimitiveRef
    {
        unsigned int TypeAndIndex;
    };

    struct __align__(16) PackedTriangle
    {
        Vec4 Position0;
        Vec4 Edge1;
        Vec4 Edge2;
        Vec4 Normal0;
        Vec4 Normal1;
        Vec4 Normal2;
        Vec4 Color0;
        Vec4 Color1;
        Vec4 Color2;
        Vec4 TexCoord01;
        Vec4 TexCoord2;
        unsigned int MaterialIndex;
        unsigned int Flags;
        unsigned int Padding0;
        unsigned int Padding1;
    };

    struct __align__(16) PackedSphere
    {
        Vec4 CenterRadius;
        unsigned int MaterialIndex;
        unsigned int Padding0;
        unsigned int Padding1;
        unsigned int Padding2;
    };

#include "MaterialTypes.cuh"

    struct __align__(16) PackedTexture
    {
        unsigned int OffsetTexels;
        unsigned int Width;
        unsigned int Height;
        unsigned int Format;
    };

    struct __align__(16) PackedLight
    {
        Vec3 Position;
        unsigned int Type;
        Vec3 Direction;
        float Intensity;
        Vec3 Color;
        unsigned int CastShadows;
        float Width;
        float Height;
        unsigned int Padding0;
        unsigned int Padding1;
    };

    static_assert(sizeof(PackedLight) == 64, "CUDA light ABI mismatch.");

    struct __align__(16) FrameConstants
    {
        Vec3 CameraPosition;
        unsigned int Width;
        Vec3 CameraForward;
        unsigned int Height;
        Vec3 CameraRight;
        unsigned int TotalSamples;
        Vec3 CameraUp;
        unsigned int MaxReflectionBounces;
        float HalfWidth;
        float HalfHeight;
        unsigned int MaterialCount;
        unsigned int LightCount;
        Vec3 BackgroundTop;
        float AmbientIntensity;
        Vec3 BackgroundBottom;
        unsigned int NodeCount;
        unsigned int PrimitiveRefCount;
        unsigned int TriangleCount;
        unsigned int SphereCount;
        float ShadowStrength;
        unsigned int PixelBegin;
        unsigned int PixelCount;
        unsigned int SampleBegin;
        unsigned int SampleCount;
        unsigned int GammaCorrection;
        unsigned int GroupCount;
        unsigned int TextureCount;
        unsigned int TextureTexelCount;
        unsigned int FullWidth;
        unsigned int FullHeight;
        unsigned int TileX;
        unsigned int TileY;
        unsigned int Integrator;
        unsigned int TransportFlags;
        unsigned int RouletteStartDepth;
        unsigned int SamplingSequence;
        unsigned int AdaptiveEnabled;
        unsigned int AdaptivePilotSamples;
        unsigned int AdaptiveMinimumSamples;
        unsigned int AdaptivePhase;
        float AdaptiveRelativeError;
        float AdaptiveAbsoluteError;
        unsigned int Acceleration;
        unsigned int InstanceNodeCount;
        const Arvo::RayTracing::CudaInstances::Record* InstanceRecords;
        const Arvo::RayTracing::CudaInstances::Node* InstanceNodes;
        unsigned int* InstanceError;
        float LensRadius;
        float FocusDistance;
        unsigned int SamplingSeed;
        unsigned int CameraInterior, SamplingPadding[2];
        const PackedMaterial* SurfaceMaterials;
        const PackedTexture* SurfaceTextureDescriptors;
        const unsigned* SurfaceTextureTexels;
        unsigned CameraParents[32];
    };

    static_assert(sizeof(FrameConstants) == 432 && offsetof(FrameConstants, CameraParents) == 296 && offsetof(FrameConstants, InstanceRecords) == 224
        && offsetof(FrameConstants, InstanceError) == 240, "CUDA instance constant ABI mismatch.");

    struct __align__(16) GroupStatistics
    {
        unsigned long long PrimaryRays;
        unsigned long long ShadowRays;
        unsigned long long ReflectionRays;
        unsigned long long PrimitiveTests;
    };

    struct Ray
    {
        Vec3 Origin;
        Vec3 Direction;
        float MinimumDistance;
        float MaximumDistance;
    };

    struct Hit
    {
        float Distance;
        Vec3 Normal;
        Vec3 GeometricNormal;
        unsigned int FrontFace;
        Vec3 Color;
        unsigned int MaterialIndex;
        float TexCoordX;
        float TexCoordY;
        unsigned int HasTexCoord;
        unsigned int PrimitiveIndex;
    };

    static_assert(sizeof(PackedTriangle) == 192, "CUDA triangle ABI mismatch.");
    static_assert(sizeof(PackedMaterial) == 176, "CUDA material ABI mismatch.");
    static_assert(sizeof(PackedTexture) == 16, "CUDA texture ABI mismatch.");

    __device__ Vec3 ToVec3(const Vec4& value)
    {
        return {value.X, value.Y, value.Z};
    }

    __device__ Vec3 Add(const Vec3& left, const Vec3& right)
    {
        return {left.X + right.X, left.Y + right.Y, left.Z + right.Z};
    }

    __device__ Vec3 Subtract(const Vec3& left, const Vec3& right)
    {
        return {left.X - right.X, left.Y - right.Y, left.Z - right.Z};
    }

    __device__ Vec3 Multiply(const Vec3& value, float scalar)
    {
        return {value.X * scalar, value.Y * scalar, value.Z * scalar};
    }

    __device__ Vec3 Multiply(const Vec3& left, const Vec3& right)
    {
        return {left.X * right.X, left.Y * right.Y, left.Z * right.Z};
    }


    __device__ unsigned int WrapIndex(long long value, unsigned int size)
    {
        const long long signedSize = static_cast<long long>(size);
        long long wrapped = value % signedSize;
        return static_cast<unsigned int>(
            wrapped < 0 ? wrapped + signedSize : wrapped);
    }

    __device__ Vec3 ReadDiffuseTexel(const unsigned* words, unsigned address, unsigned format)
    {
        const float3 linear = ArvoCudaTexture::ReadReflectance(words, address, format);
        return {linear.x, linear.y, linear.z};
    }

    __device__ Vec3 SampleDiffuseTexture(
        const PackedTexture* textures,
        const unsigned int* textureTexels,
        const FrameConstants& constants,
        unsigned int textureIndex,
        float textureU,
        float textureV)
    {
        if (textureIndex >= constants.TextureCount
            || !isfinite(textureU) || !isfinite(textureV))
        {
            return {1.0f, 1.0f, 1.0f};
        }
        const PackedTexture descriptor = textures[textureIndex];
        const unsigned long long texelCount =
            static_cast<unsigned long long>(descriptor.Width) * descriptor.Height;
        if (descriptor.Width == 0u || descriptor.Height == 0u
            || descriptor.OffsetTexels >= constants.TextureTexelCount
            || texelCount > static_cast<unsigned long long>(
                (constants.TextureTexelCount - descriptor.OffsetTexels) / ArvoCudaTexture::WordStride(descriptor.Format)))
        {
            return {1.0f, 1.0f, 1.0f};
        }

        const float repeatU = textureU - floorf(textureU);
        const float flippedV = 1.0f - textureV;
        const float repeatV = flippedV - floorf(flippedV);
        const float x = repeatU * static_cast<float>(descriptor.Width) - 0.5f;
        const float y = repeatV * static_cast<float>(descriptor.Height) - 0.5f;
        const float floorX = floorf(x);
        const float floorY = floorf(y);
        const long long x0 = static_cast<long long>(floorX);
        const long long y0 = static_cast<long long>(floorY);
        const float blendX = x - floorX;
        const float blendY = y - floorY;
        const unsigned int ix0 = WrapIndex(x0, descriptor.Width);
        const unsigned int ix1 = WrapIndex(x0 + 1, descriptor.Width);
        const unsigned int iy0 = WrapIndex(y0, descriptor.Height);
        const unsigned int iy1 = WrapIndex(y0 + 1, descriptor.Height);
        const unsigned int stride = ArvoCudaTexture::WordStride(descriptor.Format);
        const unsigned int row0 = descriptor.OffsetTexels + iy0 * descriptor.Width * stride;
        const unsigned int row1 = descriptor.OffsetTexels + iy1 * descriptor.Width * stride;
        const Vec3 color00 = ReadDiffuseTexel(textureTexels, row0 + ix0 * stride, descriptor.Format);
        const Vec3 color10 = ReadDiffuseTexel(textureTexels, row0 + ix1 * stride, descriptor.Format);
        const Vec3 color01 = ReadDiffuseTexel(textureTexels, row1 + ix0 * stride, descriptor.Format);
        const Vec3 color11 = ReadDiffuseTexel(textureTexels, row1 + ix1 * stride, descriptor.Format);
        const Vec3 top = Add(
            Multiply(color00, 1.0f - blendX),
            Multiply(color10, blendX));
        const Vec3 bottom = Add(
            Multiply(color01, 1.0f - blendX),
            Multiply(color11, blendX));
        return Add(
            Multiply(top, 1.0f - blendY),
            Multiply(bottom, blendY));
    }

    __device__ float Dot(const Vec3& left, const Vec3& right)
    {
        return left.X * right.X + left.Y * right.Y + left.Z * right.Z;
    }

    __device__ Vec3 Cross(const Vec3& left, const Vec3& right)
    {
        return {
            left.Y * right.Z - left.Z * right.Y,
            left.Z * right.X - left.X * right.Z,
            left.X * right.Y - left.Y * right.X};
    }

    __device__ Vec3 Normalize(const Vec3& value)
    {
        const float lengthSquared = Dot(value, value);
        if (lengthSquared <= 1.0e-20f)
            return {0.0f, 0.0f, 0.0f};
        return Multiply(value, rsqrtf(lengthSquared));
    }

    __device__ Vec3 Reflect(const Vec3& direction, const Vec3& normal)
    {
        return Subtract(direction, Multiply(normal, 2.0f * Dot(direction, normal)));
    }

    __device__ float Component(const Vec3& value, unsigned int axis)
    {
        return axis == 0 ? value.X : (axis == 1 ? value.Y : value.Z);
    }

    __device__ unsigned int Hash(unsigned int value)
    {
        value ^= value >> 16;
        value *= AvalancheMultiplierA;
        value ^= value >> 15;
        value *= AvalancheMultiplierB;
        value ^= value >> 16;
        return value;
    }

    __device__ float Random01(unsigned int seed)
    {
        return static_cast<float>(Hash(seed) & RandomMantissaMask) / RandomMantissaRange;
    }

#include "Sequence.cu"
#include "InteriorLayers.cu"
#include "RectLightIntersection.cu"
#include "FilmMoments.cu"
#include "Adaptive.cu"
#include "ThinLens.cu"

#include "SurfaceTextures.cu"
#include "Triangle.cu"
#include "Sphere.cu"
#include "Bvh.cu"
#include "KdTree.cu"
#include "Bih.cu"
#include "Dispatch.cu"
#include "SurfaceScattering.cu"

    constexpr unsigned BounceSeedMultiplier = 0x9e3779b9u;
    constexpr unsigned SpecularBranchCount = 2, AreaStrataPerAxis = 2;
    static_assert(AreaStrataPerAxis * AreaStrataPerAxis == AreaLightSamples);
    struct WhittedEvents
    {
        PhysicalSample Values[SpecularBranchCount];
    };
    struct WhittedBranch
    {
        Ray RayValue;
        Vec3 Throughput;
        unsigned Depth;
        bool IncludeRegisteredEmission;
        unsigned InteriorMaterial, ParentLayer;
    };
    struct WhittedGeometry
    {
        const PackedAccelerationNode* Nodes;
        const PackedPrimitiveRef* References;
        const PackedTriangle* Triangles;
        const PackedSphere* Spheres;
        const FrameConstants* Frame;
    };

#include "EnvironmentLighting.cu"

    // Enumerate the two ends of the discrete Fresnel CDF. Multiplying Weight
    // by Pdf recovers each branch's f*abs(cos), without random lobe selection.
    // TIR, equal indices and ideal conductors have only one distinct event.
    __device__ WhittedEvents WhittedDeltaEvents(const PhysicalSurface& surface)
    {
        if (!PhysicalDelta(surface))
            return {};
        WhittedEvents events{{SamplePhysical(surface, make_float2(0, 0), 0, true),
                              SamplePhysical(surface, make_float2(0, 0), nextafterf(1, 0), true)}};
        if (events.Values[0].Event == events.Values[1].Event)
            events.Values[1] = {};
        return events;
    }
    __device__ float WhittedVisibility(const WhittedGeometry& geometry, const PhysicalSurface& surface,
        Vec3 position, Vec3 direction, const Vec3* endpoint, bool shadows,
        unsigned long long& shadowRays, unsigned long long& primitiveTests)
    {
        if (!shadows || geometry.Frame->ShadowStrength <= 0)
            return 1;
        Ray segment{PhysicalRayOrigin(surface, position, direction), direction, RayEpsilon, MaximumRayDistance};
        if (endpoint)
        {
            const Vec3 offset = Subtract(*endpoint, segment.Origin);
            const float distance = sqrtf(Dot(offset, offset));
            segment.MaximumDistance = distance - RayEpsilon;
            if (segment.MaximumDistance <= segment.MinimumDistance)
                return 1;
            segment.Direction = Multiply(offset, 1 / distance);
        }
        Hit blocker{};
        blocker.Distance = segment.MaximumDistance;
        ++shadowRays;
        const bool blocked = IntersectScene(geometry.Nodes, geometry.References, geometry.Triangles,
            geometry.Spheres, *geometry.Frame, segment, true, blocker, primitiveTests);
        return blocked ? 1 - fminf(1, fmaxf(0, geometry.Frame->ShadowStrength)) : 1;
    }
    __device__ Vec3 WhittedBeam(const PhysicalSurface& surface, Vec3 currentAbsorption,
                               Vec3 direction, float distance)
    {
        const Vec3 boundary = ToVec3(surface.Material.InteriorAbsorption);
        const Vec3 coefficient = surface.Material.Model == DielectricMaterial &&
            Dot(surface.Geometry, direction) < 0 ? boundary : currentAbsorption;
        return {expf(-distance * coefficient.X), expf(-distance * coefficient.Y),
                expf(-distance * coefficient.Z)};
    }
    __device__ Vec3 WhittedFiniteContribution(const WhittedGeometry& geometry,
        const PhysicalSurface& surface, Vec3 position, Vec3 direction, Vec3 radiance,
        const Vec3* endpoint, bool shadows, float weight,
        unsigned long long& shadowRays, unsigned long long& primitiveTests,
        Vec3 currentAbsorption)
    {
        const PhysicalEvaluation evaluation = EvaluatePhysical(surface, direction, true);
        if (evaluation.Value.X == 0 && evaluation.Value.Y == 0 && evaluation.Value.Z == 0)
            return {};
        const float visibility = WhittedVisibility(geometry, surface, position, direction, endpoint,
            shadows, shadowRays, primitiveTests);
        const float distance = endpoint ? sqrtf(Dot(Subtract(*endpoint, position),
            Subtract(*endpoint, position))) : MaximumRayDistance;
        radiance = Multiply(radiance, WhittedBeam(surface, currentAbsorption, direction, distance));
        return Multiply(Multiply(evaluation.Value, radiance),
            weight * fabsf(Dot(surface.Normal, direction)) * visibility);
    }
    // Deterministic rectangle quadrature for diffuse surfaces; exact directional
    // connections for ideal branches. No stochastic MIS or continuation policy
    // is borrowed from PathTracing or DistributedRayTracing.
    __device__ Vec3 WhittedPhysicalLighting(const WhittedGeometry& geometry, const PackedLight* lights,
        const PhysicalSurface& surface, const WhittedEvents& events, Vec3 position,
        unsigned long long& shadowRays, unsigned long long& primitiveTests,
        const SampleContext& samples, unsigned depth, Vec3 currentAbsorption)
    {
        Vec3 result{};
        for (unsigned index = 0; index < geometry.Frame->LightCount; ++index)
        {
            const PackedLight& light = lights[index];
            if (light.Intensity <= 0)
                continue;
            if (light.Type == DirectionalLightType || light.Type == PointLightType)
            {
                Vec3 direction = light.Direction;
                float weight = light.Intensity;
                const Vec3* endpoint = nullptr;
                if (light.Type == PointLightType)
                {
                    const Vec3 delta = Subtract(light.Position, position);
                    const float distanceSquared = Dot(delta, delta);
                    if (distanceSquared <= RayEpsilon * RayEpsilon)
                        continue;
                    direction = Multiply(delta, rsqrtf(distanceSquared));
                    weight /= distanceSquared;
                    endpoint = &light.Position;
                }
                result = Add(result, WhittedFiniteContribution(geometry, surface, position, direction,
                    light.Color, endpoint, light.CastShadows != 0, weight, shadowRays, primitiveTests,
                    currentAbsorption));
                continue;
            }
            const float area = light.Width * light.Height;
            if (light.Type != RectAreaLightType || area <= 0)
                continue;
            const Vec3 normal = light.Direction;
            const Vec3 helper = fabsf(normal.Y) < BasisParallelThreshold ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
            const Vec3 tangent = Normalize(Cross(helper, normal));
            const Vec3 bitangent = Cross(normal, tangent);
            const Vec3 emitted = Multiply(light.Color, light.Intensity / area);
            if (PhysicalDelta(surface))
            {
                for (unsigned eventIndex = 0; eventIndex < SpecularBranchCount; ++eventIndex)
                {
                    const PhysicalSample& event = events.Values[eventIndex];
                    if (event.Event == 0 || event.Pdf <= 0)
                        continue;
                    const float emitterCosine = -Dot(normal, event.Direction);
                    if (emitterCosine <= 0)
                        continue;
                    const float distance = Dot(Subtract(position, light.Position), normal) / emitterCosine;
                    if (distance <= RayEpsilon)
                        continue;
                    const Vec3 endpoint = Add(position, Multiply(event.Direction, distance));
                    const Vec3 offset = Subtract(endpoint, light.Position);
                    if (fabsf(Dot(offset, tangent)) > light.Width * 0.5f ||
                        fabsf(Dot(offset, bitangent)) > light.Height * 0.5f)
                        continue;
                    const float visibility = WhittedVisibility(geometry, surface, position, event.Direction,
                        &endpoint, light.CastShadows != 0, shadowRays, primitiveTests);
                    result = Add(result, Multiply(Multiply(Multiply(event.Weight, emitted),
                        WhittedBeam(surface, currentAbsorption, event.Direction, distance)),
                        event.Pdf * visibility));
                }
                continue;
            }
            for (unsigned sampleIndex = 0; sampleIndex < AreaLightSamples; ++sampleIndex)
            {
                const float u = (sampleIndex % AreaStrataPerAxis + 0.5f) / AreaStrataPerAxis - 0.5f;
                const float v = (sampleIndex / AreaStrataPerAxis + 0.5f) / AreaStrataPerAxis - 0.5f;
                const Vec3 endpoint = Add(light.Position,
                    Add(Multiply(tangent, u * light.Width), Multiply(bitangent, v * light.Height)));
                const Vec3 offset = Subtract(endpoint, position);
                const float distanceSquared = Dot(offset, offset);
                if (distanceSquared <= RayEpsilon * RayEpsilon)
                    continue;
                const Vec3 direction = Multiply(offset, rsqrtf(distanceSquared));
                const float emitterCosine = -Dot(normal, direction);
                if (emitterCosine <= 0)
                    continue;
                const float weight = area * emitterCosine / (AreaLightSamples * distanceSquared);
                result = Add(result, WhittedFiniteContribution(geometry, surface, position, direction,
                    emitted, &endpoint, light.CastShadows != 0, weight, shadowRays, primitiveTests,
                    currentAbsorption));
            }
        }
        const ArvoCudaEnvironment::View environment = ArvoCudaEnvironment::Read(*geometry.Frame);
        if (ArvoCudaEnvironment::Has(environment))
        {
            if (PhysicalDelta(surface))
            {
                for (unsigned index = 0; index < SpecularBranchCount; ++index)
                {
                    const PhysicalSample& event = events.Values[index];
                    if (event.Event != 0 && event.Pdf > 0)
                    {
                        const float visible = WhittedVisibility(geometry, surface, position, event.Direction,
                            nullptr, true, shadowRays, primitiveTests);
                        result = Add(result, Multiply(Multiply(Multiply(event.Weight,
                            DirectEnvironmentRadiance(geometry, event.Direction)),
                            WhittedBeam(surface, currentAbsorption, event.Direction, MaximumRayDistance)),
                            event.Pdf * visible));
                    }
                }
            }
            else
            {
                float pdf = 0;
                const Vec3 direction = EnvironmentVector(ArvoCudaEnvironment::Sample(environment,
                    Sample2D(samples, (depth + 1u) * BounceSeedMultiplier ^ 0x454e564cu), pdf));
                if (pdf > 0)
                {
                    result = Add(result, WhittedFiniteContribution(geometry, surface, position, direction,
                        DirectEnvironmentRadiance(geometry, direction), nullptr, true, 1 / pdf,
                        shadowRays, primitiveTests, currentAbsorption));
                }
            }
        }
        return result;
    }

    __device__ Vec3 Background(const FrameConstants& constants, const Vec3& direction)
    {
        const float3 value = ArvoCudaEnvironment::Evaluate(ArvoCudaEnvironment::Read(constants),
            make_float3(constants.BackgroundBottom.X, constants.BackgroundBottom.Y, constants.BackgroundBottom.Z),
            make_float3(constants.BackgroundTop.X, constants.BackgroundTop.Y, constants.BackgroundTop.Z),
            make_float3(direction.X, direction.Y, direction.Z));
        return {value.x, value.y, value.z};
    }

    __device__ void AccumulateLightSample(
        const Vec3& lightDirection,
        const Vec3& radiance,
        float visibility,
        const Vec3& surfaceNormal,
        const Vec3& viewDirection,
        const Vec3& diffuse,
        const Vec3& specular,
        float shininess,
        Vec3& direct)
    {
        const float directionLengthSquared = Dot(lightDirection, lightDirection);
        if (!isfinite(directionLengthSquared) || directionLengthSquared <= MinimumDirectionLengthSquared)
        {
            return;
        }
        const Vec3 direction = Multiply(lightDirection, rsqrtf(directionLengthSquared));
        const float normalToLight = fmaxf(Dot(surfaceNormal, direction), 0.0f);
        if (normalToLight <= 0.0f)
        {
            return;
        }
        const Vec3 visibleRadiance = Multiply(
            radiance,
            fminf(1.0f, fmaxf(0.0f, visibility)));
        direct = Add(
            direct,
            Multiply(Multiply(diffuse, visibleRadiance), normalToLight));
        const Vec3 halfVector = Normalize(Add(direction, viewDirection));
        const float specularAmount = powf(
            fmaxf(Dot(surfaceNormal, halfVector), 0.0f),
            fmaxf(shininess, 1.0f));
        direct = Add(
            direct,
            Multiply(Multiply(specular, visibleRadiance), specularAmount));
    }

    __device__ void AccumulateFiniteLight(
        const PackedAccelerationNode* nodes,
        const PackedPrimitiveRef* primitiveRefs,
        const PackedTriangle* triangles,
        const PackedSphere* spheres,
        const FrameConstants& constants,
        const PackedLight& light,
        const Vec3& lightPosition,
        float emitterWeight,
        bool areaEmitter,
        const Vec3& position,
        const Vec3& surfaceNormal,
        const Vec3& viewDirection,
        const Vec3& diffuse,
        const Vec3& specular,
        float shininess,
        Vec3& direct,
        unsigned long long& shadowRays,
        unsigned long long& primitiveTests)
    {
        if (light.Intensity <= 0.0f || emitterWeight <= 0.0f)
        {
            return;
        }
        const Vec3 toLight = Subtract(lightPosition, position);
        const float distanceSquared = Dot(toLight, toLight);
        if (!isfinite(distanceSquared)
            || distanceSquared <= RayEpsilon * RayEpsilon)
        {
            return;
        }
        const float distance = sqrtf(distanceSquared);
        const Vec3 directionToLight = Multiply(toLight, 1.0f / distance);
        const float surfaceCosine =
            fmaxf(Dot(surfaceNormal, directionToLight), 0.0f);
        if (surfaceCosine <= 0.0f)
        {
            return;
        }
        float emitterCosine = 1.0f;
        if (areaEmitter)
        {
            emitterCosine = fmaxf(
                Dot(light.Direction, Multiply(directionToLight, -1.0f)),
                0.0f);
            if (emitterCosine <= 0.0f)
            {
                return;
            }
        }

        float visibility = 1.0f;
        if (constants.ShadowStrength > 0.0f && light.CastShadows != 0u)
        {
            Ray shadowRay;
            shadowRay.Origin =
                Add(position, Multiply(surfaceNormal, RayEpsilon));
            // Aim from the displaced origin; the original segment can hit its emitter.
            const Vec3 shadowOffset = Subtract(lightPosition, shadowRay.Origin);
            const float shadowDistance = sqrtf(Dot(shadowOffset, shadowOffset));
            shadowRay.MinimumDistance = RayEpsilon;
            shadowRay.MaximumDistance = shadowDistance - RayEpsilon;
            if (shadowRay.MaximumDistance > shadowRay.MinimumDistance)
            {
                shadowRay.Direction = Multiply(shadowOffset, 1.0f / shadowDistance);
                ++shadowRays;
                Hit shadowHit;
                shadowHit.Distance = shadowRay.MaximumDistance;
                shadowHit.Normal = {0.0f, 0.0f, 0.0f};
                shadowHit.Color = {1.0f, 1.0f, 1.0f};
                shadowHit.MaterialIndex = 0u;
                shadowHit.TexCoordX = 0.0f;
                shadowHit.TexCoordY = 0.0f;
                shadowHit.HasTexCoord = 0u;
                if (IntersectScene(
                        nodes,
                        primitiveRefs,
                        triangles,
                        spheres,
                        constants,
                        shadowRay,
                        true,
                        shadowHit,
                        primitiveTests))
                {
                    visibility = 1.0f - constants.ShadowStrength;
                }
            }
        }
        const float attenuation =
            light.Intensity * emitterCosine * emitterWeight / distanceSquared;
        AccumulateLightSample(
            directionToLight,
            Multiply(light.Color, attenuation),
            visibility,
            surfaceNormal,
            viewDirection,
            diffuse,
            specular,
            shininess,
            direct);
    }
}

ARVO_KERNEL void TracePixelsKernel(
    const PackedAccelerationNode* nodes,
    const PackedPrimitiveRef* primitiveRefs,
    const PackedTriangle* triangles,
    const PackedSphere* spheres,
    const PackedMaterial* materials,
    const PackedLight* lights,
    const PackedTexture* textures,
    const unsigned int* textureTexels,
    const FrameConstants* constantsPointer,
    Vec4* accumulation,
    unsigned int* sampleCounts,
    GroupStatistics* groupStatistics,
    unsigned int* sampleTargets)
{
    const FrameConstants constants = *constantsPointer;
    const unsigned int localIndex = TransportLane();
    unsigned long long primaryRays = 0;
    unsigned long long shadowRays = 0;
    unsigned long long reflectionRays = 0;
    unsigned long long primitiveTests = 0;
    if (localIndex < constants.PixelCount)
    {
        const unsigned int pixelIndex = constants.PixelBegin + localIndex;
        const unsigned int x = pixelIndex % constants.Width;
        const unsigned int y = pixelIndex / constants.Width;
        Vec4 moments = accumulation[pixelIndex];
        unsigned int completedSamples = sampleCounts[pixelIndex];
        const bool pilot = constants.AdaptiveEnabled != 0u && constants.AdaptivePhase == AdaptivePilotPhase;
        if (constants.AdaptiveEnabled == 0u && constants.SampleBegin == 0u)
            sampleTargets[pixelIndex] = constants.TotalSamples;
        const unsigned int target = pilot ? constants.AdaptivePilotSamples : sampleTargets[pixelIndex];
        for (unsigned int sampleOffset = 0; sampleOffset < constants.SampleCount; ++sampleOffset)
        {
            const unsigned int sample = constants.SampleBegin + sampleOffset;
            if (sample >= target)
                break;
            ++primaryRays;
            const SampleContext samples = AdaptiveSampleContext(x + constants.TileX, y + constants.TileY, sample, target, constants);
            float jitterX = 0.5f;
            float jitterY = 0.5f;
            if (samples.SampleCount > 1u || samples.Sequence != IndependentSequence || samples.SamplingSeed != 0)
            {
                const float2 pixelSample = Sample2D(samples, 0u);
                jitterX = pixelSample.x;
                jitterY = pixelSample.y;
            }
            const float u = (static_cast<float>(x + constants.TileX) + jitterX) / constants.FullWidth;
            const float v = (static_cast<float>(y + constants.TileY) + jitterY) / constants.FullHeight;
            const float screenX = (2.0f * u - 1.0f) * constants.HalfWidth;
            const float screenY = (1.0f - 2.0f * v) * constants.HalfHeight;
            Ray ray;
            ray.Origin = constants.CameraPosition;
            ray.Direction = Normalize(Add(
                Add(constants.CameraForward, Multiply(constants.CameraRight, screenX)),
                Multiply(constants.CameraUp, screenY)));
            if (constants.LensRadius > 0)
                ApplyThinLens(ray, constants, Sample2D(samples, LensSampleDimension));
            ray.MinimumDistance = RayEpsilon;
            ray.MaximumDistance = MaximumRayDistance;
            Vec3 radiance = {0.0f, 0.0f, 0.0f};
            // Depth-first traversal retains at most one deferred sibling per
            // level. Capacity is depth+1; traced branch count can be exponential.
            InteriorLayers layers;
            WhittedBranch pending[Arvo::RayTracing::CudaLimits::WhittedBranchCapacity];
            unsigned pendingCount = 1;
            pending[0] = {ray, {1, 1, 1}, 0, true, constants.CameraInterior, 0};
            while (pendingCount != 0)
            {
                const WhittedBranch branch = pending[--pendingCount];
                ray = branch.RayValue;
                Vec3 throughput = branch.Throughput;
                const unsigned bounce = branch.Depth;
                unsigned interiorMaterial = branch.InteriorMaterial;
                Hit hit;
                hit.Distance = ray.MaximumDistance;
                hit.Normal = {0.0f, 0.0f, 0.0f};
                hit.Color = {1.0f, 1.0f, 1.0f};
                hit.MaterialIndex = 0;
                hit.TexCoordX = 0.0f;
                hit.TexCoordY = 0.0f;
                hit.HasTexCoord = 0u;
                const bool found = IntersectScene(
                    nodes, primitiveRefs, triangles, spheres, constants,
                    ray, false, hit, primitiveTests);
                float segmentEnd = found ? hit.Distance : ray.MaximumDistance;
                const unsigned rectangle = IntersectRectLights(lights, constants.LightCount, ray.Origin, ray.Direction, ray.MinimumDistance, segmentEnd);
                if (interiorMaterial == ~0u && found && !hit.FrontFace &&
                    (materials[hit.MaterialIndex].InteriorAbsorption.X > 0 ||
                     materials[hit.MaterialIndex].InteriorAbsorption.Y > 0 ||
                     materials[hit.MaterialIndex].InteriorAbsorption.Z > 0))
                    interiorMaterial = hit.MaterialIndex;
                const Vec3 absorption = interiorMaterial == InvalidPrimitiveIndex ? Vec3{} :
                    ToVec3(materials[interiorMaterial].InteriorAbsorption);
                const float distance = segmentEnd;
                throughput = Multiply(throughput, Vec3{expf(-absorption.X * distance),
                    expf(-absorption.Y * distance), expf(-absorption.Z * distance)});
                if (rectangle != ~0u)
                {
                    if (branch.IncludeRegisteredEmission)
                    {
                        const PackedLight source = lights[rectangle];
                        const float scale = source.Intensity / (source.Width * source.Height);
                        radiance = Add(radiance, Multiply(throughput, Multiply(source.Color, scale)));
                    }
                    continue;
                }
                if (!found)
                {
                    if (branch.IncludeRegisteredEmission || !ArvoCudaEnvironment::Has(ArvoCudaEnvironment::Read(constants)))
                    {
                        radiance = Add(radiance, Multiply(throughput, Background(constants, ray.Direction)));
                    }
                    continue;
                }
                const PackedMaterial material = ApplyEmissionTexture(constants, materials[
                    hit.MaterialIndex < constants.MaterialCount ? hit.MaterialIndex : 0], make_float2(hit.TexCoordX, hit.TexCoordY), hit.HasTexCoord);
                Vec3 textureColor = {1.0f, 1.0f, 1.0f};
                if (hit.HasTexCoord != 0u)
                {
                    textureColor = SampleDiffuseTexture(
                        textures,
                        textureTexels,
                        constants,
                        material.DiffuseTextureIndex,
                        hit.TexCoordX,
                        hit.TexCoordY);
                }
                const Vec3 surface = Multiply(hit.Color, textureColor);
                const Vec3 diffuse = Multiply(
                    surface,
                    Multiply(ToVec3(material.AlbedoReflectivity),
                        1.0f));
                const Vec3 position = Add(ray.Origin, Multiply(ray.Direction, hit.Distance));
                const Vec3 viewDirection = Normalize(Multiply(ray.Direction, -1.0f));
                if (material.Model != LegacyMaterial)
                {
                    const unsigned exterior = material.Model == DielectricMaterial && !hit.FrontFace ?
                        CameraParent(layers, branch.ParentLayer, constants.CameraParents) : interiorMaterial;
                    const Vec3 exteriorAbsorption = exterior == ~0u ? Vec3{} :
                        ToVec3(materials[exterior].InteriorAbsorption);
                    const PhysicalSurface bsdf = MakePhysicalSurface(constants, material, hit, viewDirection, surface);
                    const WhittedEvents events = WhittedDeltaEvents(bsdf);
                    const WhittedGeometry geometry{nodes, primitiveRefs, triangles, spheres, &constants};
                    const Vec3 emission = branch.IncludeRegisteredEmission || material.SampledEmitter == 0
                        ? ToVec3(material.Emission) : Vec3{};
                    const Vec3 directPhysical = WhittedPhysicalLighting(geometry, lights, bsdf, events,
                        position, shadowRays, primitiveTests, samples, bounce, exteriorAbsorption);
                    radiance = Add(radiance, Multiply(throughput, Add(emission, directPhysical)));
                    if (bounce == constants.MaxReflectionBounces)
                        continue;
                    for (unsigned eventIndex = 0; eventIndex < SpecularBranchCount; ++eventIndex)
                    {
                        const PhysicalSample& event = events.Values[eventIndex];
                        if (event.Event == 0 || event.Pdf <= 0)
                            continue;
                        const Vec3 branchWeight = Multiply(Multiply(throughput, event.Weight), event.Pdf);
                        if (branchWeight.X == 0 && branchWeight.Y == 0 && branchWeight.Z == 0)
                            continue;
                        const Ray continuation{PhysicalRayOrigin(bsdf, position, event.Direction),
                            event.Direction, RayEpsilon, MaximumRayDistance};
                        unsigned nextInterior = interiorMaterial;
                        unsigned nextParent = branch.ParentLayer;
                        if ((event.Event & ArvoCuda::ScatteringTransmission) != 0)
                        {
                            CrossCameraInterior(layers, nextInterior, nextParent,
                                                bounce, hit.FrontFace != 0, hit.MaterialIndex, constants.CameraParents);
                        }
                        pending[pendingCount++] = {continuation, branchWeight, bounce + 1, false, nextInterior, nextParent};
                        ++reflectionRays;
                    }
                    continue;
                }
                Vec3 direct = Add(
                    ToVec3(material.Emission),
                    Multiply(
                        Multiply(surface, ToVec3(material.AmbientShininess)),
                        fmaxf(0.0f, constants.AmbientIntensity)));
                for (unsigned int lightIndex = 0; lightIndex < constants.LightCount; ++lightIndex)
                {
                    const PackedLight light = lights[lightIndex];
                    if (light.Type == DirectionalLightType)
                    {
                        const Vec3 directionToLight = light.Direction;
                        const float cosine =
                            fmaxf(0.0f, Dot(hit.Normal, directionToLight));
                        if (cosine <= 0.0f || light.Intensity <= 0.0f)
                        {
                            continue;
                        }
                        float visibility = 1.0f;
                        if (constants.ShadowStrength > 0.0f
                            && light.CastShadows != 0u)
                        {
                            ++shadowRays;
                            Ray shadowRay;
                            const Vec3 shadowNormal =
                                Dot(hit.Normal, directionToLight) >= 0.0f
                                    ? hit.Normal
                                    : Multiply(hit.Normal, -1.0f);
                            shadowRay.Origin =
                                Add(position, Multiply(shadowNormal, RayEpsilon));
                            shadowRay.Direction = directionToLight;
                            shadowRay.MinimumDistance = RayEpsilon;
                            shadowRay.MaximumDistance = MaximumRayDistance;
                            Hit shadowHit;
                            shadowHit.Distance = shadowRay.MaximumDistance;
                            shadowHit.Normal = {0.0f, 0.0f, 0.0f};
                            shadowHit.Color = {1.0f, 1.0f, 1.0f};
                            shadowHit.MaterialIndex = 0u;
                            shadowHit.TexCoordX = 0.0f;
                            shadowHit.TexCoordY = 0.0f;
                            shadowHit.HasTexCoord = 0u;
                            if (IntersectScene(
                                    nodes,
                                    primitiveRefs,
                                    triangles,
                                    spheres,
                                    constants,
                                    shadowRay,
                                    true,
                                    shadowHit,
                                    primitiveTests))
                            {
                                visibility = 1.0f - constants.ShadowStrength;
                            }
                        }
                        AccumulateLightSample(
                            directionToLight,
                            Multiply(light.Color, light.Intensity),
                            visibility,
                            hit.Normal,
                            viewDirection,
                            diffuse,
                            ToVec3(material.Specular),
                            material.AmbientShininess.W,
                            direct);
                    }
                    else if (light.Type == PointLightType)
                    {
                        AccumulateFiniteLight(
                            nodes,
                            primitiveRefs,
                            triangles,
                            spheres,
                            constants,
                            light,
                            light.Position,
                            1.0f,
                            false,
                            position,
                            hit.Normal,
                            viewDirection,
                            diffuse,
                            ToVec3(material.Specular),
                            material.AmbientShininess.W,
                            direct,
                            shadowRays,
                            primitiveTests);
                    }
                    else if (light.Type == RectAreaLightType)
                    {
                        const Vec3 emissionDirection = light.Direction;
                        const Vec3 helper =
                            fabsf(emissionDirection.Y) < BasisParallelThreshold
                            ? Vec3{0.0f, 1.0f, 0.0f}
                            : Vec3{1.0f, 0.0f, 0.0f};
                        const Vec3 tangent =
                            Normalize(Cross(helper, emissionDirection));
                        const Vec3 bitangent =
                            Normalize(Cross(emissionDirection, tangent));
#pragma unroll
                        for (unsigned int sampleIndex = 0u;
                             sampleIndex < AreaLightSamples;
                             ++sampleIndex)
                        {
                            float offsetX = (sampleIndex & 1u) != 0u ? (1.0f / AreaLightSamples) : -(1.0f / AreaLightSamples);
                            float offsetY = (sampleIndex & 2u) != 0u ? (1.0f / AreaLightSamples) : -(1.0f / AreaLightSamples);

                            const Vec3 samplePosition = Add(
                                Add(
                                    light.Position,
                                    Multiply(
                                        tangent,
                                        offsetX * light.Width)),
                                Multiply(
                                    bitangent,
                                    offsetY * light.Height));
                            AccumulateFiniteLight(
                                nodes,
                                primitiveRefs,
                                triangles,
                                spheres,
                                constants,
                                light,
                                samplePosition,
                                (1.0f / AreaLightSamples),
                                true,
                                position,
                                hit.Normal,
                                viewDirection,
                                diffuse,
                                ToVec3(material.Specular),
                                material.AmbientShininess.W,
                                direct,
                                shadowRays,
                                primitiveTests);
                        }
                    }
                }
                if (!branch.IncludeRegisteredEmission && material.SampledEmitter != 0)
                    direct = Subtract(direct, ToVec3(material.Emission));
                direct = Add(direct, LegacyEnvironmentLighting(WhittedGeometry{nodes, primitiveRefs, triangles, spheres, &constants}, position, hit.Normal, viewDirection,
                    diffuse, ToVec3(material.Specular), material.AmbientShininess.W, false,
                    samples, bounce, shadowRays, primitiveTests));
                const float reflectivity = fminf(1.0f, fmaxf(0.0f, material.AlbedoReflectivity.W));

                radiance = Add(radiance, Multiply(Multiply(throughput, direct), 1.0f - reflectivity));
                if (reflectivity <= 0.0f || bounce == constants.MaxReflectionBounces)
                    continue;
                const Vec3 reflectedDirection =
                    Normalize(Reflect(ray.Direction, hit.Normal));
                const Vec3 reflectionNormal =
                    Dot(hit.Normal, reflectedDirection) >= 0.0f
                        ? hit.Normal
                        : Multiply(hit.Normal, -1.0f);
                ray.Origin =
                    Add(position, Multiply(reflectionNormal, RayEpsilon));
                ray.Direction = reflectedDirection;
                pending[pendingCount++] = {ray, Multiply(throughput, reflectivity), bounce + 1, true,
                                           interiorMaterial, branch.ParentLayer};
                ++reflectionRays;
            }
            AccumulateFilmSample(moments, completedSamples, radiance);
        }
        if (pilot && completedSamples == constants.AdaptivePilotSamples)
        {
            sampleTargets[pixelIndex] = AdaptiveSampleBudget(moments, completedSamples, constants);
            moments = {0.0f, 0.0f, 0.0f, 0.0f};
            completedSamples = 0u;
        }
        accumulation[pixelIndex] = moments;
        sampleCounts[pixelIndex] = completedSamples;
    }

#include "GroupStatistics.cuh"
}


#include "QueryRays.cu"

ARVO_RAYGEN(TracePixelsKernel)
