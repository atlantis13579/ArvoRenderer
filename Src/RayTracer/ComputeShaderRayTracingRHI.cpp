#include "Renderer/SubsurfaceValidation.h"
#include "ComputeShaderRayTracingRHI.h"
#include "Core/ShaderCompression.h"
#include "Renderer/Reconstruction.h"
#include "Renderer/AdaptiveReconstruction.h"
#include "Renderer/PathFrameData.h"
#include "Renderer/SpectralSceneData.h"
#include "Renderer/GeometryGuides.h"
#include "Renderer/TemporalReconstruction.h"
#include "Renderer/MicropolygonPreparation.h"
#include <type_traits>
#include "Backends/Compute/Limits.h"
#include "Backends/Compute/BidirectionalLayout.h"
#include "Backends/Compute/MetropolisLayout.h"
#include "Backends/Compute/PhotonLayout.h"
#include "Backends/Compute/ProgressivePhotonLayout.h"
#include "Backends/Compute/VertexConnectionMergingDispatch.h"
#include "Backends/Compute/PointGiGeometry.h"
#include "Renderer/EmitterData.h"

#include "Renderer/RayTracingBackendCommon.h"
#include "Backends/Compute/BihBuilder.h"
#include "Backends/Compute/InstancingBuilder.h"
#include "Backends/Compute/SpatialBvhBuilder.h"
#include "Backends/Compute/BvhBuilder.h"
#include "Backends/Compute/KdTreeBuilder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  include "ComputeShaderBytecode.h"
#  if !defined(NOMINMAX)
#    define NOMINMAX
#  endif
#  include <Windows.h>
#  include <d3d12.h>
#  include <dxgi1_6.h>
#  include <wrl/client.h>
#endif

namespace Arvo
{
namespace RayTracing
{
    namespace
    {
#if defined(_WIN32)
        using Microsoft::WRL::ComPtr;

        constexpr std::uint32_t SphereBit = 0x80000000u;

        constexpr uint32_t SpectralPaletteDescriptor = 10, SpectralReferenceDescriptor = 11;
        constexpr uint32_t SceneDescriptorCount = 12, FrameDescriptorBegin = SceneDescriptorCount;
        constexpr uint32_t InstanceErrorDescriptor = FrameDescriptorBegin + 5;
        constexpr uint32_t DescriptorCount = InstanceErrorDescriptor + 1;
        constexpr std::uint32_t ThreadsPerGroup = 256;
        constexpr std::uint32_t PixelChunkSize = 262144;
        constexpr std::uint32_t PrimarySamplesPerLaunch = 1048576;
        constexpr std::uint64_t MaximumRawNodeBufferBytes =
            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1;
        constexpr std::uint32_t DirectionalLightType = 0;
        constexpr std::uint32_t PointLightType = 1;
        constexpr std::uint32_t RectAreaLightType = 2;
        constexpr std::size_t ReadbackChunkSize = 32u * 1024u * 1024u;
        constexpr float Pi = 3.14159265358979323846f;
        constexpr DWORD GpuWaitTimeoutMilliseconds = 120000;
        constexpr DWORD GpuWaitPollMilliseconds = 250;

        struct Vec3
        {
            float X = 0.0f;
            float Y = 0.0f;
            float Z = 0.0f;
        };

        struct alignas(16) Vec4
        {
            float X = 0.0f;
            float Y = 0.0f;
            float Z = 0.0f;
            float W = 0.0f;
        };

        struct alignas(16) PackedBvhNode
        {
            float MinX = 0.0f;
            float MinY = 0.0f;
            float MinZ = 0.0f;
            std::uint32_t FirstOrEscape = 0;
            float MaxX = 0.0f;
            float MaxY = 0.0f;
            float MaxZ = 0.0f;
            std::uint32_t PrimitiveCount = 0;
        };

        struct PackedPrimitiveRef
        {
            std::uint32_t TypeAndIndex = 0;
        };

        struct alignas(16) PackedTriangle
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
            std::uint32_t MaterialIndex = 0;
            std::uint32_t Flags = 0;
            std::uint32_t Padding0 = 0;
            std::uint32_t Padding1 = 0;
        };

        struct alignas(16) PackedSphere
        {
            Vec4 CenterRadius;
            std::uint32_t MaterialIndex = 0;
            std::uint32_t Padding0 = 0;
            std::uint32_t Padding1 = 0;
            std::uint32_t Padding2 = 0;
        };

        struct alignas(16) PackedMaterial
        {
            Vec4 AlbedoReflectivity;
            Vec4 AmbientShininess;
            Vec4 Specular;
            Vec4 Emission;
            std::uint32_t DiffuseTextureIndex = InvalidRayTextureIndex;
            std::uint32_t SampledEmitter = 0;
            std::uint32_t Model = 0;
            float ExteriorAbbeNumber = 0;
            Vec4 Optical;
            Vec4 ConductorIndex;
            Vec4 ConductorExtinction;
            uint32_t NormalTextureIndex, OpacityTextureIndex;
            float Opacity, AlphaCutoff, NormalScale;
            uint32_t RoughnessTextureIndex = InvalidRayTextureIndex;
            uint32_t EmissionTextureIndex = InvalidRayTextureIndex;
            float InteriorAbbeNumber{};
            Vec4 InteriorAbsorption;
        };

        struct alignas(16) PackedLight
        {
            Vec3 Position;
            std::uint32_t Type = DirectionalLightType;
            Vec3 Direction;
            float Intensity = 0.0f;
            Vec3 Color;
            std::uint32_t CastShadows = 0;
            float Width = 0.0f;
            float Height = 0.0f;
            std::uint32_t Padding0 = 0;
            std::uint32_t Padding1 = 0;
        };

        // Packed shader fields; upload records have the required CBV alignment.
        struct FrameConstants
        {
            Vec3 CameraPosition;
            std::uint32_t Width = 0;
            Vec3 CameraForward;
            std::uint32_t Height = 0;
            Vec3 CameraRight;
            std::uint32_t TotalSamples = 0;
            Vec3 CameraUp;
            std::uint32_t MaxReflectionBounces = 0;
            float HalfWidth = 0.0f;
            float HalfHeight = 0.0f;
            std::uint32_t MaterialCount = 0;
            std::uint32_t LightCount = 0;
            Vec3 BackgroundTop;
            float AmbientIntensity = 0.0f;
            Vec3 BackgroundBottom;
            std::uint32_t NodeCount = 0;
            std::uint32_t PrimitiveRefCount = 0;
            std::uint32_t TriangleCount = 0;
            std::uint32_t SphereCount = 0;
            float ShadowStrength = 0.0f;
            std::uint32_t PixelBegin = 0;
            std::uint32_t PixelCount = 0;
            std::uint32_t SampleBegin = 0;
            std::uint32_t SampleCount = 0;
            std::uint32_t GammaCorrection = 0;
            std::uint32_t GroupCount = 0;
            std::uint32_t TextureCount = 0;
            std::uint32_t TextureTexelCount = 0;
            std::uint32_t FullWidth = 0;
            std::uint32_t FullHeight = 0;
            std::uint32_t TileX = 0;
            std::uint32_t TileY = 0;
            std::uint32_t Integrator = 0;
            std::uint32_t TransportFlags = 0;
            std::uint32_t RouletteStartDepth = 0;
            std::uint32_t SamplingSequence = 0;
            std::uint32_t AdaptiveEnabled = 0;
            std::uint32_t AdaptivePilotSamples = 0;
            std::uint32_t AdaptiveMinimumSamples = 0;
            std::uint32_t AdaptivePhase = 0;
            float AdaptiveRelativeError = 0.0f;
            float AdaptiveAbsoluteError = 0.0f;
            std::uint32_t Acceleration = 0;
            std::uint32_t InstanceNodeCount = 0;
            float LensRadius = 0;
            float FocusDistance = 0;
            std::uint32_t SamplingSeed = 0;
            std::uint32_t CameraInterior = InvalidRayPrimitiveIndex;
            InteriorParents CameraParents{};
        };

        struct Counter64Parts
        {
            std::uint32_t Low = 0;
            std::uint32_t High = 0;

            std::uint64_t Value() const
            {
                return static_cast<std::uint64_t>(Low)
                    | (static_cast<std::uint64_t>(High) << 32);
            }
        };

        struct GroupStatistics
        {
            Counter64Parts PrimaryRays;
            Counter64Parts ShadowRays;
            Counter64Parts ReflectionRays;
            Counter64Parts PrimitiveTests;
        };

        static_assert(sizeof(Vec4) == 16, "Compute Vec4 ABI mismatch.");
        static_assert(sizeof(PackedBvhNode) == 32, "Compute BVH ABI mismatch.");
        static_assert(sizeof(PackedPrimitiveRef) == 4, "Compute primitive ABI mismatch.");
        static_assert(sizeof(PackedTriangle) == 192, "Compute triangle ABI mismatch.");
        static_assert(offsetof(PackedTriangle, TexCoord01) == 144, "Compute triangle field ABI mismatch.");
        static_assert(offsetof(PackedTriangle, MaterialIndex) == 176, "Compute triangle field ABI mismatch.");
        static_assert(sizeof(PackedSphere) == 32, "Compute sphere ABI mismatch.");
        static_assert(sizeof(PackedMaterial) == 176, "Compute material ABI mismatch.");
        static_assert(
            offsetof(PackedMaterial, AmbientShininess) == 16
                && offsetof(PackedMaterial, Specular) == 32
                && offsetof(PackedMaterial, Emission) == 48
                && offsetof(PackedMaterial, DiffuseTextureIndex) == 64
                && offsetof(PackedMaterial, Model) == 72
                && offsetof(PackedMaterial, Optical) == 80
                && offsetof(PackedMaterial, ConductorIndex) == 96
                && offsetof(PackedMaterial, ConductorExtinction) == 112,
            "Compute material field ABI mismatch.");
        static_assert(sizeof(PackedLight) == 64, "Compute light ABI mismatch.");
        static_assert(
            offsetof(PackedLight, Type) == 12
                && offsetof(PackedLight, Direction) == 16
                && offsetof(PackedLight, Intensity) == 28
                && offsetof(PackedLight, Color) == 32
                && offsetof(PackedLight, CastShadows) == 44
                && offsetof(PackedLight, Width) == 48,
            "Compute light field ABI mismatch.");
        static_assert(
            sizeof(FrameConstants) == 368
                && offsetof(FrameConstants, ShadowStrength) == 124,
            "Compute constants ABI mismatch.");
        static_assert(offsetof(FrameConstants, Acceleration) == 216, "Acceleration constant ABI mismatch.");
        static_assert(offsetof(FrameConstants, InstanceNodeCount) == 220, "Instance constant ABI mismatch.");
        static_assert(offsetof(FrameConstants, LensRadius) == 224 && offsetof(FrameConstants, FocusDistance) == 228,
            "Compute lens constant ABI mismatch.");
        static_assert(offsetof(FrameConstants, SamplingSeed) == 232, "Compute sampling seed ABI mismatch.");
        constexpr uint32_t RootTableCost = 2, RootBufferCost = 4, RootFrameCost = 4;
        static_assert(RootFrameCost + RootTableCost + RootBufferCost <= D3D12_MAX_ROOT_COST,
                      "Compute root signature exceeds the hardware budget.");
        constexpr uint64_t FrameAlignment = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;
        constexpr uint64_t MediumConstantOffset =
            (sizeof(FrameConstants) + FrameAlignment - 1) / FrameAlignment * FrameAlignment;
        constexpr uint64_t FrameConstantStride = MediumConstantOffset + FrameAlignment;
        constexpr uint64_t FrameConstantPageBytes = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        constexpr uint64_t FrameConstantsPerPage = FrameConstantPageBytes / FrameConstantStride;
        static_assert(sizeof(FrameConstants) <= MediumConstantOffset, "Frame constants overlap medium data.");
        static_assert(sizeof(PathFrameData) <= FrameConstantStride - MediumConstantOffset,
                      "Grow the medium CBV slot.");
        constexpr uint32_t MediumRootParameter = 5;
        static_assert(sizeof(Counter64Parts) == 8, "Compute counter ABI mismatch.");
        static_assert(offsetof(FrameConstants, FullWidth) == 160, "Tile constant ABI mismatch.");
        static_assert(offsetof(FrameConstants, Integrator) == 176, "Integrator constant ABI mismatch.");
        static_assert(offsetof(FrameConstants, AdaptiveEnabled) == 192, "Adaptive constant ABI mismatch.");
        static_assert(sizeof(Ray) == 32 && offsetof(Ray, Direction) == 12
            && offsetof(Ray, MinDistance) == 24, "Compute query-ray layout must match native RayData.");
        static_assert(sizeof(RayQueryHit) == 64 && offsetof(RayQueryHit, PrimitiveIndex) == 28
            && offsetof(RayQueryHit, Flags) == 44, "Compute query-hit layout must match native QueryHit.");
        static_assert(sizeof(GroupStatistics) == 32, "Compute statistics ABI mismatch.");

        Vec3 ToVec3(const Float3& value)
        {
            return {value.X, value.Y, value.Z};
        }

        Vec4 ToVec4(const Float3& value, float w = 0.0f)
        {
            return {value.X, value.Y, value.Z, w};
        }

        Vec3 Add(const Vec3& left, const Vec3& right)
        {
            return {left.X + right.X, left.Y + right.Y, left.Z + right.Z};
        }

        Vec3 Subtract(const Vec3& left, const Vec3& right)
        {
            return {left.X - right.X, left.Y - right.Y, left.Z - right.Z};
        }

        Vec3 Multiply(const Vec3& value, float scalar)
        {
            return {value.X * scalar, value.Y * scalar, value.Z * scalar};
        }

        float Dot(const Vec3& left, const Vec3& right)
        {
            return left.X * right.X + left.Y * right.Y + left.Z * right.Z;
        }

        Vec3 Cross(const Vec3& left, const Vec3& right)
        {
            return {
                left.Y * right.Z - left.Z * right.Y,
                left.Z * right.X - left.X * right.Z,
                left.X * right.Y - left.Y * right.X};
        }

        Vec3 NormalizeVector(const Vec3& value)
        {
            const float lengthSquared = Dot(value, value);
            if (lengthSquared <= 1.0e-20f)
                return {};
            return Multiply(value, 1.0f / std::sqrt(lengthSquared));
        }

        bool IsFinite(const Float3& value)
        {
            return std::isfinite(value.X) && std::isfinite(value.Y) && std::isfinite(value.Z);
        }

        bool IsFinite(const Vec3& value)
        {
            return std::isfinite(value.X) && std::isfinite(value.Y) && std::isfinite(value.Z);
        }

        struct Bounds
        {
            Vec3 Minimum = {
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max()};
            Vec3 Maximum = {
                -std::numeric_limits<float>::max(),
                -std::numeric_limits<float>::max(),
                -std::numeric_limits<float>::max()};

            void Expand(const Vec3& point)
            {
                Minimum.X = std::min(Minimum.X, point.X);
                Minimum.Y = std::min(Minimum.Y, point.Y);
                Minimum.Z = std::min(Minimum.Z, point.Z);
                Maximum.X = std::max(Maximum.X, point.X);
                Maximum.Y = std::max(Maximum.Y, point.Y);
                Maximum.Z = std::max(Maximum.Z, point.Z);
            }

            void Expand(const Bounds& bounds)
            {
                Expand(bounds.Minimum);
                Expand(bounds.Maximum);
            }

            Vec3 Center() const
            {
                return Multiply(Add(Minimum, Maximum), 0.5f);
            }

        };

        struct BuildPrimitive
        {
            Bounds BoundingBox;
            Vec3 Centroid;
            PackedPrimitiveRef Reference;
        };

        struct PackedScene
        {
            std::vector<uint8_t> ObjectNodes;
            std::vector<ComputeInstances::Instance> Instances;
            std::vector<ComputeInstances::Node> InstanceNodes;
            std::vector<PackedBvhNode> Nodes;
            std::vector<uint8_t> KdNodes;
            uint32_t KdNodeCount = 0;
            std::vector<uint8_t> BihNodes;
            uint32_t BihNodeCount = 0;
            std::vector<PackedPrimitiveRef> PrimitiveRefs;
            std::vector<PackedTriangle> Triangles;
            std::vector<PackedSphere> Spheres;
            std::vector<PackedMaterial> Materials;
            std::vector<PackedLight> Lights;
            Detail::PackedRayTextureAtlas TextureAtlas;
        };

        bool ValidateInput(
            const Scene& scene,
            const Camera& camera,
            const RenderSettings& settings,
            std::string& error, bool validateMotionSchedule = true)
        {
            if (!ComputeInstances::Validate(scene, error))
                return false;
            if (!ValidateCameraLens(camera.Lens, error) ||
                !ValidateCameraPixelAspect(camera.PixelAspectRatio, error) ||
                (validateMotionSchedule && !ValidateSubsurfaceScene(scene, settings, error)) ||
                !ValidateCameraMotionSupport(settings.Integrator, camera.Motion, error) ||
                (validateMotionSchedule && !ValidateSceneMotionSupport(settings.Integrator, scene, error)) ||
                !ValidateCameraSamplePlan(camera, settings, error))
                return false;
            if (!ValidateTileSettings(settings, error))
                return false;
            if (!ValidateAcceleration(settings.Acceleration, error))
                return false;
            if (!ValidateIntegrator(BackendType::ComputeShader, settings.Integrator, error))
                return false;
            if (settings.Width == 0 || settings.Height == 0
                || settings.Width > 16384 || settings.Height > 16384)
            {
                error = "Compute image dimensions must be in the range [1, 16384].";
                return false;
            }
            if (settings.SamplesPerPixel == 0 || settings.SamplesPerPixel > 4096
                || settings.MaxReflectionBounces > ComputeLimits::MaximumReflectionBounces
                || !std::isfinite(settings.ShadowStrength)
                || settings.ShadowStrength < 0.0f
                || settings.ShadowStrength > 1.0f)
            {
                error = "Compute sample, reflection, or shadow settings exceed their safety limits.";
                return false;
            }
            if (!IsFinite(camera.Position) || !IsFinite(camera.Target) || !IsFinite(camera.Up)
                || !std::isfinite(camera.VerticalFieldOfViewDegrees)
                || camera.VerticalFieldOfViewDegrees <= 1.0f
                || camera.VerticalFieldOfViewDegrees >= 179.0f)
            {
                error = "Compute camera values are invalid.";
                return false;
            }
            const Vec3 cameraDirection = Subtract(ToVec3(camera.Target), ToVec3(camera.Position));
            const Vec3 cameraUp = ToVec3(camera.Up);
            const Vec3 frameCross = Cross(
                NormalizeVector(cameraDirection), NormalizeVector(cameraUp));
            if (!std::isfinite(Dot(cameraDirection, cameraDirection))
                || !std::isfinite(Dot(cameraUp, cameraUp))
                || Dot(cameraDirection, cameraDirection) < 1.0e-10f
                || Dot(cameraUp, cameraUp) < 1.0e-10f
                || Dot(frameCross, frameCross) < 1.0e-10f)
            {
                error = "Compute camera vectors do not form a valid frame.";
                return false;
            }
            if ((!scene.Triangles.empty() || !scene.Spheres.empty()) && scene.Materials.empty())
            {
                error = "Compute geometry requires at least one material.";
                return false;
            }
            if (scene.Triangles.size() >= SphereBit || scene.Spheres.size() >= SphereBit
                || scene.Triangles.size() + scene.Spheres.size() >= SphereBit
                || scene.Materials.size() > std::numeric_limits<std::uint32_t>::max()
                || scene.DirectionalLights.size() > std::numeric_limits<std::uint32_t>::max()
                || scene.PointLights.size() > std::numeric_limits<std::uint32_t>::max()
                || scene.RectAreaLights.size() > std::numeric_limits<std::uint32_t>::max()
                || static_cast<std::uint64_t>(scene.DirectionalLights.size())
                        + scene.PointLights.size()
                        + scene.RectAreaLights.size()
                    > std::numeric_limits<std::uint32_t>::max())
            {
                error = "Compute scene counts exceed the 31-bit primitive layout.";
                return false;
            }
            if (!IsFinite(scene.BackgroundTop) || !IsFinite(scene.BackgroundBottom)
                || !std::isfinite(scene.AmbientIntensity) || scene.AmbientIntensity < 0.0f)
            {
                error = "Compute background and ambient values are invalid.";
                return false;
            }
            for (const Material& material : scene.Materials)
            {
                if (!IsFinite(material.Albedo)
                    || !IsFinite(material.AmbientColor)
                    || !IsFinite(material.SpecularColor)
                    || !IsFinite(material.Emission)
                    || !std::isfinite(material.Shininess)
                    || !std::isfinite(material.Reflectivity))
                {
                    error = "Compute material values must be finite.";
                    return false;
                }
                if (material.AmbientColor.X < 0.0f
                    || material.AmbientColor.Y < 0.0f
                    || material.AmbientColor.Z < 0.0f
                    || material.SpecularColor.X < 0.0f
                    || material.SpecularColor.Y < 0.0f
                    || material.SpecularColor.Z < 0.0f
                    || material.Shininess < 0.0f)
                {
                    error = "Compute material ambient and specular values must be non-negative.";
                    return false;
                }
            }
            std::vector<const SceneGeometry*> geometries{&scene};
            for (const std::shared_ptr<const Arvo::RayTracing::SceneGeometry>& geometry : scene.Geometries)
                geometries.push_back(geometry.get());
            for (const Arvo::RayTracing::SceneGeometry* geometry : geometries)
            {
                for (const Triangle& triangle : geometry->Triangles)
                {
                    if (triangle.MaterialIndex >= scene.Materials.size()
                        || !IsFinite(triangle.Position0) || !IsFinite(triangle.Position1)
                        || !IsFinite(triangle.Position2) || !IsFinite(triangle.Normal0)
                        || !IsFinite(triangle.Normal1) || !IsFinite(triangle.Normal2)
                        || !IsFinite(triangle.Color0) || !IsFinite(triangle.Color1)
                        || !IsFinite(triangle.Color2)
                        || !std::isfinite(triangle.TexCoord0.X)
                        || !std::isfinite(triangle.TexCoord0.Y)
                        || !std::isfinite(triangle.TexCoord1.X)
                        || !std::isfinite(triangle.TexCoord1.Y)
                        || !std::isfinite(triangle.TexCoord2.X)
                        || !std::isfinite(triangle.TexCoord2.Y))
                    {
                        error = "Compute triangle data is invalid.";
                        return false;
                    }
                    const Vec3 edge1 = Subtract(ToVec3(triangle.Position1), ToVec3(triangle.Position0));
                    const Vec3 edge2 = Subtract(ToVec3(triangle.Position2), ToVec3(triangle.Position0));
                    const Vec3 area = Cross(edge1, edge2);
                    if (!std::isfinite(Dot(edge1, edge1)) || !std::isfinite(Dot(edge2, edge2))
                        || !std::isfinite(Dot(area, area)) || Dot(area, area) < 1.0e-16f)
                    {
                        error = "Compute does not accept degenerate or numerically unsafe triangles.";
                        return false;
                    }
                }
                for (const Sphere& sphere : geometry->Spheres)
                {
                    const float radiusSquared = sphere.Radius * sphere.Radius;
                    const Float3 minimum = {
                        sphere.Center.X - sphere.Radius,
                        sphere.Center.Y - sphere.Radius,
                        sphere.Center.Z - sphere.Radius};
                    const Float3 maximum = {
                        sphere.Center.X + sphere.Radius,
                        sphere.Center.Y + sphere.Radius,
                        sphere.Center.Z + sphere.Radius};
                    if (sphere.MaterialIndex >= scene.Materials.size() || !IsFinite(sphere.Center)
                        || !std::isfinite(sphere.Radius) || sphere.Radius <= 0.0f
                        || !std::isfinite(radiusSquared)
                        || !IsFinite(minimum) || !IsFinite(maximum))
                    {
                        error = "Compute sphere data is invalid.";
                        return false;
                    }
                }
            }
            for (const DirectionalLight& light : scene.DirectionalLights)
            {
                const Vec3 direction = ToVec3(light.DirectionToLight);
                if (!IsFinite(light.DirectionToLight) || !IsFinite(light.Color)
                    || !std::isfinite(light.Intensity) || light.Intensity < 0.0f
                    || !std::isfinite(Dot(direction, direction))
                    || Dot(direction, direction) < 1.0e-12f)
                {
                    error = "Compute directional light data is invalid.";
                    return false;
                }
            }
            for (const PointLight& light : scene.PointLights)
            {
                if (!IsFinite(light.Position) || !IsFinite(light.Color)
                    || !std::isfinite(light.Intensity) || light.Intensity < 0.0f)
                {
                    error = "Compute point light data is invalid.";
                    return false;
                }
            }
            for (const RectAreaLight& light : scene.RectAreaLights)
            {
                const Vec3 direction = ToVec3(light.Direction);
                const float directionLengthSquared = Dot(direction, direction);
                if (!IsFinite(light.Position) || !IsFinite(light.Direction)
                    || !IsFinite(light.Color)
                    || !std::isfinite(light.Size.X)
                    || !std::isfinite(light.Size.Y)
                    || !std::isfinite(light.Intensity)
                    || light.Intensity < 0.0f
                    || !std::isfinite(directionLengthSquared)
                    || directionLengthSquared < 1.0e-12f
                    || light.Size.X <= 0.0f || light.Size.Y <= 0.0f)
                {
                    error = "Compute rect area light data is invalid.";
                    return false;
                }
                const Vec3 emissionDirection = NormalizeVector(direction);
                const Vec3 helper = std::fabs(emissionDirection.Y) < 0.999f
                    ? Vec3{0.0f, 1.0f, 0.0f}
                    : Vec3{1.0f, 0.0f, 0.0f};
                const Vec3 tangent =
                    NormalizeVector(Cross(helper, emissionDirection));
                const Vec3 bitangent =
                    NormalizeVector(Cross(emissionDirection, tangent));
                const Vec3 position = ToVec3(light.Position);
                const Vec3 halfTangent =
                    Multiply(tangent, light.Size.X * 0.5f);
                const Vec3 halfBitangent =
                    Multiply(bitangent, light.Size.Y * 0.5f);
                if (!IsFinite(Add(Add(position, halfTangent), halfBitangent))
                    || !IsFinite(Subtract(Add(position, halfTangent), halfBitangent))
                    || !IsFinite(Add(Subtract(position, halfTangent), halfBitangent))
                    || !IsFinite(Subtract(
                        Subtract(position, halfTangent),
                        halfBitangent)))
                {
                    error = "Compute rect area light bounds are invalid.";
                    return false;
                }
            }
            return true;
        }

        class ScenePacker
        {
        public:
            explicit ScenePacker(const Detail::CancellationProbe& cancellation)
                : Cancellation(cancellation)
            {
            }

            bool Pack(const Scene& scene, AccelerationOptions acceleration, PackedScene& output, std::string& error)
            {
                output = {};
                if (!Detail::BuildRayTextureAtlas(
                        scene,
                        output.TextureAtlas,
                        error))
                {
                    return false;
                }
                output.Materials.reserve(scene.Materials.size());
                output.Lights.reserve(
                    scene.DirectionalLights.size()
                    + scene.PointLights.size()
                    + scene.RectAreaLights.size());

                for (std::uint32_t index = 0; index < scene.Materials.size(); ++index)
                {
                    if ((index & 4095u) == 0 && IsCancelled())
                        return Cancel(error);
                    const Material& source = scene.Materials[index];
                    PackedMaterial material;
                    material.AlbedoReflectivity = ToVec4(source.Albedo, source.Reflectivity);
                    material.AmbientShininess = ToVec4(source.AmbientColor, source.Shininess);
                    material.Specular = ToVec4(source.SpecularColor);
                    material.Emission = ToVec4(source.Emission);
                    material.DiffuseTextureIndex = source.DiffuseTextureIndex;
                    material.RoughnessTextureIndex = source.RoughnessTextureIndex;
                    material.EmissionTextureIndex = source.EmissionTextureIndex;
                    material.ExteriorAbbeNumber = source.ExteriorAbbeNumber;
                    material.InteriorAbbeNumber = source.InteriorAbbeNumber;
                    material.InteriorAbsorption = ToVec4(source.InteriorAbsorption);
                    material.NormalTextureIndex = source.NormalTextureIndex;
                    material.OpacityTextureIndex = source.OpacityTextureIndex;
                    material.Opacity = source.Opacity;
                    material.AlphaCutoff = source.AlphaCutoff;
                    material.NormalScale = source.NormalScale;
                    material.SampledEmitter = source.SampledEmitter ? 1u : 0u;
                    material.Model = static_cast<std::uint32_t>(source.Model);
                    material.Optical = {source.MicrofacetSlope, source.ExteriorIndex, source.InteriorIndex, source.SubsurfaceMeanFreePath};
                    material.ConductorIndex = ToVec4(source.ConductorIndex, source.SubsurfaceAnisotropy);
                    material.ConductorExtinction = ToVec4(source.ConductorExtinction, source.SubsurfaceAlbedoScale);
                    output.Materials.push_back(material);
                }
                for (std::uint32_t index = 0; index < scene.DirectionalLights.size(); ++index)
                {
                    if ((index & 4095u) == 0 && IsCancelled())
                        return Cancel(error);
                    const DirectionalLight& source = scene.DirectionalLights[index];
                    const Vec3 direction = NormalizeVector(ToVec3(source.DirectionToLight));
                    PackedLight light;
                    light.Type = DirectionalLightType;
                    light.Direction = direction;
                    light.Intensity = source.Intensity;
                    light.Color = ToVec3(source.Color);
                    light.CastShadows = source.CastShadows ? 1u : 0u;
                    output.Lights.push_back(light);
                }
                for (std::uint32_t index = 0; index < scene.PointLights.size(); ++index)
                {
                    if ((index & 4095u) == 0 && IsCancelled())
                        return Cancel(error);
                    const PointLight& source = scene.PointLights[index];
                    PackedLight light;
                    light.Position = ToVec3(source.Position);
                    light.Type = PointLightType;
                    light.Intensity = source.Intensity;
                    light.Color = ToVec3(source.Color);
                    light.CastShadows = source.CastShadows ? 1u : 0u;
                    output.Lights.push_back(light);
                }
                for (std::uint32_t index = 0; index < scene.RectAreaLights.size(); ++index)
                {
                    if ((index & 4095u) == 0 && IsCancelled())
                        return Cancel(error);
                    const RectAreaLight& source = scene.RectAreaLights[index];
                    PackedLight light;
                    light.Position = ToVec3(source.Position);
                    light.Type = RectAreaLightType;
                    light.Direction =
                        NormalizeVector(ToVec3(source.Direction));
                    light.Intensity = source.Intensity;
                    light.Color = ToVec3(source.Color);
                    light.CastShadows = source.CastShadows ? 1u : 0u;
                    light.Width = source.Size.X;
                    light.Height = source.Size.Y;
                    output.Lights.push_back(light);
                }

                if (scene.Instances.empty())
                    return PackGeometry(scene, acceleration, output, error);
                ComputeInstances::Hierarchy hierarchy;
                if (!ComputeInstances::Build(scene, Cancellation, hierarchy, error))
                    return false;
                std::vector<ComputeInstances::GeometryRange> ranges(hierarchy.Objects.size());
                for (size_t object = 0; object < hierarchy.Objects.size(); ++object)
                {
                    if (IsCancelled())
                        return Cancel(error);
                    PackedScene local;
                    if (!PackGeometry(*hierarchy.Objects[object], acceleration, local, error))
                        return false;
                    const void* nodeData = local.Nodes.data();
                    size_t nodeBytes = local.Nodes.size() * sizeof(PackedBvhNode);
                    uint32_t nodeCount = uint32_t(local.Nodes.size());
                    if (acceleration.Type == AccelerationType::KdTree)
                    {
                        nodeData = local.KdNodes.data();
                        nodeBytes = local.KdNodes.size();
                        nodeCount = local.KdNodeCount;
                    }
                    else if (acceleration.Type == AccelerationType::Bih)
                    {
                        nodeData = local.BihNodes.data();
                        nodeBytes = local.BihNodes.size();
                        nodeCount = local.BihNodeCount;
                    }
                    struct FitsCallable
                    {
                        bool operator()(size_t count, size_t added) const
                        {
                            return uint64_t(count) + added <= std::numeric_limits<uint32_t>::max();
                        }
                    };
                    const FitsCallable fits{};
                    if (!fits(output.ObjectNodes.size(), nodeBytes)
                        || !fits(output.PrimitiveRefs.size(), local.PrimitiveRefs.size())
                        || !fits(output.Triangles.size(), local.Triangles.size())
                        || !fits(output.Spheres.size(), local.Spheres.size()))
                    {
                        error = "Compute object buffers exceed 32-bit addressing.";
                        return false;
                    }
                    Arvo::RayTracing::ComputeInstances::GeometryRange& range = ranges[object];
                    range.NodeByteOffset = uint32_t(output.ObjectNodes.size());
                    range.NodeCount = nodeCount;
                    range.ReferenceOffset = uint32_t(output.PrimitiveRefs.size());
                    range.TriangleOffset = uint32_t(output.Triangles.size());
                    range.SphereOffset = uint32_t(output.Spheres.size());
                    range.TriangleCount = uint32_t(local.Triangles.size());
                    const uint8_t* bytes = static_cast<const uint8_t*>(nodeData);
                    if (nodeBytes)
                        output.ObjectNodes.insert(output.ObjectNodes.end(), bytes, bytes + nodeBytes);
                    output.PrimitiveRefs.insert(output.PrimitiveRefs.end(),
                        local.PrimitiveRefs.begin(), local.PrimitiveRefs.end());
                    output.Triangles.insert(output.Triangles.end(), local.Triangles.begin(), local.Triangles.end());
                    output.Spheres.insert(output.Spheres.end(), local.Spheres.begin(), local.Spheres.end());
                }
                for (Arvo::RayTracing::ComputeInstances::Instance& instance : hierarchy.Instances)
                {
                    if (IsCancelled())
                        return Cancel(error);
                    const uint32_t first = instance.Geometry.FirstPrimitive;
                    instance.Geometry = ranges[instance.ObjectIndex];
                    instance.Geometry.FirstPrimitive = first;
                }
                output.Instances = std::move(hierarchy.Instances);
                output.InstanceNodes = std::move(hierarchy.Nodes);
                return !IsCancelled() || Cancel(error);
            }

            bool PackGeometry(const SceneGeometry& scene, AccelerationOptions acceleration,
                PackedScene& output, std::string& error)
            {
                Primitives.clear();
                Primitives.reserve(scene.Triangles.size() + scene.Spheres.size());
                output.Triangles.reserve(scene.Triangles.size());
                output.Spheres.reserve(scene.Spheres.size());
                for (std::uint32_t index = 0; index < scene.Triangles.size(); ++index)
                {
                    if ((index & 4095u) == 0 && IsCancelled())
                        return Cancel(error);
                    const Triangle& source = scene.Triangles[index];
                    const Vec3 position0 = ToVec3(source.Position0);
                    const Vec3 edge1 = Subtract(ToVec3(source.Position1), position0);
                    const Vec3 edge2 = Subtract(ToVec3(source.Position2), position0);
                    PackedTriangle triangle;
                    triangle.Position0 = {position0.X, position0.Y, position0.Z, 0.0f};
                    triangle.Edge1 = {edge1.X, edge1.Y, edge1.Z, 0.0f};
                    triangle.Edge2 = {edge2.X, edge2.Y, edge2.Z, 0.0f};
                    triangle.Normal0 = ToVec4(source.Normal0);
                    triangle.Normal1 = ToVec4(source.Normal1);
                    triangle.Normal2 = ToVec4(source.Normal2);
                    triangle.Color0 = ToVec4(source.Color0, 1.0f);
                    triangle.Color1 = ToVec4(source.Color1, 1.0f);
                    triangle.Color2 = ToVec4(source.Color2, 1.0f);
                    triangle.TexCoord01 = {
                        source.TexCoord0.X,
                        source.TexCoord0.Y,
                        source.TexCoord1.X,
                        source.TexCoord1.Y};
                    triangle.TexCoord2 = {
                        source.TexCoord2.X,
                        source.TexCoord2.Y,
                        0.0f,
                        0.0f};
                    triangle.MaterialIndex = source.MaterialIndex;
                    triangle.Flags = source.SmoothNormals ? 1u : 0u;
                    output.Triangles.push_back(triangle);

                    BuildPrimitive primitive;
                    primitive.BoundingBox.Expand(position0);
                    primitive.BoundingBox.Expand(Add(position0, edge1));
                    primitive.BoundingBox.Expand(Add(position0, edge2));
                    primitive.Centroid = primitive.BoundingBox.Center();
                    primitive.Reference.TypeAndIndex = index;
                    Primitives.push_back(primitive);
                }
                for (std::uint32_t index = 0; index < scene.Spheres.size(); ++index)
                {
                    if ((index & 4095u) == 0 && IsCancelled())
                        return Cancel(error);
                    const Sphere& source = scene.Spheres[index];
                    PackedSphere sphere;
                    sphere.CenterRadius = ToVec4(source.Center, source.Radius);
                    sphere.MaterialIndex = source.MaterialIndex;
                    output.Spheres.push_back(sphere);
                    const float finiteLimit = std::numeric_limits<float>::max();
                    const Vec3 minimumBound = {
                        std::nextafter(static_cast<float>(static_cast<double>(source.Center.X) - static_cast<double>(source.Radius)), -finiteLimit),
                        std::nextafter(static_cast<float>(static_cast<double>(source.Center.Y) - static_cast<double>(source.Radius)), -finiteLimit),
                        std::nextafter(static_cast<float>(static_cast<double>(source.Center.Z) - static_cast<double>(source.Radius)), -finiteLimit)};
                    const Vec3 maximumBound = {
                        std::nextafter(static_cast<float>(static_cast<double>(source.Center.X) + static_cast<double>(source.Radius)), finiteLimit),
                        std::nextafter(static_cast<float>(static_cast<double>(source.Center.Y) + static_cast<double>(source.Radius)), finiteLimit),
                        std::nextafter(static_cast<float>(static_cast<double>(source.Center.Z) + static_cast<double>(source.Radius)), finiteLimit)};
                    BuildPrimitive primitive;
                    primitive.BoundingBox.Expand(minimumBound);
                    primitive.BoundingBox.Expand(maximumBound);
                    primitive.Centroid = ToVec3(source.Center);
                    primitive.Reference.TypeAndIndex = SphereBit | index;
                    Primitives.push_back(primitive);
                }
                if (!Primitives.empty() && acceleration.Type == AccelerationType::Bvh
                    && acceleration.BvhPolicy == BvhBuildPolicy::SpatialSplits)
                {
                    std::vector<ComputeAcceleration::SpatialPrimitive> primitives;
                    constexpr size_t CancellationStride = 1024;
                    primitives.reserve(Primitives.size());
                    for (size_t index = 0; index < Primitives.size(); ++index)
                    {
                        if ((index & 4095u) == 0 && IsCancelled())
                            return Cancel(error);
                        const Arvo::RayTracing::BuildPrimitive& primitive = Primitives[index];
                        const Arvo::RayTracing::Vec3& low = primitive.BoundingBox.Minimum;
                        const Arvo::RayTracing::Vec3& high = primitive.BoundingBox.Maximum;
                        primitives.push_back({{low.X, low.Y, low.Z}, {high.X, high.Y, high.Z}, primitive.Reference.TypeAndIndex});
                    }
                    ComputeAcceleration::SpatialTree tree;
                    if (!ComputeAcceleration::BuildSpatialBvh(primitives, Cancellation, tree, error))
                        return false;
                    output.Nodes.reserve(tree.Nodes.size());
                    for (size_t index = 0; index < tree.Nodes.size(); ++index)
                    {
                        if (index % CancellationStride == 0 && IsCancelled())
                            return Cancel(error);
                        const Arvo::RayTracing::ComputeAcceleration::SpatialNode& node = tree.Nodes[index];
                        output.Nodes.push_back({node.Minimum.X, node.Minimum.Y, node.Minimum.Z, node.FirstOrEscape,
                            node.Maximum.X, node.Maximum.Y, node.Maximum.Z, node.PrimitiveCount});
                    }
                    output.PrimitiveRefs.reserve(tree.References.size());
                    for (size_t index = 0; index < tree.References.size(); ++index)
                    {
                        if (index % CancellationStride == 0 && IsCancelled())
                            return Cancel(error);
                        output.PrimitiveRefs.push_back({tree.References[index]});
                    }
                }
                else if (!Primitives.empty() && acceleration.Type == AccelerationType::KdTree)
                {
                    std::vector<ComputeAcceleration::KdPrimitive> kdPrimitives;
                    kdPrimitives.reserve(Primitives.size());
                    for (size_t index = 0; index < Primitives.size(); ++index)
                    {
                        if ((index & 4095u) == 0 && IsCancelled())
                            return Cancel(error);
                        const Arvo::RayTracing::BuildPrimitive& primitive = Primitives[index];
                        const Arvo::RayTracing::Vec3& minimum = primitive.BoundingBox.Minimum;
                        const Arvo::RayTracing::Vec3& maximum = primitive.BoundingBox.Maximum;
                        kdPrimitives.push_back({Float3(minimum.X, minimum.Y, minimum.Z),
                            Float3(maximum.X, maximum.Y, maximum.Z), primitive.Reference.TypeAndIndex});
                    }
                    ComputeAcceleration::KdTree tree;
                    if (!ComputeAcceleration::BuildKdTree(kdPrimitives, Cancellation, tree, error))
                        return false;
                    output.KdNodeCount = static_cast<uint32_t>(tree.Nodes.size());
                    const size_t headerBytes = sizeof(tree.Bounds);
                    const size_t nodeBytes = tree.Nodes.size() * sizeof(ComputeAcceleration::KdNode);
                    output.KdNodes.resize(headerBytes + nodeBytes);
                    std::memcpy(output.KdNodes.data(), &tree.Bounds, headerBytes);
                    std::memcpy(output.KdNodes.data() + headerBytes, tree.Nodes.data(), nodeBytes);
                    output.PrimitiveRefs.reserve(tree.References.size());
                    for (const uint32_t reference : tree.References)
                        output.PrimitiveRefs.push_back({reference});
                }
                else if (!Primitives.empty() && acceleration.Type == AccelerationType::Bih)
                {
                    std::vector<ComputeAcceleration::BihPrimitive> bihPrimitives;
                    bihPrimitives.reserve(Primitives.size());
                    for (size_t index = 0; index < Primitives.size(); ++index)
                    {
                        if ((index & 4095u) == 0 && IsCancelled())
                            return Cancel(error);
                        const Arvo::RayTracing::BuildPrimitive& primitive = Primitives[index];
                        const Arvo::RayTracing::Vec3& minimum = primitive.BoundingBox.Minimum;
                        const Arvo::RayTracing::Vec3& maximum = primitive.BoundingBox.Maximum;
                        bihPrimitives.push_back({Float3(minimum.X, minimum.Y, minimum.Z),
                            Float3(maximum.X, maximum.Y, maximum.Z), primitive.Reference.TypeAndIndex});
                    }
                    ComputeAcceleration::BihTree tree;
                    if (!ComputeAcceleration::BuildBih(bihPrimitives, Cancellation, tree, error))
                        return false;
                    output.BihNodeCount = static_cast<uint32_t>(tree.Nodes.size());
                    const size_t headerBytes = sizeof(tree.Bounds);
                    const size_t nodeBytes = tree.Nodes.size() * sizeof(ComputeAcceleration::BihNode);
                    output.BihNodes.resize(headerBytes + nodeBytes);
                    std::memcpy(output.BihNodes.data(), &tree.Bounds, headerBytes);
                    std::memcpy(output.BihNodes.data() + headerBytes, tree.Nodes.data(), nodeBytes);
                    output.PrimitiveRefs.reserve(tree.References.size());
                    for (size_t index = 0; index < tree.References.size(); ++index)
                    {
                        if ((index & 4095u) == 0 && IsCancelled())
                            return Cancel(error);
                        output.PrimitiveRefs.push_back({tree.References[index]});
                    }
                }
                else if (!Primitives.empty())
                {
                    constexpr size_t CancellationStride = 1024;
                    std::vector<ComputeBvh::Primitive> input;
                    input.reserve(Primitives.size());
                    for (size_t index = 0; index < Primitives.size(); ++index)
                    {
                        if (index % CancellationStride == 0 && IsCancelled())
                            return Cancel(error);
                        const Arvo::RayTracing::BuildPrimitive& primitive = Primitives[index];
                        const Arvo::RayTracing::Bounds& box = primitive.BoundingBox;
                        const Arvo::RayTracing::Vec3& center = primitive.Centroid;
                        input.push_back({{box.Minimum.X, box.Minimum.Y, box.Minimum.Z},
                            {box.Maximum.X, box.Maximum.Y, box.Maximum.Z}, {center.X, center.Y, center.Z},
                            primitive.Reference.TypeAndIndex});
                    }
                    ComputeBvh::Tree tree;
                    if (!ComputeBvh::Build(input, Cancellation, tree, error))
                        return false;
                    output.Nodes.resize(tree.Nodes.size());
                    for (size_t index = 0; index < tree.Nodes.size(); ++index)
                    {
                        if (index % CancellationStride == 0 && IsCancelled())
                            return Cancel(error);
                        const Arvo::RayTracing::ComputeBvh::Node& source = tree.Nodes[index];
                        Arvo::RayTracing::PackedBvhNode& target = output.Nodes[index];
                        target.MinX = source.MinX;
                        target.MinY = source.MinY;
                        target.MinZ = source.MinZ;
                        target.MaxX = source.MaxX;
                        target.MaxY = source.MaxY;
                        target.MaxZ = source.MaxZ;
                        target.FirstOrEscape = source.FirstOrEscape;
                        target.PrimitiveCount = source.PrimitiveCount;
                    }
                    output.PrimitiveRefs.reserve(tree.References.size());
                    for (size_t index = 0; index < tree.References.size(); ++index)
                    {
                        if (index % CancellationStride == 0 && IsCancelled())
                            return Cancel(error);
                        output.PrimitiveRefs.push_back({tree.References[index]});
                    }
                }
                return true;
            }

        private:

            bool IsCancelled() const
            {
                return Cancellation && Cancellation();
            }

            bool Cancel(std::string& error) const
            {
                error = "Compute scene packing was cancelled.";
                return false;
            }

            Detail::CancellationProbe Cancellation;
            std::vector<BuildPrimitive> Primitives;
        };

        struct DynamicModule
        {
            ~DynamicModule()
            {
                if (Handle)
                    FreeLibrary(Handle);
            }

            DynamicModule(const DynamicModule&) = delete;
            DynamicModule& operator=(const DynamicModule&) = delete;
            DynamicModule() = default;

            bool Load(const wchar_t* name)
            {
                Handle = LoadLibraryW(name);
                return Handle != nullptr;
            }

            template <typename Function>
            Function Get(const char* name) const
            {
                return reinterpret_cast<Function>(GetProcAddress(Handle, name));
            }

            HMODULE Handle = nullptr;
        };

        struct EventHandle
        {
            ~EventHandle()
            {
                if (Handle)
                    CloseHandle(Handle);
            }

            EventHandle(const EventHandle&) = delete;
            EventHandle& operator=(const EventHandle&) = delete;
            EventHandle() = default;

            HANDLE Handle = nullptr;
        };

        struct GpuBuffer
        {
            ComPtr<ID3D12Resource> Resource;
            std::uint64_t Size = 0;
            mutable D3D12_RESOURCE_STATES State = D3D12_RESOURCE_STATE_COMMON;
            mutable std::uint64_t StateEpoch = 0;

            void Reset()
            {
                Resource.Reset();
                Size = 0;
                State = D3D12_RESOURCE_STATE_COMMON;
                StateEpoch = 0;
            }
        };

        std::string HResultError(const char* operation, HRESULT result)
        {
            char code[32]{};
            std::snprintf(code, sizeof(code), "0x%08lx", static_cast<unsigned long>(result));
            return std::string(operation) + " failed (" + code + ").";
        }

        std::string Narrow(const wchar_t* text)
        {
            if (!text || !*text)
                return {};
            const int required = WideCharToMultiByte(
                CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
            if (required <= 1)
                return {};
            std::string result(static_cast<std::size_t>(required), '\0');
            WideCharToMultiByte(
                CP_UTF8, 0, text, -1, result.data(), required, nullptr, nullptr);
            result.pop_back();
            return result;
        }
#endif
    }

    struct ComputeShaderRayTracingRHI::Impl
    {
        Impl()
        {
#if defined(_WIN32)
            Initialize();
#else
            AvailabilityError = "D3D12 compute is available only on Windows.";
#endif
        }

        ~Impl()
        {
            ComputeQueue.WaitIdle();
#if defined(_WIN32)
            if (Queue && Fence && FenceEvent.Handle)
            {
                std::string ignored;
                SignalAndWait(ignored);
            }
#endif
        }

        RenderJob Submit(
            const Scene* scene,
            std::shared_ptr<const Scene> owner,
            Camera camera,
            RenderSettings settings,
            CancellationToken external = CancellationToken()) const
        {
            return ComputeQueue.Submit(
                [this, scene, owner = std::move(owner), camera, settings, external]
                (const CancellationToken& queued) mutable
                {
                    if (!scene)
                    {
                        return Detail::MakeFailedResult(
                            "The compute shader submission has no scene.");
                    }
                    const Detail::CancellationProbe cancellation =
                        Detail::CombineCancellation(queued, external);
                    if (cancellation())
                        return Detail::MakeCancelledResult();
                    if (!Available)
                    {
                        return Detail::MakeFailedResult(
                            std::string("D3D12 compute is unavailable: ") + AvailabilityError);
                    }
#if defined(_WIN32)
                    if (settings.Micropolygons.Enabled)
                    {
                        Arvo::RayTracing::MicropolygonResult diced = Detail::PrepareMicropolygons(
                            *scene, camera, settings, cancellation,
                            [&](const ::Arvo::RayTracing::MicropolygonData::Controls& controls,
                                const std::vector<::Arvo::RayTracing::MicropolygonData::Patch>& patches,
                                const std::vector<::Arvo::RayTracing::MicropolygonData::Range>& ranges,
                                std::vector<uint32_t>& words, std::string& error)
                            {
                                return MicropolygonPassNative(controls, patches, ranges, words, cancellation,
                                                              error);
                            });
                        if (diced.Status != RenderStatus::Completed)
                            return diced.Status == RenderStatus::Cancelled
                                       ? Detail::MakeCancelledResult()
                                       : Detail::MakeFailedResult(diced.Error);
                        owner = std::move(diced.Geometry);
                        scene = owner.get();
                        settings.Micropolygons.Enabled = false;
                        settings.DicingPlan.reset();
                    }
                    Detail::SpatialGuideCache spatialGuides;
                    return Detail::RenderWithDenoisedSampling(
                        *scene, camera, settings, cancellation,
                        [&](const RenderSettings& expanded)
                        {
                            return RenderNative(*scene, owner, camera, expanded, cancellation);
                        },
                        [&](const RenderSettings& raster, const LinearFilm& film, ReconstructedImage& image,
                            std::string& error)
                        {
                            const GeometryGuideImage *guides = nullptr;
                            if (settings.Reconstruction.GeometryGuidance)
                            {
                                guides = spatialGuides.Get(
                                    raster,
                                    [&] { return CaptureGuidesNative(*scene, camera, raster, cancellation, true); },
                                    error);
                                if (!guides)
                                    return false;
                            }
                            return ReconstructNative(film, settings, guides, cancellation, image, error);
                        },
                        [&](const std::vector<::Arvo::RayTracing::AdaptiveReconstructionData::Pixel>& input,
                            ::Arvo::RayTracing::AdaptiveReconstructionData::Controls controls,
                            std::vector<uint32_t>& counts, std::string& error)
                        {
                            return AllocateDenoisedNative(input, controls, cancellation, counts, error);
                        });
#else
                    return Detail::MakeFailedResult("D3D12 compute is available only on Windows.");
#endif
                });
        }

        RayQueryResult Query(const Scene& scene, const std::vector<Ray>& rays,
            AccelerationOptions acceleration, const CancellationToken& external) const
        {
            // Reuse the backend queue: scene caches, descriptors and the command
            // allocator must never race a render submitted by the editor.
            std::shared_ptr<RayQueryResult> result = std::make_shared<RayQueryResult>();
            Arvo::RayTracing::RenderJob job = ComputeQueue.Submit([this, &scene, &rays, acceleration, external, result]
                (const CancellationToken& queued)
            {
                const Arvo::RayTracing::Detail::CancellationProbe cancellation = Detail::CombineCancellation(queued, external);
                if (cancellation())
                    return Detail::MakeCancelledResult();
                if (!Available)
                    return Detail::MakeFailedResult("D3D12 compute is unavailable: " + AvailabilityError);
#if defined(_WIN32)
                *result = QueryNative(scene, rays, acceleration, cancellation);
                RenderResult completion;
                completion.Status = result->Status;
                completion.Error = result->Error;
                return completion;
#else
                return Detail::MakeFailedResult("D3D12 compute is available only on Windows.");
#endif
            });
            const Arvo::RayTracing::RenderResult completion = job.GetResult();
            result->Status = completion.Status;
            result->Error = completion.Error;
            return std::move(*result);
        }

#if defined(_WIN32)
        using D3D12CreateDeviceFunction = HRESULT(WINAPI*)(
            IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
        using CreateDxgiFactory2Function = HRESULT(WINAPI*)(UINT, REFIID, void**);

        bool Check(HRESULT result, const char* operation, std::string& error) const
        {
            if (SUCCEEDED(result))
                return true;
            error = HResultError(operation, result);
            return false;
        }

        bool Initialize()
        {
            if (!D3D12Module.Load(L"d3d12.dll") || !DxgiModule.Load(L"dxgi.dll"))
            {
                AvailabilityError = "The D3D12 or DXGI runtime could not be loaded.";
                return false;
            }
            CreateDevice = D3D12Module.Get<D3D12CreateDeviceFunction>("D3D12CreateDevice");
            CreateFactory = DxgiModule.Get<CreateDxgiFactory2Function>("CreateDXGIFactory2");
            if (!CreateDevice || !CreateFactory)
            {
                AvailabilityError = "The D3D12 runtime does not export the required functions.";
                return false;
            }

            ComPtr<IDXGIFactory4> factory;
            if (!Check(CreateFactory(0, IID_PPV_ARGS(&factory)),
                    "CreateDXGIFactory2", AvailabilityError))
            {
                return false;
            }
            std::size_t bestMemory = 0;
            for (UINT ordinal = 0;; ++ordinal)
            {
                ComPtr<IDXGIAdapter1> adapter;
                if (factory->EnumAdapters1(ordinal, &adapter) == DXGI_ERROR_NOT_FOUND)
                {
                    break;
                }
                DXGI_ADAPTER_DESC1 description{};
                if (FAILED(adapter->GetDesc1(&description))
                    || (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0)
                {
                    continue;
                }
                ComPtr<ID3D12Device> candidate;
                if (FAILED(CreateDevice(
                        adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&candidate))))
                {
                    continue;
                }
                // Affine ray transforms use double operations before conditioning
                // the object-space float ray. D3D12 exposes extended doubles here:
                // https://learn.microsoft.com/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_d3d12_options
                D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
                if (FAILED(candidate->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options)))
                    || !options.DoublePrecisionFloatShaderOps)
                    continue;
                if (!Device || description.DedicatedVideoMemory >= bestMemory)
                {
                    bestMemory = description.DedicatedVideoMemory;
                    Device = std::move(candidate);
                    Adapter = std::move(adapter);
                    AdapterName = Narrow(description.Description);
                }
            }
            if (!Device || !Adapter)
            {
                AvailabilityError = "No hardware D3D12 adapter with double-precision shader operations is available.";
                return false;
            }
            Adapter.As(&Adapter3);
            D3D12_FEATURE_DATA_SHADER_MODEL shaderModel{D3D_SHADER_MODEL_6_0};
            if (!Check(Device->CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL, &shaderModel, sizeof(shaderModel)),
                    "CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL)", AvailabilityError)
                || shaderModel.HighestShaderModel < D3D_SHADER_MODEL_6_0)
            {
                if (AvailabilityError.empty())
                {
                    AvailabilityError = "The D3D12 adapter does not support shader model 6.0.";
                }
                return false;
            }

            D3D12_COMMAND_QUEUE_DESC queueDescription{};
            const D3D12_COMMAND_LIST_TYPE commandType = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            queueDescription.Type = commandType;
            if (!Check(Device->CreateCommandQueue(
                    &queueDescription, IID_PPV_ARGS(&Queue)),
                    "ID3D12Device::CreateCommandQueue", AvailabilityError)
                || !Check(Device->CreateCommandAllocator(
                    commandType, IID_PPV_ARGS(&Allocator)),
                    "ID3D12Device::CreateCommandAllocator", AvailabilityError)
                || !Check(Device->CreateCommandList(
                    0, commandType, Allocator.Get(), nullptr,
                    IID_PPV_ARGS(&CommandList)),
                    "ID3D12Device::CreateCommandList", AvailabilityError)
                || !Check(CommandList->Close(), "ID3D12GraphicsCommandList::Close", AvailabilityError)
                || !Check(Device->CreateFence(
                    0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&Fence)),
                    "ID3D12Device::CreateFence", AvailabilityError))
            {
                return false;
            }
            FenceEvent.Handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (!FenceEvent.Handle)
            {
                AvailabilityError = "CreateEventW failed for the D3D12 compute fence.";
                return false;
            }

            D3D12_DESCRIPTOR_HEAP_DESC heapDescription{};
            heapDescription.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            heapDescription.NumDescriptors = DescriptorCount;
            heapDescription.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            if (!Check(Device->CreateDescriptorHeap(
                    &heapDescription, IID_PPV_ARGS(&DescriptorHeap)),
                    "ID3D12Device::CreateDescriptorHeap", AvailabilityError))
            {
                return false;
            }
            DescriptorSize = Device->GetDescriptorHandleIncrementSize(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            heapDescription.NumDescriptors = 1;
            heapDescription.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
            if (!Check(Device->CreateDescriptorHeap(&heapDescription, IID_PPV_ARGS(&ErrorClearHeap)),
                "CreateDescriptorHeap(instance error clear)", AvailabilityError))
                return false;
            if (!CreateRootSignature(AvailabilityError))
                return false;
            Available = true;
            return true;
        }

        bool CreateRootSignature(std::string& error)
        {
            return Check(Device->CreateRootSignature(
                    0, Detail::ComputeRootSignature, sizeof(Detail::ComputeRootSignature),
                    IID_PPV_ARGS(&RootSignature)),
                "ID3D12Device::CreateRootSignature", error);
        }

        bool CreatePipeline(
            const void* bytecode,
            std::size_t bytecodeSize,
            ComPtr<ID3D12PipelineState>& pipeline,
            const char* operation,
            std::string& error, ID3D12RootSignature* signature = nullptr) const
        {
            if (pipeline)
            {
                return true;
            }
            std::vector<unsigned char> decoded;
            try
            {
                decoded = Arvo::Core::DecodeEmbeddedBlob(
                    static_cast<const unsigned char*>(bytecode), bytecodeSize);
            }
            catch (const std::exception& exception)
            {
                error = std::string(operation) + " decompression failed: " + exception.what();
                return false;
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC description{};
            description.pRootSignature = signature ? signature : RootSignature.Get();
            description.CS = {decoded.data(), decoded.size()};
            const bool ready = Check(Device->CreateComputePipelineState(
                    &description, IID_PPV_ARGS(&pipeline)), operation, error);
            return ready;
        }

        bool EnsureRenderPipelines(Algorithm algorithm, std::string& error) const
        {
            // Called only on ComputeQueue. Driver compilation can be expensive;
            // backend discovery and GUI construction must never wait for it.
            // Each handwritten integrator retains its own cached pipeline.
            bool ready = false;
            switch (algorithm)
            {
            case Algorithm::PointBasedGlobalIllumination:
                ready = EnsurePointGiPipelines(error);
                break;
            case Algorithm::VertexConnectionMerging:
                ready = EnsureVcmPipelines(error);
                break;
            case Algorithm::ProgressivePhotonMapping:
                ready = EnsureProgressivePhotonPipelines(error);
                break;
            case Algorithm::PhotonMapping:
                ready = EnsurePhotonPipelines(error);
                break;
            case Algorithm::MetropolisLightTransport:
                ready = EnsureMetropolisPipelines(error);
                break;
            case Algorithm::BidirectionalPathTracing:
                ready = EnsureBidirectionalPipelines(error);
                break;
            case Algorithm::RayTracing:
                ready = CreatePipeline(Detail::ComputeWhittedDxil, sizeof(Detail::ComputeWhittedDxil),
                    WhittedPipeline, "CreateComputePipelineState(Whitted)", error);
                break;
            case Algorithm::PathTracing:
                ready = CreatePipeline(Detail::ComputePathTracingDxil, sizeof(Detail::ComputePathTracingDxil),
                    PathTracingPipeline, "CreateComputePipelineState(PathTracing)", error);
                break;
            case Algorithm::DistributedRayTracing:
                ready = CreatePipeline(Detail::ComputeDistributedRayDxil, sizeof(Detail::ComputeDistributedRayDxil),
                    DistributedRayPipeline, "CreateComputePipelineState(DistributedRayTracing)", error);
                break;
            default: error = "No native Compute pipeline for the integrator."; return false;
            }
            return ready
                && CreatePipeline(Detail::ComputeClearPixelsDxil, sizeof(Detail::ComputeClearPixelsDxil),
                    ClearPixelsPipeline, "CreateComputePipelineState(ClearPixels)", error)
                && CreatePipeline(Detail::ComputeClearStatisticsDxil, sizeof(Detail::ComputeClearStatisticsDxil),
                    ClearStatisticsPipeline, "CreateComputePipelineState(ClearStatistics)", error)
                && CreatePipeline(Detail::ComputeResolvePixelsDxil, sizeof(Detail::ComputeResolvePixelsDxil),
                    ResolvePixelsPipeline, "CreateComputePipelineState(ResolvePixels)", error);
        }

        bool BeginCommands(std::string& error) const
        {
            if (Fence->GetCompletedValue() < FenceValue)
            {
                error = "The previous compute submission has not retired.";
                return false;
            }
            if (!Check(Allocator->Reset(), "ID3D12CommandAllocator::Reset", error)
                || !Check(CommandList->Reset(Allocator.Get(), nullptr),
                    "ID3D12GraphicsCommandList::Reset", error))
            {
                return false;
            }
            ID3D12DescriptorHeap* heaps[] = {DescriptorHeap.Get()};
            CommandList->SetDescriptorHeaps(1, heaps);
            CommandList->SetComputeRootSignature(RootSignature.Get());
            D3D12_GPU_DESCRIPTOR_HANDLE handle =
                DescriptorHeap->GetGPUDescriptorHandleForHeapStart();
            CommandList->SetComputeRootDescriptorTable(0, handle);
            handle.ptr += static_cast<std::uint64_t>(FrameDescriptorBegin) * DescriptorSize;
            CommandList->SetComputeRootDescriptorTable(1, handle);
            FrameConstantCursor = 0;
            return true;
        }

        void RetireFailedDevice(const std::string& reason) const
        {
            Available = false;
            AvailabilityError = reason;
            ComPtr<ID3D12Device5> failedDevice;
            if (SUCCEEDED(Device.As(&failedDevice)))
            {
                failedDevice->RemoveDevice();
            }
        }

        bool SignalAndWait(std::string& error) const
        {
            const std::uint64_t value = ++FenceValue;
            if (!Check(Queue->Signal(Fence.Get(), value), "ID3D12CommandQueue::Signal", error))
            {
                RetireFailedDevice(error);
                return false;
            }
            if (Fence->GetCompletedValue() < value)
            {
                if (!Check(Fence->SetEventOnCompletion(value, FenceEvent.Handle),
                        "ID3D12Fence::SetEventOnCompletion", error))
                {
                    RetireFailedDevice(error);
                    return false;
                }
                DWORD elapsedMilliseconds = 0;
                for (;;)
                {
                    const DWORD slice = std::min(
                        GpuWaitPollMilliseconds, GpuWaitTimeoutMilliseconds - elapsedMilliseconds);
                    const DWORD waitResult = WaitForSingleObject(FenceEvent.Handle, slice);
                    if (waitResult == WAIT_OBJECT_0)
                    {
                        break;
                    }
                    const HRESULT removedReason = Device->GetDeviceRemovedReason();
                    if (FAILED(removedReason))
                    {
                        error = HResultError("The D3D12 compute device was removed", removedReason);
                        Available = false;
                        AvailabilityError = error;
                        return false;
                    }
                    if (waitResult != WAIT_TIMEOUT)
                    {
                        error = "Waiting for the D3D12 compute fence failed.";
                        RetireFailedDevice(error);
                        return false;
                    }
                    elapsedMilliseconds += slice;
                    if (elapsedMilliseconds >= GpuWaitTimeoutMilliseconds)
                    {
                        error = "Waiting for the D3D12 compute fence timed out.";
                        RetireFailedDevice(error);
                        return false;
                    }
                }
            }
            const HRESULT removedReason = Device->GetDeviceRemovedReason();
            if (FAILED(removedReason))
            {
                error = HResultError("The D3D12 compute device was removed", removedReason);
                Available = false;
                AvailabilityError = error;
                return false;
            }
            return true;
        }

        bool ExecuteCommands(std::string& error) const
        {
            if (!Check(CommandList->Close(), "ID3D12GraphicsCommandList::Close", error))
            {
                return false;
            }
            ID3D12CommandList* lists[] = {CommandList.Get()};
            Queue->ExecuteCommandLists(1, lists);
            ++CommandEpoch;
            return SignalAndWait(error);
        }

        bool BindDispatch(
            ID3D12PipelineState* pipeline,
            const FrameConstants& constants, std::string& error) const
        {
            // A clear/resolve list may record many dispatches before execution.
            // Each one needs immutable constants until its fence completes. Use
            // aligned records in reusable upload pages, not one allocation per tile.
            const uint64_t page = FrameConstantCursor / FrameConstantsPerPage;
            const uint64_t offset = (FrameConstantCursor % FrameConstantsPerPage) * FrameConstantStride;
            if (page == FrameConstantPages.size())
            {
                GpuBuffer upload;
                if (!CreateBuffer(upload, FrameConstantPageBytes, D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
                {
                    CommandList->Close();
                    return false;
                }
                FrameConstantPages.push_back(std::move(upload));
            }
            ID3D12Resource* resource = FrameConstantPages[page].Resource.Get();
            void* mapped = nullptr;
            const D3D12_RANGE noRead{0, 0},
                written{SIZE_T(offset), SIZE_T(offset + MediumConstantOffset + sizeof(PathFrameData))};
            if (!Check(resource->Map(0, &noRead, &mapped), "Map(compute dispatch constants)", error))
            {
                CommandList->Close();
                return false;
            }
            std::memcpy(static_cast<uint8_t*>(mapped) + offset, &constants, sizeof(constants));
            std::memcpy(static_cast<uint8_t*>(mapped) + offset + MediumConstantOffset, &CurrentMedium, sizeof(CurrentMedium));
            resource->Unmap(0, &written);
            ++FrameConstantCursor;
            CommandList->SetPipelineState(pipeline);
            CommandList->SetComputeRootConstantBufferView(2, resource->GetGPUVirtualAddress() + offset);
            CommandList->SetComputeRootConstantBufferView(MediumRootParameter, resource->GetGPUVirtualAddress() + offset + MediumConstantOffset);
            return true;
        }

        void Transition(GpuBuffer& buffer, D3D12_RESOURCE_STATES state) const
        {
            if (!buffer.Resource)
            {
                return;
            }
            const D3D12_RESOURCE_STATES before =
                buffer.StateEpoch == CommandEpoch ? buffer.State : D3D12_RESOURCE_STATE_COMMON;
            buffer.State = state;
            buffer.StateEpoch = CommandEpoch;
            if (before == state)
            {
                return;
            }
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition.pResource = buffer.Resource.Get();
            barrier.Transition.StateBefore = before;
            barrier.Transition.StateAfter = state;
            barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            CommandList->ResourceBarrier(1, &barrier);
        }

        void UavBarrier(const GpuBuffer& buffer) const
        {
            if (!buffer.Resource)
            {
                return;
            }
            if (buffer.StateEpoch != CommandEpoch)
            {
                buffer.State = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                buffer.StateEpoch = CommandEpoch;
            }
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.UAV.pResource = buffer.Resource.Get();
            CommandList->ResourceBarrier(1, &barrier);
        }

        bool CreateBuffer(
            GpuBuffer& buffer,
            std::uint64_t size,
            D3D12_HEAP_TYPE heapType,
            D3D12_RESOURCE_STATES initialState,
            D3D12_RESOURCE_FLAGS flags,
            std::string& error) const
        {
            buffer.Reset();
            if (size == 0)
            {
                return true;
            }
            D3D12_HEAP_PROPERTIES heapProperties{};
            heapProperties.Type = heapType;
            heapProperties.CreationNodeMask = 1;
            heapProperties.VisibleNodeMask = 1;
            D3D12_RESOURCE_DESC description{};
            description.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            description.Width = size;
            description.Height = 1;
            description.DepthOrArraySize = 1;
            description.MipLevels = 1;
            description.Format = DXGI_FORMAT_UNKNOWN;
            description.SampleDesc.Count = 1;
            description.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            description.Flags = flags;
            const D3D12_RESOURCE_STATES creationState =
                heapType == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_STATE_COMMON : initialState;
            if (!Check(Device->CreateCommittedResource(
                    &heapProperties, D3D12_HEAP_FLAG_NONE, &description,
                    creationState, nullptr, IID_PPV_ARGS(&buffer.Resource)),
                "ID3D12Device::CreateCommittedResource", error))
            {
                return false;
            }
            buffer.Size = size;
            if (heapType == D3D12_HEAP_TYPE_DEFAULT && initialState == D3D12_RESOURCE_STATE_COPY_DEST)
            {
                buffer.State = D3D12_RESOURCE_STATE_COPY_DEST;
                buffer.StateEpoch = CommandEpoch;
            }
            else
            {
                buffer.State = creationState;
                buffer.StateEpoch = heapType == D3D12_HEAP_TYPE_DEFAULT ? 0 : CommandEpoch;
            }
            return true;
        }

        bool CheckVideoMemory(
            std::uint64_t required,
            const char* label,
            std::string& error) const
        {
            if (!Adapter3)
                return true;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (FAILED(Adapter3->QueryVideoMemoryInfo(
                    0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
            {
                return true;
            }
            const std::uint64_t available =
                info.Budget > info.CurrentUsage ? info.Budget - info.CurrentUsage : 0;
            if (required > available - available / 10)
            {
                error = std::string(label)
                    + " exceed 90 percent of the available D3D12 video-memory budget.";
                return false;
            }
            return true;
        }

        bool PrepareUpload(
            GpuBuffer& destination,
            const void* data,
            std::size_t size,
            ComPtr<ID3D12Resource>& staging,
            std::string& error) const
        {
            if (size == 0)
            {
                destination.Reset();
                staging.Reset();
                return true;
            }
            if (!CreateBuffer(
                    destination, size, D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, error))
            {
                return false;
            }
            GpuBuffer upload;
            if (!CreateBuffer(
                    upload, size, D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
            {
                return false;
            }
            void* mapped = nullptr;
            D3D12_RANGE noRead{0, 0};
            if (!Check(upload.Resource->Map(0, &noRead, &mapped),
                    "ID3D12Resource::Map(upload)", error))
            {
                return false;
            }
            std::memcpy(mapped, data, size);
            upload.Resource->Unmap(0, nullptr);
            staging = std::move(upload.Resource);
            return true;
        }

        void ReleaseSceneBuffers() const
        {
            Instances.Reset();
            InstanceNodes.Reset();
            InstanceError.Reset();
            InstanceErrorReadback.Reset();
            InstanceCount = InstanceNodeCount = 0;
            Nodes.Reset();
            PrimitiveRefs.Reset();
            Triangles.Reset();
            Spheres.Reset();
            Materials.Reset();
            Lights.Reset();
            TextureDescriptors.Reset();
            TextureTexels.Reset();
            SpectralPalette.Reset();
            SpectralReferences.Reset();
            NodeCount = PrimitiveRefCount = TriangleCount = SphereCount = 0;
            MaterialCount = LightCount = 0;
            TextureCount = TextureTexelCount = 0;
            CachedOwner.reset();
        }

        void ReleaseFrameBuffers() const
        {
            Accumulation.Reset();
            SampleCounts.Reset();
            SampleTargets.Reset();
            Output.Reset();
            Statistics.Reset();
            OutputReadback.Reset();
            FilmReadback.Reset();
            SamplesReadback.Reset();
            TargetsReadback.Reset();
            StatisticsReadback.Reset();
            FramePixelCapacity = 0;
        }

        bool OwnerMatches(const std::shared_ptr<const Scene>& owner, AccelerationOptions acceleration) const
        {
            if (!owner || CachedAcceleration != acceleration)
                return false;
            const std::shared_ptr<const Scene> cached = CachedOwner.lock();
            return cached && cached.get() == owner.get();
        }

        void CreateRawSrv(uint32_t descriptorIndex, const GpuBuffer& buffer,
                          ID3D12DescriptorHeap* heap = nullptr) const
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC description{};
            description.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            description.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            description.Format = DXGI_FORMAT_R32_TYPELESS;
            description.Buffer.NumElements = static_cast<UINT>(std::max<uint64_t>(buffer.Size / sizeof(uint32_t), 1));
            description.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            D3D12_CPU_DESCRIPTOR_HANDLE handle = (heap ? heap : DescriptorHeap.Get())->GetCPUDescriptorHandleForHeapStart();
            handle.ptr += static_cast<uint64_t>(descriptorIndex) * DescriptorSize;
            Device->CreateShaderResourceView(buffer.Resource.Get(), &description, handle);
        }

        void CreateStructuredSrv(
            std::uint32_t descriptorIndex,
            const GpuBuffer& buffer,
            std::uint32_t count,
            std::uint32_t stride, ID3D12DescriptorHeap* heap = nullptr) const
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC description{};
            description.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            description.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            description.Format = DXGI_FORMAT_UNKNOWN;
            description.Buffer.NumElements = std::max(count, 1u);
            description.Buffer.StructureByteStride = stride;
            D3D12_CPU_DESCRIPTOR_HANDLE handle =
                (heap ? heap : DescriptorHeap.Get())->GetCPUDescriptorHandleForHeapStart();
            handle.ptr += static_cast<std::uint64_t>(descriptorIndex) * DescriptorSize;
            Device->CreateShaderResourceView(buffer.Resource.Get(), &description, handle);
        }

        void CreateStructuredUav(
            std::uint32_t descriptorIndex,
            const GpuBuffer& buffer,
            std::uint32_t count,
            std::uint32_t stride, ID3D12DescriptorHeap* heap = nullptr) const
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC description{};
            description.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            description.Format = DXGI_FORMAT_UNKNOWN;
            description.Buffer.NumElements = std::max(count, 1u);
            description.Buffer.StructureByteStride = stride;
            D3D12_CPU_DESCRIPTOR_HANDLE handle =
                (heap ? heap : DescriptorHeap.Get())->GetCPUDescriptorHandleForHeapStart();
            handle.ptr += static_cast<std::uint64_t>(descriptorIndex) * DescriptorSize;
            Device->CreateUnorderedAccessView(
                buffer.Resource.Get(), nullptr, &description, handle);
        }

        void CreateRawUav(
            std::uint32_t descriptorIndex,
            const GpuBuffer& buffer,
            std::uint32_t dwordCount,
            ID3D12DescriptorHeap* heap = nullptr) const
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC description{};
            description.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            description.Format = DXGI_FORMAT_R32_TYPELESS;
            description.Buffer.NumElements = dwordCount;
            description.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            D3D12_CPU_DESCRIPTOR_HANDLE handle =
                (heap ? heap : DescriptorHeap.Get())->GetCPUDescriptorHandleForHeapStart();
            handle.ptr += static_cast<std::uint64_t>(descriptorIndex) * DescriptorSize;
            Device->CreateUnorderedAccessView(
                buffer.Resource.Get(), nullptr, &description, handle);
        }

        void RefreshSceneDescriptors() const
        {
            CreateStructuredSrv(SpectralPaletteDescriptor, SpectralPalette,
                                uint32_t(SpectralPalette.Size / sizeof(SpectralSceneData::GpuSpectrum)),
                                sizeof(SpectralSceneData::GpuSpectrum));
            CreateStructuredSrv(SpectralReferenceDescriptor, SpectralReferences,
                                uint32_t(SpectralReferences.Size / sizeof(uint32_t)), sizeof(uint32_t));
            CreateStructuredSrv(8, Instances, InstanceCount, sizeof(ComputeInstances::Instance));
            CreateStructuredSrv(9, InstanceNodes, InstanceNodeCount, sizeof(ComputeInstances::Node));
            CreateRawUav(InstanceErrorDescriptor, InstanceError, 1);
            CreateRawUav(0, InstanceError, 1, ErrorClearHeap.Get());
            CreateRawSrv(0, Nodes);
            CreateStructuredSrv(1, PrimitiveRefs, PrimitiveRefCount, sizeof(PackedPrimitiveRef));
            CreateStructuredSrv(2, Triangles, TriangleCount, sizeof(PackedTriangle));
            CreateStructuredSrv(3, Spheres, SphereCount, sizeof(PackedSphere));
            CreateStructuredSrv(4, Materials, MaterialCount, sizeof(PackedMaterial));
            CreateStructuredSrv(5, Lights, LightCount, sizeof(PackedLight));
            CreateStructuredSrv(
                6,
                TextureDescriptors,
                TextureCount,
                sizeof(Detail::PackedRayTextureDescriptor));
            CreateStructuredSrv(
                7,
                TextureTexels,
                TextureTexelCount,
                sizeof(std::uint32_t));
        }

        void RefreshFrameDescriptors(std::uint32_t pixelCount) const
        {
            CreateStructuredUav(FrameDescriptorBegin, Accumulation, pixelCount, sizeof(Vec4));
            CreateStructuredUav(FrameDescriptorBegin + 1, SampleCounts, pixelCount, sizeof(std::uint32_t));
            CreateStructuredUav(FrameDescriptorBegin + 2, Output, FramePixelCapacity, sizeof(std::uint32_t));
            CreateRawUav(FrameDescriptorBegin + 3, Statistics, sizeof(GroupStatistics) / sizeof(std::uint32_t));
            CreateStructuredUav(FrameDescriptorBegin + 4, SampleTargets, pixelCount, sizeof(std::uint32_t));
        }

        bool PrepareSpectralCoefficients(const SpectralSceneData::Request* sources, uint32_t count,
                                         const Detail::CancellationProbe& cancellation, GpuBuffer& output,
                                         std::string& error) const
        {
            namespace S = SpectralSceneData;
            constexpr uint32_t ResponseEntries = 256, FitBatchSize = 8192, FitGroupSize = 64;
            constexpr uint32_t SourceRoot = 0, ResponseRoot = 1, ResponseOutputRoot = 5;
            constexpr uint32_t CoefficientOutputRoot = 6, ControlsRoot = 8, FitConverged = 0;
            if (count == 0)
            {
                error = "Compute spectral preparation requires at least one source.";
                return false;
            }
            if (!SpectralRoot &&
                !Check(Device->CreateRootSignature(0, Detail::ComputeSpectralRootSignature,
                                                   sizeof(Detail::ComputeSpectralRootSignature),
                                                   IID_PPV_ARGS(&SpectralRoot)),
                       "Creating the compute spectral preparation root", error))
                return false;
            if (!CreatePipeline(Detail::ComputeSpectralResponseDxil,
                                sizeof(Detail::ComputeSpectralResponseDxil), SpectralResponsePipeline,
                                "Creating the compute spectral quadrature pipeline", error,
                                SpectralRoot.Get()) ||
                !CreatePipeline(Detail::ComputeSpectralPaletteDxil,
                                sizeof(Detail::ComputeSpectralPaletteDxil), SpectralPalettePipeline,
                                "Creating the compute spectral fit pipeline", error, SpectralRoot.Get()))
                return false;
            const uint64_t sourceBytes = uint64_t(count) * sizeof(S::Request);
            const uint64_t coefficientBytes = uint64_t(count) * sizeof(S::GpuSpectrum);
            if (!CheckVideoMemory(sourceBytes + coefficientBytes + ResponseEntries * sizeof(Vec4),
                                  "Compute spectral preparation", error))
                return false;
            GpuBuffer input, response, coefficients, readback;
            ComPtr<ID3D12Resource> staging;
            if (!PrepareUpload(input, sources, size_t(sourceBytes), staging, error) ||
                !CreateBuffer(response, ResponseEntries * sizeof(Vec4), D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error) ||
                !CreateBuffer(coefficients, coefficientBytes, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error) ||
                !CreateBuffer(readback, uint64_t(std::min(count, FitBatchSize)) * sizeof(S::GpuSpectrum),
                              D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                              D3D12_RESOURCE_FLAG_NONE, error))
                return false;
            if (cancellation())
            {
                error = "Compute spectral preparation cancelled.";
                return false;
            }
            if (!BeginCommands(error))
                return false;
            CommandList->CopyBufferRegion(input.Resource.Get(), 0, staging.Get(), 0, input.Size);
            Transition(input, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            CommandList->SetComputeRootSignature(SpectralRoot.Get());
            CommandList->SetPipelineState(SpectralResponsePipeline.Get());
            CommandList->SetComputeRootUnorderedAccessView(ResponseOutputRoot,
                                                           response.Resource->GetGPUVirtualAddress());
            CommandList->Dispatch((ResponseEntries + FitGroupSize - 1) / FitGroupSize, 1, 1);
            Transition(response, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if (!ExecuteCommands(error))
                return false;

            // Each fence bounds latency and cancellation. Publication requires
            // status readback for every entry, not merely a completed dispatch.
            for (uint32_t first = 0; first < count;)
            {
                if (cancellation())
                {
                    error = "Compute spectral fitting cancelled.";
                    return false;
                }
                const uint32_t batch = std::min(count - first, FitBatchSize);
                const uint32_t controls[]{batch, 0};
                if (!BeginCommands(error))
                    return false;
                Transition(coefficients, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                CommandList->SetComputeRootSignature(SpectralRoot.Get());
                CommandList->SetPipelineState(SpectralPalettePipeline.Get());
                CommandList->SetComputeRootShaderResourceView(SourceRoot,
                                                              input.Resource->GetGPUVirtualAddress() +
                                                                  uint64_t(first) * sizeof(S::Request));
                CommandList->SetComputeRootShaderResourceView(ResponseRoot,
                                                              response.Resource->GetGPUVirtualAddress());
                CommandList->SetComputeRootUnorderedAccessView(CoefficientOutputRoot,
                                                               coefficients.Resource->GetGPUVirtualAddress() +
                                                                   uint64_t(first) * sizeof(S::GpuSpectrum));
                CommandList->SetComputeRoot32BitConstants(ControlsRoot, uint32_t(std::size(controls)),
                                                          controls, 0);
                CommandList->Dispatch((batch + FitGroupSize - 1) / FitGroupSize, 1, 1);
                Transition(coefficients, D3D12_RESOURCE_STATE_COPY_SOURCE);
                const size_t bytes = size_t(batch) * sizeof(S::GpuSpectrum);
                CommandList->CopyBufferRegion(readback.Resource.Get(), 0, coefficients.Resource.Get(),
                                              uint64_t(first) * sizeof(S::GpuSpectrum), bytes);
                if (!ExecuteCommands(error))
                    return false;
                D3D12_RANGE range{0, bytes};
                const S::GpuSpectrum* values = nullptr;
                void* mapped = nullptr;
                if (!Check(readback.Resource->Map(0, &range, &mapped), "Mapping compute spectral fit status",
                           error))
                    return false;
                values = static_cast<const S::GpuSpectrum*>(mapped);
                uint32_t failed = batch;
                for (uint32_t index = 0; index < batch; ++index)
                {
                    const Arvo::RayTracing::SpectralSceneData::GpuSpectrum& fit = values[index];
                    if (fit.Status != FitConverged || !std::isfinite(fit.Quadratic) ||
                        !std::isfinite(fit.Linear) || !std::isfinite(fit.Offset) ||
                        !std::isfinite(fit.Scale) || !std::isfinite(fit.Constant) ||
                        !std::isfinite(fit.Error) || fit.Scale < 0 || fit.Constant < 0 || fit.Error < 0)
                    {
                        failed = index;
                        break;
                    }
                }
                D3D12_RANGE noWrite{0, 0};
                readback.Resource->Unmap(0, &noWrite);
                if (failed != batch)
                {
                    error = "Compute spectral fit failed at palette entry " + std::to_string(first + failed);
                    return false;
                }
                first += batch;
            }
            if (cancellation())
            {
                error = "Compute spectral publication cancelled.";
                return false;
            }
            if (!BeginCommands(error))
                return false;
            Transition(coefficients, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if (!ExecuteCommands(error))
                return false;
            output = std::move(coefficients);
            return true;
        }

        bool UpdateSpectralMedium(const MediumOptions& medium, const Detail::CancellationProbe& cancellation,
                                  std::string& error) const
        {
            if (medium == SpectralMedium)
                return true;
            namespace S = SpectralSceneData;
            const S::Request sources[]{{medium.Enabled ? medium.Absorption : Float3(), S::Role::Nonnegative},
                                       {medium.Enabled ? medium.Scattering : Float3(), S::Role::Nonnegative}};
            GpuBuffer candidate;
            if (!PrepareSpectralCoefficients(sources, uint32_t(std::size(sources)), cancellation, candidate,
                                             error))
                return false;
            if (cancellation())
            {
                error = "Compute spectral medium update cancelled.";
                return false;
            }
            if (!BeginCommands(error))
                return false;
            Transition(candidate, D3D12_RESOURCE_STATE_COPY_SOURCE);
            Transition(SpectralPalette, D3D12_RESOURCE_STATE_COPY_DEST);
            CommandList->CopyBufferRegion(SpectralPalette.Resource.Get(),
                                          uint64_t(SpectralSceneSourceCount) * sizeof(S::GpuSpectrum),
                                          candidate.Resource.Get(), 0, candidate.Size);
            Transition(SpectralPalette, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if (!ExecuteCommands(error))
                return false;
            SpectralMedium = medium;
            return true;
        }

        bool EnsureScene(const Scene& scene, const std::shared_ptr<const Scene>& owner,
                         AccelerationOptions acceleration, const Detail::CancellationProbe& cancellation,
                         std::string& error, const MediumOptions* spectralMedium = nullptr) const
        {
            if (OwnerMatches(owner, acceleration) && (!spectralMedium || SpectralPalette.Resource))
                return !spectralMedium || UpdateSpectralMedium(*spectralMedium, cancellation, error);
            PackedScene packed;
            ScenePacker packer(cancellation);
            if (!packer.Pack(scene, acceleration, packed, error))
                return false;
            SpectralSceneData::GpuScene spectral;
            GpuBuffer palette, spectralReferences;
            if (spectralMedium)
            {
                if (ComputeSpectralHost::BuildGpuInputs(scene, *spectralMedium, cancellation, spectral,
                                                        error) != RenderStatus::Completed)
                    return false;
                for (Arvo::RayTracing::PackedTriangle& triangle : packed.Triangles)
                {
                    const Arvo::RayTracing::Vec4& a = triangle.Color0;
                    const Arvo::RayTracing::Vec4& b = triangle.Color1;
                    const Arvo::RayTracing::Vec4& c = triangle.Color2;
                    const auto location =
                        spectral.TriangleReferences.find({a.X, a.Y, a.Z, b.X, b.Y, b.Z, c.X, c.Y, c.Z});
                    if (location == spectral.TriangleReferences.end())
                    {
                        error = "Compute packed vertex colors do not match the spectral scene.";
                        return false;
                    }
                    triangle.Padding0 = location->second;
                }
                if (!PrepareSpectralCoefficients(spectral.Sources.data(), uint32_t(spectral.Sources.size()),
                                                 cancellation, palette, error))
                    return false;
                ComPtr<ID3D12Resource> spectralStaging;
                if (!PrepareUpload(spectralReferences, spectral.References.data(),
                                   spectral.References.size() * sizeof(uint32_t), spectralStaging, error) ||
                    !BeginCommands(error))
                    return false;
                CommandList->CopyBufferRegion(spectralReferences.Resource.Get(), 0, spectralStaging.Get(), 0,
                                              spectralReferences.Size);
                Transition(spectralReferences, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                if (!ExecuteCommands(error))
                    return false;
            }
            if (cancellation())
            {
                error = "Compute scene construction was cancelled.";
                return false;
            }
            size_t nodeBytes = packed.Nodes.size() * sizeof(PackedBvhNode);
            const void* nodeData = packed.Nodes.data();
            uint32_t packedNodeCount = static_cast<uint32_t>(packed.Nodes.size());
            if (acceleration.Type == AccelerationType::KdTree)
            {
                nodeBytes = packed.KdNodes.size();
                nodeData = packed.KdNodes.data();
                packedNodeCount = packed.KdNodeCount;
            }
            else if (acceleration.Type == AccelerationType::Bih)
            {
                nodeBytes = packed.BihNodes.size();
                nodeData = packed.BihNodes.data();
                packedNodeCount = packed.BihNodeCount;
            }
            if (!packed.InstanceNodes.empty())
            {
                nodeBytes = packed.ObjectNodes.size();
                nodeData = packed.ObjectNodes.data();
                packedNodeCount = 0; // Individual BLAS counts live in instance records.
            }
            // Every native traversal uses 32-bit ByteAddressBuffer byte offsets.
            if (nodeBytes > MaximumRawNodeBufferBytes)
            {
                error = "Compute acceleration nodes exceed the 4 GiB raw-buffer addressing limit.";
                return false;
            }
            const std::uint64_t requiredBytes =
                nodeBytes + packed.Instances.size() * sizeof(ComputeInstances::Instance)
                + packed.InstanceNodes.size() * sizeof(ComputeInstances::Node) + sizeof(uint32_t)
                + packed.PrimitiveRefs.size() * sizeof(PackedPrimitiveRef)
                + packed.Triangles.size() * sizeof(PackedTriangle)
                + packed.Spheres.size() * sizeof(PackedSphere)
                + packed.Materials.size() * sizeof(PackedMaterial)
                + packed.Lights.size() * sizeof(PackedLight)
                + packed.TextureAtlas.Descriptors.size()
                    * sizeof(Detail::PackedRayTextureDescriptor)
                + packed.TextureAtlas.Texels.size() * sizeof(std::uint32_t);
            if (!CheckVideoMemory(requiredBytes, "Compute scene buffers", error))
                return false;

            ReleaseSceneBuffers();
            std::array<ComPtr<ID3D12Resource>, 10> staging;
            if (!PrepareUpload(Nodes, nodeData, nodeBytes, staging[0], error)
                || !PrepareUpload(PrimitiveRefs, packed.PrimitiveRefs.data(),
                    packed.PrimitiveRefs.size() * sizeof(PackedPrimitiveRef), staging[1], error)
                || !PrepareUpload(Triangles, packed.Triangles.data(),
                    packed.Triangles.size() * sizeof(PackedTriangle), staging[2], error)
                || !PrepareUpload(Spheres, packed.Spheres.data(),
                    packed.Spheres.size() * sizeof(PackedSphere), staging[3], error)
                || !PrepareUpload(Materials, packed.Materials.data(),
                    packed.Materials.size() * sizeof(PackedMaterial), staging[4], error)
                || !PrepareUpload(Lights, packed.Lights.data(),
                    packed.Lights.size() * sizeof(PackedLight), staging[5], error)
                || !PrepareUpload(
                    TextureDescriptors,
                    packed.TextureAtlas.Descriptors.data(),
                    packed.TextureAtlas.Descriptors.size()
                        * sizeof(Detail::PackedRayTextureDescriptor),
                    staging[6],
                    error)
                || !PrepareUpload(
                    TextureTexels,
                    packed.TextureAtlas.Texels.data(),
                    packed.TextureAtlas.Texels.size() * sizeof(std::uint32_t),
                    staging[7],
                    error)
                || !PrepareUpload(Instances, packed.Instances.data(),
                    packed.Instances.size() * sizeof(ComputeInstances::Instance), staging[8], error)
                || !PrepareUpload(InstanceNodes, packed.InstanceNodes.data(),
                    packed.InstanceNodes.size() * sizeof(ComputeInstances::Node), staging[9], error)
                || !CreateBuffer(InstanceError, sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error)
                || !CreateBuffer(InstanceErrorReadback, sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, error))
            {
                ReleaseSceneBuffers();
                return false;
            }
            if (cancellation())
            {
                ReleaseSceneBuffers();
                error = "Compute scene upload was cancelled.";
                return false;
            }
            if (!BeginCommands(error))
            {
                ReleaseSceneBuffers();
                return false;
            }
            std::array<GpuBuffer*, 10> destinations = {
                &Nodes,
                &PrimitiveRefs,
                &Triangles,
                &Spheres,
                &Materials,
                &Lights,
                &TextureDescriptors,
                &TextureTexels,
                &Instances,
                &InstanceNodes};
            for (std::size_t index = 0; index < destinations.size(); ++index)
            {
                if (!destinations[index]->Resource)
                    continue;
                CommandList->CopyBufferRegion(
                    destinations[index]->Resource.Get(), 0, staging[index].Get(), 0,
                    destinations[index]->Size);
                Transition(*destinations[index], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            if (!ExecuteCommands(error))
            {
                ReleaseSceneBuffers();
                return false;
            }
            InstanceCount = uint32_t(packed.Instances.size());
            InstanceNodeCount = uint32_t(packed.InstanceNodes.size());
            NodeCount = packedNodeCount;
            PrimitiveRefCount = static_cast<std::uint32_t>(packed.PrimitiveRefs.size());
            TriangleCount = static_cast<std::uint32_t>(packed.Triangles.size());
            SphereCount = static_cast<std::uint32_t>(packed.Spheres.size());
            MaterialCount = static_cast<std::uint32_t>(packed.Materials.size());
            LightCount = static_cast<std::uint32_t>(packed.Lights.size());
            TextureCount = static_cast<std::uint32_t>(
                packed.TextureAtlas.MaterialTextureCount);
            TextureTexelCount = static_cast<std::uint32_t>(
                packed.TextureAtlas.Texels.size());
            CachedOwner = owner;
            Interior = {};
            CachedAcceleration = acceleration;
            SpectralPalette = std::move(palette);
            SpectralReferences = std::move(spectralReferences);
            SpectralSceneSourceCount = spectral.SceneSourceCount;
            if (spectralMedium)
                SpectralMedium = *spectralMedium;
            RefreshSceneDescriptors();
            return true;
        }

        bool EnsureFrameBuffers(std::uint32_t pixelCount, std::string& error) const
        {
            if (FramePixelCapacity >= pixelCount)
                return true;
            const std::uint64_t defaultBytes =
                static_cast<std::uint64_t>(pixelCount)
                    * (sizeof(Vec4) + sizeof(std::uint32_t) * 2)
                + uint64_t(pixelCount) * sizeof(uint32_t) + sizeof(GroupStatistics);
            if (!CheckVideoMemory(defaultBytes, "Compute frame buffers", error))
                return false;
            ReleaseFrameBuffers();
            if (!CreateBuffer(Accumulation,
                    static_cast<std::uint64_t>(pixelCount) * sizeof(Vec4),
                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error)
                || !CreateBuffer(SampleCounts,
                    static_cast<std::uint64_t>(pixelCount) * sizeof(std::uint32_t),
                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error)
                || !CreateBuffer(Output,
                    static_cast<std::uint64_t>(pixelCount) * sizeof(std::uint32_t),
                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error)
                || !CreateBuffer(SampleTargets,
                    static_cast<std::uint64_t>(pixelCount) * sizeof(std::uint32_t),
                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error)
                || !CreateBuffer(Statistics, sizeof(GroupStatistics),
                    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error)
                || !CreateBuffer(OutputReadback,
                    static_cast<std::uint64_t>(pixelCount) * sizeof(std::uint32_t),
                    D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_FLAG_NONE, error)
                || !CreateBuffer(SamplesReadback,
                    static_cast<std::uint64_t>(pixelCount) * sizeof(std::uint32_t),
                    D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_FLAG_NONE, error)
                || !CreateBuffer(FilmReadback,
                    static_cast<std::uint64_t>(pixelCount) * sizeof(Vec4),
                    D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_FLAG_NONE, error)
                || !CreateBuffer(TargetsReadback,
                    static_cast<std::uint64_t>(pixelCount) * sizeof(std::uint32_t),
                    D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_FLAG_NONE, error)
                || !CreateBuffer(StatisticsReadback, sizeof(GroupStatistics),
                    D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_FLAG_NONE, error))
            {
                ReleaseFrameBuffers();
                return false;
            }
            FramePixelCapacity = pixelCount;
            RefreshFrameDescriptors(pixelCount);
            return true;
        }

        bool ClearFrame(
            FrameConstants constants,
            std::uint32_t pixelCount,
            const Detail::CancellationProbe& cancellation,
            std::string& error) const
        {
            if (!BeginCommands(error))
                return false;
            for (std::uint32_t begin = 0; begin < pixelCount; begin += PixelChunkSize)
            {
                if (cancellation())
                {
                    CommandList->Close();
                    error = "Compute frame clear was cancelled.";
                    return false;
                }
                constants.PixelBegin = begin;
                constants.PixelCount = std::min(PixelChunkSize, pixelCount - begin);
                if (!BindDispatch(ClearPixelsPipeline.Get(), constants, error))
                    return false;
                CommandList->Dispatch(
                    (constants.PixelCount + ThreadsPerGroup - 1) / ThreadsPerGroup, 1, 1);
            }
            UavBarrier(Accumulation);
            UavBarrier(SampleCounts);
            UavBarrier(Output);
            UavBarrier(SampleTargets);
            return ExecuteCommands(error);
        }

        bool ReadStatistics(GroupStatistics& statistics, std::string& error) const
        {
            void* mapped = nullptr;
            D3D12_RANGE readRange{0, sizeof(GroupStatistics)};
            if (!Check(StatisticsReadback.Resource->Map(
                    0, &readRange, &mapped),
                "ID3D12Resource::Map(statistics readback)", error))
            {
                return false;
            }
            std::memcpy(&statistics, mapped, sizeof(statistics));
            D3D12_RANGE noWrite{0, 0};
            StatisticsReadback.Resource->Unmap(0, &noWrite);
            return true;
        }

        void ClearInstanceError() const
        {
            if (!InstanceNodeCount)
                return;
            D3D12_GPU_DESCRIPTOR_HANDLE gpu = DescriptorHeap->GetGPUDescriptorHandleForHeapStart();
            const D3D12_CPU_DESCRIPTOR_HANDLE cpu = ErrorClearHeap->GetCPUDescriptorHandleForHeapStart();
            gpu.ptr += uint64_t(InstanceErrorDescriptor) * DescriptorSize;
            const UINT zeros[4]{};
            CommandList->ClearUnorderedAccessViewUint(gpu, cpu, InstanceError.Resource.Get(), zeros, 0, nullptr);
            UavBarrier(InstanceError);
        }

        void CopyInstanceError() const
        {
            if (!InstanceNodeCount)
                return;
            UavBarrier(InstanceError);
            Transition(InstanceError, D3D12_RESOURCE_STATE_COPY_SOURCE);
            CommandList->CopyBufferRegion(InstanceErrorReadback.Resource.Get(), 0,
                InstanceError.Resource.Get(), 0, sizeof(uint32_t));
            Transition(InstanceError, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }

        bool CheckInstanceError(std::string& error) const
        {
            if (!InstanceNodeCount)
                return true;
            void* mapped = nullptr;
            const D3D12_RANGE read{0, sizeof(uint32_t)}, noWrite{0, 0};
            if (!Check(InstanceErrorReadback.Resource->Map(0, &read, &mapped),
                "Map(instance error readback)", error))
                return false;
            uint32_t flags;
            std::memcpy(&flags, mapped, sizeof(flags));
            InstanceErrorReadback.Resource->Unmap(0, &noWrite);
            if (!flags)
                return true;
            error = "Compute instance ray cannot be represented in object-space float coordinates.";
            return false;
        }

        bool DispatchTrace(
            const FrameConstants& constants,
            GroupStatistics& statistics,
            std::string& error) const
        {
            if (!BeginCommands(error))
                return false;
            ClearInstanceError();
            if (!BindDispatch(ClearStatisticsPipeline.Get(), constants, error))
                return false;
            CommandList->Dispatch(1, 1, 1);
            UavBarrier(Statistics);
            ID3D12PipelineState* pipeline = nullptr;
            switch (static_cast<Algorithm>(constants.Integrator))
            {
            case Algorithm::RayTracing: pipeline = WhittedPipeline.Get(); break;
            case Algorithm::PathTracing: pipeline = PathTracingPipeline.Get(); break;
            case Algorithm::DistributedRayTracing: pipeline = DistributedRayPipeline.Get(); break;
            default: error = "No native compute pipeline for the integrator"; return false;
            }
            if (!BindDispatch(pipeline, constants, error))
                return false;
            CommandList->Dispatch(constants.GroupCount, 1, 1);
            UavBarrier(Accumulation);
            UavBarrier(SampleCounts);
            UavBarrier(Statistics);
            Transition(Statistics, D3D12_RESOURCE_STATE_COPY_SOURCE);
            UavBarrier(SampleTargets);
            CommandList->CopyBufferRegion(
                StatisticsReadback.Resource.Get(), 0, Statistics.Resource.Get(), 0,
                sizeof(GroupStatistics));
            Transition(Statistics, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            CopyInstanceError();
            if (!ExecuteCommands(error))
                return false;
            return ReadStatistics(statistics, error) && CheckInstanceError(error);
        }

        bool ReadSampleTargets(std::uint32_t pixelCount,
            std::vector<std::uint32_t>& targets, std::string& error) const
        {
            if (!BeginCommands(error))
            {
                return false;
            }
            const size_t byteCount = static_cast<size_t>(pixelCount) * sizeof(std::uint32_t);
            Transition(SampleTargets, D3D12_RESOURCE_STATE_COPY_SOURCE);
            CommandList->CopyBufferRegion(
                TargetsReadback.Resource.Get(), 0, SampleTargets.Resource.Get(), 0, byteCount);
            if (!ExecuteCommands(error))
            {
                return false;
            }
            void* mapped = nullptr;
            const D3D12_RANGE readRange{0, byteCount};
            if (!Check(TargetsReadback.Resource->Map(0, &readRange, &mapped),
                    "ID3D12Resource::Map(adaptive targets)", error))
                return false;
            targets.resize(pixelCount);
            std::memcpy(targets.data(), mapped, byteCount);
            const D3D12_RANGE noWrite{0, 0};
            TargetsReadback.Resource->Unmap(0, &noWrite);
            return true;
        }

        bool ResolveAndReadback(
            FrameConstants constants,
            std::uint32_t pixelCount,
            const Detail::CancellationProbe& cancellation,
            std::vector<std::uint32_t>& packedOutput,
            std::vector<std::uint32_t>& completedSamples,
            std::vector<FilmPixel>& film,
            std::string& error) const
        {
            if (!BeginCommands(error))
                return false;
            UavBarrier(Accumulation);
            UavBarrier(SampleCounts);
            for (std::uint32_t begin = 0; begin < pixelCount; begin += PixelChunkSize)
            {
                if (cancellation())
                {
                    CommandList->Close();
                    error = "Compute resolve was cancelled.";
                    return false;
                }
                constants.PixelBegin = begin;
                constants.PixelCount = std::min(PixelChunkSize, pixelCount - begin);
                if (!BindDispatch(ResolvePixelsPipeline.Get(), constants, error))
                    return false;
                CommandList->Dispatch(
                    (constants.PixelCount + ThreadsPerGroup - 1) / ThreadsPerGroup, 1, 1);
            }
            UavBarrier(Output);
            Transition(Output, D3D12_RESOURCE_STATE_COPY_SOURCE);
            Transition(SampleCounts, D3D12_RESOURCE_STATE_COPY_SOURCE);
            Transition(Accumulation, D3D12_RESOURCE_STATE_COPY_SOURCE);
            CommandList->CopyBufferRegion(
                FilmReadback.Resource.Get(), 0, Accumulation.Resource.Get(), 0,
                static_cast<std::uint64_t>(pixelCount) * sizeof(Vec4));
            CommandList->CopyBufferRegion(
                OutputReadback.Resource.Get(), 0, Output.Resource.Get(), 0,
                static_cast<std::uint64_t>(pixelCount) * sizeof(std::uint32_t));
            CommandList->CopyBufferRegion(
                SamplesReadback.Resource.Get(), 0, SampleCounts.Resource.Get(), 0,
                static_cast<std::uint64_t>(pixelCount) * sizeof(std::uint32_t));
            Transition(Output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            Transition(SampleCounts, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            Transition(Accumulation, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (!ExecuteCommands(error))
                return false;
            if (cancellation())
            {
                error = "Compute readback was cancelled.";
                return false;
            }

            packedOutput.resize(pixelCount);
            completedSamples.resize(pixelCount);
            const std::size_t byteCount =
                static_cast<std::size_t>(pixelCount) * sizeof(std::uint32_t);
            for (std::size_t offset = 0; offset < byteCount; offset += ReadbackChunkSize)
            {
                if (cancellation())
                {
                    error = "Compute readback was cancelled.";
                    return false;
                }
                const std::size_t chunk = std::min(ReadbackChunkSize, byteCount - offset);
                D3D12_RANGE readRange{offset, offset + chunk};
                void* outputMapped = nullptr;
                void* samplesMapped = nullptr;
                void* filmMapped = nullptr;
                const size_t firstPixel = offset / sizeof(std::uint32_t);
                const size_t chunkPixels = chunk / sizeof(std::uint32_t);
                const D3D12_RANGE filmRange{firstPixel * sizeof(Vec4), (firstPixel + chunkPixels) * sizeof(Vec4)};
                if (!Check(OutputReadback.Resource->Map(0, &readRange, &outputMapped),
                        "ID3D12Resource::Map(output readback)", error)
                    || !Check(SamplesReadback.Resource->Map(0, &readRange, &samplesMapped),
                        "ID3D12Resource::Map(sample readback)", error)
                    || !Check(FilmReadback.Resource->Map(0, &filmRange, &filmMapped),
                        "ID3D12Resource::Map(linear film readback)", error))
                {
                    if (outputMapped)
                    {
                        D3D12_RANGE noWrite{0, 0};
                        OutputReadback.Resource->Unmap(0, &noWrite);
                    }
                    if (samplesMapped)
                    {
                        const D3D12_RANGE noWrite{0, 0};
                        SamplesReadback.Resource->Unmap(0, &noWrite);
                    }
                    return false;
                }
                std::memcpy(
                    reinterpret_cast<std::uint8_t*>(packedOutput.data()) + offset,
                    static_cast<const std::uint8_t*>(outputMapped) + offset, chunk);
                std::memcpy(
                    reinterpret_cast<std::uint8_t*>(completedSamples.data()) + offset,
                    static_cast<const std::uint8_t*>(samplesMapped) + offset, chunk);
                const Arvo::RayTracing::Vec4* moments = static_cast<const Vec4*>(filmMapped);
                for (size_t pixel = firstPixel; pixel < firstPixel + chunkPixels; ++pixel)
                {
                    const Vec4& value = moments[pixel];
                    film[pixel] = {Float3(value.X, value.Y, value.Z), value.W, completedSamples[pixel]};
                }
                D3D12_RANGE noWrite{0, 0};
                OutputReadback.Resource->Unmap(0, &noWrite);
                SamplesReadback.Resource->Unmap(0, &noWrite);
                FilmReadback.Resource->Unmap(0, &noWrite);
            }
            return true;
        }

        RayQueryResult QueryNative(const Scene& scene, const std::vector<Ray>& rays,
            AccelerationOptions acceleration, const Detail::CancellationProbe& cancellation) const
        {
            RayQueryResult result;
            if (cancellation())
            {
                result.Status = RenderStatus::Cancelled;
                return result;
            }
            if (!ValidateRayQueries(rays, result.Error) || !ValidateAcceleration(acceleration, result.Error))
                return result;
            RenderSettings validationSettings;
            validationSettings.Acceleration = acceleration.Type;
            validationSettings.BvhPolicy = acceleration.BvhPolicy;
            validationSettings.Width = validationSettings.Height = 1;
            if (!ValidateInput(scene, Camera{}, validationSettings, result.Error, false))
                return result;
            if (rays.empty())
            {
                result.Status = RenderStatus::Completed;
                return result;
            }
            if (!CreatePipeline(Detail::ComputeQueryRaysDxil, sizeof(Detail::ComputeQueryRaysDxil),
                QueryRaysPipeline, "CreateComputePipelineState(QueryRays)", result.Error))
                return result;
            if (cancellation())
            {
                result.Status = RenderStatus::Cancelled;
                return result;
            }
            if (!EnsureScene(scene, nullptr, acceleration, cancellation, result.Error))
            {
                if (cancellation())
                {
                    result.Status = RenderStatus::Cancelled;
                    result.Error.clear();
                }
                return result;
            }

            const std::uint32_t count = static_cast<std::uint32_t>(rays.size());
            const size_t inputBytes = rays.size() * sizeof(Ray);
            const size_t outputBytes = rays.size() * sizeof(RayQueryHit);
            if (!CheckVideoMemory(inputBytes + outputBytes, "Compute ray-query buffers", result.Error))
                return result;
            GpuBuffer input, output, readback;
            ComPtr<ID3D12Resource> staging;
            if (!PrepareUpload(input, rays.data(), inputBytes, staging, result.Error)
                || !CreateBuffer(output, outputBytes, D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error)
                || !CreateBuffer(readback, outputBytes, D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, result.Error))
                return result;

            if (!BeginCommands(result.Error))
                return result;
            CommandList->CopyBufferRegion(input.Resource.Get(), 0, staging.Get(), 0, inputBytes);
            Transition(input, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if (!ExecuteCommands(result.Error))
                return result;

            FrameConstants constants;
            constants.MaterialCount = MaterialCount;
            constants.TextureCount = TextureCount;
            constants.TextureTexelCount = TextureTexelCount;
            constants.InstanceNodeCount = InstanceNodeCount;
            constants.Acceleration = static_cast<uint32_t>(acceleration.Type);
            constants.NodeCount = NodeCount;
            constants.PrimitiveRefCount = PrimitiveRefCount;
            constants.TriangleCount = TriangleCount;
            constants.SphereCount = SphereCount;
            for (std::uint32_t begin = 0; begin < count; begin += PixelChunkSize)
            {
                if (cancellation())
                {
                    result.Status = RenderStatus::Cancelled;
                    return result;
                }
                constants.PixelBegin = begin;
                constants.PixelCount = std::min(PixelChunkSize, count - begin);
                if (!BeginCommands(result.Error))
                    return result;
                ClearInstanceError();
                CommandList->SetComputeRootShaderResourceView(3, input.Resource->GetGPUVirtualAddress());
                CommandList->SetComputeRootUnorderedAccessView(4, output.Resource->GetGPUVirtualAddress());
                if (!BindDispatch(QueryRaysPipeline.Get(), constants, result.Error))
                    return result;
                CommandList->Dispatch((constants.PixelCount + ThreadsPerGroup - 1) / ThreadsPerGroup, 1, 1);
                UavBarrier(output);
                CopyInstanceError();
                if (!ExecuteCommands(result.Error) || !CheckInstanceError(result.Error))
                    return result;
            }
            if (cancellation())
            {
                result.Status = RenderStatus::Cancelled;
                return result;
            }
            if (!BeginCommands(result.Error))
                return result;
            Transition(output, D3D12_RESOURCE_STATE_COPY_SOURCE);
            CommandList->CopyBufferRegion(readback.Resource.Get(), 0, output.Resource.Get(), 0, outputBytes);
            if (!ExecuteCommands(result.Error))
                return result;
            if (cancellation())
            {
                result.Status = RenderStatus::Cancelled;
                return result;
            }

            result.Hits.resize(rays.size());
            void* mapped = nullptr;
            const D3D12_RANGE readRange{0, outputBytes};
            if (!Check(readback.Resource->Map(0, &readRange, &mapped),
                    "ID3D12Resource::Map(ray-query hits)", result.Error))
                return result;
            std::memcpy(result.Hits.data(), mapped, outputBytes);
            const D3D12_RANGE noWrite{0, 0};
            readback.Resource->Unmap(0, &noWrite);
            result.Status = RenderStatus::Completed;
            return result;
        }

        bool EnsureBidirectionalPipelines(std::string& error) const;

        bool RenderBidirectional(const Scene& scene, FrameConstants constants, const RenderSettings& settings,
                                 const Detail::CancellationProbe& cancellation, RenderResult& result) const;

        bool EnsurePhotonPipelines(std::string& error) const;

        bool RenderPhotons(const Scene& scene, const FrameConstants& constants,
                           const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                           RenderResult& result) const;

        bool EnsureProgressivePhotonPipelines(std::string& error) const;

        bool RenderProgressivePhotons(const Scene& scene, const FrameConstants& constants,
                                      const RenderSettings& settings,
                                      const Detail::CancellationProbe& cancellation,
                                      RenderResult& result) const;

        bool MicropolygonPassNative(MicropolygonData::Controls controls,
                                    const std::vector<MicropolygonData::Patch>& patches,
                                    const std::vector<MicropolygonData::Range>& ranges,
                                    std::vector<uint32_t>& words, const Detail::CancellationProbe& cancelled,
                                    std::string& error) const
        {
            namespace M = MicropolygonData;
            if (!DicingRoot &&
                !Check(Device->CreateRootSignature(0, Detail::ComputeMicropolygonRootSignature,
                                                   sizeof(Detail::ComputeMicropolygonRootSignature),
                                                   IID_PPV_ARGS(&DicingRoot)),
                       "Creating Compute dicing root", error))
                return false;
            if (!CreatePipeline(Detail::ComputeMicropolygonDxil, sizeof(Detail::ComputeMicropolygonDxil),
                                DicingPipeline, "Creating Compute dicing pipeline", error, DicingRoot.Get()))
                return false;
            constexpr uint32_t InputCount = 2;
            const M::Range empty{};
            const void* sources[]{patches.data(), ranges.empty() ? &empty : ranges.data()};
            const uint32_t counts[]{uint32_t(patches.size()), uint32_t(std::max(size_t(1), ranges.size()))};
            const uint32_t strides[]{sizeof(M::Patch), sizeof(M::Range)};
            const uint64_t outputBytes = words.size() * sizeof(uint32_t);
            if (!CheckVideoMemory(outputBytes + uint64_t(counts[0]) * strides[0] +
                                      uint64_t(counts[1]) * strides[1],
                                  "Compute micropolygons", error))
                return false;
            GpuBuffer inputs[InputCount], output, readback, clear;
            ComPtr<ID3D12Resource> uploads[InputCount];
            for (uint32_t i = 0; i < InputCount; ++i)
                if (!PrepareUpload(inputs[i], sources[i], size_t(counts[i]) * strides[i], uploads[i], error))
                    return false;
            if (!CreateBuffer(output, outputBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error) ||
                !CreateBuffer(readback, outputBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                              D3D12_RESOURCE_FLAG_NONE, error) ||
                !CreateBuffer(clear, outputBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ,
                              D3D12_RESOURCE_FLAG_NONE, error))
                return false;
            void* mapped = nullptr;
            const D3D12_RANGE noAccess{0, 0}, allBytes{0, size_t(outputBytes)};
            if (!Check(clear.Resource->Map(0, &noAccess, &mapped), "Mapping Compute dicing clear", error))
                return false;
            std::memset(mapped, 0, size_t(outputBytes));
            clear.Resource->Unmap(0, &allBytes);
            D3D12_DESCRIPTOR_HEAP_DESC description{};
            description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            description.NumDescriptors = InputCount + 1;
            description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            ComPtr<ID3D12DescriptorHeap> heap;
            if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
                       "Creating Compute dicing descriptors", error))
                return false;
            for (uint32_t i = 0; i < InputCount; ++i)
                CreateStructuredSrv(i, inputs[i], counts[i], strides[i], heap.Get());
            CreateStructuredUav(InputCount, output, uint32_t(words.size()), sizeof(uint32_t), heap.Get());
            if (cancelled() || !BeginCommands(error))
                return false;
            for (uint32_t i = 0; i < InputCount; ++i)
            {
                CommandList->CopyBufferRegion(inputs[i].Resource.Get(), 0, uploads[i].Get(), 0,
                                              uint64_t(counts[i]) * strides[i]);
                Transition(inputs[i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            CommandList->CopyBufferRegion(output.Resource.Get(), 0, clear.Resource.Get(), 0, outputBytes);
            Transition(output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (!ExecuteCommands(error))
                return false;
            constexpr uint32_t BatchItems = 16384, Threads = 64;
            const uint32_t population = controls.Dispatch.Y;
            for (controls.Dispatch.X = 0; controls.Dispatch.X < population; controls.Dispatch.X += BatchItems)
            {
                if (cancelled() || !BeginCommands(error))
                    return false;
                controls.Dispatch.Y = std::min(BatchItems, population - controls.Dispatch.X);
                ID3D12DescriptorHeap* heaps[]{heap.Get()};
                CommandList->SetDescriptorHeaps(1, heaps);
                CommandList->SetComputeRootSignature(DicingRoot.Get());
                CommandList->SetComputeRoot32BitConstants(0, sizeof(controls) / sizeof(uint32_t), &controls,
                                                          0);
                D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
                CommandList->SetComputeRootDescriptorTable(1, handle);
                handle.ptr += uint64_t(InputCount) * DescriptorSize;
                CommandList->SetComputeRootDescriptorTable(2, handle);
                CommandList->SetPipelineState(DicingPipeline.Get());
                CommandList->Dispatch((controls.Dispatch.Y + Threads - 1) / Threads, 1, 1);
                UavBarrier(output);
                if (!ExecuteCommands(error))
                    return false;
            }
            if (cancelled() || !BeginCommands(error))
                return false;
            Transition(output, D3D12_RESOURCE_STATE_COPY_SOURCE);
            CommandList->CopyBufferRegion(readback.Resource.Get(), 0, output.Resource.Get(), 0, outputBytes);
            if (!ExecuteCommands(error) ||
                !Check(readback.Resource->Map(0, &allBytes, &mapped), "Reading Compute micropolygons", error))
                return false;
            std::memcpy(words.data(), mapped, size_t(outputBytes));
            readback.Resource->Unmap(0, &noAccess);
            return !cancelled();
        }

        bool ReconstructTemporalNative(
            TemporalData::Controls controls, const std::vector<TemporalPixel>& current,
            const std::vector<GeometryGuide>& guides, const std::vector<TemporalPixel>& previous,
            const std::vector<GeometryGuide>& oldGuides, const Detail::CancellationProbe& cancelled,
            std::vector<TemporalPixel>& result, Image& display, std::string& error) const;

        template <class GuideOutput>
        bool GeometryGuideStage(GeometryGuideData::Controls controls,
                                const std::vector<GeometryGuideData::EncodedRay>& rays,
                                const std::vector<RayQueryHit>& hits,
                                const Detail::CancellationProbe& cancelled, std::vector<GuideOutput>& result,
                                std::string& error) const;

        bool AllocateDenoisedNative(const std::vector<AdaptiveReconstructionData::Pixel>& input,
            AdaptiveReconstructionData::Controls controls, const Detail::CancellationProbe& cancellation,
            std::vector<uint32_t>& result, std::string& error) const;

        GeometryGuideResult CaptureGuidesNative(const Scene &scene, const Camera &camera,
                                                const RenderSettings &settings,
                                                const Detail::CancellationProbe &stopped, bool spatialAlbedo = false) const;

        bool ReconstructNative(const LinearFilm &film, const RenderSettings &settings,
                               const GeometryGuideImage *guides,
                               const Detail::CancellationProbe &cancellation, ReconstructedImage &result,
                               std::string &error) const;

        bool EnsurePointGiPipelines(std::string& error) const;

        bool RenderPointGi(const Scene& scene, const FrameConstants& constants,
                           const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                           RenderResult& result) const;

        bool EnsureVcmPipelines(std::string& error) const;

        bool RenderVcm(const Scene& scene, const FrameConstants& constants, const RenderSettings& settings,
                       const Detail::CancellationProbe& cancellation, RenderResult& result) const;

        bool EnsureMetropolisPipelines(std::string& error) const;

        bool RenderMetropolis(const Scene& scene, const FrameConstants& constants,
                              const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                              RenderResult& result) const;

        RenderResult RenderNative(const Scene& scene, const std::shared_ptr<const Scene>& owner,
                                  const Camera& camera, const RenderSettings& settings,
                                  const Detail::CancellationProbe& cancellation) const
        {
            CurrentMedium = {PackMedium(settings.Medium), {camera.Motion, HasSceneMotion(scene)}};
            RenderResult result;
            if (!ValidateInput(scene, camera, settings, result.Error))
                return result;
            if (!Detail::ValidateMaterialTransport(scene, BackendType::ComputeShader,
                    settings.Integrator, result.Error))
                return result;
            const std::chrono::steady_clock::time_point buildBegin = std::chrono::steady_clock::now();
            if (!EnsureRenderPipelines(settings.Integrator, result.Error))
                return result;
            if (cancellation())
                return Detail::MakeCancelledResult();
            if (!EnsureScene(scene, owner, {settings.Acceleration, settings.BvhPolicy}, cancellation,
                             result.Error,
                             settings.Radiometry == RadiometryMode::Spectral ? &settings.Medium : nullptr))
            {
                if (cancellation())
                    return Detail::MakeCancelledResult();
                return result;
            }
            const std::chrono::steady_clock::time_point buildEnd = std::chrono::steady_clock::now();
            if (cancellation())
                return Detail::MakeCancelledResult();
            const std::uint32_t pixelCount = settings.Width * settings.Height;
            if (!EnsureFrameBuffers(pixelCount, result.Error))
                return result;

            FrameConstants constants;
            constants.InstanceNodeCount = InstanceNodeCount;
            constants.CameraPosition = ToVec3(camera.Position);
            constants.Width = settings.Width;
            constants.FullWidth = FullImageWidth(settings);
            constants.FullHeight = FullImageHeight(settings);
            constants.TileX = settings.TileX;
            constants.TileY = settings.TileY;
            constants.Integrator = static_cast<uint32_t>(settings.Integrator);
            constants.Acceleration = static_cast<uint32_t>(settings.Acceleration);
            constexpr uint32_t SpectralTransportBit = 1u << 5;
            constants.TransportFlags =
                PackTransportFlags(settings.Transport) |
                (settings.Radiometry == RadiometryMode::Spectral ? SpectralTransportBit : 0);
            constants.RouletteStartDepth = settings.Transport.RouletteStartDepth;
            constants.SamplingSequence = static_cast<uint32_t>(settings.Sampling);
            constants.SamplingSeed = settings.SamplingSeed;
            constants.CameraInterior = Interior.Resolve(scene, camera, constants.CameraParents);
            constants.AdaptiveEnabled = settings.Adaptive.Enabled ? 1u : 0u;
            constants.AdaptivePilotSamples = settings.Adaptive.PilotSamples;
            constants.AdaptiveMinimumSamples = settings.Adaptive.MinimumSamples;
            constants.AdaptiveRelativeError = settings.Adaptive.RelativeError;
            constants.AdaptiveAbsoluteError = settings.Adaptive.AbsoluteError;
            constants.Height = settings.Height;
            constants.TotalSamples = settings.SamplesPerPixel;
            constants.MaxReflectionBounces = settings.MaxReflectionBounces;
            const Vec3 forward = NormalizeVector(
                Subtract(ToVec3(camera.Target), ToVec3(camera.Position)));
            const Vec3 right = NormalizeVector(Cross(forward, ToVec3(camera.Up)));
            constants.CameraForward = forward;
            constants.LensRadius = camera.Lens.Radius;
            constants.FocusDistance = camera.Lens.FocusDistance;
            constants.CameraRight = right;
            constants.CameraUp = NormalizeVector(Cross(right, forward));
            constants.HalfHeight = std::tan(camera.VerticalFieldOfViewDegrees * Pi / 360.0f);
            constants.HalfWidth = constants.HalfHeight
                * static_cast<float>(FullImageWidth(settings)) / FullImageHeight(settings)
                * camera.PixelAspectRatio;
            constants.MaterialCount = MaterialCount;
            constants.LightCount = LightCount;
            constants.BackgroundTop = ToVec3(scene.BackgroundTop);
            constants.AmbientIntensity = scene.AmbientIntensity;
            constants.BackgroundBottom = ToVec3(scene.BackgroundBottom);
            constants.NodeCount = NodeCount;
            constants.PrimitiveRefCount = PrimitiveRefCount;
            constants.TriangleCount = TriangleCount;
            constants.SphereCount = SphereCount;
            constants.ShadowStrength = settings.ShadowsEnabled
                ? std::clamp(settings.ShadowStrength, 0.0f, 1.0f)
                : 0.0f;
            constants.GammaCorrection = settings.GammaCorrection ? 1u : 0u;
            constants.TextureCount = TextureCount;
            constants.TextureTexelCount = TextureTexelCount;

            if (!ClearFrame(constants, pixelCount, cancellation, result.Error))
            {
                if (cancellation())
                    return Detail::MakeCancelledResult();
                return result;
            }
            const std::chrono::steady_clock::time_point renderBegin = std::chrono::steady_clock::now();
            constexpr std::uint32_t PilotPhase = 1;
            const bool variancePilot = settings.Adaptive.Enabled && !settings.ProductionBudgets;
            const std::uint32_t phaseCount = variancePilot ? 2u : 1u;
            std::vector<std::uint32_t> sampleTargets(pixelCount, settings.SamplesPerPixel);
            std::uint32_t productionLimit = settings.SamplesPerPixel;
            if (settings.ProductionBudgets)
            {
                sampleTargets = settings.ProductionBudgets->Counts;
                productionLimit = *std::max_element(sampleTargets.begin(), sampleTargets.end());
                const size_t bytes = sampleTargets.size() * sizeof(uint32_t);
                GpuBuffer upload;
                if (!CreateBuffer(upload, bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ,
                                  D3D12_RESOURCE_FLAG_NONE, result.Error))
                    return result;
                void* mapped = nullptr;
                const D3D12_RANGE noRead{0, 0};
                if (!Check(upload.Resource->Map(0, &noRead, &mapped), "Map(production budgets)", result.Error))
                    return result;
                std::memcpy(mapped, sampleTargets.data(), bytes);
                upload.Resource->Unmap(0, nullptr);
                if (!BeginCommands(result.Error))
                    return result;
                Transition(SampleTargets, D3D12_RESOURCE_STATE_COPY_DEST);
                CommandList->CopyBufferRegion(SampleTargets.Resource.Get(), 0, upload.Resource.Get(), 0, bytes);
                Transition(SampleTargets, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                if (!ExecuteCommands(result.Error))
                    return result;
            }
            const bool bidirectional = settings.Integrator == Algorithm::BidirectionalPathTracing;
            const bool metropolis = settings.Integrator == Algorithm::MetropolisLightTransport;
            const bool photon = settings.Integrator == Algorithm::PhotonMapping;
            const bool progressive = settings.Integrator == Algorithm::ProgressivePhotonMapping;
            const bool vcm = settings.Integrator == Algorithm::VertexConnectionMerging;
            const bool pointGi = settings.Integrator == Algorithm::PointBasedGlobalIllumination;
            if (pointGi && !RenderPointGi(scene, constants, settings, cancellation, result))
            {
                if (cancellation())
                    result.Status = RenderStatus::Cancelled;
                return result;
            }
            if (vcm && !RenderVcm(scene, constants, settings, cancellation, result))
            {
                if (cancellation())
                    result.Status = RenderStatus::Cancelled;
                return result;
            }
            if (progressive && !RenderProgressivePhotons(scene, constants, settings, cancellation, result))
            {
                if (cancellation())
                    result.Status = RenderStatus::Cancelled;
                return result;
            }
            if (photon && !RenderPhotons(scene, constants, settings, cancellation, result))
            {
                if (cancellation())
                    result.Status = RenderStatus::Cancelled;
                return result;
            }
            if (bidirectional && !RenderBidirectional(scene, constants, settings, cancellation, result))
            {
                if (cancellation())
                    result.Status = RenderStatus::Cancelled;
                return result;
            }
            if (metropolis && !RenderMetropolis(scene, constants, settings, cancellation, result))
            {
                if (cancellation())
                    result.Status = RenderStatus::Cancelled;
                return result;
            }
            for (std::uint32_t phase = 0; !bidirectional && !metropolis && !photon && !progressive && !vcm && !pointGi && phase < phaseCount; ++phase)
            {
                const bool pilot = variancePilot && phase == 0;
                constants.AdaptivePhase = pilot ? PilotPhase : uint32_t(settings.SampleStream);
                const std::uint32_t sampleLimit = pilot ? settings.Adaptive.PilotSamples : productionLimit;
                const bool whitted = settings.Integrator == Algorithm::RayTracing;
                const std::uint32_t chunkBudget = whitted ? 65536u : PixelChunkSize;
                const std::uint32_t activeChunk = std::min(chunkBudget, std::max(1u, pixelCount));
                const std::uint32_t maxSamplesPerBatch = whitted
                    ? 1u
                    : std::clamp(PrimarySamplesPerLaunch / activeChunk, 1u, 16u);
                for (std::uint32_t sample = 0; sample < sampleLimit;)
                {
                    const std::uint32_t sampleStep = std::min(maxSamplesPerBatch, sampleLimit - sample);
                    for (std::uint32_t begin = 0; begin < pixelCount; begin += chunkBudget)
                    {
                        if (cancellation())
                        {
                            result.Status = RenderStatus::Cancelled;
                            result.Statistics.BuildMilliseconds =
                                std::chrono::duration<double, std::milli>(
                                    buildEnd - buildBegin).count();
                            result.Statistics.RenderMilliseconds =
                                std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - renderBegin).count();
                            return result;
                        }
                        constants.PixelBegin = begin;
                        constants.PixelCount = std::min(chunkBudget, pixelCount - begin);
                        constants.SampleBegin = sample;
                        constants.SampleCount = sampleStep;
                        constants.GroupCount =
                            (constants.PixelCount + ThreadsPerGroup - 1) / ThreadsPerGroup;
                        GroupStatistics statistics;
                        if (!DispatchTrace(constants, statistics, result.Error))
                        {
                            return result;
                        }
                        result.Statistics.PrimaryRays += statistics.PrimaryRays.Value();
                        if (pilot)
                        {
                            result.Statistics.PilotRays += statistics.PrimaryRays.Value();
                        }
                        result.Statistics.ShadowRays += statistics.ShadowRays.Value();
                        result.Statistics.ReflectionRays += statistics.ReflectionRays.Value();
                        result.Statistics.PrimitiveTests += statistics.PrimitiveTests.Value();
                    }
                    sample += sampleStep;
                }
                if (pilot)
                {
                    if (!ReadSampleTargets(pixelCount, sampleTargets, result.Error))
                        return result;
                    for (const std::uint32_t target : sampleTargets)
                    {
                        if (target < settings.Adaptive.MinimumSamples || target > settings.SamplesPerPixel)
                            return Detail::MakeFailedResult("Compute adaptive target is outside the requested sample limits.");
                    }
                    productionLimit = *std::max_element(sampleTargets.begin(), sampleTargets.end());
                }
            }

            std::vector<std::uint32_t> packedOutput;
            std::vector<std::uint32_t> completedSamples;
            result.Film = LinearFilm(settings.Width, settings.Height);
            if (!ResolveAndReadback(
                    constants, pixelCount, cancellation,
                    packedOutput, completedSamples, result.Film.Pixels, result.Error))
            {
                if (cancellation())
                    result.Status = RenderStatus::Cancelled;
                return result;
            }
            const std::chrono::steady_clock::time_point renderEnd = std::chrono::steady_clock::now();
            result.Output = Image(settings.Width, settings.Height);
            std::memcpy(
                result.Output.GetPixelsRGBA8().data(), packedOutput.data(),
                static_cast<std::size_t>(pixelCount) * sizeof(std::uint32_t));
            for (size_t pixel = 0; pixel < completedSamples.size(); ++pixel)
            {
                if (completedSamples[pixel] != sampleTargets[pixel])
                    return Detail::MakeFailedResult("Compute film did not reach its per-pixel sample targets.");
                ++result.Statistics.CompletedPixels;
            }
            result.Statistics.BuildMilliseconds =
                std::chrono::duration<double, std::milli>(buildEnd - buildBegin).count();
            result.Statistics.RenderMilliseconds =
                std::chrono::duration<double, std::milli>(renderEnd - renderBegin).count();
            result.Status = cancellation() ? RenderStatus::Cancelled : RenderStatus::Completed;
            return result;
        }

        DynamicModule D3D12Module;
        DynamicModule DxgiModule;
        D3D12CreateDeviceFunction CreateDevice = nullptr;
        CreateDxgiFactory2Function CreateFactory = nullptr;
        ComPtr<IDXGIAdapter1> Adapter;
        ComPtr<IDXGIAdapter3> Adapter3;
        ComPtr<ID3D12Device> Device;
        ComPtr<ID3D12CommandQueue> Queue;
        ComPtr<ID3D12CommandAllocator> Allocator;
        ComPtr<ID3D12GraphicsCommandList> CommandList;
        ComPtr<ID3D12Fence> Fence;
        EventHandle FenceEvent;
        ComPtr<ID3D12DescriptorHeap> DescriptorHeap;
        ComPtr<ID3D12DescriptorHeap> ErrorClearHeap;
        ComPtr<ID3D12RootSignature> RootSignature;
        mutable ComPtr<ID3D12RootSignature> BidirectionalRoot;
        mutable ComPtr<ID3D12RootSignature> MetropolisRoot;
        mutable ComPtr<ID3D12RootSignature> PhotonRoot;
        mutable ComPtr<ID3D12PipelineState> PhotonClear, PhotonEmit, PhotonIndex, PhotonCamera;
        mutable ComPtr<ID3D12RootSignature> ProgressivePhotonRoot;
        mutable ComPtr<ID3D12RootSignature> VcmRoot;
        mutable ComPtr<ID3D12RootSignature> PointGiRoot;
        mutable ComPtr<ID3D12PipelineState> PointGiInitialize, PointGiBake, PointGiCamera;
        mutable std::array<ComPtr<ID3D12PipelineState>, size_t(ComputeVcm::Stage::Count)> VcmPipelines;
        mutable ComPtr<ID3D12PipelineState> ProgressivePhotonClear, ProgressivePhotonInitialize,
            ProgressivePhotonCamera, ProgressivePhotonEmit, ProgressivePhotonIndex, ProgressivePhotonGather,
            ProgressivePhotonUpdate;
        mutable ComPtr<ID3D12PipelineState> MetropolisBootstrap, MetropolisDistribution, MetropolisInitialize,
                                           MetropolisMutate, MetropolisClear, MetropolisCommit;
        mutable ComPtr<ID3D12PipelineState> BidirectionalPairs, BidirectionalClear, BidirectionalCommit;
        mutable ComPtr<ID3D12PipelineState> ClearPixelsPipeline;
        mutable ComPtr<ID3D12PipelineState> ClearStatisticsPipeline;
        mutable ComPtr<ID3D12PipelineState> WhittedPipeline;
        mutable ComPtr<ID3D12PipelineState> PathTracingPipeline;
        mutable ComPtr<ID3D12PipelineState> DistributedRayPipeline;
        mutable ComPtr<ID3D12PipelineState> ResolvePixelsPipeline;
        mutable ComPtr<ID3D12RootSignature> SpatialDenoiseRoot;
        mutable ComPtr<ID3D12RootSignature> AdaptiveDenoiseRoot;
        mutable ComPtr<ID3D12PipelineState> AdaptiveDenoisePipeline;
        mutable ComPtr<ID3D12RootSignature> GeometryGuidesRoot;
        mutable ComPtr<ID3D12RootSignature> TemporalRoot;
        mutable ComPtr<ID3D12RootSignature> DicingRoot;
        mutable ComPtr<ID3D12PipelineState> DicingPipeline;
        mutable ComPtr<ID3D12PipelineState> TemporalPipeline;
        mutable ComPtr<ID3D12PipelineState> GeometryGuideGenerate, GeometryGuideResolve;
        mutable ComPtr<ID3D12PipelineState> SpatialDenoisePipeline;
        mutable ComPtr<ID3D12PipelineState> QueryRaysPipeline;
        std::uint32_t DescriptorSize = 0;
        std::string AdapterName;

        mutable std::uint64_t FenceValue = 0;
        mutable std::uint64_t CommandEpoch = 1;
        mutable GpuBuffer Instances;
        mutable GpuBuffer InstanceNodes;
        mutable GpuBuffer InstanceError;
        mutable GpuBuffer InstanceErrorReadback;
        mutable uint32_t InstanceCount = 0, InstanceNodeCount = 0;
        mutable GpuBuffer Nodes;
        mutable GpuBuffer PrimitiveRefs;
        mutable GpuBuffer Triangles;
        mutable GpuBuffer Spheres;
        mutable GpuBuffer Materials;
        mutable GpuBuffer Lights;
        mutable GpuBuffer TextureDescriptors;
        mutable GpuBuffer TextureTexels;
        mutable GpuBuffer SpectralPalette;
        mutable GpuBuffer SpectralReferences;
        mutable uint32_t SpectralSceneSourceCount = 0;
        mutable MediumOptions SpectralMedium;
        mutable ComPtr<ID3D12RootSignature> SpectralRoot;
        mutable ComPtr<ID3D12PipelineState> SpectralResponsePipeline, SpectralPalettePipeline;
        mutable GpuBuffer Accumulation;
        mutable GpuBuffer SampleCounts;
        mutable GpuBuffer SampleTargets;
        mutable GpuBuffer Output;
        mutable GpuBuffer Statistics;
        mutable GpuBuffer OutputReadback;
        mutable GpuBuffer FilmReadback;
        mutable GpuBuffer SamplesReadback;
        mutable GpuBuffer TargetsReadback;
        mutable GpuBuffer StatisticsReadback;
        mutable std::vector<GpuBuffer> FrameConstantPages;
        mutable uint64_t FrameConstantCursor = 0;
        mutable PathFrameData CurrentMedium;
        mutable std::uint32_t NodeCount = 0;
        mutable std::uint32_t PrimitiveRefCount = 0;
        mutable std::uint32_t TriangleCount = 0;
        mutable std::uint32_t SphereCount = 0;
        mutable std::uint32_t MaterialCount = 0;
        mutable std::uint32_t LightCount = 0;
        mutable std::uint32_t TextureCount = 0;
        mutable std::uint32_t TextureTexelCount = 0;
        mutable std::uint32_t FramePixelCapacity = 0;
        mutable std::weak_ptr<const Scene> CachedOwner;
        mutable CameraInteriorCache Interior;
        mutable AccelerationOptions CachedAcceleration = AccelerationType::Bvh;
#endif
        mutable bool Available = false;
        mutable std::string AvailabilityError;
        mutable Detail::PersistentRenderQueue ComputeQueue;
    };


#if defined(_WIN32)
#include "Dispatch/ComputeLightPaths.inl"
#include "Dispatch/ComputeDensityEstimation.inl"
#include "Dispatch/ComputeReconstruction.inl"
#endif
    ComputeShaderRayTracingRHI::ComputeShaderRayTracingRHI()
        : m_Impl(std::make_unique<Impl>())
    {
    }

    ComputeShaderRayTracingRHI::~ComputeShaderRayTracingRHI() = default;

    BackendInfo ComputeShaderRayTracingRHI::GetBackendInfo() const
    {
        BackendInfo info;
        info.Type = BackendType::ComputeShader;
        info.Name = "ComputeShader";
        info.IsNative = m_Impl->Available;
        info.IsHardwareAccelerated = m_Impl->Available;
        info.IsAvailable = m_Impl->Available;
        info.Description = m_Impl->Available
#if defined(_WIN32)
            ? std::string("Native D3D12 compute shader backend on ") + m_Impl->AdapterName
#else
            ? "Native D3D12 compute shader backend"
#endif
            : std::string("Unavailable: ") + m_Impl->AvailabilityError;
        return info;
    }

    MicropolygonResult ComputeShaderRayTracingRHI::PrepareMicropolygons(
        const Scene& scene, const Camera& camera, const RenderSettings& settings,
        const CancellationToken& cancellation) const
    {
        MicropolygonResult result;
        const Arvo::RayTracing::RenderResult task = m_Impl->ComputeQueue
                              .Submit([&](const CancellationToken& queued) {
                                  const Arvo::RayTracing::Detail::CancellationProbe stopped = Detail::CombineCancellation(queued, cancellation);
                                  if (stopped())
                                      return Detail::MakeCancelledResult();
                                  if (!m_Impl->Available)
                                      return Detail::MakeFailedResult("Compute is unavailable: " +
                                                                      m_Impl->AvailabilityError);
#if defined(_WIN32)
                                  result = Detail::PrepareMicropolygons(
                                      scene, camera, settings, stopped,
                                      [&](const ::Arvo::RayTracing::MicropolygonData::Controls& controls,
                                          const std::vector<::Arvo::RayTracing::MicropolygonData::Patch>& patches,
                                          const std::vector<::Arvo::RayTracing::MicropolygonData::Range>& ranges,
                                          std::vector<uint32_t>& words, std::string& error)
                                      {
                                          return m_Impl->MicropolygonPassNative(controls, patches, ranges,
                                                                                words, stopped, error);
                                      });
                                  RenderResult completion;
                                  completion.Status = result.Status;
                                  completion.Error = result.Error;
                                  return completion;
#else
                                  return Detail::MakeFailedResult("Micropolygons require native Compute");
#endif
                              })
                              .GetResult();
        result.Status = task.Status;
        result.Error = task.Error;
        return result;
    }

    TemporalResult ComputeShaderRayTracingRHI::ReconstructTemporal(
        const TemporalFrame& frame, const TemporalHistory* history, const TemporalOptions& options,
        const CancellationToken& cancellation) const
    {
        TemporalResult result;
        const Arvo::RayTracing::RenderResult task = m_Impl->ComputeQueue
                              .Submit([&](const CancellationToken& queued) {
                                  const Arvo::RayTracing::Detail::CancellationProbe stopped = Detail::CombineCancellation(queued, cancellation);
                                  if (stopped())
                                      return Detail::MakeCancelledResult();
                                  if (!m_Impl->Available)
                                      return Detail::MakeFailedResult("Compute is unavailable: " +
                                                                      m_Impl->AvailabilityError);
#if defined(_WIN32)
                                  result = Detail::ReconstructTemporal(
                                      BackendType::ComputeShader, frame, history, options, stopped,
                                      [&](const ::Arvo::RayTracing::TemporalData::Controls& controls,
                                          const std::vector<::Arvo::RayTracing::TemporalPixel>& current,
                                          const std::vector<::Arvo::RayTracing::GeometryGuide>& guides,
                                          const std::vector<::Arvo::RayTracing::TemporalPixel>& previous,
                                          const std::vector<::Arvo::RayTracing::GeometryGuide>& oldGuides,
                                          std::vector<::Arvo::RayTracing::TemporalPixel>& output,
                                          ::Arvo::RayTracing::Image& display, std::string& error)
                                      {
                                          return m_Impl->ReconstructTemporalNative(
                                              controls, current, guides, previous, oldGuides, stopped, output,
                                              display, error);
                                      });
                                  RenderResult completion;
                                  completion.Status = result.Status;
                                  completion.Error = result.Error;
                                  return completion;
#else
                                  return Detail::MakeFailedResult(
                                      "Temporal reconstruction requires native D3D12 compute");
#endif
                              })
                              .GetResult();
        result.Status = task.Status;
        result.Error = task.Error;
        if (result.Status != RenderStatus::Completed)
        {
            result.History = {};
            result.Display = {};
            result.AcceptedHistoryPixels = 0;
        }
        return result;
    }

    GeometryGuideResult ComputeShaderRayTracingRHI::CaptureGeometryGuides(
        const Scene& scene, const Camera& camera, const RenderSettings& settings,
        const CancellationToken& cancellation) const
    {
        GeometryGuideResult result;
        if (settings.Micropolygons.Enabled)
        {
            Arvo::RayTracing::MicropolygonResult diced = PrepareMicropolygons(scene, camera, settings, cancellation);
            if (diced.Status != RenderStatus::Completed)
                return {diced.Status, {}, diced.Error};
            Arvo::RayTracing::RenderSettings prepared = settings;
            prepared.Micropolygons.Enabled = false;
            prepared.DicingPlan.reset();
            return CaptureGeometryGuides(*diced.Geometry, camera, prepared, cancellation);
        }
        const Arvo::RayTracing::RenderResult task =
            m_Impl->ComputeQueue
                .Submit([&](const CancellationToken& queued) {
                    const Arvo::RayTracing::Detail::CancellationProbe stopped = Detail::CombineCancellation(queued, cancellation);
                    if (stopped())
                        return Detail::MakeCancelledResult();
                    if (!m_Impl->Available)
                        return Detail::MakeFailedResult("D3D12 compute is unavailable: " +
                                                        m_Impl->AvailabilityError);
#if defined(_WIN32)
                    result = m_Impl->CaptureGuidesNative(scene, camera, settings, stopped);
                    RenderResult completion;
                    completion.Status = result.Status;
                    completion.Error = result.Error;
                    return completion;
#else
                    return Detail::MakeFailedResult("Geometry guides require native D3D12 compute");
#endif
                })
                .GetResult();
        result.Status = task.Status;
        result.Error = task.Error;
        if (result.Status != RenderStatus::Completed)
            result.Image = {};
        return result;
    }

    RenderResult ComputeShaderRayTracingRHI::Render(
        const Scene& scene,
        const Camera& camera,
        const RenderSettings& settings,
        const CancellationToken& cancellation) const
    {
        return m_Impl->Submit(&scene, nullptr, camera, settings, cancellation).GetResult();
    }

    RayQueryResult ComputeShaderRayTracingRHI::QueryRays(
        const Scene& scene, const std::vector<Ray>& rays, AccelerationOptions acceleration,
        const CancellationToken& cancellation) const
    {
        return m_Impl->Query(scene, rays, acceleration, cancellation);
    }

    RenderJob ComputeShaderRayTracingRHI::RenderAsync(
        Scene scene,
        Camera camera,
        RenderSettings settings) const
    {
        return RenderAsync(std::make_shared<Scene>(std::move(scene)), camera, settings);
    }

    RenderJob ComputeShaderRayTracingRHI::RenderAsync(
        std::shared_ptr<const Scene> scene,
        Camera camera,
        RenderSettings settings) const
    {
        const Scene* pointer = scene.get();
        return m_Impl->Submit(pointer, std::move(scene), camera, settings);
    }

    void ComputeShaderRayTracingRHI::WaitIdle() const
    {
        m_Impl->ComputeQueue.WaitIdle();
    }
}
}
