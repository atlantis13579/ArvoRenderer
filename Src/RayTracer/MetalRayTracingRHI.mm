#include "Renderer/SubsurfaceValidation.h"
#include "MetalRayTracingRHI.h"
#include "Renderer/Reconstruction.h"
#include "Renderer/AdaptiveReconstruction.h"
#include "Renderer/ParticipatingMedia.h"
#include "Renderer/SpectralSceneData.h"
#include "Renderer/GeometryGuides.h"
#include "Renderer/TemporalReconstruction.h"
#include "Renderer/MicropolygonPreparation.h"
#include <type_traits>

#if defined(__APPLE__)

#include "Backends/Metal/Limits.h"
#include "Backends/Metal/ScenePacking.h"
#include "Backends/Metal/BidirectionalLayout.h"
#include "Backends/Metal/MetropolisLayout.h"
#include "Backends/Metal/PhotonLayout.h"
#include "Backends/Metal/ProgressivePhotonLayout.h"
#include "Backends/Metal/PointGiGeometry.h"
#include "Backends/Metal/VertexConnectionMergingFrame.h"
#include "Maths/ColorSpace.h"
#include "Renderer/EmitterData.h"
#include "MetalShaderSources.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace Arvo
{
namespace RayTracing
{
namespace
{

using namespace MetalScene;
static_assert(MetalBdpt::MaximumReflections == MetalLimits::MaximumReflectionBounces,
              "Metal BDPT path storage must cover the validated depth range.");
constexpr NSUInteger InstanceRecordBinding = 13u, InstanceNodeBinding = 14u, InstanceErrorBinding = 15u;

constexpr std::uint32_t ThreadsPerGroup = 256u;
constexpr std::uint32_t PixelChunkSize = 262144u;
constexpr std::uint32_t PrimarySamplesPerLaunch = 1048576u;
constexpr float Pi = 3.14159265358979323846f;

struct QueryRay
{
    Vec4 OriginMinimum;
    Vec4 DirectionMaximum;
};
static_assert(sizeof(QueryRay) == 32u && sizeof(RayQueryHit) == 64u
    && offsetof(RayQueryHit, Flags) == 44u && offsetof(RayQueryHit, GeometricNormal) == 48u,
    "Metal query buffer ABI mismatch.");

struct alignas(16) FrameConstants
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
    std::uint32_t SamplingSeed = 0, CameraInterior = InvalidRayPrimitiveIndex;
    InteriorParents CameraParents{};
};

struct Counter64Parts
{
    std::uint32_t Low = 0;
    std::uint32_t High = 0;

    [[nodiscard]] std::uint64_t Value() const noexcept
    {
        return static_cast<std::uint64_t>(Low)
            | (static_cast<std::uint64_t>(High) << 32u);
    }

    void Add(std::uint64_t amount) noexcept
    {
        const std::uint64_t total = Value() + amount;
        Low = static_cast<std::uint32_t>(total);
        High = static_cast<std::uint32_t>(total >> 32u);
    }
};

struct GroupStatistics
{
    Counter64Parts PrimaryRays;
    Counter64Parts ShadowRays;
    Counter64Parts ReflectionRays;
    Counter64Parts PrimitiveTests;
};

static_assert(sizeof(Vec3) == 12u, "Metal packed float3 host ABI mismatch.");
static_assert(sizeof(Vec4) == 16u, "Metal float4 host ABI mismatch.");
static_assert(sizeof(PackedAccelerationNode) == 48u, "Metal acceleration node ABI mismatch.");
static_assert(offsetof(PackedAccelerationNode, SplitPosition) == 32u
    && offsetof(PackedAccelerationNode, AboveChild) == 40u, "Metal kd-tree field ABI mismatch.");
static_assert(offsetof(PackedAccelerationNode, SecondPlane) == 44u, "Metal BIH field ABI mismatch.");
static_assert(offsetof(PackedAccelerationNode, FirstOrEscape) == 12u, "Metal BVH field ABI mismatch.");
static_assert(offsetof(PackedAccelerationNode, PrimitiveCount) == 28u, "Metal BVH field ABI mismatch.");
static_assert(sizeof(PackedPrimitiveRef) == 4u, "Metal primitive reference ABI mismatch.");
static_assert(sizeof(PackedTriangle) == 192u, "Metal triangle ABI mismatch.");
static_assert(offsetof(PackedTriangle, TexCoord01) == 144u, "Metal triangle field ABI mismatch.");
static_assert(offsetof(PackedTriangle, TexCoord2) == 160u, "Metal triangle field ABI mismatch.");
static_assert(offsetof(PackedTriangle, MaterialIndex) == 176u, "Metal triangle field ABI mismatch.");
static_assert(sizeof(PackedSphere) == 32u, "Metal sphere ABI mismatch.");
static_assert(sizeof(PackedMaterial) == 128u, "Metal material ABI mismatch.");
static_assert(
    offsetof(PackedMaterial, AmbientShininess) == 16u
        && offsetof(PackedMaterial, Specular) == 32u
        && offsetof(PackedMaterial, Emission) == 48u
        && offsetof(PackedMaterial, DiffuseTextureIndex) == 64u,
    "Metal material field ABI mismatch.");
static_assert(
    sizeof(Detail::PackedRayTextureDescriptor) == 16u,
    "Metal texture descriptor ABI mismatch.");
static_assert(sizeof(PackedLight) == 64u, "Metal light ABI mismatch.");
static_assert(offsetof(PackedLight, Position) == 0u, "Metal light position ABI mismatch.");
static_assert(offsetof(PackedLight, Type) == 12u, "Metal light type ABI mismatch.");
static_assert(offsetof(PackedLight, Direction) == 16u, "Metal light direction ABI mismatch.");
static_assert(offsetof(PackedLight, Intensity) == 28u, "Metal light intensity ABI mismatch.");
static_assert(offsetof(PackedLight, Color) == 32u, "Metal light color ABI mismatch.");
static_assert(offsetof(PackedLight, CastShadows) == 44u, "Metal light shadow ABI mismatch.");
static_assert(offsetof(PackedLight, Width) == 48u, "Metal light width ABI mismatch.");
static_assert(offsetof(PackedLight, Height) == 52u, "Metal light height ABI mismatch.");
static_assert(offsetof(PackedLight, Padding0) == 56u, "Metal light padding ABI mismatch.");
static_assert(offsetof(PackedLight, Padding1) == 60u, "Metal light padding ABI mismatch.");
static_assert(sizeof(FrameConstants) == 368u, "Metal frame constant ABI mismatch.");
static_assert(offsetof(FrameConstants, Width) == 12u, "Metal camera constant ABI mismatch.");
static_assert(offsetof(FrameConstants, BackgroundBottom) == 96u, "Metal environment constant ABI mismatch.");
static_assert(offsetof(FrameConstants, ShadowStrength) == 124u, "Metal shadow constant ABI mismatch.");
static_assert(offsetof(FrameConstants, PixelBegin) == 128u, "Metal dispatch constant ABI mismatch.");
static_assert(offsetof(FrameConstants, TextureCount) == 152u, "Metal texture constant ABI mismatch.");
static_assert(offsetof(FrameConstants, FullWidth) == 160u, "Metal tile constant ABI mismatch.");
static_assert(offsetof(FrameConstants, Integrator) == 176u, "Metal integrator constant ABI mismatch.");
static_assert(offsetof(FrameConstants, AdaptiveEnabled) == 192u, "Metal adaptive constant ABI mismatch.");
static_assert(offsetof(FrameConstants, Acceleration) == 216u, "Metal acceleration constant ABI mismatch.");
static_assert(offsetof(FrameConstants, InstanceNodeCount) == 220u, "Metal instance constant ABI mismatch.");
static_assert(offsetof(FrameConstants, LensRadius) == 224u && offsetof(FrameConstants, FocusDistance) == 228u,
    "Metal lens constant ABI mismatch.");
static_assert(sizeof(GroupStatistics) == 32u, "Metal statistics ABI mismatch.");

[[nodiscard]] Vec3 ToVec3(const Float3& value)
{
    return {value.X, value.Y, value.Z};
}

[[nodiscard]] Vec3 Add(const Vec3& left, const Vec3& right)
{
    return {left.X + right.X, left.Y + right.Y, left.Z + right.Z};
}

[[nodiscard]] Vec3 Subtract(const Vec3& left, const Vec3& right)
{
    return {left.X - right.X, left.Y - right.Y, left.Z - right.Z};
}

[[nodiscard]] Vec3 Multiply(const Vec3& value, float scalar)
{
    return {value.X * scalar, value.Y * scalar, value.Z * scalar};
}

[[nodiscard]] float DotVector(const Vec3& left, const Vec3& right)
{
    return left.X * right.X + left.Y * right.Y + left.Z * right.Z;
}

[[nodiscard]] Vec3 CrossVector(const Vec3& left, const Vec3& right)
{
    return {
        left.Y * right.Z - left.Z * right.Y,
        left.Z * right.X - left.X * right.Z,
        left.X * right.Y - left.Y * right.X};
}

[[nodiscard]] Vec3 NormalizeVector(const Vec3& value)
{
    const float lengthSquared = DotVector(value, value);
    if (lengthSquared <= 1.0e-20f)
    {
        return {};
    }
    return Multiply(value, 1.0f / std::sqrt(lengthSquared));
}

[[nodiscard]] bool IsFinite(const Float3& value)
{
    return std::isfinite(value.X) && std::isfinite(value.Y) && std::isfinite(value.Z);
}

[[nodiscard]] bool IsNonNegative(const Float3& value)
{
    return value.X >= 0.0f && value.Y >= 0.0f && value.Z >= 0.0f;
}

[[nodiscard]] bool IsFinite(const Float2& value)
{
    return std::isfinite(value.X) && std::isfinite(value.Y);
}

[[nodiscard]] bool IsFinite(const Vec3& value)
{
    return std::isfinite(value.X) && std::isfinite(value.Y) && std::isfinite(value.Z);
}

[[nodiscard]] bool ValidateInput(
    const Scene& scene,
    const Camera& camera,
    const RenderSettings& settings,
    std::string& error, bool validateMotionSchedule = true)
{
    if (!MetalInstances::Validate(scene, error))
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
    if (!ValidateIntegrator(BackendType::Metal, settings.Integrator, error))
        return false;
    if (settings.Width == 0u || settings.Height == 0u
        || settings.Width > 16384u || settings.Height > 16384u)
    {
        error = "Metal image dimensions must be in the range [1, 16384].";
        return false;
    }
    if (settings.SamplesPerPixel == 0u || settings.SamplesPerPixel > 4096u
        || settings.MaxReflectionBounces > MetalLimits::MaximumReflectionBounces)
    {
        error = "Metal sample or reflection settings exceed their safety limits.";
        return false;
    }
    if (!std::isfinite(settings.ShadowStrength)
        || settings.ShadowStrength < 0.0f || settings.ShadowStrength > 1.0f)
    {
        error = "Metal shadow strength must be finite and in the range [0, 1].";
        return false;
    }
    if (!IsFinite(camera.Position) || !IsFinite(camera.Target) || !IsFinite(camera.Up)
        || !std::isfinite(camera.VerticalFieldOfViewDegrees)
        || camera.VerticalFieldOfViewDegrees <= 1.0f
        || camera.VerticalFieldOfViewDegrees >= 179.0f)
    {
        error = "Metal camera values are invalid.";
        return false;
    }
    const Vec3 cameraDirection = Subtract(ToVec3(camera.Target), ToVec3(camera.Position));
    const Vec3 cameraUp = ToVec3(camera.Up);
    const Vec3 frameCross = CrossVector(
        NormalizeVector(cameraDirection),
        NormalizeVector(cameraUp));
    const float directionLengthSquared = DotVector(cameraDirection, cameraDirection);
    const float upLengthSquared = DotVector(cameraUp, cameraUp);
    const float frameAreaSquared = DotVector(frameCross, frameCross);
    if (!std::isfinite(directionLengthSquared) || !std::isfinite(upLengthSquared)
        || !std::isfinite(frameAreaSquared)
        || directionLengthSquared < 1.0e-10f
        || upLengthSquared < 1.0e-10f
        || frameAreaSquared < 1.0e-10f)
    {
        error = "Metal camera vectors do not form a valid frame.";
        return false;
    }
    if ((!scene.Triangles.empty() || !scene.Spheres.empty()) && scene.Materials.empty())
    {
        error = "Metal geometry requires at least one material.";
        return false;
    }
    if (scene.Triangles.size() >= SphereBit || scene.Spheres.size() >= SphereBit
        || scene.Triangles.size() + scene.Spheres.size() >= SphereBit
        || scene.Materials.size() > std::numeric_limits<std::uint32_t>::max()
        || scene.Textures.size() > std::numeric_limits<std::uint32_t>::max())
    {
        error = "Metal scene counts exceed the 31-bit primitive layout.";
        return false;
    }
    std::uint64_t textureTexelCount = 0u;
    for (const RayTexture& texture : scene.Textures)
    {
        if (!texture.IsValid())
        {
            continue;
        }
        textureTexelCount +=
            static_cast<std::uint64_t>(texture.Width) * texture.Height;
        if (textureTexelCount > std::numeric_limits<std::uint32_t>::max())
        {
            error = "Metal texture atlas exceeds its 32-bit texel layout.";
            return false;
        }
    }
    const std::size_t maximumLightCount =
        std::numeric_limits<std::uint32_t>::max();
    if (scene.DirectionalLights.size() > maximumLightCount
        || scene.PointLights.size() > maximumLightCount
        || scene.RectAreaLights.size() > maximumLightCount
        || scene.PointLights.size()
            > maximumLightCount - scene.DirectionalLights.size()
        || scene.RectAreaLights.size()
            > maximumLightCount
                - scene.DirectionalLights.size()
                - scene.PointLights.size())
    {
        error = "Metal light counts exceed the 32-bit light layout.";
        return false;
    }
    if (!IsFinite(scene.BackgroundTop) || !IsFinite(scene.BackgroundBottom)
        || !std::isfinite(scene.AmbientIntensity) || scene.AmbientIntensity < 0.0f)
    {
        error = "Metal background and ambient values are invalid.";
        return false;
    }
    for (const Material& material : scene.Materials)
    {
        if (!IsFinite(material.Albedo) || !IsFinite(material.AmbientColor)
            || !IsFinite(material.SpecularColor) || !IsFinite(material.Emission)
            || !std::isfinite(material.Shininess)
            || !std::isfinite(material.Reflectivity)
            || !IsNonNegative(material.AmbientColor)
            || !IsNonNegative(material.SpecularColor)
            || material.Shininess < 0.0f)
        {
            error = "Metal material values must be finite; ambient, specular, and shininess must be non-negative.";
            return false;
        }
    }
    if (!ValidateGeometry(scene, scene.Materials.size(), error))
        return false;
    for (const std::shared_ptr<const SceneGeometry>& geometry : scene.Geometries)
        if (!ValidateGeometry(*geometry, scene.Materials.size(), error))
            return false;
    for (const DirectionalLight& light : scene.DirectionalLights)
    {
        const Vec3 direction = ToVec3(light.DirectionToLight);
        const float directionLengthSquared = DotVector(direction, direction);
        if (!IsFinite(light.DirectionToLight) || !IsFinite(light.Color)
            || !std::isfinite(light.Intensity) || light.Intensity < 0.0f
            || !std::isfinite(directionLengthSquared)
            || directionLengthSquared < 1.0e-12f)
        {
            error = "Metal directional light data is invalid.";
            return false;
        }
    }
    for (const PointLight& light : scene.PointLights)
    {
        if (!IsFinite(light.Position) || !IsFinite(light.Color)
            || !std::isfinite(light.Intensity) || light.Intensity < 0.0f)
        {
            error =
                "Metal point light values must be finite with non-negative intensity.";
            return false;
        }
    }
    for (const RectAreaLight& light : scene.RectAreaLights)
    {
        const Vec3 direction = ToVec3(light.Direction);
        const float directionLengthSquared = DotVector(direction, direction);
        if (!IsFinite(light.Position) || !IsFinite(light.Direction)
            || !IsFinite(light.Color) || !IsFinite(light.Size)
            || !std::isfinite(light.Intensity) || light.Intensity < 0.0f
            || !std::isfinite(directionLengthSquared)
            || directionLengthSquared < 1.0e-12f
            || light.Size.X <= 0.0f || light.Size.Y <= 0.0f)
        {
            error =
                "Metal rect area light values must be finite with a non-zero "
                "direction, positive size, and non-negative intensity.";
            return false;
        }
        const Vec3 normalizedDirection = NormalizeVector(direction);
        const Vec3 helper = std::fabs(normalizedDirection.Y) < 0.999f
            ? Vec3{0.0f, 1.0f, 0.0f}
            : Vec3{1.0f, 0.0f, 0.0f};
        const Vec3 tangent =
            NormalizeVector(CrossVector(helper, normalizedDirection));
        const Vec3 bitangent =
            NormalizeVector(CrossVector(normalizedDirection, tangent));
        const Vec3 halfTangent = Multiply(tangent, light.Size.X * 0.5f);
        const Vec3 halfBitangent = Multiply(bitangent, light.Size.Y * 0.5f);
        const Vec3 position = ToVec3(light.Position);
        if (!IsFinite(Add(Add(position, halfTangent), halfBitangent))
            || !IsFinite(Subtract(Add(position, halfTangent), halfBitangent))
            || !IsFinite(Add(Subtract(position, halfTangent), halfBitangent))
            || !IsFinite(Subtract(Subtract(position, halfTangent), halfBitangent)))
        {
            error = "Metal rect area light bounds must remain finite.";
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::string ErrorDescription(NSError* error, const char* fallback)
{
    if (error != nil)
    {
        const char* description = [[error localizedDescription] UTF8String];
        if (description != nullptr)
        {
            return description;
        }
    }
    return fallback;
}

void ReleaseObject(id object)
{
    if (object != nil)
    {
        [object release];
    }
}

struct CommandCompletionState
{
    std::mutex Mutex;
    std::condition_variable Condition;
    bool Completed = false;
};

} // namespace

struct MetalRayTracingRHI::Impl
{
    struct AvailabilitySnapshot
    {
        bool Available = false;
        bool Terminal = false;
        std::string Error;
        std::string DeviceName;
    };

    struct Buffer
    {
        Buffer() = default;

        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;

        Buffer(Buffer&& other) noexcept
            : Handle(other.Handle)
            , LogicalSize(other.LogicalSize)
        {
            other.Handle = nil;
            other.LogicalSize = 0u;
        }

        Buffer& operator=(Buffer&& other) noexcept
        {
            if (this != &other)
            {
                Reset();
                Handle = other.Handle;
                LogicalSize = other.LogicalSize;
                other.Handle = nil;
                other.LogicalSize = 0u;
            }
            return *this;
        }

        ~Buffer()
        {
            Reset();
        }

        void Reset()
        {
            ReleaseObject(Handle);
            Handle = nil;
            LogicalSize = 0u;
        }

        id<MTLBuffer> Handle = nil;
        std::size_t LogicalSize = 0u;
    };

    Impl()
    {
        Initialize();
    }

    ~Impl()
    {
        MetalQueue.WaitIdle();
        Shutdown();
    }

    [[nodiscard]] AvailabilitySnapshot GetAvailability() const
    {
        std::lock_guard<std::mutex> lock(AvailabilityMutex);
        return {Available, Terminal, AvailabilityError, DeviceName};
    }

    void SetUnavailable(std::string error)
    {
        std::lock_guard<std::mutex> lock(AvailabilityMutex);
        Available = false;
        if (!Terminal)
        {
            AvailabilityError = std::move(error);
        }
    }

    void SetAvailable(std::string deviceName)
    {
        std::lock_guard<std::mutex> lock(AvailabilityMutex);
        Available = true;
        Terminal = false;
        AvailabilityError.clear();
        DeviceName = std::move(deviceName);
    }

    void MarkTerminal(std::string error) const
    {
        std::lock_guard<std::mutex> lock(AvailabilityMutex);
        Available = false;
        Terminal = true;
        AvailabilityError = std::move(error);
    }

    RenderJob Submit(
        const Scene* scene,
        std::shared_ptr<const Scene> owner,
        Camera camera,
        RenderSettings settings,
        CancellationToken external = CancellationToken()) const
    {
        return MetalQueue.Submit(
            [this,
             scene,
             owner = std::move(owner),
             camera,
             settings,
             external](const CancellationToken& queued) mutable
            {
                if (scene == nullptr)
                {
                    return Detail::MakeFailedResult(
                        "The Metal ray tracing submission has no scene.");
                }
                const Detail::CancellationProbe cancellation =
                    Detail::CombineCancellation(queued, external);
                if (cancellation())
                {
                    return Detail::MakeCancelledResult();
                }
                const AvailabilitySnapshot availability = GetAvailability();
                if (!availability.Available)
                {
                    return Detail::MakeFailedResult(
                        std::string("Metal compute ray tracing is unavailable: ")
                        + availability.Error);
                }
                @autoreleasepool
                {
                    if (settings.Micropolygons.Enabled)
                    {
                        MicropolygonResult diced = Detail::PrepareMicropolygons(
                            *scene, camera, settings, cancellation,
                            [&](const MicropolygonData::Controls& controls,
                                const std::vector<MicropolygonData::Patch>& patches,
                                const std::vector<MicropolygonData::Range>& ranges,
                                std::vector<uint32_t>& words, std::string& error) {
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
                        *scene, camera, settings, cancellation, [&](const RenderSettings &expanded)
                        { return RenderNative(*scene, owner, camera, expanded, cancellation); },
                        [&](const RenderSettings &raster, const LinearFilm &film, ReconstructedImage &image,
                            std::string &error)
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
                        [&](const std::vector<AdaptiveReconstructionData::Pixel>& input,
                            AdaptiveReconstructionData::Controls controls,
                            std::vector<uint32_t>& counts, std::string& error)
                        { return AllocateDenoisedNative(input, controls, cancellation, counts, error); });
                }
            });
    }

    bool Initialize()
    {
        @autoreleasepool
        {
            Device = MTLCreateSystemDefaultDevice();
            if (Device == nil)
            {
                SetUnavailable("No Metal device is available.");
                return false;
            }
            CommandQueue = [Device newCommandQueue];
            if (CommandQueue == nil)
            {
                SetUnavailable(
                    "The Metal device could not create a command queue.");
                return false;
            }

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
            if (@available(macOS 14.0, *))
            {
                NativeTraversal = Device.supportsRaytracing && [Device supportsFamily:MTLGPUFamilyApple9]
                    && Device.argumentBuffersSupport == MTLArgumentBuffersTier2;
            }
#endif
            if (!CreateTransportPipelines())
            {
                if (!NativeTraversal)
                {
                    return false;
                }
                ReleaseTransportPipelines();
                NativeTraversal = false;
                if (!CreateTransportPipelines())
                {
                    return false;
                }
            }
            if (!CreatePipeline(Detail::MetalFilmSource, @"ArvoResolvePixels", ResolvePipeline))
            {
                return false;
            }

            const char* name = [[Device name] UTF8String];
            SetAvailable(name != nullptr ? name : "Unknown Metal Device");
            return true;
        }
    }

    bool CreateTransportPipelines()
    {
        return CreatePipeline(Detail::MetalWhittedSource, @"ArvoTracePixels", WhittedPipeline)
            && CreatePipeline(Detail::MetalWhittedSource, @"ArvoQueryRays", QueryPipeline)
            && CreatePipeline(Detail::MetalPathTracingSource, @"ArvoTracePixels", PathTracingPipeline)
            && CreatePipeline(Detail::MetalDistributedRaySource, @"ArvoTracePixels", DistributedRayPipeline);
    }

    void ReleaseTransportPipelines()
    {
        ReleaseObject(WhittedPipeline);
        ReleaseObject(QueryPipeline);
        ReleaseObject(PathTracingPipeline);
        ReleaseObject(DistributedRayPipeline);
        WhittedPipeline = QueryPipeline = PathTracingPipeline = DistributedRayPipeline = nil;
    }

    bool CreatePipeline(const char* source, NSString* entryPoint, id<MTLComputePipelineState>& pipeline)
    {
        NSError* error = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.fastMathEnabled = NO;
        ConfigureTraversal(options);
        id<MTLLibrary> library = [Device
            newLibraryWithSource:[NSString stringWithUTF8String:source]
            options:options error:&error];
        ReleaseObject(options);
        if (library == nil)
        {
            SetUnavailable(ErrorDescription(error, "Metal integrator compilation failed."));
            return false;
        }
        id<MTLFunction> function = [library newFunctionWithName:entryPoint];
        if (function != nil)
            pipeline = [Device newComputePipelineStateWithFunction:function error:&error];
        ReleaseObject(function);
        ReleaseObject(library);
        if (pipeline == nil)
        {
            SetUnavailable(ErrorDescription(error, "Metal integrator pipeline creation failed."));
            return false;
        }
        if (pipeline.maxTotalThreadsPerThreadgroup < ThreadsPerGroup)
        {
            SetUnavailable("The Metal device does not support the required compute group size.");
            return false;
        }
        return true;
    }

    void Shutdown()
    {
        SetUnavailable("The Metal compute backend has been shut down.");
        CachedOwner.reset();
        ReleaseFrameBuffers();
        SpectralFallback.Reset();
        ReleaseSceneBuffers();
        ReleaseTransportPipelines();
        ReleaseObject(ResolvePipeline);
        ReleaseObject(SpectralResponsePipeline);
        ReleaseObject(SpectralPalettePipeline);
        SpectralResponsePipeline = SpectralPalettePipeline = nil;
        ReleaseObject(SpatialDenoisePipeline);
        SpatialDenoisePipeline = nil;
        ReleaseObject(AdaptiveDenoisePipeline);
        AdaptiveDenoisePipeline = nil;
        ReleaseObject(TemporalDenoisePipeline);
        ReleaseObject(DicingPipeline);
        TemporalDenoisePipeline = nil;
        DicingPipeline = nil;
        for (id<MTLComputePipelineState>& pipeline : GeometryGuidePipelines)
        {
            ReleaseObject(pipeline);
            pipeline = nil;
        }
        for (id<MTLComputePipelineState>& pipeline : VcmPipelines)
        {
            ReleaseObject(pipeline);
            pipeline = nil;
        }
        ReleaseObject(BidirectionalPairs);
        ReleaseObject(BidirectionalClear);
        ReleaseObject(BidirectionalCommit);
        for (id<MTLComputePipelineState>& pipeline : MetropolisPipelines)
        {
            ReleaseObject(pipeline);
            pipeline = nil;
        }
        for (id<MTLComputePipelineState>& pipeline : PhotonPipelines)
        {
            ReleaseObject(pipeline);
            pipeline = nil;
        }
        for (id<MTLComputePipelineState>& pipeline : ProgressivePipelines)
        {
            ReleaseObject(pipeline);
            pipeline = nil;
        }
        for (id<MTLComputePipelineState>& pipeline : PointGiPipelines)
        {
            ReleaseObject(pipeline);
            pipeline = nil;
        }
        ReleaseObject(CommandQueue);
        ReleaseObject(Device);
        WhittedPipeline = nil;
        QueryPipeline = nil;
        PathTracingPipeline = nil;
        DistributedRayPipeline = nil;
        ResolvePipeline = nil;
        BidirectionalPairs = BidirectionalClear = BidirectionalCommit = nil;
        CommandQueue = nil;
        Device = nil;
    }

    [[nodiscard]] bool CommandSucceeded(
        id<MTLCommandBuffer> commandBuffer,
        const char* operation,
        std::string& error) const
    {
        if (commandBuffer == nil)
        {
            error = std::string(operation) + " did not create a command buffer.";
            return false;
        }
        if (commandBuffer.status == MTLCommandBufferStatusCompleted)
        {
            return true;
        }
        error = std::string(operation) + " failed: "
            + ErrorDescription(
                commandBuffer.error,
                "the Metal command buffer did not complete.");
        return false;
    }

    [[nodiscard]] bool CommitAndWait(
        id<MTLCommandBuffer> commandBuffer,
        const char* operation,
        const Detail::CancellationProbe& cancellation,
        std::string& error) const
    {
        if (commandBuffer == nil)
        {
            error = std::string(operation) + " did not create a command buffer.";
            return false;
        }
        const std::shared_ptr<CommandCompletionState> completion =
            std::make_shared<CommandCompletionState>();
        [commandBuffer
            addCompletedHandler:^(id<MTLCommandBuffer>)
            {
                {
                    std::lock_guard<std::mutex> lock(completion->Mutex);
                    completion->Completed = true;
                }
                completion->Condition.notify_all();
            }];
        [commandBuffer commit];

        constexpr std::chrono::seconds CommandTimeout(30);
        constexpr std::chrono::milliseconds CancellationPollInterval(10);
        bool cancellationObserved = false;
        const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + CommandTimeout;
        std::unique_lock<std::mutex> lock(completion->Mutex);
        while (!completion->Completed)
        {
            completion->Condition.wait_for(
                lock,
                CancellationPollInterval,
                [&completion]() { return completion->Completed; });
            if (cancellation && cancellation())
            {
                cancellationObserved = true;
            }
            if (!completion->Completed
                && std::chrono::steady_clock::now() >= deadline)
            {
                lock.unlock();
                error = std::string("Terminal Metal device-lost state: ")
                    + operation
                    + " timed out after 30 seconds; the backend was disabled "
                      "to protect resources retained by the in-flight command buffer.";
                MarkTerminal(error);
                return false;
            }
        }
        lock.unlock();
        if (!CommandSucceeded(commandBuffer, operation, error))
        {
            MarkTerminal(
                std::string("Terminal Metal device-lost state: ") + error);
            return false;
        }
        if (cancellationObserved)
        {
            error = std::string(operation)
                + " completed after cancellation was requested.";
            return false;
        }
        return true;
    }

    [[nodiscard]] bool CreateBuffer(
        Buffer& output,
        std::size_t logicalSize,
        const void* data,
        const char* label,
        std::string& error) const
    {
        const std::size_t allocationSize = std::max<std::size_t>(logicalSize, 16u);
        if (allocationSize > std::numeric_limits<NSUInteger>::max())
        {
            error = std::string(label) + " exceeds Metal's addressable buffer size.";
            return false;
        }
        id<MTLBuffer> buffer = [Device
            newBufferWithLength:static_cast<NSUInteger>(allocationSize)
            options:MTLResourceStorageModeShared];
        if (buffer == nil)
        {
            error = std::string("Metal could not allocate ") + label + ".";
            return false;
        }
        buffer.label = [NSString stringWithUTF8String:label];
        if (data != nullptr && logicalSize != 0u)
        {
            void* destination = buffer.contents;
            if (destination == nullptr)
            {
                ReleaseObject(buffer);
                error = std::string("Metal could not map ") + label + ".";
                return false;
            }
            std::memcpy(destination, data, logicalSize);
        }
        output.Reset();
        output.Handle = buffer;
        output.LogicalSize = logicalSize;
        return true;
    }

    template <typename Element>
    [[nodiscard]] bool CreateVectorBuffer(
        Buffer& output,
        const std::vector<Element>& source,
        const char* label,
        std::string& error) const
    {
        if (source.size() > std::numeric_limits<std::size_t>::max() / sizeof(Element))
        {
            error = std::string(label) + " size overflows host memory.";
            return false;
        }
        return CreateBuffer(
            output,
            source.size() * sizeof(Element),
            source.empty() ? nullptr : source.data(),
            label,
            error);
    }

#include "Dispatch/MetalAcceleration.inl"

    void ReleaseSceneBuffers() const
    {
        ReleaseNativeStructures();
        InstanceRecords.Reset();
        InstanceNodes.Reset();
        InstanceError.Reset();
        InstanceNodeCount = 0u;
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
        NodeCount = 0u;
        PrimitiveRefCount = 0u;
        TriangleCount = 0u;
        SphereCount = 0u;
        MaterialCount = 0u;
        LightCount = 0u;
        TextureCount = 0u;
        TextureTexelCount = 0u;
        CachedOwner.reset();
    }

    void ReleaseFrameBuffers() const
    {
        Accumulation.Reset();
        SampleCounts.Reset();
        SampleTargets.Reset();
        Output.Reset();
        GroupStats.Reset();
        FramePixelCapacity = 0u;
    }

    [[nodiscard]] bool OwnerMatches(
        const std::shared_ptr<const Scene>& owner) const
    {
        if (!owner)
        {
            return false;
        }
        const std::shared_ptr<const Scene> cached = CachedOwner.lock();
        return cached && cached.get() == owner.get();
    }

    bool EnsureSpectralPipelines(std::string& error) const
    {
        if (SpectralResponsePipeline && SpectralPalettePipeline)
            return true;
        @autoreleasepool
        {
            NSError* detail = nil;
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            options.fastMathEnabled = NO;
            id<MTLLibrary> library = [Device
                newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalSpectralPrepareSource]
                             options:options
                               error:&detail];
            ReleaseObject(options);
            if (!library)
            {
                error = ErrorDescription(detail, "Metal spectral preparation compilation failed.");
                return false;
            }
            id<MTLComputePipelineState> response = nil, palette = nil;
            const std::function<bool(NSString*, id<MTLComputePipelineState>&)> create = [&](NSString* name, id<MTLComputePipelineState>& pipeline) {
                id<MTLFunction> function = [library newFunctionWithName:name];
                if (function)
                    pipeline = [Device newComputePipelineStateWithFunction:function error:&detail];
                ReleaseObject(function);
                constexpr NSUInteger FitThreads = 64;
                if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < FitThreads)
                {
                    error = ErrorDescription(
                        detail, "Metal spectral preparation cannot create its threadgroup pipeline.");
                    return false;
                }
                return true;
            };
            const bool ready =
                create(@"SpectralPrepareResponse", response) && create(@"SpectralPreparePalette", palette);
            ReleaseObject(library);
            if (!ready)
            {
                ReleaseObject(response);
                ReleaseObject(palette);
                return false;
            }
            ReleaseObject(SpectralResponsePipeline);
            ReleaseObject(SpectralPalettePipeline);
            SpectralResponsePipeline = response;
            SpectralPalettePipeline = palette;
            return true;
        }
    }

    bool PrepareSpectralCoefficients(const SpectralSceneData::Request* sources, uint32_t count,
                                     const Detail::CancellationProbe& cancellation, Buffer& output,
                                     std::string& error) const
    {
        namespace S = SpectralSceneData;
        constexpr uint32_t ResponseCount = 256, FitThreads = 64, BatchSize = 8192, FitConverged = 0;
        if (!count || !EnsureSpectralPipelines(error))
        {
            if (!count)
                error = "Metal spectral preparation needs a nonempty palette.";
            return false;
        }
        const size_t inputBytes = size_t(count) * sizeof(S::Request);
        const size_t outputBytes = size_t(count) * sizeof(S::GpuSpectrum);
        if (std::max(inputBytes, outputBytes) > Device.maxBufferLength)
        {
            error = "Metal spectral palette exceeds the device buffer limit.";
            return false;
        }
        Buffer input, response, coefficients;
        if (!CreateBuffer(input, inputBytes, sources, "Arvo Metal spectral source colors", error) ||
            !CreateBuffer(response, ResponseCount * sizeof(Vec4), nullptr, "Arvo Metal spectral quadrature",
                          error) ||
            !CreateBuffer(coefficients, outputBytes, nullptr, "Arvo Metal spectral coefficients", error))
            return false;
        if (cancellation())
        {
            error = "Metal spectral preparation cancelled.";
            return false;
        }
        @autoreleasepool
        {
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!command || !encoder)
            {
                error = "Metal spectral quadrature encoder is unavailable.";
                return false;
            }
            [encoder setComputePipelineState:SpectralResponsePipeline];
            [encoder setBuffer:response.Handle offset:0 atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((ResponseCount + FitThreads - 1) / FitThreads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(FitThreads, 1, 1)];
            [encoder endEncoding];
            if (!CommitAndWait(command, "Metal spectral quadrature", cancellation, error))
                return false;
        }
        for (uint32_t first = 0; first < count;)
        {
            if (cancellation())
            {
                error = "Metal spectral fitting cancelled.";
                return false;
            }
            const uint32_t batch = std::min(BatchSize, count - first);
            @autoreleasepool
            {
                id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                if (!command || !encoder)
                {
                    error = "Metal spectral fit encoder is unavailable.";
                    return false;
                }
                [encoder setComputePipelineState:SpectralPalettePipeline];
                [encoder setBuffer:input.Handle offset:size_t(first) * sizeof(S::Request) atIndex:0];
                [encoder setBuffer:response.Handle offset:0 atIndex:1];
                [encoder setBuffer:coefficients.Handle
                            offset:size_t(first) * sizeof(S::GpuSpectrum)
                           atIndex:2];
                [encoder setBytes:&batch length:sizeof(batch) atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake((batch + FitThreads - 1) / FitThreads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(FitThreads, 1, 1)];
                [encoder endEncoding];
                if (!CommitAndWait(command, "Metal spectral palette fitting", cancellation, error))
                    return false;
            }
            const S::GpuSpectrum* data = static_cast<const S::GpuSpectrum*>(coefficients.Handle.contents);
            if (!data)
            {
                error = "Metal spectral status is not CPU-visible.";
                return false;
            }
            for (uint32_t index = first; index < first + batch; ++index)
            {
                const S::GpuSpectrum& fit = data[index];
                if (fit.Status != FitConverged || !std::isfinite(fit.Quadratic) ||
                    !std::isfinite(fit.Linear) || !std::isfinite(fit.Offset) || !std::isfinite(fit.Scale) ||
                    !std::isfinite(fit.Constant) || !std::isfinite(fit.Error) || fit.Scale < 0 ||
                    fit.Constant < 0 || fit.Error < 0)
                {
                    error = "Metal spectral fit failed at entry " + std::to_string(index);
                    return false;
                }
            }
            first += batch;
        }
        if (cancellation())
        {
            error = "Metal spectral coefficient publication cancelled.";
            return false;
        }
        output = std::move(coefficients);
        return true;
    }

    bool UpdateSpectralMedium(const MediumOptions& medium, const Detail::CancellationProbe& cancellation,
                              std::string& error) const
    {
        if (SpectralMedium == medium)
            return true;
        namespace S = SpectralSceneData;
        const S::Request sources[]{{medium.Enabled ? medium.Absorption : Float3(), S::Role::Nonnegative},
                                   {medium.Enabled ? medium.Scattering : Float3(), S::Role::Nonnegative}};
        Buffer candidate;
        if (!PrepareSpectralCoefficients(sources, uint32_t(std::size(sources)), cancellation, candidate,
                                         error))
            return false;
        if (cancellation())
        {
            error = "Metal spectral medium publication cancelled.";
            return false;
        }
        S::GpuSpectrum* destination = static_cast<S::GpuSpectrum*>(SpectralPalette.Handle.contents);
        const void* source = candidate.Handle.contents;
        if (!destination || !source)
        {
            error = "Metal spectral medium buffers are not CPU-visible.";
            return false;
        }
        // The queue is serialized and the fit command has completed. Shared
        // storage needs no managed-memory synchronization for this small update.
        std::memcpy(destination + SpectralSceneSourceCount, source, candidate.LogicalSize);
        SpectralMedium = medium;
        return true;
    }

    [[nodiscard]] bool EnsureScene(const Scene& scene, const std::shared_ptr<const Scene>& owner,
                                   AccelerationOptions acceleration,
                                   const Detail::CancellationProbe& cancellation, std::string& error,
                                   const MediumOptions* spectralMedium = nullptr) const
    {
        if (OwnerMatches(owner) && CachedAcceleration == acceleration &&
            (!spectralMedium || SpectralPalette.Handle != nil))
        {
            return !spectralMedium || UpdateSpectralMedium(*spectralMedium, cancellation, error);
        }
        PackedScene packed;
        if (!MetalScene::Pack(scene, acceleration, cancellation, packed, error))
        {
            return false;
        }
        SpectralSceneData::GpuScene spectral;
        Buffer spectralPalette, spectralReferences;
        if (spectralMedium)
        {
            if (MetalSpectralHost::BuildGpuInputs(scene, *spectralMedium, cancellation, spectral, error) !=
                RenderStatus::Completed)
                return false;
            for (PackedTriangle& triangle : packed.Triangles)
            {
                const Vec4& a = triangle.Color0;
                const Vec4& b = triangle.Color1;
                const Vec4& c = triangle.Color2;
                const auto link =
                    spectral.TriangleReferences.find({a.X, a.Y, a.Z, b.X, b.Y, b.Z, c.X, c.Y, c.Z});
                if (link == spectral.TriangleReferences.end())
                {
                    error = "Metal packed vertex colors do not match the spectral scene.";
                    return false;
                }
                triangle.Padding0 = link->second;
            }
            if (!PrepareSpectralCoefficients(spectral.Sources.data(), uint32_t(spectral.Sources.size()),
                                             cancellation, spectralPalette, error) ||
                !CreateVectorBuffer(spectralReferences, spectral.References, "Arvo Metal spectral references",
                                    error))
                return false;
        }
        if (cancellation())
        {
            error = "Metal scene construction was cancelled.";
            return false;
        }

        Buffer nodes;
        Buffer primitiveRefs;
        Buffer triangles;
        Buffer spheres;
        Buffer materials;
        Buffer lights;
        Buffer textureDescriptors;
        Buffer textureTexels;
        Buffer instanceRecords, instanceNodes, instanceError;
        if (!CreateVectorBuffer(nodes, packed.Nodes, "Arvo Metal BVH nodes", error)
            || !CreateVectorBuffer(
                primitiveRefs,
                packed.PrimitiveRefs,
                "Arvo Metal primitive references",
                error)
            || !CreateVectorBuffer(
                triangles,
                packed.Triangles,
                "Arvo Metal triangles",
                error)
            || !CreateVectorBuffer(
                spheres,
                packed.Spheres,
                "Arvo Metal spheres",
                error)
            || !CreateVectorBuffer(
                materials,
                packed.Materials,
                "Arvo Metal materials",
                error)
            || !CreateVectorBuffer(
                lights,
                packed.Lights,
                "Arvo Metal lights",
                error)
            || !CreateVectorBuffer(
                textureDescriptors,
                packed.TextureAtlas.Descriptors,
                "Arvo Metal texture descriptors",
                error)
            || !CreateVectorBuffer(
                textureTexels,
                packed.TextureAtlas.Texels,
                "Arvo Metal texture texels",
                error)
            || !CreateVectorBuffer(instanceRecords, packed.Instances, "Arvo Metal instance records", error)
            || !CreateVectorBuffer(instanceNodes, packed.InstanceNodes, "Arvo Metal instance TLAS", error)
            || !CreateBuffer(instanceError, sizeof(uint32_t), nullptr, "Arvo Metal traversal error", error))
        {
            return false;
        }
        if (cancellation())
        {
            error = "Metal scene upload was cancelled.";
            return false;
        }

        ReleaseSceneBuffers();
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *))
        {
            if (NativeTraversal && acceleration == AccelerationOptions{} &&
                (!packed.Triangles.empty() || !packed.Spheres.empty()))
            {
                if (scene.Instances.empty())
                {
                    packed.Objects.push_back(&scene);
                }
                if (!BuildNativeStructures(packed.Objects, cancellation))
                {
                    ReleaseNativeStructures();
                    if (cancellation() || GetAvailability().Terminal)
                    {
                        error = "Metal acceleration construction cancelled or device unavailable.";
                        return false;
                    }
                }
            }
        }
#endif
        InstanceRecords = std::move(instanceRecords);
        InstanceNodes = std::move(instanceNodes);
        InstanceError = std::move(instanceError);
        InstanceNodeCount = uint32_t(packed.InstanceNodes.size());
        Nodes = std::move(nodes);
        PrimitiveRefs = std::move(primitiveRefs);
        Triangles = std::move(triangles);
        Spheres = std::move(spheres);
        Materials = std::move(materials);
        Lights = std::move(lights);
        TextureDescriptors = std::move(textureDescriptors);
        TextureTexels = std::move(textureTexels);
        NodeCount = static_cast<std::uint32_t>(packed.Nodes.size());
        PrimitiveRefCount =
            static_cast<std::uint32_t>(packed.PrimitiveRefs.size());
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
        SpectralPalette = std::move(spectralPalette);
        SpectralReferences = std::move(spectralReferences);
        SpectralSceneSourceCount = spectral.SceneSourceCount;
        if (spectralMedium)
            SpectralMedium = *spectralMedium;
        return true;
    }

    [[nodiscard]] bool EnsureFrameBuffers(
        std::uint32_t pixelCount,
        std::string& error) const
    {
        if (!SpectralFallback.Handle)
        {
            const SpectralSceneData::GpuSpectrum zero{};
            if (!CreateBuffer(SpectralFallback, sizeof(zero), &zero, "Arvo Metal RGB spectral fallback",
                              error))
                return false;
        }
        if (FramePixelCapacity >= pixelCount)
        {
            return true;
        }
        if (pixelCount > std::numeric_limits<std::size_t>::max() / sizeof(Vec4))
        {
            error = "Metal frame buffer dimensions overflow host memory.";
            return false;
        }

        Buffer accumulation;
        Buffer sampleCounts;
        Buffer sampleTargets;
        Buffer output;
        Buffer groupStats;
        const std::size_t groupCapacity =
            (PixelChunkSize + ThreadsPerGroup - 1u) / ThreadsPerGroup;
        if (!CreateBuffer(
                accumulation,
                static_cast<std::size_t>(pixelCount) * sizeof(Vec4),
                nullptr,
                "Arvo Metal accumulation",
                error)
            || !CreateBuffer(
                sampleCounts,
                static_cast<std::size_t>(pixelCount) * sizeof(std::uint32_t),
                nullptr,
                "Arvo Metal sample counts",
                error)
            || !CreateBuffer(
                sampleTargets,
                static_cast<std::size_t>(pixelCount) * sizeof(std::uint32_t),
                nullptr,
                "Arvo Metal sample targets",
                error)
            || !CreateBuffer(
                output,
                static_cast<std::size_t>(pixelCount) * sizeof(std::uint32_t),
                nullptr,
                "Arvo Metal output",
                error)
            || !CreateBuffer(
                groupStats,
                groupCapacity * sizeof(GroupStatistics),
                nullptr,
                "Arvo Metal group statistics",
                error))
        {
            return false;
        }
        ReleaseFrameBuffers();
        Accumulation = std::move(accumulation);
        SampleCounts = std::move(sampleCounts);
        SampleTargets = std::move(sampleTargets);
        Output = std::move(output);
        GroupStats = std::move(groupStats);
        FramePixelCapacity = pixelCount;
        return true;
    }

    [[nodiscard]] bool ClearFrame(
        std::uint32_t pixelCount,
        const Detail::CancellationProbe& cancellation,
        std::string& error) const
    {
        void* accumulation = Accumulation.Handle.contents;
        void* sampleCounts = SampleCounts.Handle.contents;
        void* sampleTargets = SampleTargets.Handle.contents;
        if (accumulation == nullptr || sampleCounts == nullptr || sampleTargets == nullptr)
        {
            error = "Metal frame buffers are not CPU-visible.";
            return false;
        }
        constexpr std::size_t ClearChunkSize = 32u * 1024u * 1024u;
        const std::size_t accumulationBytes =
            static_cast<std::size_t>(pixelCount) * sizeof(Vec4);
        const std::size_t sampleBytes =
            static_cast<std::size_t>(pixelCount) * sizeof(std::uint32_t);
        for (std::size_t offset = 0u;
             offset < accumulationBytes;
             offset += ClearChunkSize)
        {
            if (cancellation())
            {
                error = "Metal frame clear was cancelled.";
                return false;
            }
            std::memset(
                static_cast<std::uint8_t*>(accumulation) + offset,
                0,
                std::min(ClearChunkSize, accumulationBytes - offset));
        }
        for (std::size_t offset = 0u; offset < sampleBytes; offset += ClearChunkSize)
        {
            if (cancellation())
            {
                error = "Metal frame clear was cancelled.";
                return false;
            }
            std::memset(
                static_cast<std::uint8_t*>(sampleCounts) + offset,
                0,
                std::min(ClearChunkSize, sampleBytes - offset));
            std::memset(
                static_cast<std::uint8_t*>(sampleTargets) + offset,
                0,
                std::min(ClearChunkSize, sampleBytes - offset));
        }
        return true;
    }

    bool ResetTraversalError(std::string& error) const
    {
        void* value = InstanceError.Handle.contents;
        if (!value)
        {
            error = "Metal traversal error buffer is not CPU-visible.";
            return false;
        }
        std::memset(value, 0, sizeof(uint32_t));
        return true;
    }

    bool CheckTraversalError(std::string& error) const
    {
        uint32_t value = 0;
        std::memcpy(&value, InstanceError.Handle.contents, sizeof(value));
        if (value == 0)
            return true;
        error = "Metal affine ray or normal exceeds native primitive arithmetic range.";
        return false;
    }

    void BindInstanceBuffers(id<MTLComputeCommandEncoder> encoder) const
    {
        BindNativeStructures(encoder);
        [encoder setBuffer:InstanceRecords.Handle offset:0u atIndex:InstanceRecordBinding];
        [encoder setBuffer:InstanceNodes.Handle offset:0u atIndex:InstanceNodeBinding];
        [encoder setBuffer:InstanceError.Handle offset:0u atIndex:InstanceErrorBinding];
    }

    [[nodiscard]] bool DispatchTrace(const FrameConstants& constants, const MediumData& medium,
                                     const MotionData::FrameExposure& cameraExposure, GroupStatistics& totals,
                                     const Detail::CancellationProbe& cancellation, std::string& error) const
    {
        if (!ResetTraversalError(error))
            return false;
        @autoreleasepool
        {
            id<MTLCommandBuffer> commandBuffer = [CommandQueue commandBuffer];
            if (commandBuffer == nil)
            {
                error = "Metal trace dispatch did not create a command buffer.";
                return false;
            }
            id<MTLComputeCommandEncoder> encoder =
                [commandBuffer computeCommandEncoder];
            if (encoder == nil)
            {
                error = "Metal trace dispatch did not create a compute encoder.";
                return false;
            }
            id<MTLComputePipelineState> pipeline = nil;
            switch (static_cast<Algorithm>(constants.Integrator))
            {
            case Algorithm::RayTracing: pipeline = WhittedPipeline; break;
            case Algorithm::PathTracing: pipeline = PathTracingPipeline; break;
            case Algorithm::DistributedRayTracing: pipeline = DistributedRayPipeline; break;
            default:
                [encoder endEncoding];
                error = "No native Metal pipeline for the integrator";
                return false;
            }
            [encoder setComputePipelineState:pipeline];
            if (constants.Integrator == uint32_t(Algorithm::PathTracing))
            {
                constexpr NSUInteger MediumBinding = 16;
                [encoder setBytes:&medium length:sizeof(medium) atIndex:MediumBinding];
                constexpr NSUInteger CameraExposureBinding = 19;
                [encoder setBytes:&cameraExposure
                           length:sizeof(cameraExposure)
                          atIndex:CameraExposureBinding];
                constexpr NSUInteger SpectralPaletteBinding = 17, SpectralReferenceBinding = 18;
                [encoder setBuffer:SpectralPalette.Handle ? SpectralPalette.Handle : SpectralFallback.Handle
                            offset:0
                           atIndex:SpectralPaletteBinding];
                [encoder
                    setBuffer:SpectralReferences.Handle ? SpectralReferences.Handle : SpectralFallback.Handle
                       offset:0
                      atIndex:SpectralReferenceBinding];
            }
            if (constants.Integrator == uint32_t(Algorithm::DistributedRayTracing))
            {
                constexpr NSUInteger CameraExposureBinding = 19;
                [encoder setBytes:&cameraExposure length:sizeof(cameraExposure) atIndex:CameraExposureBinding];
            }
            [encoder setBuffer:Nodes.Handle offset:0u atIndex:0u];
            [encoder setBuffer:PrimitiveRefs.Handle offset:0u atIndex:1u];
            [encoder setBuffer:Triangles.Handle offset:0u atIndex:2u];
            [encoder setBuffer:Spheres.Handle offset:0u atIndex:3u];
            [encoder setBuffer:Materials.Handle offset:0u atIndex:4u];
            [encoder setBuffer:Lights.Handle offset:0u atIndex:5u];
            [encoder
                setBytes:&constants
                length:sizeof(constants)
                atIndex:6u];
            [encoder setBuffer:Accumulation.Handle offset:0u atIndex:7u];
            [encoder setBuffer:SampleCounts.Handle offset:0u atIndex:8u];
            [encoder setBuffer:GroupStats.Handle offset:0u atIndex:9u];
            [encoder setBuffer:TextureDescriptors.Handle offset:0u atIndex:10u];
            [encoder setBuffer:TextureTexels.Handle offset:0u atIndex:11u];
            [encoder setBuffer:SampleTargets.Handle offset:0u atIndex:12u];
            BindInstanceBuffers(encoder);
            [encoder
                dispatchThreadgroups:MTLSizeMake(constants.GroupCount, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(ThreadsPerGroup, 1u, 1u)];
            [encoder endEncoding];
            if (!CommitAndWait(
                    commandBuffer,
                    "Metal trace dispatch",
                    cancellation,
                    error))
            {
                return false;
            }
            if (!CheckTraversalError(error))
                return false;
            if (cancellation())
            {
                error = "Metal trace dispatch was cancelled.";
                return false;
            }
        }

        const GroupStatistics* groups =
            static_cast<const GroupStatistics*>(GroupStats.Handle.contents);
        if (groups == nullptr)
        {
            error = "Metal group statistics are not CPU-visible.";
            return false;
        }
        for (std::uint32_t group = 0u; group < constants.GroupCount; ++group)
        {
            const GroupStatistics& value = groups[group];
            totals.PrimaryRays.Add(value.PrimaryRays.Value());
            totals.ShadowRays.Add(value.ShadowRays.Value());
            totals.ReflectionRays.Add(value.ReflectionRays.Value());
            totals.PrimitiveTests.Add(value.PrimitiveTests.Value());
        }
        return true;
    }

    [[nodiscard]] bool ResolvePixels(
        FrameConstants constants,
        std::uint32_t pixelCount,
        const Detail::CancellationProbe& cancellation,
        std::string& error) const
    {
        for (std::uint32_t begin = 0u; begin < pixelCount; begin += PixelChunkSize)
        {
            if (cancellation())
            {
                error = "Metal resolve was cancelled.";
                return false;
            }
            constants.PixelBegin = begin;
            constants.PixelCount = std::min(PixelChunkSize, pixelCount - begin);
            const std::uint32_t groupCount =
                (constants.PixelCount + ThreadsPerGroup - 1u) / ThreadsPerGroup;
            @autoreleasepool
            {
                id<MTLCommandBuffer> commandBuffer = [CommandQueue commandBuffer];
                if (commandBuffer == nil)
                {
                    error = "Metal resolve did not create a command buffer.";
                    return false;
                }
                id<MTLComputeCommandEncoder> encoder =
                    [commandBuffer computeCommandEncoder];
                if (encoder == nil)
                {
                    error = "Metal resolve did not create a compute encoder.";
                    return false;
                }
                [encoder setComputePipelineState:ResolvePipeline];
                [encoder setBuffer:Accumulation.Handle offset:0u atIndex:0u];
                [encoder setBuffer:SampleCounts.Handle offset:0u atIndex:1u];
                [encoder setBuffer:Output.Handle offset:0u atIndex:2u];
                [encoder
                    setBytes:&constants
                    length:sizeof(constants)
                    atIndex:3u];
                [encoder
                    dispatchThreadgroups:MTLSizeMake(groupCount, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(ThreadsPerGroup, 1u, 1u)];
                [encoder endEncoding];
                if (!CommitAndWait(
                        commandBuffer,
                        "Metal resolve",
                        cancellation,
                        error))
                {
                    return false;
                }
            }
        }
        return true;
    }

    [[nodiscard]] RayQueryResult QueryNative(const Scene& scene, const std::vector<Ray>& rays, AccelerationOptions acceleration,
        const Detail::CancellationProbe& cancellation) const
    {
        RayQueryResult result;
        if (!ValidateAcceleration(acceleration, result.Error)
                || !ValidateRayQueries(rays, result.Error)
            || !ValidateInput(scene, Camera{}, RenderSettings{}, result.Error, false))
            return result;
        if (cancellation())
        {
            result.Status = RenderStatus::Cancelled;
            return result;
        }
        if (rays.empty())
        {
            result.Status = RenderStatus::Completed;
            return result;
        }
        if (!EnsureScene(scene, {}, acceleration, cancellation, result.Error))
        {
            if (cancellation())
                result.Status = RenderStatus::Cancelled;
            return result;
        }
        std::vector<QueryRay> input;
        input.reserve(rays.size());
        for (const Ray& ray : rays)
            input.push_back({{ray.Origin.X, ray.Origin.Y, ray.Origin.Z, ray.MinDistance},
                {ray.Direction.X, ray.Direction.Y, ray.Direction.Z, ray.MaxDistance}});
        Buffer queryInput, queryOutput;
        if (!CreateVectorBuffer(queryInput, input, "Arvo Metal query rays", result.Error)
            || !CreateBuffer(queryOutput, input.size() * sizeof(RayQueryHit), nullptr,
                "Arvo Metal query hits", result.Error))
            return result;
        FrameConstants constants;
        constants.MaterialCount = MaterialCount;
        constants.TextureCount = TextureCount;
        constants.TextureTexelCount = TextureTexelCount;
        constants.Acceleration = static_cast<std::uint32_t>(acceleration.Type);
        constants.NodeCount = NodeCount;
        constants.InstanceNodeCount = InstanceNodeCount;
        constants.PrimitiveRefCount = PrimitiveRefCount;
        constants.TriangleCount = TriangleCount;
        constants.SphereCount = SphereCount;
        for (std::uint32_t begin = 0; begin < input.size(); begin += PixelChunkSize)
        {
            if (cancellation())
            {
                result.Status = RenderStatus::Cancelled;
                return result;
            }
            constants.PixelBegin = begin;
            constants.PixelCount = std::min(PixelChunkSize, static_cast<std::uint32_t>(input.size()) - begin);
            if (!ResetTraversalError(result.Error))
                return result;
            @autoreleasepool
            {
                id<MTLCommandBuffer> commandBuffer = [CommandQueue commandBuffer];
                if (commandBuffer == nil)
                {
                    result.Error = "Metal query did not create a command buffer.";
                    return result;
                }
                id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
                if (encoder == nil)
                {
                    result.Error = "Metal query did not create a compute encoder.";
                    return result;
                }
                [encoder setComputePipelineState:QueryPipeline];
                [encoder setBuffer:Nodes.Handle offset:0u atIndex:0u];
                [encoder setBuffer:PrimitiveRefs.Handle offset:0u atIndex:1u];
                [encoder setBuffer:Triangles.Handle offset:0u atIndex:2u];
                [encoder setBuffer:Spheres.Handle offset:0u atIndex:3u];
                [encoder setBytes:&constants length:sizeof(constants) atIndex:4u];
                [encoder setBuffer:queryInput.Handle offset:0u atIndex:5u];
                [encoder setBuffer:queryOutput.Handle offset:0u atIndex:6u];
                [encoder setBuffer:Materials.Handle offset:0u atIndex:7u];
                [encoder setBuffer:TextureDescriptors.Handle offset:0u atIndex:10u];
                [encoder setBuffer:TextureTexels.Handle offset:0u atIndex:11u];
                BindInstanceBuffers(encoder);
                const std::uint32_t groups = (constants.PixelCount + ThreadsPerGroup - 1u) / ThreadsPerGroup;
                [encoder dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(ThreadsPerGroup, 1u, 1u)];
                [encoder endEncoding];
                if (!CommitAndWait(commandBuffer, "Metal ray queries", cancellation, result.Error))
                {
                    if (cancellation())
                        result.Status = RenderStatus::Cancelled;
                    return result;
                }
                if (!CheckTraversalError(result.Error))
                    return result;
            }
        }
        const void* hits = queryOutput.Handle.contents;
        if (hits == nullptr)
        {
            result.Error = "Metal query hits are not CPU-visible.";
            return result;
        }
        result.Traversal = NativeObjects.Handle ? TraversalBackend::Metal : TraversalBackend::Software;
        result.Hits.resize(rays.size());
        constexpr size_t ReadbackChunkSize = 32u * 1024u * 1024u;
        const size_t bytes = result.Hits.size() * sizeof(RayQueryHit);
        for (size_t offset = 0; offset < bytes; offset += ReadbackChunkSize)
        {
            if (cancellation())
            {
                result.Status = RenderStatus::Cancelled;
                return result;
            }
            std::memcpy(reinterpret_cast<std::uint8_t*>(result.Hits.data()) + offset,
                static_cast<const std::uint8_t*>(hits) + offset, std::min(ReadbackChunkSize, bytes - offset));
        }
        result.Status = cancellation() ? RenderStatus::Cancelled : RenderStatus::Completed;
        return result;
    }

    bool EnsureBidirectionalPipelines(std::string& error) const;

    bool RenderBidirectional(const Scene& scene, FrameConstants constants,
                             const Detail::CancellationProbe& cancellation, RenderResult& result) const;

    bool EnsureMetropolisPipelines(std::string& error) const;

    bool RenderMetropolis(const Scene& scene, FrameConstants constants, const MetropolisOptions& options,
                          const Detail::CancellationProbe& cancellation, RenderResult& result) const;

    bool EnsureProgressivePipelines(std::string& error) const;
    bool RenderProgressivePhotons(const Scene& scene, FrameConstants constants,
                                  const ProgressivePhotonOptions& options,
                                  const Detail::CancellationProbe& cancellation, RenderResult& result) const;

    bool EnsurePhotonPipelines(std::string& error) const;
    bool RenderPhotons(const Scene& scene, FrameConstants constants, const PhotonMappingOptions& options,
                       const Detail::CancellationProbe& cancellation, RenderResult& result) const;

    bool EnsureVcmPipelines(std::string& error) const;

    bool RenderVcm(const Scene& scene, const FrameConstants& camera, const RenderSettings& settings,
                   const Detail::CancellationProbe& cancellation, RenderResult& result) const;

    bool MicropolygonPassNative(MicropolygonData::Controls controls,
                                const std::vector<MicropolygonData::Patch>& patches,
                                const std::vector<MicropolygonData::Range>& ranges,
                                std::vector<uint32_t>& words, const Detail::CancellationProbe& cancelled,
                                std::string& error) const
    {
        namespace M = MicropolygonData;
        constexpr uint32_t Threads = 64;
        if (DicingPipeline == nil)
        {
            if (@available(macOS 11.0, *))
            {
                NSError* detail = nil;
                MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
                options.languageVersion = MTLLanguageVersion2_3;
                options.fastMathEnabled = NO;
                id<MTLLibrary> library = [Device
                    newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalMicropolygonSource]
                                 options:options
                                   error:&detail];
                ReleaseObject(options);
                if (library == nil)
                {
                    error = ErrorDescription(detail, "Metal dicing compilation failed");
                    return false;
                }
                id<MTLFunction> function = [library newFunctionWithName:@"ArvoDiceMicropolygons"];
                id<MTLComputePipelineState> pipeline =
                    function == nil ? nil
                                    : [Device newComputePipelineStateWithFunction:function error:&detail];
                ReleaseObject(function);
                ReleaseObject(library);
                if (pipeline == nil || pipeline.maxTotalThreadsPerThreadgroup < Threads)
                {
                    ReleaseObject(pipeline);
                    error = ErrorDescription(detail, "Metal dicing pipeline is unavailable");
                    return false;
                }
                DicingPipeline = pipeline;
            }
            else
            {
                error = "Metal micropolygons require macOS 11 or later";
                return false;
            }
        }
        const M::Range empty{};
        const void* sources[]{patches.data(), ranges.empty() ? &empty : ranges.data(), nullptr};
        const size_t sizes[]{patches.size() * sizeof(M::Patch),
                             std::max(size_t(1), ranges.size()) * sizeof(M::Range),
                             words.size() * sizeof(uint32_t)};
        constexpr uint32_t BufferCount = 3, Output = 2;
        Buffer buffers[BufferCount];
        for (uint32_t i = 0; i < BufferCount; ++i)
        {
            if (sizes[i] > Device.maxBufferLength)
            {
                error = "Metal micropolygon buffer exceeds device limits";
                return false;
            }
            if (cancelled() || !CreateBuffer(buffers[i], sizes[i], sources[i], "Arvo micropolygons", error))
                return false;
        }
        if (!buffers[Output].Handle.contents)
        {
            error = "Metal dicing output is not CPU-visible";
            return false;
        }
        std::memset(buffers[Output].Handle.contents, 0, sizes[Output]);
        constexpr uint32_t BatchItems = 16384;
        const uint32_t population = controls.Dispatch.Y;
        for (controls.Dispatch.X = 0; controls.Dispatch.X < population; controls.Dispatch.X += BatchItems)
        {
            if (cancelled())
                return false;
            controls.Dispatch.Y = std::min(BatchItems, population - controls.Dispatch.X);
            @autoreleasepool
            {
                id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                if (command == nil || encoder == nil)
                {
                    error = "Metal dicing command allocation failed";
                    return false;
                }
                [encoder setComputePipelineState:DicingPipeline];
                [encoder setBytes:&controls length:sizeof(controls) atIndex:0];
                for (NSUInteger i = 0; i < BufferCount; ++i)
                    [encoder setBuffer:buffers[i].Handle offset:0 atIndex:i + 1];
                [encoder dispatchThreadgroups:MTLSizeMake((controls.Dispatch.Y + Threads - 1) / Threads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(Threads, 1, 1)];
                [encoder endEncoding];
                if (!CommitAndWait(command, "Metal micropolygon generation", cancelled, error))
                    return false;
            }
        }
        std::memcpy(words.data(), buffers[Output].Handle.contents, sizes[Output]);
        return !cancelled();
    }

    bool EnsureTemporalPipeline(std::string& error) const;
    bool ReconstructTemporalNative(TemporalData::Controls controls, const std::vector<TemporalPixel>& current,
                                   const std::vector<GeometryGuide>& guides,
                                   const std::vector<TemporalPixel>& previous,
                                   const std::vector<GeometryGuide>& oldGuides,
                                   const Detail::CancellationProbe& cancelled,
                                   std::vector<TemporalPixel>& result, Image& display,
                                   std::string& error) const;

    bool EnsureGeometryGuidePipelines(std::string& error) const;

    template <class GuideOutput>
    bool GeometryGuideStage(GeometryGuideData::Controls controls,
                            const std::vector<GeometryGuideData::EncodedRay>& rays,
                            const std::vector<RayQueryHit>& hits, const Detail::CancellationProbe& cancelled,
                            std::vector<GuideOutput>& result, std::string& error) const;

    bool EnsureSpatialDenoisePipeline(std::string& error) const;

    bool AllocateDenoisedNative(const std::vector<AdaptiveReconstructionData::Pixel>& input,
        AdaptiveReconstructionData::Controls controls, const Detail::CancellationProbe& cancellation,
        std::vector<uint32_t>& result, std::string& error) const;

    GeometryGuideResult CaptureGuidesNative(const Scene &scene, const Camera &camera,
                                            const RenderSettings &settings,
                                            const Detail::CancellationProbe &stopped, bool spatialAlbedo = false) const;

    bool ReconstructNative(const LinearFilm &film, const RenderSettings &settings,
                           const GeometryGuideImage *guides, const Detail::CancellationProbe &cancellation,
                           ReconstructedImage &result, std::string &error) const;

    bool EnsurePointGiPipelines(std::string& error) const;

    bool RenderPointGi(const Scene& scene, const FrameConstants& constants, const PointGiOptions& options,
                       const Detail::CancellationProbe& cancellation, RenderResult& result) const;

    [[nodiscard]] RenderResult RenderNative(
        const Scene& scene,
        const std::shared_ptr<const Scene>& owner,
        const Camera& camera,
        const RenderSettings& settings,
        const Detail::CancellationProbe& cancellation) const
    {
        RenderResult result;
        if (!ValidateInput(scene, camera, settings, result.Error))
        {
            return result;
        }
        if (!Detail::ValidateMaterialTransport(scene, BackendType::Metal,
                settings.Integrator, result.Error))
            return result;
        const bool bidirectional = settings.Integrator == Algorithm::BidirectionalPathTracing;
        const bool metropolis = settings.Integrator == Algorithm::MetropolisLightTransport;
        const bool photon = settings.Integrator == Algorithm::PhotonMapping;
        const bool progressive = settings.Integrator == Algorithm::ProgressivePhotonMapping;
        const bool vcm = settings.Integrator == Algorithm::VertexConnectionMerging;
        const bool pointGi = settings.Integrator == Algorithm::PointBasedGlobalIllumination;
        if (pointGi && (settings.Adaptive.Enabled || settings.Transport.RussianRoulette ||
            settings.MaxReflectionBounces > MetalPointGi::MaximumReflections ||
            settings.Transport.Mis != MisHeuristic::None || !settings.Transport.NextEventEstimation ||
            !settings.ShadowsEnabled || settings.ShadowStrength != 1))
            return Detail::MakeFailedResult("Metal Point GI requires fixed samples/depth, NEE, no MIS and full visibility.");
        if (vcm && (settings.Adaptive.Enabled || settings.Transport.RussianRoulette ||
            !settings.ShadowsEnabled || settings.ShadowStrength != 1))
            return Detail::MakeFailedResult("Metal VCM requires fixed passes/depth and full physical visibility.");
        if (progressive && (settings.Adaptive.Enabled || settings.MaxReflectionBounces > MetalPpm::MaximumReflections ||
            settings.Transport.Mis != MisHeuristic::None || !settings.ShadowsEnabled || settings.ShadowStrength != 1))
            return Detail::MakeFailedResult("Metal PPM requires fixed passes, at most 32 reflections, no MIS and full physical visibility.");
        if (photon && (settings.Adaptive.Enabled || settings.MaxReflectionBounces > MetalPhoton::MaximumReflections ||
            settings.Transport.Mis != MisHeuristic::None || !settings.ShadowsEnabled || settings.ShadowStrength != 1))
            return Detail::MakeFailedResult("Metal photon mapping requires fixed samples, at most 32 reflections, no connection MIS and full physical visibility.");
        if (bidirectional && (settings.Adaptive.Enabled || settings.Transport.RussianRoulette ||
            !settings.Transport.NextEventEstimation || !settings.ShadowsEnabled || settings.ShadowStrength != 1))
            return Detail::MakeFailedResult("Metal BDPT requires fixed samples/depth, NEE and full physical visibility.");
        if (metropolis && (settings.Adaptive.Enabled || settings.MaxReflectionBounces > MetalMlt::MaximumReflections ||
            !settings.ShadowsEnabled || settings.ShadowStrength != 1))
            return Detail::MakeFailedResult("Metal MLT requires fixed samples, at most 32 reflections and full physical visibility.");
        const std::chrono::steady_clock::time_point buildBegin = std::chrono::steady_clock::now();
        if (!EnsureScene(scene, owner, {settings.Acceleration, settings.BvhPolicy}, cancellation,
                         result.Error,
                         settings.Radiometry == RadiometryMode::Spectral ? &settings.Medium : nullptr))
        {
            if (cancellation())
            {
                return Detail::MakeCancelledResult();
            }
            return result;
        }
        const std::chrono::steady_clock::time_point buildEnd = std::chrono::steady_clock::now();
        if (cancellation())
        {
            return Detail::MakeCancelledResult();
        }

        const std::uint32_t pixelCount = settings.Width * settings.Height;
        if (!vcm && (!EnsureFrameBuffers(pixelCount, result.Error)
            || !ClearFrame(pixelCount, cancellation, result.Error)))
        {
            if (cancellation())
            {
                return Detail::MakeCancelledResult();
            }
            return result;
        }

        FrameConstants constants;
        constants.CameraPosition = ToVec3(camera.Position);
        constants.Width = settings.Width;
        constants.FullWidth = FullImageWidth(settings);
        constants.FullHeight = FullImageHeight(settings);
        constants.TileX = settings.TileX;
        constants.TileY = settings.TileY;
        constants.Integrator = static_cast<std::uint32_t>(settings.Integrator);
        constexpr uint32_t SpectralTransportBit = 1u << 5;
        constants.TransportFlags =
            PackTransportFlags(settings.Transport) |
            (settings.Radiometry == RadiometryMode::Spectral ? SpectralTransportBit : 0);
        constants.RouletteStartDepth = settings.Transport.RouletteStartDepth;
        constants.SamplingSequence = static_cast<uint32_t>(settings.Sampling);
        constants.SamplingSeed = settings.SamplingSeed;
        constants.CameraInterior = Interior.Resolve(scene, camera, constants.CameraParents);
        constants.Acceleration = static_cast<std::uint32_t>(settings.Acceleration);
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
        const Vec3 right = NormalizeVector(CrossVector(forward, ToVec3(camera.Up)));
        constants.CameraForward = forward;
        constants.LensRadius = camera.Lens.Radius;
        constants.FocusDistance = camera.Lens.FocusDistance;
        constants.CameraRight = right;
        constants.CameraUp = NormalizeVector(CrossVector(right, forward));
        constants.HalfHeight =
            std::tan(camera.VerticalFieldOfViewDegrees * Pi / 360.0f);
        constants.HalfWidth = constants.HalfHeight
            * static_cast<float>(FullImageWidth(settings))
            / static_cast<float>(FullImageHeight(settings)) * camera.PixelAspectRatio;
        constants.MaterialCount = MaterialCount;
        constants.LightCount = LightCount;
        constants.BackgroundTop = ToVec3(scene.BackgroundTop);
        constants.AmbientIntensity = scene.AmbientIntensity;
        constants.BackgroundBottom = ToVec3(scene.BackgroundBottom);
        constants.NodeCount = NodeCount;
        constants.InstanceNodeCount = InstanceNodeCount;
        constants.PrimitiveRefCount = PrimitiveRefCount;
        constants.TriangleCount = TriangleCount;
        constants.SphereCount = SphereCount;
        constants.ShadowStrength = settings.ShadowsEnabled
            ? std::clamp(settings.ShadowStrength, 0.0f, 1.0f)
            : 0.0f;
        constants.GammaCorrection = settings.GammaCorrection ? 1u : 0u;
        constants.TextureCount = TextureCount;
        constants.TextureTexelCount = TextureTexelCount;

        const std::chrono::steady_clock::time_point renderBegin = std::chrono::steady_clock::now();
        result.Statistics.Traversal = NativeObjects.Handle ? TraversalBackend::Metal : TraversalBackend::Software;
        if (vcm)
        {
            bool success = RenderVcm(scene, constants, settings, cancellation, result);
            result.Statistics.BuildMilliseconds = std::chrono::duration<double, std::milli>(buildEnd - buildBegin).count();
            result.Statistics.RenderMilliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - renderBegin).count();
            result.Status = cancellation() ? RenderStatus::Cancelled : success ? RenderStatus::Completed : RenderStatus::Failed;
            if (!success)
            {
                result.Film = {};
                result.Output = {};
                result.Statistics.CompletedPixels = 0;
            }
            return result;
        }
        constexpr std::uint32_t PilotPhase = 1u;
        const bool variancePilot = settings.Adaptive.Enabled && !settings.ProductionBudgets;
        const std::uint32_t phaseCount = variancePilot ? 2u : 1u;
        if (settings.ProductionBudgets)
            std::memcpy(SampleTargets.Handle.contents, settings.ProductionBudgets->Counts.data(),
                        size_t(pixelCount) * sizeof(uint32_t));
        if (bidirectional && !RenderBidirectional(scene, constants, cancellation, result))
        {
            if (cancellation())
                result.Status = RenderStatus::Cancelled;
            return result;
        }
        if (metropolis && !RenderMetropolis(scene, constants, settings.Metropolis, cancellation, result))
        {
            if (cancellation())
                result.Status = RenderStatus::Cancelled;
            return result;
        }
        if (photon && !RenderPhotons(scene, constants, settings.Photons, cancellation, result))
        {
            if (cancellation())
                result.Status = RenderStatus::Cancelled;
            return result;
        }
        if (progressive && !RenderProgressivePhotons(scene, constants, settings.ProgressivePhotons, cancellation, result))
        {
            if (cancellation())
                result.Status = RenderStatus::Cancelled;
            return result;
        }
        if (pointGi && !RenderPointGi(scene, constants, settings.PointGi, cancellation, result))
        {
            if (cancellation())
                result.Status = RenderStatus::Cancelled;
            return result;
        }
        for (std::uint32_t phase = 0u; !bidirectional && !metropolis && !photon && !progressive && !pointGi && phase < phaseCount; ++phase)
        {
            const bool pilot = variancePilot && phase == 0u;
            constants.AdaptivePhase = pilot ? PilotPhase : uint32_t(settings.SampleStream);
            const std::uint32_t phaseSamples = pilot ? settings.Adaptive.PilotSamples : settings.SamplesPerPixel;
            const bool whitted = settings.Integrator == Algorithm::RayTracing;
            const std::uint32_t chunkBudget = whitted ? 65536u : PixelChunkSize;
            const std::uint32_t activeChunk = std::min(chunkBudget, std::max(1u, pixelCount));
            const std::uint32_t maxSamplesPerBatch = whitted
                ? 1u
                : std::clamp(PrimarySamplesPerLaunch / activeChunk, 1u, 16u);
            for (std::uint32_t sample = 0u;
                 sample < phaseSamples;)
            {
                const std::uint32_t sampleStep = std::min(maxSamplesPerBatch, phaseSamples - sample);
                std::uint64_t passPrimaryRays = 0;
                for (std::uint32_t begin = 0u;
                     begin < pixelCount;
                     begin += chunkBudget)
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
                        (constants.PixelCount + ThreadsPerGroup - 1u)
                        / ThreadsPerGroup;
                    GroupStatistics statistics;
                    if (!DispatchTrace(constants, PackMedium(settings.Medium), {camera.Motion, HasSceneMotion(scene)}, statistics,
                                       cancellation, result.Error))
                    {
                        if (cancellation())
                        {
                            result.Status = RenderStatus::Cancelled;
                        }
                        return result;
                    }
                    result.Statistics.PrimaryRays += statistics.PrimaryRays.Value();
                    passPrimaryRays += statistics.PrimaryRays.Value();
                    if (pilot)
                    {
                        result.Statistics.PilotRays += statistics.PrimaryRays.Value();
                    }
                    result.Statistics.ShadowRays += statistics.ShadowRays.Value();
                    result.Statistics.ReflectionRays +=
                        statistics.ReflectionRays.Value();
                    result.Statistics.PrimitiveTests +=
                        statistics.PrimitiveTests.Value();
                }
                sample += sampleStep;
                // Fixed targets cannot become active again after an empty pass.
                if (!pilot && passPrimaryRays == 0)
                {
                    break;
                }
            }
        }

        if (!ResolvePixels(constants, pixelCount, cancellation, result.Error))
        {
            if (cancellation())
            {
                result.Status = RenderStatus::Cancelled;
            }
            return result;
        }
        if (cancellation())
        {
            return Detail::MakeCancelledResult();
        }

        const void* output = Output.Handle.contents;
        const std::uint32_t* completedSamples =
            static_cast<const std::uint32_t*>(SampleCounts.Handle.contents);
        const Vec4* filmMoments = static_cast<const Vec4*>(Accumulation.Handle.contents);
        const std::uint32_t* sampleTargets = static_cast<const std::uint32_t*>(SampleTargets.Handle.contents);
        if (output == nullptr || completedSamples == nullptr || filmMoments == nullptr || sampleTargets == nullptr)
        {
            result.Error = "Metal frame readback buffers are not CPU-visible.";
            return result;
        }
        result.Output = Image(settings.Width, settings.Height);
        result.Film = LinearFilm(settings.Width, settings.Height);
        std::vector<std::uint8_t>& pixels = result.Output.GetPixelsRGBA8();
        constexpr std::size_t ReadbackChunkSize = 32u * 1024u * 1024u;
        const std::size_t outputBytes =
            static_cast<std::size_t>(pixelCount) * sizeof(std::uint32_t);
        for (std::size_t offset = 0u;
             offset < outputBytes;
             offset += ReadbackChunkSize)
        {
            if (cancellation())
            {
                return Detail::MakeCancelledResult();
            }
            const std::size_t chunk =
                std::min(ReadbackChunkSize, outputBytes - offset);
            std::memcpy(
                pixels.data() + offset,
                static_cast<const std::uint8_t*>(output) + offset,
                chunk);
        }
        for (std::uint32_t pixel = 0u; pixel < pixelCount; ++pixel)
        {
            const std::uint32_t minimum = settings.Adaptive.Enabled ? settings.Adaptive.MinimumSamples : settings.SamplesPerPixel;
            if (sampleTargets[pixel] < minimum || sampleTargets[pixel] > settings.SamplesPerPixel
                || completedSamples[pixel] != sampleTargets[pixel])
            {
                result.Error = "Metal did not complete the selected per-pixel sample budget.";
                return result;
            }
            const Vec4& value = filmMoments[pixel];
            result.Film.Pixels[pixel] = {Float3(value.X, value.Y, value.Z), value.W, completedSamples[pixel]};
            ++result.Statistics.CompletedPixels;
        }
        const std::chrono::steady_clock::time_point renderEnd = std::chrono::steady_clock::now();
        result.Statistics.BuildMilliseconds =
            std::chrono::duration<double, std::milli>(
                buildEnd - buildBegin).count();
        result.Statistics.RenderMilliseconds =
            std::chrono::duration<double, std::milli>(
                renderEnd - renderBegin).count();
        result.Status = cancellation()
            ? RenderStatus::Cancelled
            : RenderStatus::Completed;
        return result;
    }

    id<MTLDevice> Device = nil;
    id<MTLCommandQueue> CommandQueue = nil;
    id<MTLComputePipelineState> WhittedPipeline = nil;
    id<MTLComputePipelineState> QueryPipeline = nil;
    id<MTLComputePipelineState> PathTracingPipeline = nil;
    id<MTLComputePipelineState> DistributedRayPipeline = nil;
    id<MTLComputePipelineState> ResolvePipeline = nil;
    mutable id<MTLComputePipelineState> SpatialDenoisePipeline = nil;
    mutable id<MTLComputePipelineState> AdaptiveDenoisePipeline = nil;
    mutable id<MTLComputePipelineState> GeometryGuidePipelines[2] = {};
    mutable id<MTLComputePipelineState> TemporalDenoisePipeline = nil;
    mutable id<MTLComputePipelineState> DicingPipeline = nil;
    mutable id<MTLComputePipelineState> BidirectionalPairs = nil;
    mutable id<MTLComputePipelineState> BidirectionalClear = nil;
    mutable id<MTLComputePipelineState> BidirectionalCommit = nil;
    mutable id<MTLComputePipelineState> MetropolisPipelines[MetalMlt::StageCount] = {};
    mutable id<MTLComputePipelineState> PhotonPipelines[MetalPhoton::StageCount] = {};
    mutable id<MTLComputePipelineState> ProgressivePipelines[MetalPpm::StageCount] = {};
    mutable id<MTLComputePipelineState> PointGiPipelines[MetalPointGi::StageCount] = {};
    mutable id<MTLComputePipelineState> VcmPipelines[MetalVcm::StageCount] = {};
    mutable std::mutex AvailabilityMutex;
    mutable bool Available = false;
    mutable bool Terminal = false;
    mutable std::string AvailabilityError;
    mutable std::string DeviceName;

    mutable Buffer Nodes;
    mutable Buffer InstanceRecords;
    mutable Buffer InstanceNodes;
    mutable Buffer InstanceError;
    mutable Buffer PrimitiveRefs;
    mutable Buffer Triangles;
    mutable Buffer Spheres;
    mutable Buffer Materials;
    mutable Buffer Lights;
    mutable Buffer TextureDescriptors;
    mutable Buffer TextureTexels;
    mutable Buffer SpectralPalette;
    mutable Buffer SpectralReferences;
    mutable Buffer SpectralFallback;
    mutable uint32_t SpectralSceneSourceCount = 0;
    mutable MediumOptions SpectralMedium;
    mutable id<MTLComputePipelineState> SpectralResponsePipeline = nil, SpectralPalettePipeline = nil;
    mutable Buffer Accumulation;
    mutable Buffer SampleCounts;
    mutable Buffer SampleTargets;
    mutable Buffer Output;
    mutable Buffer GroupStats;
    mutable std::uint32_t NodeCount = 0u;
    mutable std::uint32_t InstanceNodeCount = 0u;
    mutable std::uint32_t PrimitiveRefCount = 0u;
    mutable std::uint32_t TriangleCount = 0u;
    mutable std::uint32_t SphereCount = 0u;
    mutable std::uint32_t MaterialCount = 0u;
    mutable std::uint32_t LightCount = 0u;
    mutable std::uint32_t TextureCount = 0u;
    mutable std::uint32_t TextureTexelCount = 0u;
    mutable std::uint32_t FramePixelCapacity = 0u;
    mutable std::weak_ptr<const Scene> CachedOwner;
    mutable CameraInteriorCache Interior;
    mutable AccelerationOptions CachedAcceleration = AccelerationType::Bvh;
    mutable Detail::PersistentRenderQueue MetalQueue;
};


#include "Dispatch/MetalLightPaths.inl"
#include "Dispatch/MetalDensityEstimation.inl"
#include "Dispatch/MetalReconstruction.inl"
MetalRayTracingRHI::MetalRayTracingRHI()
    : m_Impl(std::make_unique<Impl>())
{
}

MetalRayTracingRHI::~MetalRayTracingRHI() = default;

BackendInfo MetalRayTracingRHI::GetBackendInfo() const
{
    const Impl::AvailabilitySnapshot availability = m_Impl->GetAvailability();
    BackendInfo info;
    info.Type = BackendType::Metal;
    info.Name = "Metal Compute";
    info.IsNative = availability.Available;
    info.IsHardwareAccelerated = availability.Available;
    info.IsAvailable = availability.Available;
    if (availability.Available && m_Impl->NativeTraversal)
    {
        info.HardwareTraversal = TraversalBackend::Metal;
    }
    info.Description = availability.Available
        ? std::string("Native Metal compute ray tracing backend on ")
            + availability.DeviceName + (m_Impl->NativeTraversal ? ", Metal RT" : ", software BVH")
        : std::string("Unavailable")
            + (availability.Terminal ? " (terminal)" : "")
            + ": "
            + availability.Error;
    return info;
}

RayQueryResult MetalRayTracingRHI::QueryRays(const Scene& scene, const std::vector<Ray>& rays,
    AccelerationOptions acceleration,
    const CancellationToken& cancellation) const
{
    RayQueryResult result;
    // Use the same queue as renders so packed scene and GPU resources are serial.
    RenderJob job = m_Impl->MetalQueue.Submit([&](const CancellationToken& queued)
    {
        const Detail::CancellationProbe probe = Detail::CombineCancellation(queued, cancellation);
        if (probe())
            return Detail::MakeCancelledResult();
        const Impl::AvailabilitySnapshot availability = m_Impl->GetAvailability();
        if (!availability.Available)
            return Detail::MakeFailedResult("Metal is unavailable: " + availability.Error);
        @autoreleasepool
        {
            result = m_Impl->QueryNative(scene, rays, acceleration, probe);
            RenderResult completion;
            completion.Status = result.Status;
            completion.Error = result.Error;
            return completion;
        }
    });
    const RenderResult completion = job.GetResult();
    result.Status = completion.Status;
    result.Error = completion.Error;
    return result;
}

MicropolygonResult MetalRayTracingRHI::PrepareMicropolygons(const Scene& scene, const Camera& camera,
                                                            const RenderSettings& settings,
                                                            const CancellationToken& cancellation) const
{
    MicropolygonResult result;
    const RenderResult task =
        m_Impl->MetalQueue
            .Submit([&](const CancellationToken& queued) {
                const Detail::CancellationProbe stopped = Detail::CombineCancellation(queued, cancellation);
                if (stopped())
                    return Detail::MakeCancelledResult();
                const Impl::AvailabilitySnapshot availability = m_Impl->GetAvailability();
                if (!availability.Available)
                    return Detail::MakeFailedResult("Metal is unavailable: " + availability.Error);
                @autoreleasepool
                {
                    result = Detail::PrepareMicropolygons(scene, camera, settings, stopped,
                                                          [&](const MicropolygonData::Controls& controls,
                                                              const std::vector<MicropolygonData::Patch>& patches,
                                                              const std::vector<MicropolygonData::Range>& ranges,
                                                              std::vector<uint32_t>& words, std::string& error) {
                                                              return m_Impl->MicropolygonPassNative(
                                                                  controls, patches, ranges, words, stopped,
                                                                  error);
                                                          });
                    RenderResult completion;
                    completion.Status = result.Status;
                    completion.Error = result.Error;
                    return completion;
                }
            })
            .GetResult();
    result.Status = task.Status;
    result.Error = task.Error;
    return result;
}

TemporalResult MetalRayTracingRHI::ReconstructTemporal(const TemporalFrame& frame,
                                                       const TemporalHistory* history,
                                                       const TemporalOptions& options,
                                                       const CancellationToken& cancellation) const
{
    TemporalResult result;
    const RenderResult task =
        m_Impl->MetalQueue
            .Submit([&](const CancellationToken& queued) {
                const Detail::CancellationProbe stopped = Detail::CombineCancellation(queued, cancellation);
                if (stopped())
                    return Detail::MakeCancelledResult();
                const Impl::AvailabilitySnapshot availability = m_Impl->GetAvailability();
                if (!availability.Available)
                    return Detail::MakeFailedResult("Metal is unavailable: " + availability.Error);
                @autoreleasepool
                {
                    result = Detail::ReconstructTemporal(
                        BackendType::Metal, frame, history, options, stopped,
                        [&](const TemporalData::Controls& controls, const std::vector<TemporalPixel>& current,
                            const std::vector<GeometryGuide>& guides, const std::vector<TemporalPixel>& previous,
                            const std::vector<GeometryGuide>& oldGuides, std::vector<TemporalPixel>& output,
                            Image& display, std::string& error) {
                            return m_Impl->ReconstructTemporalNative(controls, current, guides, previous,
                                                                     oldGuides, stopped, output, display,
                                                                     error);
                        });
                    RenderResult completion;
                    completion.Status = result.Status;
                    completion.Error = result.Error;
                    return completion;
                }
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

GeometryGuideResult MetalRayTracingRHI::CaptureGeometryGuides(const Scene& scene, const Camera& camera,
                                                              const RenderSettings& settings,
                                                              const CancellationToken& cancellation) const
{
    GeometryGuideResult result;
    if (settings.Micropolygons.Enabled)
    {
        MicropolygonResult diced = PrepareMicropolygons(scene, camera, settings, cancellation);
        if (diced.Status != RenderStatus::Completed)
            return {diced.Status, {}, diced.Error};
        RenderSettings prepared = settings;
        prepared.Micropolygons.Enabled = false;
        prepared.DicingPlan.reset();
        return CaptureGeometryGuides(*diced.Geometry, camera, prepared, cancellation);
    }
    const RenderResult task =
        m_Impl->MetalQueue
            .Submit([&](const CancellationToken& queued) {
                const Detail::CancellationProbe stopped = Detail::CombineCancellation(queued, cancellation);
                if (stopped())
                    return Detail::MakeCancelledResult();
                const Impl::AvailabilitySnapshot availability = m_Impl->GetAvailability();
                if (!availability.Available)
                    return Detail::MakeFailedResult("Metal is unavailable: " + availability.Error);
                @autoreleasepool
                {
                    result = m_Impl->CaptureGuidesNative(scene, camera, settings, stopped);
                    RenderResult completion;
                    completion.Status = result.Status;
                    completion.Error = result.Error;
                    return completion;
                }
            })
            .GetResult();
    result.Status = task.Status;
    result.Error = task.Error;
    if (result.Status != RenderStatus::Completed)
        result.Image = {};
    return result;
}

RenderResult MetalRayTracingRHI::Render(
    const Scene& scene,
    const Camera& camera,
    const RenderSettings& settings,
    const CancellationToken& cancellation) const
{
    return m_Impl->Submit(
        &scene,
        nullptr,
        camera,
        settings,
        cancellation).GetResult();
}

RenderJob MetalRayTracingRHI::RenderAsync(
    Scene scene,
    Camera camera,
    RenderSettings settings) const
{
    return RenderAsync(
        std::make_shared<Scene>(std::move(scene)),
        camera,
        settings);
}

RenderJob MetalRayTracingRHI::RenderAsync(
    std::shared_ptr<const Scene> scene,
    Camera camera,
    RenderSettings settings) const
{
    const Scene* pointer = scene.get();
    return m_Impl->Submit(pointer, std::move(scene), camera, settings);
}

void MetalRayTracingRHI::WaitIdle() const
{
    m_Impl->MetalQueue.WaitIdle();
}

} // namespace RayTracing
} // namespace Arvo

#endif
