#include "Editor/ModuleAdapters.h"
#include "Editor/Demos.hpp"
#include "Renderer/DxrRayTracingRHI.h"
#include "Maths/ColorSpace.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <mutex>
#include <thread>

namespace Arvo::Editor
{
namespace
{
namespace Ray = RayTracing;
constexpr uint32_t PreviewSamples = 1, ReflectionBounces = 1, TransmissionBounces = 2, SponzaBounceLimit = 3,
                   SettledFrames = 32;

// A 12-bit linear table differs from exact 8-bit sRGB by at most one code.
// Presentation alone uses this approximation; the offline film stays untouched.
constexpr uint32_t DisplayLinearIntervals = 1u << 12;
const std::array<uint8_t, DisplayLinearIntervals + 1>& DisplayTable()
{
    static const std::array<uint8_t, DisplayLinearIntervals + 1> table = [] {
        std::array<uint8_t, DisplayLinearIntervals + 1> values{};
        for (size_t index = 0; index < values.size(); ++index)
            values[index] = Maths::LinearToSRGB8(float(index) / DisplayLinearIntervals);
        return values;
    }();
    return table;
}
uint8_t DisplayByte(float linear, const std::array<uint8_t, DisplayLinearIntervals + 1>& table)
{
    if (!std::isfinite(linear))
        return linear > 0 ? 255 : 0;
    const uint32_t index = uint32_t(std::clamp(linear, 0.0f, 1.0f) * DisplayLinearIntervals + 0.5f);
    return table[index];
}

RenderResult PreviewFailure(const std::string& error)
{
    RenderResult result;
    result.Status = RenderStatus::Failed;
    result.Error = error;
    return result;
}

// Dragon uses deterministic bounded transport: rough refraction quadrature,
// finite-thickness SSS, reflected geometry and animated water focusing. Static
// acceleration structures survive camera and water motion. Offline estimators
// remain separate; stationary non-Dragon previews accumulate linear radiance.
class DxrPreviewAdapter final : public IRenderAdapter
{
public:
    DxrPreviewAdapter(BackendDescriptor descriptor, std::shared_ptr<Ray::IRayTracingRHI> rhi)
        : Descriptor_(std::move(descriptor)), RHI_(std::move(rhi)) {}
    BackendDescriptor Descriptor() const override { return Descriptor_; }
    bool IsAvailable() const override { return RHI_ && RHI_->GetBackendInfo().IsAvailable; }
    void ResetTemporalHistory() override
    {
        std::lock_guard<std::mutex> lock(Mutex_);
        History_.reset();
        ++Revision_;
    }
    RenderResult Render(const RenderRequest& request, const CancellationToken& cancellation) override
    {
        if (!request.Scene || !RHI_)
            return PreviewFailure("DXR preview has no scene or native backend");
        if (cancellation.IsCancellationRequested())
            return {RenderStatus::Cancelled};
        if (request.Progress)
            request.Progress->Set(Ray::RenderProgressStage::PreparingScene);
        std::shared_ptr<const Ray::Scene> scene;
        std::shared_ptr<const History> previous;
        uint64_t revision;
        const bool animatedWater = request.Scene->Demo == DemoId::StanfordDragon;
        const bool boundedTransport = animatedWater || std::any_of(
            request.Scene->Materials.begin(), request.Scene->Materials.end(),
            [](const Material& material) { return material.Scattering.SubsurfaceMeanFreePath > 0; });
        {
            std::lock_guard<std::mutex> lock(Mutex_);
            if (Scene_ && SceneRevision_ == request.Scene->Revision && Demo_ == request.Scene->Demo &&
                Geometry_ == request.Settings.Geometry)
                scene = Scene_;
            previous = History_;
            revision = Revision_;
        }
        if (!scene)
        {
            SceneSnapshot snapshot = *request.Scene;
            std::shared_ptr<Ray::Scene> candidate = std::make_shared<Ray::Scene>(
                *BuildOfflineScene(snapshot, request.Settings.Geometry));
            if (boundedTransport)
            {
                // Cache low-frequency incident color once per immutable scene.
                // Per-pixel sparse GI rays create sharp reflected silhouettes
                // instead of diffuse color bleeding, especially on large walls.
                const std::array<Ray::Float3, 6> axes{{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
                    {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
                Ray::Float3 lightCenter{}, irradiance{};
                float totalArea = 0;
                for (const Ray::RectAreaLight& light : candidate->RectAreaLights)
                {
                    const float area = light.Size.X * light.Size.Y;
                    lightCenter = lightCenter + light.Position * area;
                    irradiance = irradiance + light.Color * light.Intensity;
                    totalArea += area;
                }
                const Ray::Float3 target = BuildOfflineCamera(snapshot).Target;
                const Ray::Float3 origin = totalArea > 0 ? (target + lightCenter / totalArea) * .5f : target;
                irradiance = totalArea > 0 ? irradiance / totalArea : candidate->BackgroundTop;
                std::vector<Ray::Ray> probes;
                for (const Ray::Float3 axis : axes)
                {
                    probes.push_back({origin, axis});
                }
                if (request.Progress)
                {
                    request.Progress->Set(Ray::RenderProgressStage::PreparingShaders);
                }
                const Ray::RayQueryResult hits = RHI_->QueryRays(*candidate, probes);
                if (hits.Status != Ray::RenderStatus::Completed || hits.Hits.size() != axes.size())
                {
                    return PreviewFailure("Could not prepare preview irradiance: " + hits.Error);
                }
                const size_t surfaceMaterials = candidate->Materials.size();
                for (size_t index = 0; index < axes.size(); ++index)
                {
                    Ray::Material probe;
                    probe.Model = Ray::MaterialModel::Diffuse;
                    probe.Albedo = {};
                    const Ray::RayQueryHit& hit = hits.Hits[index];
                    probe.SpecularColor = candidate->BackgroundTop;
                    if (hit.HasHit() && hit.MaterialIndex < surfaceMaterials)
                    {
                        const Ray::Material& material = candidate->Materials[hit.MaterialIndex];
                        probe.SpecularColor = material.Model == Ray::MaterialModel::Diffuse
                            ? Ray::Float3{material.Albedo.X * irradiance.X, material.Albedo.Y * irradiance.Y,
                                material.Albedo.Z * irradiance.Z} * .35f : Ray::Float3{};
                    }
                    candidate->Materials.push_back(probe);
                }
            }
            if (cancellation.IsCancellationRequested())
                return {RenderStatus::Cancelled};
            scene = candidate;
            std::lock_guard<std::mutex> lock(Mutex_);
            Scene_ = scene;
            SceneRevision_ = request.Scene->Revision;
            Demo_ = request.Scene->Demo;
            Geometry_ = request.Settings.Geometry;
        }
        Arvo::RayTracing::Camera camera = BuildOfflineCamera(*request.Scene);
        camera.Lens.Radius = 0;
        const float midpoint = (camera.Motion.Interval.Open + camera.Motion.Interval.Close) / 2;
        camera.Motion.Interval = {midpoint, midpoint};
        Ray::RenderSettings settings;
        settings.Width = std::max(1u, request.Settings.Width);
        settings.Height = std::max(1u, request.Settings.Height);
        settings.Progress = request.Progress;
        const bool hasRoughSpecular = std::any_of(
            scene->Materials.begin(),
            scene->Materials.end(),
            [](const Ray::Material& material)
            {
                const bool matched = material.Model == Ray::MaterialModel::Dielectric &&
                    material.ExteriorIndex == material.InteriorIndex;
                return (material.Model == Ray::MaterialModel::Conductor ||
                        material.Model == Ray::MaterialModel::Dielectric) &&
                    material.MicrofacetSlope != 0.0f && !matched;
            });
        const bool sponza = request.Scene->Demo == DemoId::SponzaAtrium;
        settings.Integrator = boundedTransport
            ? Ray::Algorithm::DistributedRayTracing
            : ((sponza || hasRoughSpecular) ? Ray::Algorithm::PathTracing : Ray::Algorithm::RayTracing);
        settings.SamplesPerPixel = PreviewSamples;
        const bool hasGlass = std::any_of(scene->Materials.begin(), scene->Materials.end(),
            [](const Ray::Material& material) { return material.Model == Ray::MaterialModel::Dielectric; });
        settings.MaxReflectionBounces = boundedTransport ? 4 :
            (sponza ? std::min(request.Settings.MaxBounces, SponzaBounceLimit)
                    : (hasGlass ? TransmissionBounces : ReflectionBounces));
        settings.Transport.NextEventEstimation = true;
        settings.Transport.ImportanceSampling = true;
        settings.Transport.Mis = Ray::MisHeuristic::None;
        settings.Transport.RussianRoulette = false;
        settings.ShadowsEnabled = request.Settings.ShadowsEnabled;
        // Interactive camera motion coalesces frames without retiring their
        // generation. Its independent revision must also invalidate accumulation.
        const bool reuse = !animatedWater && previous && previous->Generation == request.Generation &&
                           previous->CameraRevision == request.Scene->CameraRevision &&
                           previous->Scene == scene && previous->Width == settings.Width &&
                           previous->Height == settings.Height;
        const uint32_t samples = reuse ? previous->Samples : 0;
        settings.SamplingSeed = boundedTransport ? 0 : request.Settings.SamplingSeed + samples + 1;
        if (request.Progress)
        {
            request.Progress->Set(Ray::RenderProgressStage::Queued);
        }
        const std::shared_ptr<Ray::DxrRayTracingRHI> native =
            std::dynamic_pointer_cast<Ray::DxrRayTracingRHI>(RHI_);
        if (boundedTransport && !native)
        {
            return PreviewFailure("Interactive preview requires the native DXR backend");
        }
        Ray::DxrPreviewOptions options;
        options.IrradianceMaterials = boundedTransport ? static_cast<uint32_t>(scene->Materials.size() - 6) : ~0u;
        options.Seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - WaterStart_).count();
        if (animatedWater)
        {
            for (const SceneNode& node : request.Scene->Nodes)
            {
                if (node.Name == "Water pool")
                {
                    options.WaterOffsetX = node.LocalTransform.Translation.X;
                    break;
                }
            }
            for (size_t index = 0; index < request.Scene->Materials.size(); ++index)
            {
                if (request.Scene->Materials[index].Name == "Clear water")
                {
                    options.WaterMaterial = static_cast<uint32_t>(index);
                }
            }
        }
        Arvo::RayTracing::RenderJob job = boundedTransport
            ? native->RenderPreviewAsync(scene, camera, settings, options)
            : RHI_->RenderAsync(scene, camera, settings);
        while (!job.IsReady())
        {
            if (cancellation.IsCancellationRequested())
                job.Cancel();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Arvo::RayTracing::RenderResult rendered = job.GetResult();
        if (cancellation.IsCancellationRequested() || rendered.Status == Ray::RenderStatus::Cancelled)
            return {RenderStatus::Cancelled};
        if (rendered.Status != Ray::RenderStatus::Completed)
            return PreviewFailure(rendered.Error);
        if (request.Progress)
            request.Progress->Set(Ray::RenderProgressStage::ConvertingImage);
        if (boundedTransport)
        {
            RenderResult result;
            result.Status = RenderStatus::Completed;
            result.Output.Width = settings.Width;
            result.Output.Height = settings.Height;
            result.Output.PixelsRGBA8 = std::move(rendered.Output.GetPixelsRGBA8());
            result.ContinueRendering = animatedWater;
            return result;
        }
        const size_t pixels = size_t(settings.Width) * settings.Height;
        if (rendered.Film.Pixels.size() != pixels)
            return PreviewFailure("Incomplete DXR preview film");
        std::shared_ptr<History> candidate = std::make_shared<History>();
        candidate->Generation = request.Generation;
        candidate->CameraRevision = request.Scene->CameraRevision;
        candidate->Scene = scene;
        candidate->Width = settings.Width;
        candidate->Height = settings.Height;
        candidate->Samples = samples + 1;
        candidate->Mean.resize(pixels);
        RenderResult result;
        result.Status = RenderStatus::Completed;
        result.Output.Width = settings.Width;
        result.Output.Height = settings.Height;
        result.Output.PixelsRGBA8.resize(pixels * 4);
        const std::array<uint8_t, DisplayLinearIntervals + 1>& display = DisplayTable();
        struct ConvertCallable
        {
            Arvo::RayTracing::RenderResult& rendered;
            const bool& reuse;
            std::shared_ptr<const History>& previous;
            std::shared_ptr<History>& candidate;
            RenderResult& result;
            const std::array<uint8_t, DisplayLinearIntervals + 1>& display;

            void operator()(size_t first, size_t last) const
            {
                for (size_t pixel = first; pixel < last; ++pixel)
                {
                    Arvo::RayTracing::Float3 value = rendered.ReconstructedRadiance.empty()
                        ? rendered.Film.Pixels[pixel].MeanRadiance : rendered.ReconstructedRadiance[pixel];
                    if (reuse)
                        value = previous->Mean[pixel] +
                                (value - previous->Mean[pixel]) / float(candidate->Samples);
                    candidate->Mean[pixel] = value;
                    // Match the raster preview's hue-preserving display mapping.
                    value = value / std::max({1.0f, value.X, value.Y, value.Z});
                    unsigned char* rgba = result.Output.PixelsRGBA8.data() + pixel * 4;
                    rgba[0] = DisplayByte(value.X, display);
                    rgba[1] = DisplayByte(value.Y, display);
                    rgba[2] = DisplayByte(value.Z, display);
                    rgba[3] = 255;
                }
            }
        };
        const ConvertCallable convert{rendered, reuse, previous, candidate, result, display};
        constexpr size_t MaximumConversionTasks = 4, MinimumPixelsPerTask = 65536;
        const size_t tasks = std::max(size_t{1}, std::min({MaximumConversionTasks,
            size_t(std::max(1u, std::thread::hardware_concurrency())), pixels / MinimumPixelsPerTask}));
        std::array<std::future<void>, MaximumConversionTasks - 1> conversions;
        for (size_t task = 1; task < tasks; ++task)
            conversions[task - 1] = std::async(std::launch::async, convert, pixels * task / tasks, pixels * (task + 1) / tasks);
        convert(0, pixels / tasks);
        for (size_t task = 1; task < tasks; ++task)
            conversions[task - 1].get();
        result.ContinueRendering = animatedWater || candidate->Samples < SettledFrames;
        result.Accept = [this, candidate, revision] {
            std::lock_guard<std::mutex> lock(Mutex_);
            if (revision != Revision_)
                return false;
            History_ = candidate;
            ++Revision_;
            return true;
        };
        return result;
    }
private:
    struct History
    {
        uint64_t Generation = 0, CameraRevision = 0;
        std::shared_ptr<const Ray::Scene> Scene;
        uint32_t Width = 0, Height = 0, Samples = 0;
        std::vector<Ray::Float3> Mean;
    };
    BackendDescriptor Descriptor_;
    std::shared_ptr<Ray::IRayTracingRHI> RHI_;
    std::mutex Mutex_;
    uint64_t Revision_ = 0, SceneRevision_ = 0;
    std::chrono::steady_clock::time_point WaterStart_ = std::chrono::steady_clock::now();
    DemoId Demo_ = DemoId::CornellBox;
    Ray::GeometryMode Geometry_ = Ray::GeometryMode::Flat;
    std::shared_ptr<const Ray::Scene> Scene_;
    std::shared_ptr<const History> History_;
};
} // namespace

std::shared_ptr<IRenderAdapter> CreateDxrPreviewAdapter(
    BackendDescriptor descriptor, std::shared_ptr<RayTracing::IRayTracingRHI> rhi)
{
    return std::make_shared<DxrPreviewAdapter>(std::move(descriptor), std::move(rhi));
}
} // namespace Arvo::Editor
