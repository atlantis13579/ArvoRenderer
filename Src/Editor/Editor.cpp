#include "Editor/Editor.hpp"
#include "Editor/PreviewProgressImage.h"
#include "Editor/ModuleAdapters.h"
#include "Renderer/Reconstruction.h"
#include "Renderer/EnvironmentData.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace Arvo::Editor
{
namespace
{
constexpr std::chrono::milliseconds DragonPreviewInterval{1};

template <typename Result>
[[nodiscard]] bool IsReady(const std::future<Result>& future)
{
    return future.valid() &&
           future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
}

template <typename Result>
void DrainFuture(std::future<Result>& future) noexcept
{
    if (!future.valid())
    {
        return;
    }
    try
    {
        (void)future.get();
    }
    catch (...)
    {
        // Shutdown only needs to join outstanding worker tasks.
    }
}

[[nodiscard]] std::string RenderingStatus(const BackendDescriptor& descriptor)
{
    return "Rendering with " + descriptor.DisplayName + "...";
}

[[nodiscard]] const char* PreviewStageName(RayTracing::RenderProgressStage stage, bool dxr)
{
    switch (stage)
    {
    case RayTracing::RenderProgressStage::Queued:
        return "Waiting for render queue";
    case RayTracing::RenderProgressStage::PreparingScene:
        return "Preparing scene geometry";
    case RayTracing::RenderProgressStage::PreparingShaders:
        return dxr ? "Creating DXR shader pipeline" : "Initializing graphics shaders";
    case RayTracing::RenderProgressStage::PackingScene:
        return "Packing scene materials and textures";
    case RayTracing::RenderProgressStage::UploadingScene:
        return "Uploading scene to GPU";
    case RayTracing::RenderProgressStage::BuildingAcceleration:
        return "Building ray tracing acceleration";
    case RayTracing::RenderProgressStage::Rendering:
        return "Rendering preview frame";
    case RayTracing::RenderProgressStage::ReadingBack:
        return "Reading back GPU image";
    case RayTracing::RenderProgressStage::ConvertingImage:
        return "Preparing display image";
    case RayTracing::RenderProgressStage::PreparingGuides:
        return "Preparing denoising geometry guides";
    case RayTracing::RenderProgressStage::Denoising:
        return "Denoising preview frame";
    }
    return "Preparing preview";
}

[[nodiscard]] unsigned PreviewStageNumber(RayTracing::RenderProgressStage stage, bool dxr)
{
    if (dxr)
    {
        if (stage == RayTracing::RenderProgressStage::PreparingGuides ||
            stage == RayTracing::RenderProgressStage::Denoising)
        {
            return 7;
        }
        return static_cast<unsigned>(stage);
    }
    switch (stage)
    {
    case RayTracing::RenderProgressStage::Queued:
        return 0;
    case RayTracing::RenderProgressStage::PreparingScene:
        return 1;
    case RayTracing::RenderProgressStage::PreparingShaders:
        return 2;
    case RayTracing::RenderProgressStage::PackingScene:
    case RayTracing::RenderProgressStage::UploadingScene:
    case RayTracing::RenderProgressStage::BuildingAcceleration:
        return 3;
    case RayTracing::RenderProgressStage::Rendering:
        return 4;
    case RayTracing::RenderProgressStage::ReadingBack:
    case RayTracing::RenderProgressStage::PreparingGuides:
    case RayTracing::RenderProgressStage::Denoising:
        return 5;
    case RayTracing::RenderProgressStage::ConvertingImage:
        return 6;
    }
    return 0;
}

[[nodiscard]] std::string ElapsedText(std::chrono::steady_clock::time_point started)
{
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    const std::chrono::seconds elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - started);
    return " (" + std::to_string(elapsed.count()) + "s elapsed)";
}

[[nodiscard]] std::string DemoName(DemoId demo)
{
    const std::vector<DemoDescriptor>& descriptors = DemoCatalog::Descriptors();
    const auto found = std::find_if(
        descriptors.begin(), descriptors.end(),
        [demo](const DemoDescriptor& descriptor) { return descriptor.Id == demo; });
    return found == descriptors.end() ? "Unknown Demo" : std::string(found->Name);
}

[[nodiscard]] std::string LoadingStatus(DemoId demo, bool renderQueued)
{
    std::string status = "Loading " + DemoName(demo) + "...";
    if (renderQueued)
    {
        status += " Render queued.";
    }
    return status;
}

[[nodiscard]] float Length(const Float3& value)
{
    return std::sqrt(value.X * value.X + value.Y * value.Y + value.Z * value.Z);
}

[[nodiscard]] Float3 Subtract(const Float3& left, const Float3& right)
{
    return {left.X - right.X, left.Y - right.Y, left.Z - right.Z};
}

void Translate(Float3& value, const Float3& offset)
{
    value.X += offset.X;
    value.Y += offset.Y;
    value.Z += offset.Z;
}

} // namespace

EditorCore::EditorCore(std::filesystem::path contentRoot)
    : ContentRoot_(std::move(contentRoot)), Demos_(ContentRoot_), Scene_(Demos_.Load(DemoId::CornellBox))
{
    Scene_.Revision = ++SceneRevision_;
}

EditorCore::~EditorCore()
{
    if (ActiveJob_)
    {
        ActiveJob_->Cancellation.Cancel();
        DrainFuture(ActiveJob_->Future);
        ActiveJob_.reset();
    }
    for (const std::unique_ptr<RenderJob>& job : RetiredJobs_)
    {
        job->Cancellation.Cancel();
    }
    for (const std::unique_ptr<RenderJob>& job : RetiredJobs_)
    {
        DrainFuture(job->Future);
    }
    if (ActiveDemoLoad_)
    {
        DrainFuture(ActiveDemoLoad_->Future);
    }
    if (ActivePickJob_)
    {
        DrainFuture(ActivePickJob_->Future);
    }
    for (const std::unique_ptr<PickJob>& job : RetiredPickJobs_)
    {
        DrainFuture(job->Future);
    }
}

void EditorCore::RegisterRenderAdapter(std::shared_ptr<IRenderAdapter> adapter)
{
    if (!adapter)
    {
        throw std::invalid_argument("Cannot register a null render adapter");
    }
    const BackendDescriptor descriptor = adapter->Descriptor();
    if (!descriptor.SupportsPreview())
    {
        throw std::invalid_argument("Offline-only backends belong in worker selection, not realtime preview");
    }
    if (descriptor.Id.empty())
    {
        throw std::invalid_argument("A render adapter must have a stable identifier");
    }
    Adapters_[descriptor.Id] = std::move(adapter);
    if (descriptor.Id == SelectedBackend_)
    {
        InvalidateAndRender();
    }
}

void EditorCore::SetPickHandler(PickHandler handler)
{
    ++PickRequest_;
    RetirePickJob();
    PickHandler_ = std::move(handler);
}

void EditorCore::SelectDemo(DemoId demo)
{
    BeginSceneLoad(demo, false);
}

void EditorCore::ImportModel(const std::string& path)
{
    if (path.empty())
    {
        throw std::invalid_argument("Imported model path cannot be empty");
    }
    const std::filesystem::path file = std::filesystem::u8path(path);
    std::string extension = file.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    if (extension != ".obj" && extension != ".ply")
    {
        throw std::invalid_argument("Imported model must be an OBJ or PLY file");
    }
    ImportedModelPath_ = path;
    BeginSceneLoad(DemoId::ImportedModel, true);
}

void EditorCore::BeginSceneLoad(DemoId demo, bool force)
{
    if (demo == DemoId::ImportedModel && ImportedModelPath_.empty())
    {
        StatusText_ = "Choose OBJ/PLY mesh from the Scene menu";
        return;
    }
    if (!force && ((ActiveDemoLoad_ && SelectedDemo_ == demo) ||
        (!ActiveDemoLoad_ && HasLoadedSelectedDemo() && Scene_.Demo == demo)))
    {
        return;
    }
    SelectedDemo_ = demo;
    ClearCameraInput();
    ++DemoRequest_;
    ++Generation_;
    ++PickRequest_;
    PendingRenderAfterLoad_ = false;
    RenderDirty_ = false;
    NextAnimatedPreviewAt_.reset();
    Settings_.SelectedNode = 0;
    ViewportImage_ = {};
    ViewportGeneration_ = 0;
    ProgressImageStatus_.clear();
    ViewportBackend_.clear();
    ++ViewportRevision_;
    RetireActiveJob();
    RetirePickJob();
    if (ActiveDemoLoad_)
    {
        StatusText_ = LoadingStatus(demo, false);
    }
    else
    {
        StartDemoLoad(demo);
    }
}

void EditorCore::SelectBackend(const std::string& backendId)
{
    const std::string canonicalBackend =
        backendId == "raytracer.dxr" ? "renderer.dxr" : backendId;
    (void)FindDescriptor(canonicalBackend);
    if (canonicalBackend == SelectedBackend_)
    {
        return;
    }
    if (std::shared_ptr<IRenderAdapter> previous = FindAdapter(SelectedBackend_))
        previous->ResetTemporalHistory();
    SelectedBackend_ = canonicalBackend;
    if (std::shared_ptr<IRenderAdapter> selected = FindAdapter(SelectedBackend_))
        selected->ResetTemporalHistory();
    if (!FindDescriptor(SelectedBackend_).TransportBackend)
        Settings_.TemporalPreview = false;
    InvalidateAndRender();
}

void EditorCore::SetFillMode(FillMode mode)
{
    if (Settings_.Mode != mode)
    {
        Settings_.Mode = mode;
        InvalidateAndRender();
    }
}

void EditorCore::SetShadowsEnabled(bool enabled)
{
    if (Settings_.ShadowsEnabled != enabled)
    {
        Settings_.ShadowsEnabled = enabled;
        InvalidateAndRender();
    }
}

void EditorCore::SetOutlineEnabled(bool enabled)
{
    if (Settings_.OutlineEnabled != enabled)
    {
        Settings_.OutlineEnabled = enabled;
        InvalidateAndRender();
    }
}

void EditorCore::SetMaterialScattering(std::size_t index, const RayTracing::MaterialScattering& scattering)
{
    if (ActiveDemoLoad_)
        throw std::runtime_error("Wait for scene loading before editing materials");
    if (index >= Scene_.Materials.size())
        throw std::out_of_range("Unknown scene material");
    std::string error;
    if (!RayTracing::ValidateMaterialScattering(scattering, error))
        throw std::invalid_argument(error);
    if (Scene_.Materials[index].Scattering == scattering)
        return;
    Scene_.Materials[index].Scattering = scattering;
    Scene_.Materials[index].ScatteringEdited = true;
    Scene_.Revision = ++SceneRevision_;
    InvalidateAndRender();
}

void EditorCore::SetSceneMaterialModel(RayTracing::MaterialModel model)
{
    if (ActiveDemoLoad_)
        throw std::runtime_error("Wait for scene loading before editing materials");
    std::string error;
    bool changed = false;
    for (const Arvo::Editor::Material& material : Scene_.Materials)
    {
        Arvo::RayTracing::MaterialScattering scattering = material.Scattering;
        scattering.Model = model;
        if (!RayTracing::ValidateMaterialScattering(scattering, error))
            throw std::invalid_argument(error);
        changed |= material.Scattering.Model != model;
    }
    if (!changed)
        return;
    for (Arvo::Editor::Material& material : Scene_.Materials)
    {
        if (material.Scattering.Model == model)
            continue;
        material.Scattering.Model = model;
        material.ScatteringEdited = true;
    }
    Scene_.Revision = ++SceneRevision_;
    InvalidateAndRender();
}

void EditorCore::SetEnvironment(const std::string& path, float intensity, float rotationRadians)
{
    if (ActiveDemoLoad_)
    {
        throw std::runtime_error("Wait for scene loading before editing the environment");
    }
    RayTracing::EnvironmentLight light;
    light.Intensity = intensity;
    light.RotationRadians = rotationRadians;
    if (!path.empty())
    {
        const std::filesystem::path imagePath = std::filesystem::u8path(path);
        light = FileResourceLoader::LoadEnvironment(imagePath.is_absolute() ? imagePath : ContentRoot_ / imagePath,
                                                    intensity, rotationRadians);
    }
    else
    {
        light = RayTracing::PrepareEnvironmentDistribution(light).Light;
    }
    Scene_.Environment = std::move(light);
    Scene_.EnvironmentPath = path;
    Scene_.Revision = ++SceneRevision_;
    InvalidateAndRender();
}

void EditorCore::SetCameraLens(const RayTracing::CameraLens& lens)
{
    if (ActiveDemoLoad_)
        throw std::runtime_error("Wait for scene loading before editing the camera");
    std::string error;
    if (!RayTracing::ValidateCameraLens(lens, error))
        throw std::invalid_argument(error);
    if (Scene_.SceneCamera.Lens == lens)
        return;
    Scene_.SceneCamera.Lens = lens;
    if (lens.Radius > 0)
    {
        Settings_.TemporalPreview = false;
        Settings_.Reconstruction.GeometryGuidance = false;
    }
    ++Scene_.CameraRevision;
    InvalidateAndRender();
}

void EditorCore::SetCameraPixelAspect(float pixelAspect)
{
    if (ActiveDemoLoad_)
    {
        throw std::runtime_error("Wait for scene loading before editing the camera");
    }
    std::string error;
    if (!RayTracing::ValidateCameraPixelAspect(pixelAspect, error))
    {
        throw std::invalid_argument(error);
    }
    if (Scene_.SceneCamera.PixelAspectRatio == pixelAspect)
    {
        return;
    }
    Scene_.SceneCamera.PixelAspectRatio = pixelAspect;
    ++Scene_.CameraRevision;
    InvalidateCameraAndRender();
}

void EditorCore::SetCameraMotion(const RayTracing::MotionData::Exposure& motion)
{
    if (ActiveDemoLoad_)
        throw std::runtime_error("Wait for scene loading before editing the camera");
    std::string error;
    if (!RayTracing::ValidateCameraMotion(motion, error))
        throw std::invalid_argument(error);
    if (Scene_.SceneCamera.Motion == motion)
        return;
    Scene_.SceneCamera.Motion = motion;
    if (motion.Enabled)
    {
        Settings_.TemporalPreview = false;
        Settings_.Reconstruction.GeometryGuidance = false;
    }
    ++Scene_.CameraRevision;
    InvalidateAndRender();
}

void EditorCore::SetTemporalPreview(bool enabled, const RayTracing::TemporalOptions& options)
{
    std::string error;
    if (!RayTracing::ValidateTemporalOptions(options, error))
        throw std::invalid_argument(error);
    if (enabled && (!FindDescriptor(SelectedBackend_).TransportBackend ||
                    Scene_.SceneCamera.Lens.Radius != 0 || Scene_.SceneCamera.Motion.Enabled || HasObjectMotion(Scene_) ||
                    Settings_.Reconstruction.Filter != RayTracing::ReconstructionFilter::None ||
                    Settings_.Medium.Enabled))
        throw std::invalid_argument("Temporal preview requires a stationary pinhole ray-traced view without object motion, spatial filtering or participating media");
    if (Settings_.TemporalPreview == enabled && Settings_.Temporal == options)
        return;
    Settings_.TemporalPreview = enabled;
    Settings_.Temporal = options;
    if (std::shared_ptr<IRenderAdapter> adapter = FindAdapter(SelectedBackend_))
        adapter->ResetTemporalHistory();
    InvalidateAndRender();
}

void EditorCore::SetMicropolygons(const RayTracing::MicropolygonOptions& options)
{
    std::string error;
    if (!RayTracing::ValidateMicropolygonOptions(options, error))
        throw std::invalid_argument(error);
    if (Settings_.Micropolygons == options)
        return;
    Settings_.Micropolygons = options;
    InvalidateAndRender();
}

void EditorCore::SetPreviewIntegrator(
    RayTracing::Algorithm integrator, std::uint32_t samples, std::uint32_t bounces,
    RayTracing::TransportOptions transport, RayTracing::SampleSequence sampling,
    RayTracing::AdaptiveOptions adaptive, RayTracing::AccelerationType acceleration,
    RayTracing::BvhBuildPolicy bvhPolicy, RayTracing::GeometryMode geometry,
    RayTracing::MetropolisOptions metropolis, RayTracing::PhotonMappingOptions photons,
    RayTracing::ProgressivePhotonOptions progressivePhotons, RayTracing::VertexConnectionMergingOptions vcm,
    RayTracing::PointGiOptions pointGi, RayTracing::ReconstructionOptions reconstruction, uint32_t samplingSeed,
    RayTracing::MediumOptions medium, RayTracing::RadiometryMode radiometry)
{
    samples = std::clamp(samples, 1U, 64U);
    bounces = std::min(bounces, 16U);
    std::string error;
    if (!RayTracing::ValidateTransportOptions(integrator, transport, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidateCameraMotionSupport(integrator, Scene_.SceneCamera.Motion, error))
        throw std::invalid_argument(error);
    if (HasObjectMotion(Scene_) && (!RayTracing::SupportsMotionBlur(integrator) || geometry != RayTracing::GeometryMode::Instanced))
        throw std::invalid_argument("Object motion requires Path or Distributed Ray Tracing and instanced geometry");
    if (!RayTracing::ValidateRadiometry(integrator, radiometry, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidateAdaptiveOptions(integrator, adaptive, samples, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidateMediumOptions(integrator, medium, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidateMetropolisOptions(metropolis, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidatePhotonMappingOptions(photons, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidateProgressivePhotonOptions(progressivePhotons, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidateVertexConnectionMergingOptions(vcm, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidatePointGiOptions(pointGi, error))
        throw std::invalid_argument(error);
    if (!RayTracing::ValidateReconstructionSupport(BuildOfflineCamera(Scene_), HasObjectMotion(Scene_),
                                                   reconstruction, medium, error))
        throw std::invalid_argument(error);
    if (adaptive.DenoiserAware && reconstruction.Filter != RayTracing::ReconstructionFilter::SpatialAtrous)
        throw std::invalid_argument("Denoiser-aware allocation requires spatial reconstruction");
    if (integrator == RayTracing::Algorithm::MetropolisLightTransport && sampling != RayTracing::SampleSequence::Independent)
        throw std::invalid_argument("MLT requires independent primary samples");
    if (!RayTracing::ValidateAcceleration({acceleration, bvhPolicy}, error))
        throw std::invalid_argument(error);
    if (!RayTracing::FindSampler(sampling))
        throw std::invalid_argument("Unknown sampling sequence");
    if (!RayTracing::GeometryModeKey(geometry))
        throw std::invalid_argument("Unknown geometry mode");
    if (Settings_.Integrator == integrator && Settings_.Radiometry == radiometry && Settings_.PreviewSamples == samples &&
        Settings_.MaxBounces == bounces && Settings_.Transport == transport &&
        Settings_.Sampling == sampling && Settings_.SamplingSeed == samplingSeed && Settings_.Adaptive == adaptive &&
        Settings_.Acceleration == acceleration && Settings_.BvhPolicy == bvhPolicy &&
        Settings_.Geometry == geometry && Settings_.Metropolis == metropolis &&
        Settings_.Photons == photons && Settings_.ProgressivePhotons == progressivePhotons &&
        Settings_.Vcm == vcm && Settings_.PointGi == pointGi && Settings_.Reconstruction == reconstruction && Settings_.Medium == medium)
        return;
    Settings_.Integrator = integrator;
    Settings_.Radiometry = radiometry;
    Settings_.Transport = transport;
    Settings_.Sampling = sampling;
    Settings_.SamplingSeed = samplingSeed;
    Settings_.Adaptive = adaptive;
    Settings_.Medium = medium;
    Settings_.Metropolis = metropolis;
    Settings_.Photons = photons;
    Settings_.ProgressivePhotons = progressivePhotons;
    Settings_.Vcm = vcm;
    Settings_.PointGi = pointGi;
    Settings_.Reconstruction = reconstruction;
    if (reconstruction.Filter != RayTracing::ReconstructionFilter::None || medium.Enabled)
        Settings_.TemporalPreview = false;
    Settings_.Acceleration = acceleration;
    Settings_.BvhPolicy = bvhPolicy;
    Settings_.Geometry = geometry;
    Settings_.PreviewSamples = samples;
    Settings_.MaxBounces = bounces;
    InvalidateAndRender();
}

void EditorCore::ResizeViewport(std::uint32_t width, std::uint32_t height)
{
    if (width == 0 || height == 0)
    {
        throw std::invalid_argument("The editor viewport must have non-zero dimensions");
    }
    if (Settings_.Width != width || Settings_.Height != height)
    {
        Settings_.Width = width;
        Settings_.Height = height;
        InvalidateAndRender();
    }
}

void EditorCore::SelectNode(SceneNodeId node)
{
    if (node != 0)
    {
        const auto found = std::find_if(
            Scene_.Nodes.begin(),
            Scene_.Nodes.end(),
            [node](const SceneNode& candidate)
            {
                return candidate.Id == node && candidate.Selectable;
            });
        if (found == Scene_.Nodes.end())
        {
            return;
        }
    }
    if (Settings_.SelectedNode != node)
    {
        Settings_.SelectedNode = node;
        InvalidateAndRender();
    }
}

void EditorCore::HandleViewportPointer(float x, float y, const Rect& viewportBounds)
{
    if (!PickHandler_ || viewportBounds.Width <= 0.0f || viewportBounds.Height <= 0.0f ||
        !viewportBounds.Contains(x, y) || !HasLoadedSelectedDemo())
    {
        return;
    }
    PickRequest request;
    request.ViewportX = x - viewportBounds.X;
    request.ViewportY = y - viewportBounds.Y;
    request.ViewportWidth = viewportBounds.Width;
    request.ViewportHeight = viewportBounds.Height;
    request.NormalizedX = request.ViewportX / viewportBounds.Width;
    request.NormalizedY = request.ViewportY / viewportBounds.Height;

    ++PickRequest_;
    RetirePickJob();
    const std::shared_ptr<const SceneSnapshot> scene =
        std::make_shared<SceneSnapshot>(Scene_);
    const PickHandler handler = PickHandler_;
    std::unique_ptr<PickJob> job = std::make_unique<PickJob>();
    job->Request = PickRequest_;
    job->DemoRequest = AppliedDemoRequest_;
    try
    {
        job->Future = std::async(
            std::launch::async,
            [handler, scene, request]() { return handler(*scene, request); });
    }
    catch (const std::exception& exception)
    {
        StatusText_ = std::string("Pick failed: ") + exception.what();
        return;
    }
    catch (...)
    {
        StatusText_ = "Pick failed: could not start background work";
        return;
    }
    ActivePickJob_ = std::move(job);
}

void EditorCore::SetCameraMovementKey(char key, bool down) noexcept
{
    switch (static_cast<char>(std::tolower(static_cast<unsigned char>(key))))
    {
    case 'w': CameraMovementKeys_[0] = down; break;
    case 'a': CameraMovementKeys_[1] = down; break;
    case 's': CameraMovementKeys_[2] = down; break;
    case 'd': CameraMovementKeys_[3] = down; break;
    default: break;
    }
}

void EditorCore::HandleCameraPointer(float x, float y, bool rotateButtonDown)
{
    if (!rotateButtonDown || !HasLoadedSelectedDemo())
    {
        CameraPointerActive_ = false;
        return;
    }
    if (!CameraPointerActive_)
    {
        CameraPointerActive_ = true;
        PreviousCameraPointerX_ = x;
        PreviousCameraPointerY_ = y;
        return;
    }

    const float deltaX = x - PreviousCameraPointerX_;
    const float deltaY = y - PreviousCameraPointerY_;
    PreviousCameraPointerX_ = x;
    PreviousCameraPointerY_ = y;
    if (deltaX == 0.0f && deltaY == 0.0f)
    {
        return;
    }

    Camera& camera = Scene_.SceneCamera;
    if (Scene_.Demo == DemoId::ImportedModel)
    {
        const Float3 offset = Subtract(camera.Position, camera.Target);
        const float radius = Length(offset);
        if (radius <= 1.0e-6f)
            return;
        const float yaw = std::atan2(offset.X, offset.Z) - deltaX * 0.01f;
        const float pitch = std::clamp(
            std::asin(std::clamp(offset.Y / radius, -1.0f, 1.0f)) - deltaY * 0.01f,
            -1.5f, 1.5f);
        const float horizontalRadius = radius * std::cos(pitch);
        camera.Position = {
            camera.Target.X + std::sin(yaw) * horizontalRadius,
            camera.Target.Y + std::sin(pitch) * radius,
            camera.Target.Z + std::cos(yaw) * horizontalRadius};
        ++Scene_.CameraRevision;
        InvalidateCameraAndRender();
        return;
    }
    const Float3 direction = Subtract(camera.Target, camera.Position);
    const float radius = Length(direction);
    if (radius <= 1.0e-6f)
    {
        return;
    }
    float yaw = std::atan2(direction.X, direction.Z) - deltaX * 0.01f;
    float pitch = std::asin(std::clamp(direction.Y / radius, -1.0f, 1.0f));
    pitch = std::clamp(pitch - deltaY * 0.01f, -1.5f, 1.5f);
    const float horizontalRadius = radius * std::cos(pitch);
    camera.Target = {
        camera.Position.X + std::sin(yaw) * horizontalRadius,
        camera.Position.Y + std::sin(pitch) * radius,
        camera.Position.Z + std::cos(yaw) * horizontalRadius};
    ++Scene_.CameraRevision;
    InvalidateCameraAndRender();
}

void EditorCore::ClearCameraInput() noexcept
{
    CameraMovementKeys_.fill(false);
    CameraPointerActive_ = false;
}

void EditorCore::Tick(float deltaSeconds)
{
    CollectFinishedDemoLoad();
    CollectFinishedPick();
    CollectFinishedJobs();
    CollectRetiredJobs();
    CollectRetiredPicks();
    if (NextAnimatedPreviewAt_ && !ActiveJob_ && !ActiveDemoLoad_ &&
        HasLoadedSelectedDemo() && std::chrono::steady_clock::now() >= *NextAnimatedPreviewAt_)
    {
        NextAnimatedPreviewAt_.reset();
        StartRender();
    }
    UpdateProgressText();
    UpdateProgressImage();

    if (!HasLoadedSelectedDemo())
    {
        return;
    }
    const bool cameraChanged = UpdateCameraMovement(std::max(deltaSeconds, 0.0f));
    if (cameraChanged)
        InvalidateCameraAndRender();
}

bool EditorCore::HasPreviewInProgress() const noexcept
{
    return ActiveDemoLoad_ != nullptr || ActiveJob_ != nullptr || (RenderDirty_ && !RetiredJobs_.empty());
}

void EditorCore::UpdateProgressText()
{
    if (ActiveDemoLoad_)
    {
        StatusText_ = "Loading " + DemoName(ActiveDemoLoad_->Demo) + " scene and assets" +
                      ElapsedText(ActiveDemoLoad_->StartedAt);
    }
    else if (ActiveJob_ && ActiveJob_->Progress)
    {
        const bool dxr = ActiveJob_->BackendId == "renderer.dxr";
        const RayTracing::RenderProgressStage stage = ActiveJob_->Progress->Get();
        StatusText_ = "Step " + std::to_string(PreviewStageNumber(stage, dxr)) +
                      (dxr ? "/8: " : "/6: ") + PreviewStageName(stage, dxr) +
                      ElapsedText(ActiveJob_->StartedAt);
    }
    else if (RenderDirty_ && !RetiredJobs_.empty())
    {
        const RenderJob& previous = *RetiredJobs_.front();
        const RayTracing::RenderProgressStage stage = previous.Progress
            ? previous.Progress->Get() : RayTracing::RenderProgressStage::Queued;
        StatusText_ = std::string("Stopping previous preview: ") +
                      PreviewStageName(stage, previous.BackendId == "renderer.dxr") +
                      ElapsedText(previous.StartedAt);
    }
}

void EditorCore::UpdateProgressImage()
{
    const bool active = HasPreviewInProgress();
    const bool needsFirstFrame = !ViewportImage_.IsValid() ||
        ViewportBackend_ != SelectedBackend_ || ViewportGeneration_ != Generation_;
    const bool showStatus = needsFirstFrame && (active ||
        (!StatusText_.empty() && StatusText_.rfind("Frame completed with ", 0) != 0));
    if (!showStatus)
    {
        if (ProgressImage_.IsValid())
        {
            ProgressImage_ = {};
            ProgressImageStatus_.clear();
            ++ViewportRevision_;
        }
        return;
    }

    const std::uint64_t milliseconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    const std::uint32_t phase = active ? static_cast<std::uint32_t>((milliseconds / 250U) % 8U) : 0U;
    if (ProgressImage_.IsValid() && ProgressImage_.Width == Settings_.Width &&
        ProgressImage_.Height == Settings_.Height && ProgressImageStatus_ == StatusText_ &&
        ProgressImagePhase_ == phase && ProgressImageActive_ == active)
    {
        return;
    }

    ProgressImage_ = BuildPreviewProgressImage(
        ViewportImage_, Settings_.Width, Settings_.Height, StatusText_, active, phase);
    ProgressImageStatus_ = StatusText_;
    ProgressImagePhase_ = phase;
    ProgressImageActive_ = active;
    ++ViewportRevision_;
}

bool EditorCore::UpdateCameraMovement(float deltaSeconds)
{
    if (deltaSeconds <= 0.0f ||
        std::none_of(
            CameraMovementKeys_.begin(),
            CameraMovementKeys_.end(),
            [](bool down) { return down; }))
    {
        return false;
    }

    Camera& camera = Scene_.SceneCamera;
    Float3 viewForward = Subtract(camera.Target, camera.Position);
    const float viewForwardLength = Length(viewForward);
    if (viewForwardLength > 1.0e-6f)
    {
        viewForward.X /= viewForwardLength;
        viewForward.Y /= viewForwardLength;
        viewForward.Z /= viewForwardLength;
    }
    else
    {
        viewForward = {0.0f, 0.0f, 1.0f};
    }

    Float3 planarForward = viewForward;
    planarForward.Y = 0.0f;
    const float planarForwardLength = Length(planarForward);
    if (planarForwardLength > 1.0e-6f)
    {
        planarForward.X /= planarForwardLength;
        planarForward.Z /= planarForwardLength;
    }
    else
    {
        planarForward = {0.0f, 0.0f, 1.0f};
    }

    Float3 movement;
    if (CameraMovementKeys_[0])
    {
        movement.X += viewForward.X;
        movement.Y += viewForward.Y;
        movement.Z += viewForward.Z;
    }
    if (CameraMovementKeys_[2])
    {
        movement.X -= viewForward.X;
        movement.Y -= viewForward.Y;
        movement.Z -= viewForward.Z;
    }
    if (CameraMovementKeys_[1])
    {
        movement.X += planarForward.Z;
        movement.Z -= planarForward.X;
    }
    if (CameraMovementKeys_[3])
    {
        movement.X -= planarForward.Z;
        movement.Z += planarForward.X;
    }
    const float movementLength = Length(movement);
    if (movementLength <= 1.0e-6f)
    {
        return false;
    }

    const float radius = std::max(Length(Subtract(camera.Position, camera.Target)), 1.0e-4f);
    const float distance = radius * 1.5f * deltaSeconds;
    movement.X *= distance / movementLength;
    movement.Y *= distance / movementLength;
    movement.Z *= distance / movementLength;
    Translate(camera.Target, movement);
    Translate(camera.Position, movement);
    ++Scene_.CameraRevision;
    return true;
}

void EditorCore::RequestRender()
{
    ++Generation_;
    RenderDirty_ = false;
    NextAnimatedPreviewAt_.reset();
    RetireActiveJob();
    if (ActiveDemoLoad_)
    {
        PendingRenderAfterLoad_ = true;
        StatusText_ = LoadingStatus(SelectedDemo_, true);
        return;
    }
    if (!HasLoadedSelectedDemo())
    {
        return;
    }
    StartRender();
}

std::vector<BackendDescriptor> EditorCore::Backends() const
{
    std::vector<BackendDescriptor> result;
    result.reserve(Adapters_.size());
    const std::vector<BackendDescriptor>& catalog = StandardBackendCatalog();
    for (const BackendDescriptor& descriptor : catalog)
    {
        const auto adapter = Adapters_.find(descriptor.Id);
        if (descriptor.SupportsPreview() && adapter != Adapters_.end() && adapter->second->IsAvailable())
        {
            result.push_back(adapter->second->Descriptor());
        }
    }
    for (const std::pair<const std::string, std::shared_ptr<IRenderAdapter>>& entry : Adapters_)
    {
        const std::string& id = entry.first;
        const std::shared_ptr<IRenderAdapter>& adapter = entry.second;
        if (!adapter->Descriptor().SupportsPreview() || !adapter->IsAvailable())
        {
            continue;
        }
        const auto found = std::find_if(
            result.begin(),
            result.end(),
            [&id](const BackendDescriptor& descriptor) { return descriptor.Id == id; });
        if (found == result.end())
        {
            result.push_back(adapter->Descriptor());
        }
    }
    return result;
}

void EditorCore::InvalidateAndRender()
{
    ++Generation_;
    RenderDirty_ = false;
    NextAnimatedPreviewAt_.reset();
    RetireActiveJob();
    if (ActiveDemoLoad_)
    {
        StatusText_ = LoadingStatus(SelectedDemo_, PendingRenderAfterLoad_);
        return;
    }
    if (!HasLoadedSelectedDemo())
    {
        return;
    }
    StartRender();
}

void EditorCore::InvalidateCameraAndRender()
{
    if (ActiveDemoLoad_ || !HasLoadedSelectedDemo())
    {
        return;
    }
    if (ActiveJob_)
    {
        RenderDirty_ = true;
        return;
    }
    StartRender();
}

void EditorCore::StartRender()
{
    if (ActiveDemoLoad_ || !HasLoadedSelectedDemo())
    {
        return;
    }
    if (ActiveJob_)
    {
        RenderDirty_ = true;
        return;
    }
    NextAnimatedPreviewAt_.reset();
    const std::shared_ptr<IRenderAdapter> adapter = FindAdapter(SelectedBackend_);
    if (!adapter)
    {
        StatusText_ = "No realtime preview is available; offline workers remain available";
        return;
    }
    const BackendDescriptor descriptor = adapter->Descriptor();
    if (Scene_.SceneCamera.Lens.Radius > 0 && !descriptor.TransportBackend)
    {
        StatusText_ = "Depth of field requires a ray-traced preview";
        return;
    }
    for (const Arvo::Editor::Material& material : Scene_.Materials)
    {
        if (material.Scattering.Model == RayTracing::MaterialModel::Legacy)
            continue;
        if (!descriptor.TransportBackend)
        {
            // Raster previews evaluate the physical material set natively, so
            // they are not restricted to the Cornell Box's authored materials.
            if (descriptor.PhysicalMaterialShading)
                continue;
            StatusText_ = "Physical materials require a raster or ray-traced preview";
            return;
        }
        std::string error;
        if (!RayTracing::ValidateMaterialSupport(material.Scattering, *descriptor.TransportBackend,
                                                descriptor.Id == "renderer.dxr"
                                                    ? RayTracing::Algorithm::PathTracing : Settings_.Integrator, error))
        {
            StatusText_ = material.Name + ": " + error;
            return;
        }
    }
    if (HasBlockingRetiredRenderJob(SelectedBackend_, descriptor.Domain))
    {
        RenderDirty_ = true;
        StatusText_ = "Waiting for the previous render frame to stop...";
        return;
    }
    RenderRequest request;
    request.Scene = std::make_shared<SceneSnapshot>(Scene_);
    request.Progress = std::make_shared<RayTracing::RenderProgress>();
    request.Settings = Settings_;
    request.Generation = Generation_;

    std::unique_ptr<RenderJob> job = std::make_unique<RenderJob>();
    job->Generation = Generation_;
    job->BackendId = SelectedBackend_;
    job->Domain = descriptor.Domain;
    job->Progress = request.Progress;
    job->StartedAt = std::chrono::steady_clock::now();
    const CancellationToken token = job->Cancellation.Token();
    try
    {
        job->Future = std::async(
            std::launch::async,
            [adapter, request = std::move(request), token]() mutable
            {
                if (token.IsCancellationRequested())
                {
                    return RenderResult{RenderStatus::Cancelled};
                }
                try
                {
                    return adapter->Render(request, token);
                }
                catch (const std::exception& exception)
                {
                    RenderResult result;
                    result.Status = RenderStatus::Failed;
                    result.Error = exception.what();
                    return result;
                }
                catch (...)
                {
                    RenderResult result;
                    result.Status = RenderStatus::Failed;
                    result.Error = "Unknown renderer exception";
                    return result;
                }
            });
    }
    catch (const std::exception& exception)
    {
        StatusText_ = std::string("Render could not start: ") + exception.what();
        return;
    }
    catch (...)
    {
        StatusText_ = "Render could not start: background worker creation failed";
        return;
    }
    StatusText_ = RenderingStatus(descriptor);
    ActiveJob_ = std::move(job);
}

void EditorCore::RetireActiveJob()
{
    if (!ActiveJob_)
    {
        return;
    }
    ActiveJob_->Cancellation.Cancel();
    RetiredJobs_.push_back(std::move(ActiveJob_));
}

void EditorCore::CollectFinishedJobs()
{
    if (!ActiveJob_ || !IsReady(ActiveJob_->Future))
    {
        return;
    }

    std::unique_ptr<RenderJob> completed = std::move(ActiveJob_);
    RenderResult result;
    try
    {
        result = completed->Future.get();
    }
    catch (const std::exception& exception)
    {
        result.Status = RenderStatus::Failed;
        result.Error = exception.what();
    }
    catch (...)
    {
        result.Status = RenderStatus::Failed;
        result.Error = "Unknown renderer future exception";
    }
    ApplyResult(std::move(result), *completed);

    if (RenderDirty_)
    {
        RenderDirty_ = false;
        StartRender();
    }
}

void EditorCore::CollectRetiredJobs()
{
    auto iterator = RetiredJobs_.begin();
    while (iterator != RetiredJobs_.end())
    {
        RenderJob& job = **iterator;
        if (!IsReady(job.Future))
        {
            ++iterator;
            continue;
        }
        try
        {
            job.Future.get();
        }
        catch (...)
        {
            // Results from retired generations are intentionally discarded.
        }
        iterator = RetiredJobs_.erase(iterator);
    }
    if (!ActiveJob_ && RenderDirty_ && HasLoadedSelectedDemo())
    {
        const std::shared_ptr<IRenderAdapter> selectedAdapter = FindAdapter(SelectedBackend_);
        const RenderDomain selectedDomain = selectedAdapter ? selectedAdapter->Descriptor().Domain
                                                           : RenderDomain::RealtimeRenderer;
        if (!HasBlockingRetiredRenderJob(SelectedBackend_, selectedDomain))
        {
            RenderDirty_ = false;
            StartRender();
        }
    }
}

bool EditorCore::HasBlockingRetiredRenderJob(
    const std::string& backendId,
    RenderDomain domain) const noexcept
{
    return std::any_of(
        RetiredJobs_.begin(),
        RetiredJobs_.end(),
        [&backendId, domain](const std::unique_ptr<RenderJob>& job)
        {
            return job->BackendId == backendId ||
                (job->Domain == RenderDomain::RealtimeRenderer &&
                 domain == RenderDomain::RealtimeRenderer);
        });
}

void EditorCore::StartDemoLoad(DemoId demo)
{
    std::unique_ptr<DemoLoadJob> job = std::make_unique<DemoLoadJob>();
    job->Demo = demo;
    job->Request = DemoRequest_;
    job->StartedAt = std::chrono::steady_clock::now();
    const DemoCatalog catalog = Demos_;
    const std::string importedPath = ImportedModelPath_;
    try
    {
        job->Future = std::async(
            std::launch::async,
            [catalog, demo, importedPath]() mutable
            {
                DemoLoadResult result;
                try
                {
                    result.Scene = demo == DemoId::ImportedModel
                        ? catalog.LoadModelFile(importedPath) : catalog.Load(demo);
                }
                catch (const std::exception& exception)
                {
                    result.Error = exception.what();
                }
                catch (...)
                {
                    result.Error = "Unknown scene loading exception";
                }
                return result;
            });
    }
    catch (const std::exception& exception)
    {
        StatusText_ = std::string("Scene load failed: ") + exception.what();
        return;
    }
    catch (...)
    {
        StatusText_ = "Scene load failed: could not start background work";
        return;
    }
    StatusText_ = LoadingStatus(demo, PendingRenderAfterLoad_);
    ActiveDemoLoad_ = std::move(job);
}

void EditorCore::CollectFinishedDemoLoad()
{
    if (!ActiveDemoLoad_ || !IsReady(ActiveDemoLoad_->Future))
    {
        return;
    }
    std::unique_ptr<DemoLoadJob> completed = std::move(ActiveDemoLoad_);
    DemoLoadResult result;
    try
    {
        result = completed->Future.get();
    }
    catch (const std::exception& exception)
    {
        result.Error = exception.what();
    }
    catch (...)
    {
        result.Error = "Unknown scene loading future exception";
    }
    if (completed->Demo != SelectedDemo_ || completed->Request != DemoRequest_)
    {
        StartDemoLoad(SelectedDemo_);
        return;
    }
    if (!result.Error.empty() || result.Scene.Demo != completed->Demo)
    {
        PendingRenderAfterLoad_ = false;
        StatusText_ = result.Error.empty()
            ? "Scene load failed: loader returned the wrong demo"
            : "Scene load failed: " + result.Error;
        return;
    }

    Scene_ = std::move(result.Scene);
    Scene_.Revision = ++SceneRevision_;
    AppliedDemoRequest_ = DemoRequest_;
    Settings_.SelectedNode = 0;
    PendingRenderAfterLoad_ = false;
    StartRender();
}

void EditorCore::RetirePickJob()
{
    if (ActivePickJob_)
    {
        RetiredPickJobs_.push_back(std::move(ActivePickJob_));
    }
}

void EditorCore::CollectFinishedPick()
{
    if (!ActivePickJob_ || !IsReady(ActivePickJob_->Future))
    {
        return;
    }
    std::unique_ptr<PickJob> completed = std::move(ActivePickJob_);
    SceneNodeId node = 0;
    std::string error;
    try
    {
        node = completed->Future.get();
    }
    catch (const std::exception& exception)
    {
        error = exception.what();
    }
    catch (...)
    {
        error = "Unknown picking future exception";
    }
    if (completed->Request != PickRequest_ ||
        completed->DemoRequest != AppliedDemoRequest_ || !HasLoadedSelectedDemo())
    {
        return;
    }
    if (!error.empty())
    {
        StatusText_ = "Pick failed: " + error;
        return;
    }
    SelectNode(node);
}

void EditorCore::CollectRetiredPicks()
{
    auto iterator = RetiredPickJobs_.begin();
    while (iterator != RetiredPickJobs_.end())
    {
        if (!IsReady((*iterator)->Future))
        {
            ++iterator;
            continue;
        }
        DrainFuture((*iterator)->Future);
        iterator = RetiredPickJobs_.erase(iterator);
    }
}

bool EditorCore::HasLoadedSelectedDemo() const noexcept
{
    return ActiveDemoLoad_ == nullptr && AppliedDemoRequest_ == DemoRequest_ &&
        Scene_.Demo == SelectedDemo_;
}

std::optional<float> EditorCore::PreviewFramesPerSecond() const noexcept
{
    if (ViewportGeneration_ != Generation_ || PreviewFrameSeconds_ <= 0)
    {
        return std::nullopt;
    }
    if (!ActiveJob_ && !NextAnimatedPreviewAt_ && !RenderDirty_ &&
        std::chrono::steady_clock::now() - LastPreviewFrameAt_ >= std::chrono::seconds(1))
    {
        return 0.0f;
    }
    return 1.0f / PreviewFrameSeconds_;
}

void EditorCore::ApplyResult(RenderResult result, const RenderJob& job)
{
    if (job.Generation != Generation_ || job.BackendId != SelectedBackend_)
    {
        return;
    }
    switch (result.Status)
    {
    case RenderStatus::Completed:
    {
        if (!result.Output.IsValid())
        {
            StatusText_ = "Renderer returned an invalid image";
            return;
        }
        // Allocate labels before committing adapter state. After acceptance,
        // publishing the image and its labels consists only of noexcept moves.
        std::string acceptedBackend = job.BackendId;
        std::string acceptedStatus = "Frame completed with " + FindDescriptor(job.BackendId).DisplayName;
        if (result.Accept)
        {
            try
            {
                if (!result.Accept())
                {
                    StatusText_ = "Superseded temporal frame discarded";
                    return;
                }
            }
            catch (const std::exception& error)
            {
                StatusText_ = std::string("Frame acceptance failed: ") + error.what();
                return;
            }
            catch (...)
            {
                StatusText_ = "Frame acceptance failed: unknown exception";
                return;
            }
        }
        ViewportImage_ = std::move(result.Output);
        ProgressImageStatus_.clear();
        ViewportBackend_ = std::move(acceptedBackend);
        const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
        // Count accepted preview images and include the gap between jobs, but
        // exclude time spent idle between isolated renders or scene changes.
        if (ViewportGeneration_ == job.Generation &&
            job.StartedAt - LastPreviewFrameAt_ < std::chrono::milliseconds(250))
        {
            const float interval = std::chrono::duration<float>(now - LastPreviewFrameAt_).count();
            // Limit the influence of a cold first frame or a short stall.
            const float previous = std::clamp(PreviewFrameSeconds_, 0.5f * interval, 2 * interval);
            PreviewFrameSeconds_ = 0.75f * previous + 0.25f * interval;
        }
        else
        {
            PreviewFrameSeconds_ = std::chrono::duration<float>(now - job.StartedAt).count();
        }
        LastPreviewFrameAt_ = now;
        ViewportGeneration_ = job.Generation;
        ++ViewportRevision_;
        if (result.ContinueRendering)
        {
            if (Scene_.Demo == DemoId::StanfordDragon && !RenderDirty_)
            {
                NextAnimatedPreviewAt_ = now + DragonPreviewInterval;
            }
            else
            {
                RenderDirty_ = true;
            }
        }
        StatusText_ = std::move(acceptedStatus);
        break;
    }
    case RenderStatus::Cancelled:
        StatusText_ = "Render cancelled";
        break;
    case RenderStatus::Failed:
        StatusText_ = result.Error.empty() ? "Render failed" : "Render failed: " + result.Error;
        break;
    }
}

std::shared_ptr<IRenderAdapter> EditorCore::FindAdapter(const std::string& id) const
{
    const auto found = Adapters_.find(id);
    return found == Adapters_.end() ? nullptr : found->second;
}

BackendDescriptor EditorCore::FindDescriptor(const std::string& id) const
{
    const std::shared_ptr<IRenderAdapter> adapter = FindAdapter(id);
    if (adapter)
    {
        if (!adapter->IsAvailable())
        {
            throw std::invalid_argument(
                "Editor render backend is unavailable: " + id);
        }
        return adapter->Descriptor();
    }
    const std::vector<BackendDescriptor>& descriptors = StandardBackendCatalog();
    const auto found = std::find_if(
        descriptors.begin(),
        descriptors.end(),
        [&id](const BackendDescriptor& descriptor) { return descriptor.Id == id; });
    if (found == descriptors.end())
    {
        throw std::invalid_argument("Unknown editor render backend: " + id);
    }
    throw std::invalid_argument(
        "Editor render backend is unavailable on this platform or device: " + id);
}

} // namespace Arvo::Editor
