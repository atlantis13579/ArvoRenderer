#include "Distributed/Distributed.h"
#include "Distributed/Http.h"
#include "Distributed/LocalWorkers.h"
#include "Distributed/TransportBatch.h"
#include "Distributed/Protocol.h"
#include "Distributed/FilmTransfer.h"
#include "Distributed/MicropolygonTransfer.h"
#include "Renderer/MicropolygonPreparation.h"
#include "Renderer/Reconstruction.h"
#include "Core/Paths.h"
#include "Editor/Demos.hpp"
#include "Editor/ModuleAdapters.h"
#include "Editor/Resources.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <locale>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace Arvo::Distributed
{
namespace
{

using Clock = std::chrono::steady_clock;
constexpr std::size_t MaximumCachedInProcessScenes = 4;

std::string JobIdentifier()
{
    std::random_device random;
    return std::to_string(Clock::now().time_since_epoch().count()) + "-" +
        std::to_string(random()) + "-" + std::to_string(random());
}

std::string EffectiveToken(const std::string& endpoint, const std::string& configuredToken)
{
    if (!configuredToken.empty())
    {
        return configuredToken;
    }
    return LocalWorkers::LookupManagedToken(endpoint);
}

bool IsWorkerBusyResponse(const Http::Response& response)
{
    if (response.Status != 409)
    {
        return false;
    }
    std::string body = Http::Text(response.Body);
    std::transform(body.begin(), body.end(), body.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return body.find("busy") != std::string::npos && body.find("cancel") == std::string::npos;
}

bool RetryableResponse(const Http::Response& response)
{
    return IsWorkerBusyResponse(response) ||
           response.Status == 408 ||
           response.Status == 429 ||
           response.Status == 502 ||
           response.Status == 503 ||
           response.Status == 504;
}

std::chrono::milliseconds RetryDelay(uint32_t retry)
{
    const uint32_t shift = retry > 1u ? std::min(4u, retry - 1u) : 0u;
    return std::chrono::milliseconds(50u << shift);
}

void UpdateBackend(ServerProgress& server, const std::map<std::string, std::string>& fields,
                   const std::string& prefix = {})
{
    const auto backend = fields.find(prefix + "backend");
    if (backend != fields.end())
    {
        server.Backend = backend->second;
    }
    const auto compute = fields.find(prefix + "gpu_compute");
    const auto hardware = fields.find(prefix + "hardware_rt");
    const auto traversal = fields.find(prefix + "traversal");
    if (compute != fields.end() && hardware != fields.end() && traversal != fields.end())
    {
        server.GpuCompute = compute->second;
        server.HardwareRt = hardware->second;
        server.Traversal = traversal->second;
    }
}

void PopulateServerCapabilities(ServerProgress& server, const RayTracing::BackendInfo& info,
                                const std::string& traversal)
{
    server.Backend = OfflineBackendName(info.Type);
    server.GpuCompute = info.IsHardwareAccelerated ? "yes" : "no";
    server.HardwareRt = info.HardwareTraversal == RayTracing::TraversalBackend::Software
        ? "none" : OfflineTraversalName(info.HardwareTraversal);
    server.Traversal = traversal;
    server.NativeBackend = info.Type;
}

const char* DescribeProgressStage(RayTracing::RenderProgressStage stage, bool fullFrame)
{
    using S = RayTracing::RenderProgressStage;
    switch (stage)
    {
    case S::Queued:
        return "Queued";
    case S::PreparingScene:
        return "Preparing scene";
    case S::PreparingShaders:
        return "Preparing shaders";
    case S::PackingScene:
        return "Packing scene";
    case S::UploadingScene:
        return "Uploading scene";
    case S::BuildingAcceleration:
        return "Building acceleration";
    case S::Rendering:
        return fullFrame ? "Rendering full frame" : "Rendering tiles";
    case S::ReadingBack:
        return "Reading back film";
    case S::ConvertingImage:
        return "Converting image";
    case S::PreparingGuides:
        return "Capturing geometry guides";
    case S::Denoising:
        return "Spatial denoising";
    }
    return "Rendering";
}

double Utilization(const std::string& text)
{
    if (text.empty() ||
        std::isspace(static_cast<unsigned char>(text.front())) != 0 ||
        std::isspace(static_cast<unsigned char>(text.back())) != 0)
    {
        return -1.0;
    }
    std::istringstream stream(text);
    stream.imbue(std::locale::classic());
    double value = -1.0;
    stream >> value;
    if (!stream || stream.peek() != std::char_traits<char>::eof() ||
        !std::isfinite(value) || value < 0.0 || value > 100.0)
    {
        return -1.0;
    }
    return value;
}

std::string RequestBody(const RenderConfig& config, const std::string& id, const TransportBatch& tile)
{
    std::map<std::string, std::string> fields{
        {"version", Protocol::Version},
        {"job", id},
        {"scene", config.Scene},
        {"model", config.ModelPath},
        {"environment", config.EnvironmentPath},
        {"environment_intensity", Protocol::Number(config.EnvironmentIntensity)},
        {"environment_rotation", Protocol::Number(config.EnvironmentRotation)},
        {"backend", config.Backend},
        {"output", RenderOutputKey(config.Output)},
        {"algorithm", RayTracing::FindIntegrator(config.Integrator)->Key},
        {"radiometry", RayTracing::RadiometryKey(config.Radiometry)},
        {"sampler", RayTracing::FindSampler(config.Sampling)->Key},
        {"sampling_seed", std::to_string(config.SamplingSeed)},
        {"adaptive", config.Adaptive.Enabled ? "1" : "0"},
        {"medium", config.Medium.Enabled ? "1" : "0"},
        {"medium_min", Protocol::VectorText(config.Medium.Minimum)},
        {"medium_max", Protocol::VectorText(config.Medium.Maximum)},
        {"medium_absorption", Protocol::VectorText(config.Medium.Absorption)},
        {"medium_scattering", Protocol::VectorText(config.Medium.Scattering)},
        {"medium_g", Protocol::Number(config.Medium.Anisotropy)},
        {"adaptive_denoise", config.Adaptive.DenoiserAware ? "1" : "0"},
        {"adaptive_variance_floor", Protocol::Number(config.Adaptive.MinimumVarianceFraction)},
        {"denoiser", RayTracing::ReconstructionFilterKey(config.Reconstruction.Filter)},
        {"denoise_passes", std::to_string(config.Reconstruction.Passes)},
        {"denoise_noise", Protocol::Number(config.Reconstruction.NoiseScale)},
        {"denoise_relative", Protocol::Number(config.Reconstruction.RelativeColorScale)},
        {"denoise_absolute", Protocol::Number(config.Reconstruction.AbsoluteColorScale)},
        {"denoise_geometry", config.Reconstruction.GeometryGuidance ? "1" : "0"},
        {"denoise_normal", Protocol::Number(config.Reconstruction.NormalScale)},
        {"denoise_plane", Protocol::Number(config.Reconstruction.RelativePlaneScale)},
        {"pilot_samples", std::to_string(config.Adaptive.PilotSamples)},
        {"min_samples", std::to_string(config.Adaptive.MinimumSamples)},
        {"mlt_bootstrap", std::to_string(config.Metropolis.BootstrapSamples)},
        {"mlt_chains", std::to_string(config.Metropolis.ChainCount)},
        {"mlt_seed", std::to_string(config.Metropolis.Seed)},
        {"mlt_large_step", Protocol::Number(config.Metropolis.LargeStepProbability)},
        {"mlt_scale", Protocol::Number(config.Metropolis.MutationScale)},
        {"photon_paths", std::to_string(config.Photons.PhotonPaths)},
        {"photon_seed", std::to_string(config.Photons.Seed)},
        {"photon_radius", Protocol::Number(config.Photons.RadiusScale)},
        {"photon_caustics", config.Photons.Caustics ? "1" : "0"},
        {"photon_indirect", config.Photons.Indirect ? "1" : "0"},
        {"ppm_paths", std::to_string(config.ProgressivePhotons.PathsPerPass)},
        {"ppm_seed", std::to_string(config.ProgressivePhotons.Seed)},
        {"ppm_radius", Protocol::Number(config.ProgressivePhotons.InitialRadiusScale)},
        {"ppm_alpha", Protocol::Number(config.ProgressivePhotons.Alpha)},
        {"ppm_caustics", config.ProgressivePhotons.Caustics ? "1" : "0"},
        {"ppm_indirect", config.ProgressivePhotons.Indirect ? "1" : "0"},
        {"vcm_paths", std::to_string(config.Vcm.LightPathsPerPass)},
        {"vcm_seed", std::to_string(config.Vcm.Seed)},
        {"vcm_radius", Protocol::Number(config.Vcm.InitialRadiusScale)},
        {"vcm_alpha", Protocol::Number(config.Vcm.Alpha)},
        {"point_area", Protocol::Number(config.PointGi.MaximumArea)},
        {"point_surfels", std::to_string(config.PointGi.MaximumSurfels)},
        {"point_direct", std::to_string(config.PointGi.DirectSamples)},
        {"point_gather", std::to_string(config.PointGi.GatherSamples)},
        {"point_seed", std::to_string(config.PointGi.Seed)},
        {"accel", RayTracing::FindAcceleration(config.Acceleration)->Key},
        {"bvh_build", RayTracing::BvhBuildKey(config.BvhPolicy)},
        {"geometry", RayTracing::GeometryModeKey(config.Geometry)},
        {"materials", Protocol::EncodeMaterials(config.Materials)},
        {"instance_motion", Protocol::EncodeInstanceMotions(config.InstanceMotions)},
        {"lens_radius", Protocol::Number(config.Camera.Lens.Radius)},
        {"focus_distance", Protocol::Number(config.Camera.Lens.FocusDistance)},
        {"camera_exposure", Protocol::EncodeCameraExposure(config.Camera.Motion)},
        {"relative_error", Protocol::Number(config.Adaptive.RelativeError)},
        {"absolute_error", Protocol::Number(config.Adaptive.AbsoluteError)},
        {"importance", config.Transport.ImportanceSampling ? "1" : "0"},
        {"nee", config.Transport.NextEventEstimation ? "1" : "0"},
        {"mis", RayTracing::MisKey(config.Transport.Mis)},
        {"roulette", config.Transport.RussianRoulette ? "1" : "0"},
        {"roulette_depth", std::to_string(config.Transport.RouletteStartDepth)},
        {"width", std::to_string(tile.Width)},
        {"height", std::to_string(tile.Height)},
        {"full_width", std::to_string(config.Width)},
        {"full_height", std::to_string(config.Height)},
        {"x", std::to_string(tile.X)},
        {"y", std::to_string(tile.Y)},
        {"samples", std::to_string(config.SamplesPerPixel)},
        {"bounces", std::to_string(config.MaxBounces)},
        {"shadows", config.ShadowsEnabled ? "1" : "0"},
        {"px", Protocol::Number(config.Camera.Position.X)},
        {"py", Protocol::Number(config.Camera.Position.Y)},
        {"pz", Protocol::Number(config.Camera.Position.Z)},
        {"tx", Protocol::Number(config.Camera.Target.X)},
        {"ty", Protocol::Number(config.Camera.Target.Y)},
        {"tz", Protocol::Number(config.Camera.Target.Z)},
        {"ux", Protocol::Number(config.Camera.Up.X)},
        {"uy", Protocol::Number(config.Camera.Up.Y)},
        {"uz", Protocol::Number(config.Camera.Up.Z)},
        {"fov", Protocol::Number(config.Camera.VerticalFieldOfViewDegrees)},
        {"pixel_aspect", Protocol::Number(config.Camera.PixelAspectRatio)}
    };
    if (tile.ExtentX > tile.Width || tile.ExtentY > tile.Height)
    {
        fields["batch_x"] = std::to_string(tile.OriginX);
        fields["batch_y"] = std::to_string(tile.OriginY);
        fields["batch_width"] = std::to_string(tile.ExtentX);
        fields["batch_height"] = std::to_string(tile.ExtentY);
    }
    if (config.Micropolygons.Enabled)
    {
        fields["micropolygons"] = EncodeMicropolygons(config.Micropolygons);
        if (config.DicingPlan)
        {
            fields["dicing_plan"] = EncodeDicingPlan(*config.DicingPlan);
        }
    }
    return Http::EncodeFields(fields);
}

RayTracing::RenderSettings BuildRenderSettings(const RenderConfig& config,
                                               uint32_t tileX,
                                               uint32_t tileY,
                                               uint32_t tileWidth,
                                               uint32_t tileHeight)
{
    RayTracing::RenderSettings settings;
    settings.Width = tileWidth;
    settings.Height = tileHeight;
    settings.FullWidth = config.Width;
    settings.FullHeight = config.Height;
    settings.TileX = tileX;
    settings.TileY = tileY;
    settings.Integrator = config.Integrator;
    settings.Radiometry = config.Radiometry;
    settings.Transport = config.Transport;
    settings.Sampling = config.Sampling;
    settings.SamplingSeed = config.SamplingSeed;
    settings.Adaptive = config.Adaptive;
    settings.Medium = config.Medium;
    settings.Micropolygons = config.Micropolygons;
    settings.DicingPlan = config.DicingPlan;
    settings.Reconstruction = config.Reconstruction;
    settings.Metropolis = config.Metropolis;
    settings.Photons = config.Photons;
    settings.ProgressivePhotons = config.ProgressivePhotons;
    settings.Vcm = config.Vcm;
    settings.PointGi = config.PointGi;
    settings.Acceleration = config.Acceleration;
    settings.BvhPolicy = config.BvhPolicy;
    settings.SamplesPerPixel = config.SamplesPerPixel;
    settings.MaxReflectionBounces = config.MaxBounces;
    settings.ShadowsEnabled = config.ShadowsEnabled;
    return settings;
}

struct PreparedInProcessScene
{
    std::shared_ptr<const RayTracing::Scene> Scene;
    std::uint64_t SceneHash = 0;
};

struct InProcessCacheState
{
    using SceneKey = std::pair<std::string, RayTracing::GeometryMode>;
    struct BaseEntry
    {
        std::shared_ptr<const RayTracing::Scene> Scene;
        std::uint64_t Hash = 0;
        std::string Stamp;
    };
    struct EditedEntry
    {
        std::string Key;
        std::shared_ptr<const RayTracing::Scene> Scene;
        std::uint64_t Hash = 0;
    };
    struct DicedEntry
    {
        std::shared_ptr<const RayTracing::Scene> Source;
        RayTracing::BackendType Backend = RayTracing::BackendType::CPU;
        std::string Key;
        RayTracing::MicropolygonResult Prepared;
    };

    std::mutex Mutex;
    std::map<SceneKey, BaseEntry> BaseScenes;
    std::deque<SceneKey> BaseOrder;
    std::map<SceneKey, EditedEntry> EditedScenes;
    std::weak_ptr<const RayTracing::Scene> LastLocalScene;
    std::uint64_t LastLocalSceneHash = 0;
    DicedEntry Diced;
};

InProcessCacheState& GetInProcessCache()
{
    static InProcessCacheState cache;
    return cache;
}

std::filesystem::path ResolveLocalDiskPath(const std::filesystem::path& contentRoot,
                                           const std::string& rawPath)
{
    const std::filesystem::path candidate = std::filesystem::u8path(rawPath);
    if (candidate.is_absolute())
    {
        return candidate;
    }
    std::error_code ec;
    const std::filesystem::path underContent = contentRoot / candidate;
    if (std::filesystem::exists(underContent, ec) && !ec)
    {
        return underContent;
    }
    return candidate;
}

std::string FileStampForLocalPath(const std::filesystem::path& path)
{
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec)
    {
        return path.u8string();
    }
    const std::filesystem::file_time_type modified = std::filesystem::last_write_time(path, ec);
    if (ec)
    {
        return path.u8string() + '\n' + std::to_string(size);
    }
    return path.u8string() + '\n' + std::to_string(size) + '\n' +
        std::to_string(modified.time_since_epoch().count());
}

bool SamePose(const RayTracing::MotionData::Pose& a,
              const RayTracing::MotionData::Pose& b)
{
    return a.Rotation.X == b.Rotation.X && a.Rotation.Y == b.Rotation.Y &&
           a.Rotation.Z == b.Rotation.Z && a.Rotation.W == b.Rotation.W &&
           a.Translation.X == b.Translation.X && a.Translation.Y == b.Translation.Y &&
           a.Translation.Z == b.Translation.Z;
}

bool SameRigidMotion(const RayTracing::MotionData::RigidMotion& a,
                     const RayTracing::MotionData::RigidMotion& b)
{
    if (a.Enabled != b.Enabled)
    {
        return false;
    }
    if (!a.Enabled)
    {
        return true;
    }
    return SamePose(a.Transform.Start, b.Transform.Start) &&
           SamePose(a.Transform.End, b.Transform.End);
}

bool LocalSceneAlreadyMatchesOverrides(const RayTracing::Scene& scene, const RenderConfig& config)
{
    for (const MaterialOverride& overrideItem : config.Materials)
    {
        if (overrideItem.Index >= scene.Materials.size())
        {
            throw std::runtime_error("Material override index exceeds scene");
        }
        if (static_cast<const RayTracing::MaterialScattering&>(scene.Materials[overrideItem.Index]) !=
            overrideItem.Scattering)
        {
            return false;
        }
    }
    for (const InstanceMotionOverride& motionItem : config.InstanceMotions)
    {
        if (motionItem.Index >= scene.Instances.size())
        {
            throw std::runtime_error("Instance motion index is out of range");
        }
        if (!SameRigidMotion(scene.Instances[motionItem.Index].Motion, motionItem.Motion))
        {
            return false;
        }
    }
    if (scene.Environment.Intensity != config.EnvironmentIntensity ||
        scene.Environment.RotationRadians != config.EnvironmentRotation)
    {
        return false;
    }
    if (!config.EnvironmentPath.empty() && !scene.Environment.Image.IsValid())
    {
        return false;
    }
    return true;
}

PreparedInProcessScene ResolveInProcessScene(const RenderConfig& config, RayTracing::BackendType backendType)
{
    if (config.Camera.VerticalFieldOfViewDegrees <= 1.0f ||
        config.Camera.VerticalFieldOfViewDegrees >= 179.0f ||
        RayTracing::Dot(config.Camera.Target - config.Camera.Position,
                        config.Camera.Target - config.Camera.Position) < 1e-12f ||
        RayTracing::Dot(RayTracing::Cross(config.Camera.Target - config.Camera.Position, config.Camera.Up),
                        RayTracing::Cross(config.Camera.Target - config.Camera.Position, config.Camera.Up)) < 1e-12f)
    {
        throw std::runtime_error("Invalid render camera");
    }

    std::string validationError;
    if (!RayTracing::ValidateIntegrator(backendType, config.Integrator, validationError))
    {
        throw std::runtime_error(validationError);
    }

    const std::filesystem::path contentRoot = Core::ContentRoot();
    InProcessCacheState& cache = GetInProcessCache();
    std::shared_ptr<const RayTracing::Scene> resolvedScene;
    std::uint64_t resolvedHash = 0;

    {
        std::lock_guard<std::mutex> lock(cache.Mutex);
        if (config.LocalScene)
        {
            if (LocalSceneAlreadyMatchesOverrides(*config.LocalScene, config))
            {
                resolvedScene = config.LocalScene;
                if (cache.LastLocalScene.lock() == resolvedScene)
                {
                    resolvedHash = cache.LastLocalSceneHash;
                }
                else
                {
                    resolvedHash = Protocol::SceneHash(*resolvedScene);
                    cache.LastLocalScene = resolvedScene;
                    cache.LastLocalSceneHash = resolvedHash;
                }
            }
            else
            {
                std::shared_ptr<RayTracing::Scene> edited = std::make_shared<RayTracing::Scene>(*config.LocalScene);
                Protocol::ApplyMaterials(*edited, config.Materials);
                Protocol::ApplyInstanceMotions(*edited, config.InstanceMotions);
                if (!config.EnvironmentPath.empty())
                {
                    const std::filesystem::path envFile = ResolveLocalDiskPath(contentRoot, config.EnvironmentPath);
                    edited->Environment = Editor::FileResourceLoader::LoadEnvironment(
                        envFile,
                        config.EnvironmentIntensity,
                        config.EnvironmentRotation);
                }
                else
                {
                    edited->Environment.Intensity = config.EnvironmentIntensity;
                    edited->Environment.RotationRadians = config.EnvironmentRotation;
                }
                resolvedHash = Protocol::SceneHash(*edited);
                resolvedScene = std::move(edited);
            }
        }
        else
        {
            Editor::DemoId demo;
            if (!Editor::ParseDemo(config.Scene, demo))
            {
                throw std::runtime_error("Unknown scene key");
            }
            std::string assetKey = config.Scene;
            std::string stamp = config.Scene;
            if (demo == Editor::DemoId::ImportedModel)
            {
                const std::filesystem::path modelFile = ResolveLocalDiskPath(contentRoot, config.ModelPath);
                assetKey += '\n' + modelFile.u8string();
                stamp = FileStampForLocalPath(modelFile);
            }
            const InProcessCacheState::SceneKey sceneKey{assetKey, config.Geometry};
            const auto foundBase = cache.BaseScenes.find(sceneKey);
            if (foundBase == cache.BaseScenes.end() || foundBase->second.Stamp != stamp)
            {
                cache.EditedScenes.erase(sceneKey);
                Editor::DemoCatalog catalog(contentRoot);
                const Editor::SceneSnapshot snapshot = (demo == Editor::DemoId::ImportedModel)
                    ? catalog.LoadModelFile(config.ModelPath)
                    : catalog.Load(demo);
                std::shared_ptr<const RayTracing::Scene> built = Editor::BuildOfflineScene(snapshot, config.Geometry);
                if (!built)
                {
                    throw std::runtime_error("Cannot prepare offline scene");
                }
                const std::uint64_t builtHash = Protocol::SceneHash(*built);
                cache.BaseScenes[sceneKey] = {std::move(built), builtHash, stamp};
            }
            const auto existingOrder = std::find(cache.BaseOrder.begin(), cache.BaseOrder.end(), sceneKey);
            if (existingOrder != cache.BaseOrder.end())
            {
                cache.BaseOrder.erase(existingOrder);
            }
            cache.BaseOrder.push_back(sceneKey);
            while (cache.BaseOrder.size() > MaximumCachedInProcessScenes)
            {
                const InProcessCacheState::SceneKey evicted = cache.BaseOrder.front();
                cache.BaseOrder.pop_front();
                cache.BaseScenes.erase(evicted);
                cache.EditedScenes.erase(evicted);
            }

            resolvedScene = cache.BaseScenes.at(sceneKey).Scene;
            resolvedHash = cache.BaseScenes.at(sceneKey).Hash;
            if (!config.Materials.empty() || !config.InstanceMotions.empty() || !config.EnvironmentPath.empty() ||
                resolvedScene->Environment.Image.IsValid() ||
                resolvedScene->Environment.Intensity != config.EnvironmentIntensity ||
                resolvedScene->Environment.RotationRadians != config.EnvironmentRotation)
            {
                std::filesystem::path envFile;
                std::string envKey = config.EnvironmentPath + '\n' +
                    Protocol::Number(config.EnvironmentIntensity) + '\n' +
                    Protocol::Number(config.EnvironmentRotation);
                if (!config.EnvironmentPath.empty())
                {
                    envFile = ResolveLocalDiskPath(contentRoot, config.EnvironmentPath);
                    envKey += '\n' + FileStampForLocalPath(envFile);
                }
                const std::string editKey = Protocol::EncodeMaterials(config.Materials) + '\n' +
                    Protocol::EncodeInstanceMotions(config.InstanceMotions) + '\n' + envKey;
                InProcessCacheState::EditedEntry& variant = cache.EditedScenes[sceneKey];
                if (!variant.Scene || variant.Key != editKey)
                {
                    std::shared_ptr<RayTracing::Scene> edited = std::make_shared<RayTracing::Scene>(*resolvedScene);
                    Protocol::ApplyMaterials(*edited, config.Materials);
                    Protocol::ApplyInstanceMotions(*edited, config.InstanceMotions);
                    edited->Environment = {};
                    edited->Environment.Intensity = config.EnvironmentIntensity;
                    edited->Environment.RotationRadians = config.EnvironmentRotation;
                    if (!config.EnvironmentPath.empty())
                    {
                        edited->Environment = Editor::FileResourceLoader::LoadEnvironment(
                            envFile,
                            config.EnvironmentIntensity,
                            config.EnvironmentRotation);
                    }
                    variant = {editKey, edited, Protocol::SceneHash(*edited)};
                }
                resolvedScene = variant.Scene;
                resolvedHash = variant.Hash;
            }
        }
    }

    for (const RayTracing::Material& material : resolvedScene->Materials)
    {
        if (!RayTracing::ValidateMaterialSupport(material, backendType, config.Integrator, validationError))
        {
            throw std::runtime_error(validationError);
        }
    }
    if (!RayTracing::ValidateSceneMotionSupport(config.Integrator, *resolvedScene, validationError))
    {
        throw std::runtime_error(validationError);
    }
    if (!RayTracing::ValidateReconstructionSupport(config.Camera, RayTracing::HasSceneMotion(*resolvedScene),
                                                   config.Reconstruction, config.Medium, validationError))
    {
        throw std::runtime_error(validationError);
    }
    if (config.ExpectedSceneHash != 0 && resolvedHash != config.ExpectedSceneHash)
    {
        throw std::runtime_error("In-process scene assets differ from the expected preview scene");
    }
    return {std::move(resolvedScene), resolvedHash};
}

std::string BuildMicropolygonCacheKey(const RenderConfig& config)
{
    return EncodeMicropolygons(config.Micropolygons) + '\n' +
        std::to_string(config.Width) + '\n' +
        std::to_string(config.Height) + '\n' +
        Protocol::Number(config.Camera.Position.X) + '\n' +
        Protocol::Number(config.Camera.Position.Y) + '\n' +
        Protocol::Number(config.Camera.Position.Z) + '\n' +
        Protocol::Number(config.Camera.Target.X) + '\n' +
        Protocol::Number(config.Camera.Target.Y) + '\n' +
        Protocol::Number(config.Camera.Target.Z) + '\n' +
        Protocol::Number(config.Camera.Up.X) + '\n' +
        Protocol::Number(config.Camera.Up.Y) + '\n' +
        Protocol::Number(config.Camera.Up.Z) + '\n' +
        Protocol::Number(config.Camera.VerticalFieldOfViewDegrees) + '\n' +
        Protocol::Number(config.Camera.PixelAspectRatio) + '\n';
}

RayTracing::MicropolygonResult PrepareInProcessMicropolygons(
    const RenderConfig& config,
    const std::shared_ptr<RayTracing::IRayTracingRHI>& rhi,
    const std::shared_ptr<const RayTracing::Scene>& sourceScene,
    const RayTracing::CancellationToken& cancellation,
    bool forcePlanGeneration)
{
    InProcessCacheState& cache = GetInProcessCache();
    const RayTracing::BackendType backendType = rhi->GetBackendInfo().Type;
    const std::string baseKey = BuildMicropolygonCacheKey(config);
    const std::string planKey = config.DicingPlan ? EncodeDicingPlan(*config.DicingPlan) : std::string{};
    if (!forcePlanGeneration)
    {
        std::lock_guard<std::mutex> lock(cache.Mutex);
        if (cache.Diced.Source == sourceScene &&
            cache.Diced.Backend == backendType &&
            cache.Diced.Key == baseKey + planKey &&
            cache.Diced.Prepared.Status == RayTracing::RenderStatus::Completed)
        {
            return cache.Diced.Prepared;
        }
    }

    RayTracing::RenderSettings dicingSettings = BuildRenderSettings(config, 0, 0, config.Width, config.Height);
    RayTracing::MicropolygonResult diced =
        rhi->PrepareMicropolygons(*sourceScene, config.Camera, dicingSettings, cancellation);
    if (diced.Status != RayTracing::RenderStatus::Completed)
    {
        if (diced.Status == RayTracing::RenderStatus::Cancelled || cancellation.IsCancellationRequested())
        {
            throw std::runtime_error("Micropolygon planning cancelled");
        }
        throw std::runtime_error(diced.Error.empty() ? "Micropolygon planning failed" : diced.Error);
    }

    {
        std::lock_guard<std::mutex> lock(cache.Mutex);
        cache.Diced = {sourceScene, backendType, baseKey + EncodeDicingPlan(*diced.Plan), diced};
    }
    return diced;
}

void Validate(const RenderConfig& config)
{
    if (config.Servers.size() > 64)
    {
        throw std::runtime_error("Configure at most 64 worker URLs");
    }
    std::set<std::string> unique;
    bool hasInProcessEntry = false;
    for (const std::string& url : config.Servers)
    {
        if (IsInProcessEndpoint(url))
        {
            if (hasInProcessEntry)
            {
                throw std::runtime_error("Duplicate in-process worker entry: " + url);
            }
            hasInProcessEntry = true;
            continue;
        }
        if (url.rfind("http://", 0) != 0 || url.find_first_of("\r\n\t ") != std::string::npos)
        {
            throw std::runtime_error("Worker URLs must start with http://");
        }
        if (!unique.insert(url).second)
        {
            throw std::runtime_error("Duplicate worker URL: " + url);
        }
    }

    const bool pureInProcessWithLocalScene = IsPureInProcessConfig(config) && static_cast<bool>(config.LocalScene);
    Editor::DemoId demo = Editor::DemoId::CornellBox;
    if (!pureInProcessWithLocalScene)
    {
        if (!Editor::ParseDemo(config.Scene, demo))
        {
            throw std::runtime_error("Unknown scene key");
        }
        if (config.ModelPath.size() > 4096 ||
            (demo == Editor::DemoId::ImportedModel) != !config.ModelPath.empty())
        {
            throw std::runtime_error("Imported scenes require one OBJ or PLY model path");
        }
        if (demo == Editor::DemoId::ImportedModel)
        {
            std::string extension = std::filesystem::u8path(config.ModelPath).extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
            if (extension != ".obj" && extension != ".ply")
            {
                throw std::runtime_error("Imported scenes require an OBJ or PLY model");
            }
        }
    }

    if (config.Backend != "cpu" && config.Backend != "cuda" && config.Backend != "compute" &&
        config.Backend != "metal" && config.Backend != "dxr" && config.Backend != "auto")
    {
        throw std::runtime_error("Unknown worker backend");
    }
    if (!config.Width || !config.Height || config.Width > 16384 || config.Height > 16384 ||
        static_cast<std::uint64_t>(config.Width) * config.Height > 67108864)
    {
        throw std::runtime_error("Output dimensions must be positive and at most 64 megapixels / 16384 per side");
    }
    if (config.TileSize < 16 || config.TileSize > 1024)
    {
        throw std::runtime_error("Tile size must be between 16 and 1024");
    }
    if (!config.SamplesPerPixel || config.SamplesPerPixel > 4096 || config.MaxBounces > 32 || config.MaxRetries > 16)
    {
        throw std::runtime_error("Render samples, bounces or retries exceed the supported limits");
    }
    if (!RayTracing::FindIntegrator(config.Integrator))
    {
        throw std::runtime_error("Unknown render integrator");
    }
    if (!RayTracing::FindSampler(config.Sampling))
    {
        throw std::runtime_error("Unknown sampling sequence");
    }
    if (!RayTracing::GeometryModeKey(config.Geometry))
    {
        throw std::runtime_error("Unknown geometry mode");
    }
    (void)Protocol::EncodeMaterials(config.Materials);
    if (!std::isfinite(config.EnvironmentIntensity) || config.EnvironmentIntensity < 0 ||
        config.EnvironmentIntensity > 1000000 || !std::isfinite(config.EnvironmentRotation) ||
        std::abs(config.EnvironmentRotation) > 1000000 || config.EnvironmentPath.size() > 32768 ||
        config.EnvironmentPath.find('\0') != std::string::npos)
    {
        throw std::invalid_argument("Invalid environment light settings");
    }
    (void)Protocol::EncodeInstanceMotions(config.InstanceMotions);
    if (!config.InstanceMotions.empty() && config.Geometry != RayTracing::GeometryMode::Instanced)
    {
        throw std::runtime_error("Instance motion requires instanced geometry");
    }
    const bool hasMotion = HasInstanceMotion(config) ||
        (config.LocalScene && RayTracing::HasSceneMotion(*config.LocalScene));
    if (hasMotion && !RayTracing::SupportsMotionBlur(config.Integrator))
    {
        throw std::runtime_error("Instance motion requires Path or Distributed Ray Tracing");
    }
    std::string accelerationError;
    if (!RayTracing::ValidateAcceleration({config.Acceleration, config.BvhPolicy}, accelerationError))
    {
        throw std::runtime_error(accelerationError);
    }
    std::string transportError;
    if (!RayTracing::ValidateCameraLens(config.Camera.Lens, transportError) ||
        !RayTracing::ValidateCameraPixelAspect(config.Camera.PixelAspectRatio, transportError) ||
        !RayTracing::ValidateCameraMotionSupport(config.Integrator, config.Camera.Motion, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateTransportOptions(config.Integrator, config.Transport, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateRadiometry(config.Integrator, config.Radiometry, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateAdaptiveOptions(config.Integrator, config.Adaptive, config.SamplesPerPixel, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateMetropolisOptions(config.Metropolis, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidatePhotonMappingOptions(config.Photons, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateProgressivePhotonOptions(config.ProgressivePhotons, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateVertexConnectionMergingOptions(config.Vcm, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidatePointGiOptions(config.PointGi, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateMediumOptions(config.Integrator, config.Medium, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateMicropolygonOptions(config.Micropolygons, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (!RayTracing::ValidateReconstructionSupport(config.Camera, hasMotion,
                                                   config.Reconstruction, config.Medium, transportError))
    {
        throw std::runtime_error(transportError);
    }
    if (config.Adaptive.DenoiserAware &&
        config.Reconstruction.Filter != RayTracing::ReconstructionFilter::SpatialAtrous)
    {
        throw std::runtime_error("Denoiser-aware allocation requires spatial reconstruction");
    }
    if (config.Integrator == RayTracing::Algorithm::MetropolisLightTransport &&
        config.Sampling != RayTracing::SampleSequence::Independent)
    {
        throw std::runtime_error("MLT requires independent primary samples");
    }
    if (!RenderOutputKey(config.Output))
    {
        throw std::runtime_error("Unknown worker output mode");
    }
    if (config.Output != RenderOutput::Png && config.Output != RenderOutput::Exr &&
        config.Reconstruction.Filter != RayTracing::ReconstructionFilter::None &&
        !config.Adaptive.DenoiserAware)
    {
        throw std::runtime_error("Raw film jobs reconstruct only after full-frame assembly");
    }
    if ((config.Output == RenderOutput::Png || config.Output == RenderOutput::Exr) && config.OutputPath.empty())
    {
        throw std::runtime_error("Select an image output path");
    }
}

} // namespace

void ValidateRenderConfig(const RenderConfig& config)
{
    Validate(config);
}

void PrepareRemoteMicropolygons(RenderConfig& config, const RayTracing::CancellationToken& cancellation,
                                const std::string& jobId)
{
    if (!config.Micropolygons.Enabled || config.DicingPlan)
    {
        return;
    }
    ValidateRenderConfig(config);

    const bool hasInProcessServer = IsPureInProcessConfig(config) ||
        std::any_of(config.Servers.begin(), config.Servers.end(),
                    [](const std::string& url) { return IsInProcessEndpoint(url); });
    if (hasInProcessServer)
    {
        if (cancellation.IsCancellationRequested())
        {
            throw std::runtime_error("Micropolygon planning cancelled");
        }
        const std::shared_ptr<RayTracing::IRayTracingRHI> rhi = AcquireInProcessBackend(config.Backend);
        const PreparedInProcessScene preparedScene =
            ResolveInProcessScene(config, rhi->GetBackendInfo().Type);
        const RayTracing::MicropolygonResult diced =
            PrepareInProcessMicropolygons(config, rhi, preparedScene.Scene, cancellation, true);
        if (cancellation.IsCancellationRequested())
        {
            throw std::runtime_error("Micropolygon planning cancelled");
        }
        config.ExpectedSceneHash = preparedScene.SceneHash;
        config.DicingPlan = diced.Plan;
        return;
    }

    // Try each remote worker once before spending the shared retry allowance.
    // A lost response can leave the previous dispatch running. Its cancel
    // token must never blacklist a subsequent attempt or the tile job.
    const std::string prefix = jobId.empty() ? JobIdentifier() : jobId + "-dicing";
    std::deque<size_t> workers;
    for (size_t i = 0; i < config.Servers.size(); ++i)
    {
        workers.push_back(i);
    }
    uint32_t retries = 0;
    uint32_t busyAttempts = 0;
    size_t attempt = 0;
    std::string lastError = "No micropolygon planning worker is available";
    while (!workers.empty())
    {
        if (attempt >= config.Servers.size())
        {
            const uint32_t backoffIndex = busyAttempts > 0
                ? busyAttempts
                : static_cast<uint32_t>(attempt - config.Servers.size()) + 1u;
            const Clock::time_point until = Clock::now() + RetryDelay(backoffIndex);
            while (Clock::now() < until && !cancellation.IsCancellationRequested())
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        if (cancellation.IsCancellationRequested())
        {
            throw std::runtime_error("Micropolygon planning cancelled");
        }
        const size_t worker = workers.front();
        workers.pop_front();
        const std::string& endpoint = config.Servers[worker];
        const std::string token = EffectiveToken(endpoint, config.Token);
        const std::string id = prefix + "-" + std::to_string(++attempt);
        bool transient = true;
        bool workerBusy = false;
        bool dispatched = false;
        try
        {
            const Http::Response status = Http::Request(endpoint, "GET", "/status", {}, token, 2);
            transient = RetryableResponse(status);
            if (status.Status != 200)
            {
                throw std::runtime_error("Cannot inspect micropolygon worker, HTTP " + std::to_string(status.Status));
            }
            RequireMicropolygonWorker(Http::ParseFields(Http::Text(status.Body)));
            const std::string request = RequestBody(config, id, {0, 0, 1, 1, 0});
            const Http::Bytes body(request.begin(), request.end());
            transient = true;
            dispatched = true;
            const Http::Response response = Http::RequestBinary(
                endpoint,
                "POST",
                "/micropolygon-plan",
                body,
                token,
                600,
                [&]() { return cancellation.IsCancellationRequested(); },
                MaximumMicropolygonReplyBytes,
                id);
            dispatched = false;
            workerBusy = IsWorkerBusyResponse(response);
            transient = RetryableResponse(response);
            if (response.Status != 200)
            {
                throw std::runtime_error("HTTP " + std::to_string(response.Status) + ": " + Http::Text(response.Body));
            }
            const std::map<std::string, std::string> fields = Http::ParseFields(Http::Text(response.Body));
            if (fields.at("micropolygon_wire") != MicropolygonWireVersion)
            {
                throw std::runtime_error("Micropolygon plan wire mismatch");
            }
            const std::string& identity = fields.at("scene_hash");
            uint64_t sceneHash = 0;
            const std::from_chars_result parsed =
                std::from_chars(identity.data(), identity.data() + identity.size(), sceneHash);
            if (parsed.ec != std::errc{} || parsed.ptr != identity.data() + identity.size() ||
                (config.ExpectedSceneHash != 0 && config.ExpectedSceneHash != sceneHash))
            {
                throw std::runtime_error("Planning worker assets differ from the preview scene");
            }
            std::shared_ptr<const RayTracing::MicropolygonPlan> plan = ParseDicingPlan(fields.at("dicing_plan"));
            if (cancellation.IsCancellationRequested())
            {
                throw std::runtime_error("Micropolygon planning cancelled");
            }
            config.ExpectedSceneHash = sceneHash;
            config.DicingPlan = std::move(plan);
            return;
        }
        catch (const std::exception& error)
        {
            lastError = endpoint + ": " + error.what();
            if (dispatched && !workerBusy)
            {
                try
                {
                    Http::Request(endpoint, "POST", "/cancel", Http::EncodeFields({{"job", id}}), token, 2);
                }
                catch (...)
                {
                }
            }
            if (workerBusy)
            {
                ++busyAttempts;
                workers.push_back(worker);
            }
            else if (transient && retries < config.MaxRetries)
            {
                workers.push_back(worker);
                ++retries;
            }
        }
    }
    throw std::runtime_error(lastError);
}

struct RenderClient::Impl
{
    mutable std::mutex Mutex;
    Progress Current;
    RenderConfig Config;
    std::string Id;
    std::atomic<bool> CancelRequested{false};
    std::atomic<bool> AbortRequests{false};
    std::atomic<bool> Finished{true};
    std::thread Coordinator;
    Clock::time_point Started;
    std::shared_ptr<const FrameData> Result;
    RayTracing::CancellationSource PreparationCancellation;

    void SetInProcessStage(const std::string& stage, const std::string& serverStatus)
    {
        std::lock_guard<std::mutex> lock(Mutex);
        Current.Stage = stage;
        if (!Current.Servers.empty())
        {
            Current.Servers[0].Status = serverStatus;
        }
    }

    RayTracing::RenderResult ExecuteInProcessJob(const std::shared_ptr<RayTracing::IRayTracingRHI>& rhi,
                                                 const std::shared_ptr<const RayTracing::Scene>& scene,
                                                 RayTracing::RenderSettings settings,
                                                 bool fullFrame,
                                                 const std::string& tileLabel)
    {
        std::shared_ptr<RayTracing::RenderProgress> liveProgress = std::make_shared<RayTracing::RenderProgress>();
        settings.Progress = liveProgress;
        RayTracing::RenderJob job = rhi->RenderAsync(scene, Config.Camera, settings);
        RayTracing::RenderProgressStage lastStage = RayTracing::RenderProgressStage::Queued;
        bool stageInitialized = false;
        while (!job.IsReady())
        {
            if (CancelRequested.load() || AbortRequests.load())
            {
                job.Cancel();
            }
            const RayTracing::RenderProgressStage currentStage = liveProgress->Get();
            if (!stageInitialized || currentStage != lastStage)
            {
                lastStage = currentStage;
                stageInitialized = true;
                const std::string stageText = DescribeProgressStage(currentStage, fullFrame);
                const std::string statusText = tileLabel.empty()
                    ? stageText
                    : (stageText + " (" + tileLabel + ")");
                SetInProcessStage(stageText, statusText);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return job.GetResult();
    }

    void RenderInProcess()
    {
        const RayTracing::CancellationToken cancellation = PreparationCancellation.GetToken();
        SetInProcessStage("Initializing backend", "Initializing backend");
        const std::shared_ptr<RayTracing::IRayTracingRHI> rhi = AcquireInProcessBackend(Config.Backend);
        const RayTracing::BackendInfo backendInfo = rhi->GetBackendInfo();
        {
            std::lock_guard<std::mutex> lock(Mutex);
            if (!Current.Servers.empty())
            {
                PopulateServerCapabilities(Current.Servers[0], backendInfo, "pending");
            }
        }

        SetInProcessStage("Preparing scene", "Preparing scene");
        const PreparedInProcessScene preparedScene = ResolveInProcessScene(Config, backendInfo.Type);
        std::shared_ptr<const RayTracing::Scene> renderScene = preparedScene.Scene;

        if (Config.Micropolygons.Enabled)
        {
            SetInProcessStage("Dicing micropolygons", "Dicing micropolygons");
            const RayTracing::MicropolygonResult diced =
                PrepareInProcessMicropolygons(Config, rhi, renderScene, cancellation, false);
            Config.ExpectedSceneHash = preparedScene.SceneHash;
            Config.DicingPlan = diced.Plan;
            renderScene = diced.Geometry;
        }

        if (CancelRequested.load())
        {
            std::lock_guard<std::mutex> lock(Mutex);
            Current.State = JobState::Cancelled;
            return;
        }

        const bool rawFilm = Config.Output != RenderOutput::Png;
        const bool needGuides = (Config.Output == RenderOutput::GuidedFilm || Config.Output == RenderOutput::Exr);
        const bool needReconstructed =
            (Config.Output == RenderOutput::Exr &&
             Config.Reconstruction.Filter != RayTracing::ReconstructionFilter::None);
        const RayTracing::TransportSchedule schedule = RayTracing::FindIntegrator(Config.Integrator)->Schedule;
        const bool singleFullFramePass =
            (schedule != RayTracing::TransportSchedule::CameraSamples) || (Current.TotalTiles <= 1);

        std::shared_ptr<FrameData> frame;
        std::vector<std::uint8_t> pixels;
        if (rawFilm)
        {
            frame = std::make_shared<FrameData>();
            frame->View = Config.Camera;
            frame->Integrator = Config.Integrator;
            frame->Radiometry = Config.Radiometry;
            frame->Sampling = Config.Sampling;
            frame->SamplingSeed = Config.SamplingSeed;
            frame->SceneHash = preparedScene.SceneHash;
            frame->Backends = {backendInfo.Type};
        }

        const Clock::time_point renderStart = Clock::now();
        RayTracing::TraversalBackend finalTraversal = backendInfo.HardwareTraversal;

        if (singleFullFramePass)
        {
            // Global and stateful schedules (MLT, BDPT, VCM, PM, PPM, PBGI) render
            // the complete frame in one pass so photon trees, light paths, surfels,
            // and Markov chains execute 1x instead of repeating across spatial batches.
            RayTracing::RenderSettings fullSettings =
                BuildRenderSettings(Config, 0, 0, Config.Width, Config.Height);
            fullSettings.Micropolygons.Enabled = false;
            fullSettings.DicingPlan.reset();

            RayTracing::RenderResult result =
                ExecuteInProcessJob(rhi, renderScene, std::move(fullSettings), true, {});
            if (result.Status == RayTracing::RenderStatus::Cancelled || CancelRequested.load())
            {
                std::lock_guard<std::mutex> lock(Mutex);
                Current.State = JobState::Cancelled;
                return;
            }
            if (result.Status != RayTracing::RenderStatus::Completed)
            {
                throw std::runtime_error(result.Error.empty() ? "In-process render failed" : result.Error);
            }
            if (result.Output.GetWidth() != Config.Width || result.Output.GetHeight() != Config.Height)
            {
                throw std::runtime_error("Backend returned invalid frame dimensions");
            }
            finalTraversal = result.Statistics.Traversal;
            if (rawFilm)
            {
                frame->Film = std::move(result.Film);
                if (needReconstructed)
                {
                    frame->ReconstructedRadiance = std::move(result.ReconstructedRadiance);
                }
            }
            else
            {
                pixels = std::move(result.Output.GetPixelsRGBA8());
            }
            {
                std::lock_guard<std::mutex> lock(Mutex);
                Current.CompletedTiles = Current.TotalTiles;
                if (!Current.Servers.empty())
                {
                    Current.Servers[0].CompletedTiles = Current.TotalTiles;
                }
            }
        }
        else
        {
            // Stateless camera-sample integrators step in coarse multi-tile blocks
            // to emit smooth live CompletedTiles updates without per-tile launch overhead.
            const std::size_t totalPixels = static_cast<std::size_t>(Config.Width) * Config.Height;
            if (rawFilm)
            {
                frame->Film = RayTracing::LinearFilm(Config.Width, Config.Height);
                if (needReconstructed)
                {
                    frame->ReconstructedRadiance.resize(totalPixels);
                }
            }
            else
            {
                pixels.resize(totalPixels * 4U);
            }

            const uint32_t tilesX = (Config.Width + Config.TileSize - 1u) / Config.TileSize;
            const uint32_t tilesY = (Config.Height + Config.TileSize - 1u) / Config.TileSize;
            const uint32_t targetBlockPixels = std::clamp(std::max(Config.Width, Config.Height) / 4u, 256u, 512u);
            const uint32_t tilesPerBlockSide =
                std::max(1u, (targetBlockPixels + Config.TileSize - 1u) / Config.TileSize);

            for (uint32_t tileRow = 0; tileRow < tilesY; tileRow += tilesPerBlockSide)
            {
                for (uint32_t tileCol = 0; tileCol < tilesX; tileCol += tilesPerBlockSide)
                {
                    if (CancelRequested.load())
                    {
                        std::lock_guard<std::mutex> lock(Mutex);
                        Current.State = JobState::Cancelled;
                        return;
                    }
                    const uint32_t blockTilesX = std::min(tilesPerBlockSide, tilesX - tileCol);
                    const uint32_t blockTilesY = std::min(tilesPerBlockSide, tilesY - tileRow);
                    const uint32_t pixelX = tileCol * Config.TileSize;
                    const uint32_t pixelY = tileRow * Config.TileSize;
                    const uint32_t pixelW = std::min(blockTilesX * Config.TileSize, Config.Width - pixelX);
                    const uint32_t pixelH = std::min(blockTilesY * Config.TileSize, Config.Height - pixelY);
                    const uint32_t coveredTiles = blockTilesX * blockTilesY;

                    RayTracing::RenderSettings blockSettings =
                        BuildRenderSettings(Config, pixelX, pixelY, pixelW, pixelH);
                    blockSettings.Micropolygons.Enabled = false;
                    blockSettings.DicingPlan.reset();

                    const std::string label = std::to_string(pixelX) + "," + std::to_string(pixelY);
                    RayTracing::RenderResult blockResult =
                        ExecuteInProcessJob(rhi, renderScene, std::move(blockSettings), false, label);
                    if (blockResult.Status == RayTracing::RenderStatus::Cancelled || CancelRequested.load())
                    {
                        std::lock_guard<std::mutex> lock(Mutex);
                        Current.State = JobState::Cancelled;
                        return;
                    }
                    if (blockResult.Status != RayTracing::RenderStatus::Completed)
                    {
                        throw std::runtime_error(blockResult.Error.empty() ? "In-process tile render failed"
                                                                           : blockResult.Error);
                    }
                    if (blockResult.Output.GetWidth() != pixelW || blockResult.Output.GetHeight() != pixelH)
                    {
                        throw std::runtime_error("Backend returned invalid block dimensions");
                    }
                    finalTraversal = blockResult.Statistics.Traversal;

                    if (rawFilm)
                    {
                        for (uint32_t row = 0; row < pixelH; ++row)
                        {
                            const std::size_t srcOffset = static_cast<std::size_t>(row) * pixelW;
                            const std::size_t dstOffset =
                                static_cast<std::size_t>(pixelY + row) * Config.Width + pixelX;
                            std::copy_n(blockResult.Film.Pixels.data() + srcOffset,
                                        pixelW,
                                        frame->Film.Pixels.data() + dstOffset);
                            if (needReconstructed && !blockResult.ReconstructedRadiance.empty())
                            {
                                std::copy_n(blockResult.ReconstructedRadiance.data() + srcOffset,
                                            pixelW,
                                            frame->ReconstructedRadiance.data() + dstOffset);
                            }
                        }
                    }
                    else
                    {
                        const std::vector<std::uint8_t>& blockRgba = blockResult.Output.GetPixelsRGBA8();
                        for (uint32_t row = 0; row < pixelH; ++row)
                        {
                            std::copy_n(
                                blockRgba.data() + static_cast<std::size_t>(row) * pixelW * 4U,
                                static_cast<std::size_t>(pixelW) * 4U,
                                pixels.data() +
                                    (static_cast<std::size_t>(pixelY + row) * Config.Width + pixelX) * 4U);
                        }
                    }

                    {
                        std::lock_guard<std::mutex> lock(Mutex);
                        Current.CompletedTiles += coveredTiles;
                        if (!Current.Servers.empty())
                        {
                            Current.Servers[0].CompletedTiles += coveredTiles;
                            Current.Servers[0].Traversal = OfflineTraversalName(finalTraversal);
                        }
                    }
                }
            }
        }

        if (needGuides)
        {
            SetInProcessStage("Capturing geometry guides", "Capturing geometry guides");
            RayTracing::RenderSettings guideSettings =
                BuildRenderSettings(Config, 0, 0, Config.Width, Config.Height);
            guideSettings.Micropolygons.Enabled = false;
            guideSettings.DicingPlan.reset();
            RayTracing::GeometryGuideResult guides =
                rhi->CaptureGeometryGuides(*renderScene, Config.Camera, guideSettings, cancellation);
            if (guides.Status == RayTracing::RenderStatus::Cancelled || CancelRequested.load())
            {
                std::lock_guard<std::mutex> lock(Mutex);
                Current.State = JobState::Cancelled;
                return;
            }
            if (guides.Status != RayTracing::RenderStatus::Completed)
            {
                throw std::runtime_error(guides.Error.empty() ? "Geometry guide capture failed" : guides.Error);
            }
            frame->Geometry = std::move(guides.Image);
        }

        const double renderMilliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - renderStart).count();
        {
            std::lock_guard<std::mutex> lock(Mutex);
            if (!Current.Servers.empty())
            {
                Current.Servers[0].Traversal = OfflineTraversalName(finalTraversal);
                Current.Servers[0].RenderMilliseconds = renderMilliseconds;
                Current.Servers[0].Status = "Ready";
            }
        }

        if (!rawFilm)
        {
            SetInProcessStage("Saving PNG", "Saving PNG");
            WritePng(Config.OutputPath, Config.Width, Config.Height, pixels,
                     [this]() { return CancelRequested.load(); });
        }
        else if (Config.Output == RenderOutput::Exr)
        {
            SetInProcessStage("Saving OpenEXR", "Saving OpenEXR");
            WriteExr(Config.OutputPath, *frame, frame->ReconstructedRadiance,
                     [this]() { return CancelRequested.load(); });
        }

        std::lock_guard<std::mutex> lock(Mutex);
        if (rawFilm && Config.Output != RenderOutput::Exr && CancelRequested.load())
        {
            Current.State = JobState::Cancelled;
            return;
        }
        Current.Stage.clear();
        Result = std::move(frame);
        Current.State = JobState::Completed;
    }

    void RenderInProcessHybridTile(std::size_t serverIndex,
                                   const TransportBatch& tile,
                                   bool rawFilm,
                                   uint64_t& outHash,
                                   uint64_t& outMilliseconds,
                                   FilmTile& outFilm,
                                   std::vector<std::uint8_t>& outRgba)
    {
        const RayTracing::CancellationToken cancellation = PreparationCancellation.GetToken();
        const std::shared_ptr<RayTracing::IRayTracingRHI> rhi = AcquireInProcessBackend(Config.Backend);
        const RayTracing::BackendInfo backendInfo = rhi->GetBackendInfo();
        {
            std::lock_guard<std::mutex> lock(Mutex);
            PopulateServerCapabilities(Current.Servers[serverIndex], backendInfo, "pending");
        }
        const PreparedInProcessScene preparedScene = ResolveInProcessScene(Config, backendInfo.Type);
        std::shared_ptr<const RayTracing::Scene> renderScene = preparedScene.Scene;
        if (Config.Micropolygons.Enabled)
        {
            const RayTracing::MicropolygonResult diced =
                PrepareInProcessMicropolygons(Config, rhi, renderScene, cancellation, false);
            renderScene = diced.Geometry;
        }

        const Clock::time_point start = Clock::now();
        RayTracing::RenderSettings tileSettings =
            BuildRenderSettings(Config, tile.X, tile.Y, tile.Width, tile.Height);
        tileSettings.Micropolygons.Enabled = false;
        tileSettings.DicingPlan.reset();

        RayTracing::RenderSettings domain = tileSettings;
        const bool batched = (tile.ExtentX > tile.Width || tile.ExtentY > tile.Height);
        if (batched)
        {
            domain.TileX = tile.OriginX;
            domain.TileY = tile.OriginY;
            domain.Width = tile.ExtentX;
            domain.Height = tile.ExtentY;
        }

        RayTracing::RenderJob job = rhi->RenderAsync(renderScene, Config.Camera, domain);
        while (!job.IsReady())
        {
            if (CancelRequested.load() || AbortRequests.load())
            {
                job.Cancel();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        RayTracing::RenderResult result = job.GetResult();
        if (result.Status == RayTracing::RenderStatus::Cancelled || AbortRequests.load())
        {
            throw std::runtime_error("In-process tile cancelled");
        }
        if (result.Status != RayTracing::RenderStatus::Completed)
        {
            throw std::runtime_error(result.Error.empty() ? "In-process tile failed" : result.Error);
        }
        if (batched)
        {
            result = CropTransportBatch(result, domain, tileSettings);
        }

        RayTracing::GeometryGuideResult guides;
        if (Config.Output == RenderOutput::GuidedFilm || Config.Output == RenderOutput::Exr)
        {
            guides = rhi->CaptureGeometryGuides(*renderScene, Config.Camera, tileSettings, cancellation);
            if (guides.Status != RayTracing::RenderStatus::Completed)
            {
                throw std::runtime_error(guides.Error.empty() ? "Geometry guide capture failed" : guides.Error);
            }
        }

        outMilliseconds = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count());
        outHash = preparedScene.SceneHash;

        {
            std::lock_guard<std::mutex> lock(Mutex);
            Current.Servers[serverIndex].Traversal = OfflineTraversalName(result.Statistics.Traversal);
        }

        if (rawFilm)
        {
            outFilm = {};
            outFilm.Film = std::move(result.Film);
            if (Config.Output == RenderOutput::Exr)
            {
                outFilm.ReconstructedRadiance = std::move(result.ReconstructedRadiance);
            }
            outFilm.Geometry = std::move(guides.Image);
            outFilm.FullWidth = Config.Width;
            outFilm.FullHeight = Config.Height;
            outFilm.X = tile.X;
            outFilm.Y = tile.Y;
            outFilm.Backend = backendInfo.Type;
            outFilm.Integrator = Config.Integrator;
            outFilm.Sampling = Config.Sampling;
            outFilm.Radiometry = Config.Radiometry;
            outFilm.SamplingSeed = Config.SamplingSeed;
            outFilm.RenderMilliseconds = outMilliseconds;
            outFilm.SceneHash = outHash;
        }
        else
        {
            outRgba = std::move(result.Output.GetPixelsRGBA8());
        }
    }

    void Run()
    {
        try
        {
            if (IsPureInProcessConfig(Config))
            {
                RenderInProcess();
            }
            else
            {
                RenderDistributed();
            }
        }
        catch (const std::exception& error)
        {
            std::lock_guard<std::mutex> lock(Mutex);
            Current.State = CancelRequested.load() ? JobState::Cancelled : JobState::Failed;
            Current.Error = error.what();
        }
        {
            std::lock_guard<std::mutex> lock(Mutex);
            Current.ElapsedSeconds = std::chrono::duration<double>(Clock::now() - Started).count();
        }
        Finished.store(true);
    }

    void RenderDistributed()
    {
        PrepareRemoteMicropolygons(Config, PreparationCancellation.GetToken(), Id);
        TransportBatchQueue tiles = PlanTransportBatches(Config);
        const bool rawFilm = Config.Output != RenderOutput::Png;
        std::unique_ptr<FilmAssembly> assembly;
        std::vector<std::uint8_t> pixels;
        if (rawFilm)
        {
            assembly = std::make_unique<FilmAssembly>(Config);
        }
        else
        {
            pixels.resize(static_cast<std::size_t>(Config.Width) * Config.Height * 4);
        }

        std::mutex queueMutex;
        std::condition_variable ready;
        std::uint32_t inFlight = 0;
        std::uint64_t sceneHash = 0;
        bool hasSceneHash = false;
        std::atomic<bool> stopMonitoring{false};
        std::atomic<bool> fatal{false};
        std::string lastError;

        std::vector<std::thread> workers;
        workers.reserve(Config.Servers.size());
        std::thread monitor([&]()
        {
            try
            {
                while (!stopMonitoring.load() && !AbortRequests.load())
                {
                    for (std::size_t index = 0; index < Config.Servers.size() && !stopMonitoring.load(); ++index)
                    {
                        if (AbortRequests.load())
                        {
                            break;
                        }
                        if (IsInProcessEndpoint(Config.Servers[index]))
                        {
                            continue;
                        }
                        try
                        {
                            const std::string token = EffectiveToken(Config.Servers[index], Config.Token);
                            const Arvo::Distributed::Http::Response response =
                                Http::Request(Config.Servers[index], "GET", "/status", {}, token, 2, &AbortRequests);
                            if (response.Status != 200)
                            {
                                continue;
                            }
                            const std::map<std::string, std::string> fields =
                                Http::ParseFields(Http::Text(response.Body));
                            if (fields.at("version") != Protocol::Version)
                            {
                                continue;
                            }
                            std::lock_guard<std::mutex> lock(Mutex);
                            Arvo::Distributed::ServerProgress& server = Current.Servers[index];
                            server.CpuPercent = Utilization(fields.at("cpu"));
                            server.GpuPercent = Utilization(fields.at("gpu"));
                            if (!server.CompletedTiles)
                            {
                                UpdateBackend(server, fields);
                            }
                        }
                        catch (...)
                        {
                        }
                    }
                    for (int interval = 0; interval < 5 && !stopMonitoring.load(); ++interval)
                    {
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }
                }
            }
            catch (...)
            {
            }
        });

        try
        {
            for (std::size_t index = 0; index < Config.Servers.size(); ++index)
            {
                workers.emplace_back([&, index]()
                {
                    try
                    {
                        const bool isLocalInProcess = IsInProcessEndpoint(Config.Servers[index]);
                        const std::string token = isLocalInProcess
                            ? std::string{}
                            : EffectiveToken(Config.Servers[index], Config.Token);
                        bool micropolygonReady = false;
                        bool active = false;
                        uint32_t busyStreak = 0;
                        TransportBatch tile;

                        while (!AbortRequests.load())
                        {
                            if (!active)
                            {
                                std::unique_lock<std::mutex> lock(queueMutex);
                                ready.wait_for(lock, std::chrono::milliseconds(200), [&]()
                                {
                                    return !tiles.Empty() || inFlight == 0 || AbortRequests.load() || fatal.load();
                                });
                                if (AbortRequests.load() || fatal.load())
                                {
                                    return;
                                }
                                if (tiles.Empty())
                                {
                                    if (inFlight == 0)
                                    {
                                        return;
                                    }
                                    continue;
                                }
                                tile = tiles.Take();
                                ++inFlight;
                            }
                            {
                                std::lock_guard<std::mutex> lock(Mutex);
                                Current.Servers[index].Status =
                                    "Rendering " + std::to_string(tile.X) + "," + std::to_string(tile.Y);
                            }
                            bool transient = false;
                            bool workerBusy = false;
                            try
                            {
                                const std::string request = RequestBody(Config, Id, tile);
                                FilmTile film;
                                std::vector<std::uint8_t> localRgba;
                                Http::Bytes remoteBytes;
                                std::map<std::string, std::string> responseHeaders;
                                uint64_t hash = 0;
                                uint64_t milliseconds = 0;

                                if (isLocalInProcess)
                                {
                                    RenderInProcessHybridTile(
                                        index, tile, rawFilm, hash, milliseconds, film, localRgba);
                                    if (rawFilm)
                                    {
                                        film.RequestHash = FilmRequestHash(request);
                                    }
                                }
                                else
                                {
                                    if (Config.Micropolygons.Enabled && !micropolygonReady)
                                    {
                                        transient = true;
                                        const Http::Response status = Http::Request(
                                            Config.Servers[index], "GET", "/status", {}, token, 2, &AbortRequests);
                                        workerBusy = IsWorkerBusyResponse(status);
                                        transient = RetryableResponse(status);
                                        if (status.Status != 200)
                                        {
                                            throw std::runtime_error("Cannot inspect micropolygon worker");
                                        }
                                        RequireMicropolygonWorker(Http::ParseFields(Http::Text(status.Body)));
                                        micropolygonReady = true;
                                    }
                                    constexpr size_t DisplayResponseLimit = 16 * 1024 * 1024;
                                    // Network failures can be retried. Once a response arrives,
                                    // only transient statuses qualify; corrupt payloads retire the worker.
                                    transient = true;
                                    const Arvo::Distributed::Http::Response response = Http::Request(
                                        Config.Servers[index],
                                        "POST",
                                        "/render",
                                        request,
                                        token,
                                        600,
                                        &AbortRequests,
                                        rawFilm ? MaximumFilmTileBytes : DisplayResponseLimit);
                                    transient = false;
                                    if (response.Status != 200)
                                    {
                                        const std::string message = Http::Text(response.Body);
                                        workerBusy = IsWorkerBusyResponse(response);
                                        transient = RetryableResponse(response);
                                        throw std::runtime_error("HTTP " + std::to_string(response.Status) + ": " + message);
                                    }
                                    responseHeaders = response.Headers;
                                    remoteBytes = response.Body;
                                    if (rawFilm)
                                    {
                                        film = DecodeFilmTile(remoteBytes);
                                        if (film.X != tile.X || film.Y != tile.Y ||
                                            film.Film.Width != tile.Width || film.Film.Height != tile.Height)
                                        {
                                            throw std::runtime_error("Worker returned another film rectangle");
                                        }
                                        hash = film.SceneHash;
                                        milliseconds = film.RenderMilliseconds;
                                    }
                                    else
                                    {
                                        if (remoteBytes.size() !=
                                                28 + static_cast<std::size_t>(tile.Width) * tile.Height * 4 ||
                                            remoteBytes[0] != 'A' || remoteBytes[1] != 'R' ||
                                            remoteBytes[2] != 'V' || remoteBytes[3] != '1' ||
                                            Protocol::Read32(remoteBytes, 4) != tile.Width ||
                                            Protocol::Read32(remoteBytes, 8) != tile.Height)
                                        {
                                            throw std::runtime_error("Worker returned a corrupt tile response");
                                        }
                                        hash = Protocol::Read64(remoteBytes, 20);
                                        milliseconds = Protocol::Read64(remoteBytes, 12);
                                    }
                                }

                                busyStreak = 0;
                                if (Config.ExpectedSceneHash != 0 && hash != Config.ExpectedSceneHash)
                                {
                                    throw std::runtime_error("Worker assets differ from the client's preview scene");
                                }
                                {
                                    std::lock_guard<std::mutex> lock(queueMutex);
                                    if (hasSceneHash && hash != sceneHash)
                                    {
                                        throw std::runtime_error("Worker scene assets differ from the other workers");
                                    }
                                    if (rawFilm)
                                    {
                                        assembly->Add(film, FilmRequestHash(request));
                                    }
                                    else
                                    {
                                        const std::uint8_t* sourceBytes = isLocalInProcess
                                            ? localRgba.data()
                                            : (remoteBytes.data() + 28);
                                        for (std::uint32_t row = 0; row < tile.Height; ++row)
                                        {
                                            std::copy_n(
                                                sourceBytes + static_cast<std::size_t>(row) * tile.Width * 4,
                                                static_cast<std::size_t>(tile.Width) * 4,
                                                pixels.data() +
                                                    (static_cast<std::size_t>(tile.Y + row) * Config.Width + tile.X) * 4);
                                        }
                                    }
                                    sceneHash = hash;
                                    hasSceneHash = true;
                                    active = tile.Advance(Config.TileSize);
                                    if (!active)
                                    {
                                        --inFlight;
                                    }
                                }
                                {
                                    std::lock_guard<std::mutex> lock(Mutex);
                                    ++Current.CompletedTiles;
                                    Arvo::Distributed::ServerProgress& server = Current.Servers[index];
                                    if (!isLocalInProcess)
                                    {
                                        UpdateBackend(server, responseHeaders, "x-arvo-");
                                    }
                                    ++server.CompletedTiles;
                                    if (rawFilm)
                                    {
                                        server.NativeBackend = film.Backend;
                                    }
                                    server.RenderMilliseconds += static_cast<double>(milliseconds);
                                    server.Status = "Ready";
                                }
                                ready.notify_all();
                            }
                            catch (const std::exception& error)
                            {
                                uint32_t backoffAttempt = 1;
                                {
                                    std::lock_guard<std::mutex> lock(queueMutex);
                                    active = false;
                                    --inFlight;
                                    if (!AbortRequests.load())
                                    {
                                        if (workerBusy)
                                        {
                                            // Transient HTTP 409 "Worker is busy" is not an execution failure:
                                            // push the tile back into FIFO without burning tile.Attempts.
                                            ++busyStreak;
                                            backoffAttempt = busyStreak;
                                            tiles.Retry(tile);
                                        }
                                        else
                                        {
                                            if (lastError.empty() || !AbortRequests.load())
                                            {
                                                lastError = Config.Servers[index] + ": " + error.what();
                                            }
                                            if (++tile.Attempts <= Config.MaxRetries)
                                            {
                                                backoffAttempt = tile.Attempts;
                                                tiles.Retry(tile);
                                            }
                                            else
                                            {
                                                fatal.store(true);
                                                AbortRequests.store(true);
                                            }
                                        }
                                    }
                                }
                                {
                                    std::lock_guard<std::mutex> lock(Mutex);
                                    Arvo::Distributed::ServerProgress& server = Current.Servers[index];
                                    if (workerBusy && !CancelRequested.load())
                                    {
                                        server.Status = "Worker is busy";
                                    }
                                    else
                                    {
                                        ++server.FailedAttempts;
                                        server.Status = CancelRequested.load() ? "Cancelled" : error.what();
                                    }
                                }
                                ready.notify_all();
                                if ((workerBusy || transient) && !AbortRequests.load())
                                {
                                    // A busy worker has not accepted this tile. Cancelling the job here
                                    // would blacklist every later attempt on the same endpoint.
                                    std::unique_lock<std::mutex> lock(queueMutex);
                                    ready.wait_for(lock, RetryDelay(backoffAttempt), [&]()
                                    {
                                        return AbortRequests.load() || (tiles.Empty() && inFlight == 0);
                                    });
                                    continue;
                                }
                                if (!isLocalInProcess)
                                {
                                    try
                                    {
                                        Http::Request(
                                            Config.Servers[index],
                                            "POST",
                                            "/cancel",
                                            Http::EncodeFields({{"job", Id}}),
                                            token,
                                            2);
                                    }
                                    catch (...)
                                    {
                                    }
                                }
                                return;
                            }
                        }
                    }
                    catch (...)
                    {
                        fatal.store(true);
                        AbortRequests.store(true);
                        ready.notify_all();
                    }
                });
            }
            for (std::thread& worker : workers)
            {
                worker.join();
            }
        }
        catch (...)
        {
            AbortRequests.store(true);
            fatal.store(true);
            ready.notify_all();
            for (std::thread& worker : workers)
            {
                if (worker.joinable())
                {
                    worker.join();
                }
            }
            stopMonitoring.store(true);
            if (monitor.joinable())
            {
                monitor.join();
            }
            throw;
        }

        stopMonitoring.store(true);
        monitor.join();
        if (CancelRequested.load())
        {
            std::lock_guard<std::mutex> lock(Mutex);
            Current.State = JobState::Cancelled;
            return;
        }
        {
            std::lock_guard<std::mutex> lock(Mutex);
            if (Current.CompletedTiles != Current.TotalTiles)
            {
                throw std::runtime_error(
                    lastError.empty() ? "All workers stopped before completing the image" : lastError);
            }
        }
        std::shared_ptr<const FrameData> frame;
        if (rawFilm)
        {
            frame = assembly->Finish();
        }
        else
        {
            WritePng(Config.OutputPath, Config.Width, Config.Height, pixels,
                     [this]() { return CancelRequested.load(); });
        }
        if (Config.Output == RenderOutput::Exr)
        {
            WriteExr(Config.OutputPath, *frame, frame->ReconstructedRadiance,
                     [this]() { return CancelRequested.load(); });
        }
        std::lock_guard<std::mutex> lock(Mutex);
        if (rawFilm && Config.Output != RenderOutput::Exr && CancelRequested.load())
        {
            Current.State = JobState::Cancelled;
            return;
        }
        Result = std::move(frame);
        Current.State = JobState::Completed;
    }
};

RenderClient::RenderClient() : Impl_(std::make_unique<Impl>()) {}

RenderClient::~RenderClient()
{
    Cancel();
    Wait();
}

void RenderClient::Start(RenderConfig config)
{
    Validate(config);
    if (!Impl_->Finished.load())
    {
        throw std::runtime_error("An offline render is already running");
    }
    Wait();
    Impl_->Config = std::move(config);
    Impl_->Id = JobIdentifier();
    Impl_->Started = Clock::now();
    {
        std::lock_guard<std::mutex> lock(Impl_->Mutex);
        Impl_->CancelRequested.store(false);
        Impl_->AbortRequests.store(false);
        Impl_->PreparationCancellation = RayTracing::CancellationSource{};
        Impl_->Current = {};
        Impl_->Result.reset();
        Impl_->Current.State = JobState::Running;
        if (Impl_->Config.Output == RenderOutput::Png || Impl_->Config.Output == RenderOutput::Exr)
        {
            Impl_->Current.OutputPath = Impl_->Config.OutputPath;
        }
        Impl_->Current.TotalTiles =
            ((Impl_->Config.Width + Impl_->Config.TileSize - 1) / Impl_->Config.TileSize) *
            ((Impl_->Config.Height + Impl_->Config.TileSize - 1) / Impl_->Config.TileSize);
        if (Impl_->Config.Servers.empty())
        {
            ServerProgress server;
            server.Url = "in-process";
            server.Backend = Impl_->Config.Backend;
            Impl_->Current.Servers.push_back(std::move(server));
        }
        else
        {
            for (const std::string& url : Impl_->Config.Servers)
            {
                ServerProgress server;
                server.Url = url;
                server.Backend = Impl_->Config.Backend;
                Impl_->Current.Servers.push_back(std::move(server));
            }
        }
    }
    Impl_->Finished.store(false);
    try
    {
        Impl_->Coordinator = std::thread([this]()
        {
            Impl_->Run();
        });
    }
    catch (...)
    {
        Impl_->Finished.store(true);
        std::lock_guard<std::mutex> lock(Impl_->Mutex);
        Impl_->Current.State = JobState::Failed;
        Impl_->Current.Error = "Cannot create the render coordinator thread";
        throw;
    }
}

void RenderClient::Cancel()
{
    std::lock_guard<std::mutex> lock(Impl_->Mutex);
    Impl_->CancelRequested.store(true);
    Impl_->AbortRequests.store(true);
    Impl_->PreparationCancellation.Cancel();
}

bool RenderClient::IsRunning() const
{
    return !Impl_->Finished.load();
}

void RenderClient::Wait()
{
    if (Impl_->Coordinator.joinable())
    {
        Impl_->Coordinator.join();
    }
}

Progress RenderClient::Snapshot() const
{
    std::lock_guard<std::mutex> lock(Impl_->Mutex);
    Arvo::Distributed::Progress snapshot = Impl_->Current;
    if (snapshot.State == JobState::Running)
    {
        snapshot.ElapsedSeconds = std::chrono::duration<double>(Clock::now() - Impl_->Started).count();
    }
    return snapshot;
}

std::shared_ptr<const FrameData> RenderClient::Result() const
{
    std::lock_guard<std::mutex> lock(Impl_->Mutex);
    return Impl_->Current.State == JobState::Completed ? Impl_->Result : nullptr;
}

} // namespace Arvo::Distributed
