#include "Distributed/Distributed.h"
#include "Distributed/Http.h"
#include "Distributed/Protocol.h"
#include "Distributed/FilmTransfer.h"
#include "Distributed/TransportBatch.h"
#include "Distributed/TemporalTransfer.h"
#include "Distributed/MicropolygonTransfer.h"
#include "Renderer/MicropolygonPreparation.h"
#include "Renderer/Reconstruction.h"
#include "Editor/Demos.hpp"
#include "Editor/ModuleAdapters.h"
#include "RayTracer/RayTracer.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <deque>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unordered_set>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/resource.h>
#endif

namespace Arvo::Distributed
{
namespace
{

using Clock = std::chrono::steady_clock;
constexpr std::size_t MaximumCachedScenes = 4;
constexpr std::size_t MaximumCancelledJobs = 2048;

std::map<std::string, std::string> Capabilities(const RayTracing::BackendInfo& info, const std::string& traversal)
{
    return {
        {"backend", OfflineBackendName(info.Type)},
        {"gpu_compute", info.IsHardwareAccelerated ? "yes" : "no"},
        {"hardware_rt", info.HardwareTraversal == RayTracing::TraversalBackend::Software
                            ? "none" : OfflineTraversalName(info.HardwareTraversal)},
        {"traversal", traversal}
    };
}

double CpuSeconds()
{
#ifdef _WIN32
    FILETIME creation{};
    FILETIME exit{};
    FILETIME kernel{};
    FILETIME user{};
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user))
    {
        return -1.0;
    }
    ULARGE_INTEGER k{};
    ULARGE_INTEGER u{};
    k.LowPart = kernel.dwLowDateTime;
    k.HighPart = kernel.dwHighDateTime;
    u.LowPart = user.dwLowDateTime;
    u.HighPart = user.dwHighDateTime;
    return static_cast<double>(k.QuadPart + u.QuadPart) / 10000000.0;
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0)
    {
        return -1.0;
    }
    return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
        (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1000000.0;
#endif
}

class GpuMeter
{
public:
    GpuMeter()
    {
#ifdef _WIN32
        Library_ = LoadLibraryW(L"nvml.dll");
#else
        Library_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
#endif
        if (!Library_)
        {
            return;
        }
        int (*const init)() = reinterpret_cast<int (*)()>(Symbol("nvmlInit_v2"));
        int (*const get)(unsigned int, void**) = reinterpret_cast<int (*)(unsigned int, void**)>(Symbol("nvmlDeviceGetHandleByIndex_v2"));
        Utilization_ = reinterpret_cast<int (*)(void*, Rates*)>(Symbol("nvmlDeviceGetUtilizationRates"));
        Shutdown_ = reinterpret_cast<int (*)()>(Symbol("nvmlShutdown"));
        if (!init || !get || !Utilization_ || init() != 0)
        {
            return;
        }
        Initialized_ = true;
        if (get(0, &Device_) != 0)
        {
            Device_ = nullptr;
        }
    }

    ~GpuMeter()
    {
        if (Initialized_ && Shutdown_)
        {
            Shutdown_();
        }
#ifdef _WIN32
        if (Library_)
        {
            FreeLibrary(Library_);
        }
#else
        if (Library_)
        {
            dlclose(Library_);
        }
#endif
    }

    double Read() const
    {
        Rates rates{};
        if (!Device_ || !Utilization_ || Utilization_(Device_, &rates) != 0)
        {
            return -1.0;
        }
        return rates.Gpu;
    }

private:
    struct Rates
    {
        unsigned int Gpu;
        unsigned int Memory;
    };

    void* Symbol(const char* name)
    {
#ifdef _WIN32
        return reinterpret_cast<void*>(GetProcAddress(Library_, name));
#else
        return dlsym(Library_, name);
#endif
    }

#ifdef _WIN32
    HMODULE Library_ = nullptr;
#else
    void* Library_ = nullptr;
#endif
    void* Device_ = nullptr;
    int (*Utilization_)(void*, Rates*) = nullptr;
    int (*Shutdown_)() = nullptr;
    bool Initialized_ = false;
};

struct ResolvedContentPath
{
    std::filesystem::path CanonicalFile;
    std::filesystem::path RelativeFile;
    std::string FileStamp;
};

ResolvedContentPath ResolveWorkerContentFile(const std::filesystem::path& contentRoot,
                                             const std::string& rawPath,
                                             const char* label)
{
    if (rawPath.empty() || rawPath.size() > 4096 || rawPath.find('\0') != std::string::npos)
    {
        throw std::runtime_error(std::string("Invalid ") + label);
    }
    // Reject POSIX absolute paths, Windows drive-letter paths, root-relative paths,
    // NTFS alternate data streams, and Windows UNC \\server\share paths.
    if (rawPath.front() == '/' || rawPath.front() == '\\' || rawPath.find(':') != std::string::npos)
    {
        throw std::runtime_error(std::string(label) + " must be a relative path inside worker content root");
    }

    const std::filesystem::path requested = std::filesystem::u8path(rawPath);
    if (requested.is_absolute() || requested.has_root_name() || requested.has_root_directory())
    {
        throw std::runtime_error(std::string(label) + " must be a relative path inside worker content root");
    }
    for (const std::filesystem::path& segment : requested)
    {
        if (segment == "..")
        {
            throw std::runtime_error(std::string(label) + " must not traverse parent directories");
        }
    }

    std::error_code ec;
    const std::filesystem::path canonicalRoot = std::filesystem::canonical(contentRoot, ec);
    if (ec || canonicalRoot.empty())
    {
        throw std::runtime_error("Worker content root is unavailable");
    }
    const std::filesystem::path canonicalTarget = std::filesystem::canonical(canonicalRoot / requested, ec);
    if (ec || !std::filesystem::is_regular_file(canonicalTarget, ec) || ec)
    {
        throw std::runtime_error(std::string("Missing or invalid ") + label + " inside worker content root");
    }
    const std::filesystem::path verifiedRelative = canonicalTarget.lexically_relative(canonicalRoot);
    if (verifiedRelative.empty() || verifiedRelative == "." ||
        verifiedRelative.is_absolute() || *verifiedRelative.begin() == "..")
    {
        throw std::runtime_error(std::string(label) + " escapes worker content root");
    }

    const std::uintmax_t fileSize = std::filesystem::file_size(canonicalTarget, ec);
    if (ec)
    {
        throw std::runtime_error(std::string("Cannot inspect ") + label);
    }
    const std::filesystem::file_time_type writeTime = std::filesystem::last_write_time(canonicalTarget, ec);
    if (ec)
    {
        throw std::runtime_error(std::string("Cannot inspect timestamp of ") + label);
    }

    ResolvedContentPath resolved;
    resolved.CanonicalFile = canonicalTarget;
    resolved.RelativeFile = verifiedRelative;
    resolved.FileStamp = verifiedRelative.generic_u8string() + '\n' +
        std::to_string(fileSize) + '\n' +
        std::to_string(writeTime.time_since_epoch().count());
    return resolved;
}

bool MatchesHttpEndpoint(const std::string& firstLine, const char* methodAndPath)
{
    const std::string prefix(methodAndPath);
    return firstLine == (prefix + " HTTP/1.1") || firstLine == (prefix + " HTTP/1.0");
}

bool HasCrossSiteFetchHeader(const std::map<std::string, std::string>& headers)
{
    const auto fetchSite = headers.find("sec-fetch-site");
    if (fetchSite == headers.end())
    {
        return false;
    }
    std::string lowered = fetchSite->second;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return lowered.find("cross-site") != std::string::npos;
}

struct WorkerState
{
    explicit WorkerState(WorkerConfig config)
        : Config(std::move(config)), Catalog(Config.ContentRoot)
    {
    }

    WorkerConfig Config;
    Editor::DemoCatalog Catalog;
    std::mutex StatusMutex;
    std::mutex RenderMutex;
    std::string CurrentJob;
    RayTracing::BackendInfo ActiveBackend;
    std::string Traversal = "idle";
    std::string Status = "Ready";
    RayTracing::CancellationSource Cancellation;
    std::map<std::string, RayTracing::CancellationSource> ActiveJobCancellations;
    std::deque<std::string> CancelledJobOrder;
    std::unordered_set<std::string> CancelledJobs;
    std::map<std::string, std::shared_ptr<RayTracing::IRayTracingRHI>> Backends;

    using SceneKey = std::pair<std::string, RayTracing::GeometryMode>;
    struct CachedScene
    {
        std::shared_ptr<const RayTracing::Scene> Scene;
        std::uint64_t Hash = 0;
        std::string Stamp;
    };
    std::map<SceneKey, CachedScene> Scenes;
    std::deque<SceneKey> SceneOrder;

    struct EditedVariant
    {
        std::string Key;
        std::shared_ptr<const RayTracing::Scene> Scene;
        uint64_t Hash = 0;
    };
    // Keep only the latest edited variant per demo/geometry, not one scene per slider position.
    std::map<SceneKey, EditedVariant> EditedScenes;

    struct DicedVariant
    {
        std::shared_ptr<const RayTracing::Scene> Source;
        std::string Backend;
        std::string Key;
        RayTracing::MicropolygonResult Prepared;
    } DicedScene;

    // RenderMutex protects one completed batch, including all progressive
    // passes. Cache identity excludes only the requested delivery rectangle.
    struct BatchResult
    {
        std::map<std::string, std::string> Key;
        std::weak_ptr<const RayTracing::Scene> Scene;
        RayTracing::RenderResult Result;
    } Batch;

    std::uint32_t CompletedTiles = 0;
    double CpuPercent = -1.0;
    double GpuPercent = -1.0;
    std::atomic<unsigned int> Connections{0};
};

struct ActiveJobRegistration
{
    WorkerState& State;
    std::string JobId;

    ~ActiveJobRegistration()
    {
        if (!JobId.empty())
        {
            std::lock_guard<std::mutex> lock(State.StatusMutex);
            State.ActiveJobCancellations.erase(JobId);
        }
    }
};

void RecordCancelledJobLocked(WorkerState& state, const std::string& job)
{
    if (state.CancelledJobs.insert(job).second)
    {
        state.CancelledJobOrder.push_back(job);
        while (state.CancelledJobOrder.size() > MaximumCancelledJobs)
        {
            state.CancelledJobs.erase(state.CancelledJobOrder.front());
            state.CancelledJobOrder.pop_front();
        }
    }
    if (state.CurrentJob == job)
    {
        state.Cancellation.Cancel();
    }
    const auto active = state.ActiveJobCancellations.find(job);
    if (active != state.ActiveJobCancellations.end())
    {
        active->second.Cancel();
    }
}

void TouchSceneCacheOrder(WorkerState& state, const WorkerState::SceneKey& key)
{
    const auto existing = std::find(state.SceneOrder.begin(), state.SceneOrder.end(), key);
    if (existing != state.SceneOrder.end())
    {
        state.SceneOrder.erase(existing);
    }
    state.SceneOrder.push_back(key);
    while (state.SceneOrder.size() > MaximumCachedScenes)
    {
        const WorkerState::SceneKey evicted = state.SceneOrder.front();
        state.SceneOrder.pop_front();
        state.Scenes.erase(evicted);
        state.EditedScenes.erase(evicted);
    }
}

void FinishRender(WorkerState& state, bool completed)
{
    std::lock_guard<std::mutex> lock(state.StatusMutex);
    state.CurrentJob.clear();
    state.Status = completed ? "Ready" : "Render stopped";
    if (completed)
    {
        ++state.CompletedTiles;
    }
}

std::shared_ptr<RayTracing::IRayTracingRHI> GetBackend(WorkerState& state, const std::string& name)
{
    std::shared_ptr<RayTracing::IRayTracingRHI> rhi;
    const auto found = state.Backends.find(name);
    if (found != state.Backends.end())
    {
        rhi = found->second;
    }
    else
    {
        if (name == "auto")
        {
            rhi = RayTracing::CreateRayTracingRHI();
        }
        else
        {
            rhi = RayTracing::CreateRayTracingRHI(ParseOfflineBackend(name));
        }
        if (!rhi || !rhi->GetBackendInfo().IsAvailable)
        {
            throw std::runtime_error("The requested native backend is unavailable: " + name);
        }
        const std::string resolvedName = OfflineBackendName(rhi->GetBackendInfo().Type);
        const auto existingResolved = state.Backends.find(resolvedName);
        if (existingResolved != state.Backends.end())
        {
            rhi = existingResolved->second;
        }
        else
        {
            state.Backends.emplace(resolvedName, rhi);
        }
        if (name == "auto")
        {
            state.Backends["auto"] = rhi;
        }
    }
    std::lock_guard<std::mutex> lock(state.StatusMutex);
    state.ActiveBackend = rhi->GetBackendInfo();
    state.Traversal = state.CurrentJob.empty() ? "idle" : "pending";
    return rhi;
}

void Render(WorkerState& state, Http::Socket socket, std::map<std::string, std::string> fields,
            bool planOnly = false)
{
    if (fields.at("version") != Protocol::Version)
    {
        throw std::runtime_error("Unsupported worker protocol version");
    }
    const std::string& sceneName = fields.at("scene");
    const std::string& modelPath = fields.at("model");
    Editor::DemoId demo;
    if (!Editor::ParseDemo(sceneName, demo))
    {
        throw std::runtime_error("Unknown scene key");
    }
    if (modelPath.size() > 4096 ||
        (demo == Editor::DemoId::ImportedModel) != !modelPath.empty())
    {
        throw std::runtime_error("Imported scenes require one model path");
    }

    ResolvedContentPath resolvedModel;
    if (demo == Editor::DemoId::ImportedModel)
    {
        resolvedModel = ResolveWorkerContentFile(state.Config.ContentRoot, modelPath, "model path");
        std::string extension = resolvedModel.CanonicalFile.extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
        if (extension != ".obj" && extension != ".ply")
        {
            throw std::runtime_error("Imported scenes require an OBJ or PLY model");
        }
    }

    RayTracing::GeometryMode geometry;
    if (!RayTracing::ParseGeometryMode(fields.at("geometry"), geometry))
    {
        throw std::runtime_error("Unknown geometry mode");
    }
    std::string assetKey = sceneName;
    if (demo == Editor::DemoId::ImportedModel)
    {
        assetKey += '\n' + resolvedModel.RelativeFile.generic_u8string();
    }
    const WorkerState::SceneKey sceneKey{assetKey, geometry};

    std::string backend = fields.at("backend");
    if (backend == "auto")
    {
        backend = state.Config.Backend;
    }
    const RayTracing::BackendType backendType = ParseOfflineBackend(backend);

    RenderOutput output;
    if (!ParseRenderOutput(fields.at("output"), output))
    {
        throw std::runtime_error("Unknown worker output mode");
    }
    const std::string& jobId = fields.at("job");
    if (jobId.empty() || jobId.size() > 128)
    {
        throw std::runtime_error("Invalid job identifier");
    }

    RayTracing::RenderSettings settings;
    const auto foundMicropolygons = fields.find("micropolygons");
    if (foundMicropolygons != fields.end())
    {
        settings.Micropolygons = ParseMicropolygons(foundMicropolygons->second);
    }
    const auto foundDicingPlan = fields.find("dicing_plan");
    if (foundDicingPlan != fields.end())
    {
        settings.DicingPlan = ParseDicingPlan(foundDicingPlan->second);
    }
    if (planOnly && !settings.Micropolygons.Enabled)
    {
        throw std::runtime_error("The planning endpoint requires enabled micropolygons");
    }
    if (!planOnly && settings.Micropolygons.Enabled && !settings.DicingPlan)
    {
        throw std::runtime_error("Tiled micropolygons require the coordinator's shared plan");
    }

    settings.Width = Protocol::UInt(fields, "width", 1, 1024);
    settings.Height = Protocol::UInt(fields, "height", 1, 1024);
    settings.FullWidth = Protocol::UInt(fields, "full_width", 1, 16384);
    settings.FullHeight = Protocol::UInt(fields, "full_height", 1, 16384);
    settings.TileX = Protocol::UInt(fields, "x", 0, 16383);
    settings.TileY = Protocol::UInt(fields, "y", 0, 16383);
    if (settings.TileX + settings.Width > settings.FullWidth ||
        settings.TileY + settings.Height > settings.FullHeight)
    {
        throw std::runtime_error("Tile lies outside the image");
    }
    settings.SamplesPerPixel = Protocol::UInt(fields, "samples", 1, 4096);
    settings.MaxReflectionBounces = Protocol::UInt(fields, "bounces", 0, 32);
    settings.ShadowsEnabled = Protocol::UInt(fields, "shadows", 0, 1) != 0;
    const std::string& algorithm = fields.at("algorithm");
    if (!RayTracing::ParseIntegrator(algorithm, settings.Integrator))
    {
        throw std::runtime_error("Unknown rendering algorithm");
    }
    if (!RayTracing::ParseRadiometry(fields.at("radiometry"), settings.Radiometry))
    {
        throw std::runtime_error("Unknown radiometry mode");
    }
    if (!RayTracing::ParseSampler(fields.at("sampler"), settings.Sampling))
    {
        throw std::runtime_error("Unknown sampling sequence");
    }
    settings.SamplingSeed = Protocol::UInt(fields, "sampling_seed", 0, std::numeric_limits<uint32_t>::max());
    settings.Adaptive.Enabled = Protocol::UInt(fields, "adaptive", 0, 1) != 0;
    settings.Medium.Enabled = Protocol::UInt(fields, "medium", 0, 1) != 0;
    settings.Medium.Minimum = Protocol::Vector(fields.at("medium_min"));
    settings.Medium.Maximum = Protocol::Vector(fields.at("medium_max"));
    settings.Medium.Absorption = Protocol::Vector(fields.at("medium_absorption"));
    settings.Medium.Scattering = Protocol::Vector(fields.at("medium_scattering"));
    settings.Medium.Anisotropy = Protocol::Float(fields, "medium_g");
    settings.Adaptive.DenoiserAware = Protocol::UInt(fields, "adaptive_denoise", 0, 1) != 0;
    settings.Adaptive.MinimumVarianceFraction = Protocol::Float(fields, "adaptive_variance_floor");
    if (!RayTracing::ParseReconstructionFilter(fields.at("denoiser"), settings.Reconstruction.Filter))
    {
        throw std::runtime_error("Unknown reconstruction filter");
    }
    settings.Reconstruction.Passes = Protocol::UInt(fields, "denoise_passes", 1, 5);
    settings.Reconstruction.NoiseScale = Protocol::Float(fields, "denoise_noise");
    settings.Reconstruction.RelativeColorScale = Protocol::Float(fields, "denoise_relative");
    settings.Reconstruction.AbsoluteColorScale = Protocol::Float(fields, "denoise_absolute");
    settings.Reconstruction.GeometryGuidance = Protocol::UInt(fields, "denoise_geometry", 0, 1) != 0;
    settings.Reconstruction.NormalScale = Protocol::Float(fields, "denoise_normal");
    settings.Reconstruction.RelativePlaneScale = Protocol::Float(fields, "denoise_plane");
    settings.Metropolis.BootstrapSamples = Protocol::UInt(fields, "mlt_bootstrap", 64, 65536);
    settings.Metropolis.ChainCount = Protocol::UInt(fields, "mlt_chains", 1, 128);
    settings.Metropolis.Seed = Protocol::UInt(fields, "mlt_seed", 0, std::numeric_limits<uint32_t>::max());
    settings.Metropolis.LargeStepProbability = Protocol::Float(fields, "mlt_large_step");
    settings.Metropolis.MutationScale = Protocol::Float(fields, "mlt_scale");
    settings.Photons.PhotonPaths = Protocol::UInt(fields, "photon_paths", 64, 1048576);
    settings.Photons.Seed = Protocol::UInt(fields, "photon_seed", 0, std::numeric_limits<uint32_t>::max());
    settings.Photons.RadiusScale = Protocol::Float(fields, "photon_radius");
    settings.Photons.Caustics = Protocol::UInt(fields, "photon_caustics", 0, 1) != 0;
    settings.Photons.Indirect = Protocol::UInt(fields, "photon_indirect", 0, 1) != 0;
    settings.ProgressivePhotons.PathsPerPass = Protocol::UInt(fields, "ppm_paths", 64, 1048576);
    settings.ProgressivePhotons.Seed = Protocol::UInt(fields, "ppm_seed", 0, std::numeric_limits<uint32_t>::max());
    settings.ProgressivePhotons.InitialRadiusScale = Protocol::Float(fields, "ppm_radius");
    settings.ProgressivePhotons.Alpha = Protocol::Float(fields, "ppm_alpha");
    settings.ProgressivePhotons.Caustics = Protocol::UInt(fields, "ppm_caustics", 0, 1) != 0;
    settings.ProgressivePhotons.Indirect = Protocol::UInt(fields, "ppm_indirect", 0, 1) != 0;
    settings.Vcm.LightPathsPerPass = Protocol::UInt(fields, "vcm_paths", 64, 1048576);
    settings.Vcm.Seed = Protocol::UInt(fields, "vcm_seed", 0, std::numeric_limits<uint32_t>::max());
    settings.Vcm.InitialRadiusScale = Protocol::Float(fields, "vcm_radius");
    settings.Vcm.Alpha = Protocol::Float(fields, "vcm_alpha");
    settings.PointGi.MaximumArea = Protocol::Float(fields, "point_area");
    settings.PointGi.MaximumSurfels = Protocol::UInt(fields, "point_surfels", 1, 1048576);
    settings.PointGi.DirectSamples = Protocol::UInt(fields, "point_direct", 1, 65536);
    settings.PointGi.GatherSamples = Protocol::UInt(fields, "point_gather", 1, 65536);
    settings.PointGi.Seed = Protocol::UInt(fields, "point_seed", 0, std::numeric_limits<uint32_t>::max());
    if (!RayTracing::ParseAcceleration(fields.at("accel"), settings.Acceleration))
    {
        throw std::runtime_error("Unknown acceleration structure");
    }
    if (!RayTracing::ParseBvhBuildPolicy(fields.at("bvh_build"), settings.BvhPolicy))
    {
        throw std::runtime_error("Unknown BVH build policy");
    }
    std::string accelerationError;
    if (!RayTracing::ValidateAcceleration({settings.Acceleration, settings.BvhPolicy}, accelerationError))
    {
        throw std::runtime_error(accelerationError);
    }
    settings.Adaptive.PilotSamples = Protocol::UInt(fields, "pilot_samples", 2, 256);
    settings.Adaptive.MinimumSamples = Protocol::UInt(fields, "min_samples", 2, 4096);
    settings.Adaptive.RelativeError = Protocol::Float(fields, "relative_error");
    settings.Adaptive.AbsoluteError = Protocol::Float(fields, "absolute_error");
    settings.Transport.ImportanceSampling = Protocol::UInt(fields, "importance", 0, 1) != 0;
    settings.Transport.NextEventEstimation = Protocol::UInt(fields, "nee", 0, 1) != 0;
    settings.Transport.RussianRoulette = Protocol::UInt(fields, "roulette", 0, 1) != 0;
    settings.Transport.RouletteStartDepth = Protocol::UInt(fields, "roulette_depth", 1, 32);
    if (!RayTracing::ParseMis(fields.at("mis"), settings.Transport.Mis))
    {
        throw std::runtime_error("Unknown MIS heuristic");
    }
    std::string integratorError;
    if (!RayTracing::ValidateMediumOptions(settings.Integrator, settings.Medium, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidateMetropolisOptions(settings.Metropolis, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidatePhotonMappingOptions(settings.Photons, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidateProgressivePhotonOptions(settings.ProgressivePhotons, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidateVertexConnectionMergingOptions(settings.Vcm, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidatePointGiOptions(settings.PointGi, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidateReconstructionOptions(settings.Reconstruction, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (output != RenderOutput::Png && output != RenderOutput::Exr &&
        settings.Reconstruction.Filter != RayTracing::ReconstructionFilter::None &&
        !settings.Adaptive.DenoiserAware)
    {
        throw std::runtime_error("Raw film jobs reconstruct only after full-frame assembly");
    }
    if (settings.Integrator == RayTracing::Algorithm::MetropolisLightTransport &&
        settings.Sampling != RayTracing::SampleSequence::Independent)
    {
        throw std::runtime_error("MLT requires independent primary samples");
    }
    if (!RayTracing::ValidateTransportOptions(settings.Integrator, settings.Transport, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidateRadiometry(settings.Integrator, settings.Radiometry, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidateAdaptiveOptions(settings.Integrator, settings.Adaptive, settings.SamplesPerPixel, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidateIntegrator(backendType, settings.Integrator, integratorError))
    {
        throw std::runtime_error(integratorError);
    }

    const std::string environmentPath = fields.at("environment");
    const float environmentIntensity = Protocol::Float(fields, "environment_intensity");
    const float environmentRotation = Protocol::Float(fields, "environment_rotation");
    if (environmentIntensity < 0.0f || environmentIntensity > 1000000.0f ||
        std::fabs(environmentRotation) > 1000000.0f ||
        environmentPath.size() > 4096 || environmentPath.find('\0') != std::string::npos)
    {
        throw std::runtime_error("Invalid environment light settings");
    }
    ResolvedContentPath resolvedEnvironment;
    if (!environmentPath.empty())
    {
        resolvedEnvironment = ResolveWorkerContentFile(state.Config.ContentRoot, environmentPath, "environment path");
    }

    const std::vector<MaterialOverride> materials = Protocol::ParseMaterials(fields.at("materials"));
    const std::vector<InstanceMotionOverride> motions = Protocol::ParseInstanceMotions(fields.at("instance_motion"));
    if (!motions.empty() && geometry != RayTracing::GeometryMode::Instanced)
    {
        throw std::runtime_error("Instance motion requires instanced geometry");
    }
    for (const Arvo::Distributed::MaterialOverride& entry : materials)
    {
        if (!RayTracing::ValidateMaterialSupport(entry.Scattering, backendType, settings.Integrator, integratorError))
        {
            throw std::runtime_error(integratorError);
        }
    }

    RayTracing::Camera camera;
    camera.Lens.Radius = Protocol::Float(fields, "lens_radius");
    camera.Lens.FocusDistance = Protocol::Float(fields, "focus_distance");
    camera.Motion = Protocol::ParseCameraExposure(fields.at("camera_exposure"));
    if (!RayTracing::ValidateCameraMotionSupport(settings.Integrator, camera.Motion, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (!RayTracing::ValidateCameraLens(camera.Lens, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    camera.Position = {Protocol::Float(fields, "px"), Protocol::Float(fields, "py"), Protocol::Float(fields, "pz")};
    camera.Target = {Protocol::Float(fields, "tx"), Protocol::Float(fields, "ty"), Protocol::Float(fields, "tz")};
    camera.Up = {Protocol::Float(fields, "ux"), Protocol::Float(fields, "uy"), Protocol::Float(fields, "uz")};
    camera.VerticalFieldOfViewDegrees = Protocol::Float(fields, "fov");
    camera.PixelAspectRatio = Protocol::Float(fields, "pixel_aspect");
    if (!RayTracing::ValidateCameraPixelAspect(camera.PixelAspectRatio, integratorError))
    {
        throw std::runtime_error(integratorError);
    }
    if (camera.VerticalFieldOfViewDegrees <= 1.0f || camera.VerticalFieldOfViewDegrees >= 179.0f ||
        RayTracing::Dot(camera.Target - camera.Position, camera.Target - camera.Position) < 1e-12f ||
        RayTracing::Dot(RayTracing::Cross(camera.Target - camera.Position, camera.Up),
                        RayTracing::Cross(camera.Target - camera.Position, camera.Up)) < 1e-12f)
    {
        throw std::runtime_error("Invalid render camera");
    }

    std::unique_lock<std::mutex> rendering(state.RenderMutex, std::try_to_lock);
    if (!rendering.owns_lock())
    {
        Http::Reply(socket, 409, "Worker is busy");
        return;
    }

    RayTracing::CancellationToken cancellation;
    {
        std::lock_guard<std::mutex> lock(state.StatusMutex);
        if (state.CancelledJobs.find(jobId) != state.CancelledJobs.end())
        {
            Http::Reply(socket, 409, "Job cancelled");
            return;
        }
        state.CurrentJob = jobId;
        state.Cancellation = RayTracing::CancellationSource{};
        state.ActiveJobCancellations[jobId] = state.Cancellation;
        cancellation = state.Cancellation.GetToken();
        state.Status = "Loading " + sceneName;
    }
    ActiveJobRegistration activeJob{state, jobId};

    Http::Bytes bytes;
    std::map<std::string, std::string> metadata;
    bool planReplyReady = false;
    try
    {
        const std::string expectedStamp = demo == Editor::DemoId::ImportedModel
            ? resolvedModel.FileStamp : sceneName;
        const auto cachedSceneIt = state.Scenes.find(sceneKey);
        if (cachedSceneIt == state.Scenes.end() || cachedSceneIt->second.Stamp != expectedStamp)
        {
            state.EditedScenes.erase(sceneKey);
            const Arvo::Editor::SceneSnapshot snapshot = demo == Editor::DemoId::ImportedModel
                ? state.Catalog.LoadModelFile(resolvedModel.RelativeFile.generic_u8string())
                : state.Catalog.Load(demo);
            std::shared_ptr<const RayTracing::Scene> builtScene = Editor::BuildOfflineScene(snapshot, geometry);
            if (!builtScene)
            {
                throw std::runtime_error("Cannot prepare worker scene");
            }
            const std::uint64_t builtHash = Protocol::SceneHash(*builtScene);
            state.Scenes[sceneKey] = {std::move(builtScene), builtHash, expectedStamp};
        }
        TouchSceneCacheOrder(state, sceneKey);

        std::shared_ptr<const RayTracing::Scene> scene = state.Scenes.at(sceneKey).Scene;
        std::uint64_t sceneHash = state.Scenes.at(sceneKey).Hash;
        if (!materials.empty() || !motions.empty() || !environmentPath.empty() ||
            scene->Environment.Image.IsValid() || scene->Environment.Intensity != environmentIntensity ||
            scene->Environment.RotationRadians != environmentRotation)
        {
            std::string environmentKey = environmentPath + '\n' +
                Protocol::Number(environmentIntensity) + '\n' +
                Protocol::Number(environmentRotation);
            if (!environmentPath.empty())
            {
                environmentKey += '\n' + resolvedEnvironment.FileStamp;
            }
            const std::string key = Protocol::EncodeMaterials(materials) + '\n' +
                Protocol::EncodeInstanceMotions(motions) + '\n' +
                environmentKey;
            Arvo::Distributed::WorkerState::EditedVariant& variant = state.EditedScenes[sceneKey];
            if (!variant.Scene || variant.Key != key)
            {
                std::shared_ptr<RayTracing::Scene> edited = std::make_shared<RayTracing::Scene>(*scene);
                Protocol::ApplyMaterials(*edited, materials);
                Protocol::ApplyInstanceMotions(*edited, motions);
                edited->Environment = {};
                edited->Environment.Intensity = environmentIntensity;
                edited->Environment.RotationRadians = environmentRotation;
                if (!environmentPath.empty())
                {
                    edited->Environment = Editor::FileResourceLoader::LoadEnvironment(
                        resolvedEnvironment.CanonicalFile,
                        environmentIntensity,
                        environmentRotation);
                }
                variant = {key, edited, Protocol::SceneHash(*edited)};
            }
            scene = variant.Scene;
            sceneHash = variant.Hash;
        }

        if (!RayTracing::ValidateSceneMotionSupport(settings.Integrator, *scene, integratorError))
        {
            throw std::runtime_error(integratorError);
        }
        if (!RayTracing::ValidateReconstructionSupport(camera, RayTracing::HasSceneMotion(*scene),
                                                       settings.Reconstruction, settings.Medium,
                                                       integratorError))
        {
            throw std::runtime_error(integratorError);
        }

        const std::shared_ptr<RayTracing::IRayTracingRHI> rhi = GetBackend(state, backend);
        if (settings.Micropolygons.Enabled)
        {
            std::string key;
            for (const char* field : {"micropolygons", "full_width", "full_height", "px", "py", "pz", "tx",
                                      "ty", "tz", "ux", "uy", "uz", "fov", "pixel_aspect"})
            {
                key += fields.at(field) + '\n';
            }
            Arvo::Distributed::WorkerState::DicedVariant& cache = state.DicedScene;
            const std::string planKey =
                settings.DicingPlan ? EncodeDicingPlan(*settings.DicingPlan) : std::string{};
            const bool reuse =
                !planOnly && cache.Source == scene && cache.Backend == backend && cache.Key == key + planKey;
            if (!reuse)
            {
                Arvo::RayTracing::MicropolygonResult diced =
                    rhi->PrepareMicropolygons(*scene, camera, settings, cancellation);
                if (diced.Status != RayTracing::RenderStatus::Completed)
                {
                    if (diced.Status == RayTracing::RenderStatus::Cancelled)
                    {
                        {
                            std::lock_guard<std::mutex> lock(state.StatusMutex);
                            state.CurrentJob.clear();
                            state.Status = "Dicing cancelled";
                        }
                        Http::Reply(socket, 409, "Job cancelled");
                        return;
                    }
                    throw std::runtime_error(diced.Error);
                }
                cache = {scene, backend, key + EncodeDicingPlan(*diced.Plan), std::move(diced)};
            }
            if (planOnly)
            {
                const std::string reply = Http::EncodeFields({
                    {"micropolygon_wire", MicropolygonWireVersion},
                    {"scene_hash", std::to_string(sceneHash)},
                    {"dicing_plan", EncodeDicingPlan(*cache.Prepared.Plan)},
                    {"input_triangles", std::to_string(cache.Prepared.InputTriangles)},
                    {"output_triangles", std::to_string(cache.Prepared.OutputTriangles)},
                    {"clamped_components", std::to_string(cache.Prepared.ClampedComponents)}
                });
                bytes.assign(reply.begin(), reply.end());
                {
                    std::lock_guard<std::mutex> lock(state.StatusMutex);
                    state.CurrentJob.clear();
                    state.Status = "Ready";
                }
                planReplyReady = true;
            }
            else
            {
                scene = cache.Prepared.Geometry;
                settings.Micropolygons.Enabled = false;
                settings.DicingPlan.reset();
            }
        }

        if (!planReplyReady)
        {
            {
                std::lock_guard<std::mutex> lock(state.StatusMutex);
                state.Status = "Rendering " + std::to_string(settings.TileX) + "," + std::to_string(settings.TileY);
            }
            const Clock::time_point start = Clock::now();
            RayTracing::RenderSettings domain = settings;
            // Hash the complete tile request before removing delivery coordinates from the cache key.
            const uint64_t requestHash = output == RenderOutput::Png ? 0 : FilmRequestHash(Http::EncodeFields(fields));
            const bool batched = fields.count("batch_width") != 0;
            if (batched)
            {
                domain.TileX = Protocol::UInt(fields, "batch_x", 0, 16383);
                domain.TileY = Protocol::UInt(fields, "batch_y", 0, 16383);
                domain.Width = Protocol::UInt(fields, "batch_width", 1, settings.FullWidth);
                domain.Height = Protocol::UInt(fields, "batch_height", 1, settings.FullHeight);
                const RayTracing::TransportSchedule schedule = RayTracing::FindIntegrator(settings.Integrator)->Schedule;
                if (schedule == RayTracing::TransportSchedule::CameraSamples ||
                    static_cast<uint64_t>(domain.Width) * domain.Height > BatchPixelLimit(schedule) ||
                    domain.TileX + domain.Width > settings.FullWidth ||
                    domain.TileY + domain.Height > settings.FullHeight ||
                    !ContainsTile(domain, settings))
                {
                    throw std::runtime_error("Invalid transport batch");
                }
                for (const char* key : {"x", "y", "width", "height"})
                {
                    fields.erase(key);
                }
            }

            RayTracing::RenderResult result;
            if (!batched || state.Batch.Key != fields || state.Batch.Scene.lock() != scene)
            {
                state.Batch = {};
                RayTracing::RenderJob job = rhi->RenderAsync(scene, camera, domain);
                while (!job.IsReady())
                {
                    if (cancellation.IsCancellationRequested())
                    {
                        job.Cancel();
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                result = job.GetResult();
                if (batched && result.Status == RayTracing::RenderStatus::Completed &&
                    !cancellation.IsCancellationRequested())
                {
                    state.Batch = {std::move(fields), scene, std::move(result)};
                }
            }
            if (batched && !state.Batch.Key.empty() && !cancellation.IsCancellationRequested())
            {
                result = CropTransportBatch(state.Batch.Result, domain, settings);
            }

            RayTracing::GeometryGuideResult guides;
            if (result.Status == RayTracing::RenderStatus::Completed &&
                (output == RenderOutput::GuidedFilm || output == RenderOutput::Exr))
            {
                guides = rhi->CaptureGeometryGuides(*scene, camera, settings, cancellation);
                if (guides.Status != RayTracing::RenderStatus::Completed)
                {
                    result.Status = guides.Status;
                    result.Error = std::move(guides.Error);
                }
            }

            const std::chrono::milliseconds::rep milliseconds =
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
            if (result.Status == RayTracing::RenderStatus::Cancelled || cancellation.IsCancellationRequested())
            {
                FinishRender(state, false);
                Http::Reply(socket, 409, "Job cancelled");
                return;
            }
            if (result.Status != RayTracing::RenderStatus::Completed)
            {
                throw std::runtime_error(result.Error);
            }

            const char* traversal = OfflineTraversalName(result.Statistics.Traversal);
            {
                std::lock_guard<std::mutex> lock(state.StatusMutex);
                state.Traversal = traversal;
            }
            if (result.Output.GetWidth() != settings.Width || result.Output.GetHeight() != settings.Height)
            {
                throw std::runtime_error("Backend returned invalid tile dimensions");
            }
            if (output != RenderOutput::Png)
            {
                FilmTile tile;
                tile.Film = std::move(result.Film);
                if (output == RenderOutput::Exr)
                {
                    tile.ReconstructedRadiance = std::move(result.ReconstructedRadiance);
                }
                tile.Geometry = std::move(guides.Image);
                tile.FullWidth = settings.FullWidth;
                tile.FullHeight = settings.FullHeight;
                tile.X = settings.TileX;
                tile.Y = settings.TileY;
                tile.Backend = backendType;
                tile.Integrator = settings.Integrator;
                tile.Sampling = settings.Sampling;
                tile.Radiometry = settings.Radiometry;
                tile.SamplingSeed = settings.SamplingSeed;
                tile.RenderMilliseconds = static_cast<uint64_t>(milliseconds);
                tile.SceneHash = sceneHash;
                tile.RequestHash = requestHash;
                bytes = EncodeFilmTile(tile);
            }
            else
            {
                bytes = {'A', 'R', 'V', '1'};
                Protocol::Append32(bytes, settings.Width);
                Protocol::Append32(bytes, settings.Height);
                Protocol::Append64(bytes, static_cast<std::uint64_t>(milliseconds));
                Protocol::Append64(bytes, sceneHash);
                const std::vector<uint8_t>& pixels = result.Output.GetPixelsRGBA8();
                bytes.insert(bytes.end(), pixels.begin(), pixels.end());
            }
            if (cancellation.IsCancellationRequested())
            {
                FinishRender(state, false);
                Http::Reply(socket, 409, "Job cancelled");
                return;
            }
            metadata = Capabilities(rhi->GetBackendInfo(), traversal);
            FinishRender(state, true);
        }
    }
    catch (...)
    {
        std::lock_guard<std::mutex> lock(state.StatusMutex);
        state.CurrentJob.clear();
        state.Status = "Render failed";
        throw;
    }

    // A client can request its next tile as soon as the last byte arrives.
    // Never rethrow a partial send failure after HTTP 200 headers may already be
    // on the wire, which would otherwise inject ASCII HTTP 400 bytes into the stream.
    rendering.unlock();
    try
    {
        Http::Reply(
            socket,
            200,
            bytes,
            planReplyReady ? "text/plain" : "application/octet-stream",
            [&]() { return cancellation.IsCancellationRequested(); },
            metadata);
    }
    catch (...)
    {
    }
}

struct RequestFailure : std::runtime_error
{
    int Status;

    RequestFailure(int status, const char* message)
        : std::runtime_error(message), Status(status)
    {
    }
};

void Temporal(WorkerState& state, Http::Socket socket, Http::Message& request,
              const RayTracing::CancellationToken& cancellation)
{
    // The handler acquired RenderMutex before receiving the body. No persistent
    // history is kept here: the caller owns publication and supplies every input.
    Arvo::Distributed::TemporalPacket packet = DecodeTemporalRequest(request.Body, cancellation);
    if (packet.Job != request.Headers.at("x-arvo-job"))
    {
        throw std::runtime_error("Temporal job header mismatch");
    }
    Http::Bytes{}.swap(request.Body);
    const char* name = OfflineBackendName(packet.Backend);
    {
        std::lock_guard<std::mutex> lock(state.StatusMutex);
        state.Status = "Reconstructing complete temporal frame";
    }
    if (cancellation.IsCancellationRequested())
    {
        throw RequestFailure(409, "Temporal job cancelled");
    }
    const std::shared_ptr<RayTracing::IRayTracingRHI> rhi = GetBackend(state, name);
    Arvo::RayTracing::TemporalResult result = rhi->ReconstructTemporal(
        packet.Frame(),
        packet.Previous ? &*packet.Previous : nullptr,
        packet.Options,
        cancellation);
    if (result.Status == RayTracing::RenderStatus::Cancelled || cancellation.IsCancellationRequested())
    {
        throw RequestFailure(409, "Temporal job cancelled");
    }
    if (result.Status != RayTracing::RenderStatus::Completed)
    {
        throw std::runtime_error(result.Error);
    }
    Arvo::Distributed::Http::Bytes bytes = EncodeTemporalResponse(packet, result, cancellation);
    try
    {
        Http::Reply(
            socket,
            200,
            bytes,
            "application/octet-stream",
            [&]() { return cancellation.IsCancellationRequested(); });
    }
    catch (...)
    {
        // Avoid writing a second HTTP error response onto a half-sent HTTP 200 stream.
    }
}

void Handle(WorkerState& state, Http::Socket socket)
{
    std::unique_lock<std::mutex> nativeLock(state.RenderMutex, std::defer_lock);
    RayTracing::CancellationToken nativeCancellation;
    std::string nativeJobId;
    bool nativeAdmitted = false;
    bool nativeSucceeded = false;
    try
    {
        constexpr size_t MaximumRenderRequestBytes = 4 * 1024 * 1024;
        Arvo::Distributed::Http::Message request = Http::ReadRequest(
            socket,
            MaximumTemporalRequestBytes,
            [&](const Http::Message& headers, size_t bytes, int& bodyTimeout)
            {
                if (headers.Headers.find("origin") != headers.Headers.end() ||
                    HasCrossSiteFetchHeader(headers.Headers))
                {
                    throw RequestFailure(403, "Cross-origin browser requests are forbidden");
                }
                if (!state.Config.Token.empty())
                {
                    const auto auth = headers.Headers.find("authorization");
                    if (auth == headers.Headers.end() || auth->second != "Bearer " + state.Config.Token)
                    {
                        throw RequestFailure(401, "Worker authorization required");
                    }
                }
                if (!MatchesHttpEndpoint(headers.FirstLine, "POST /temporal"))
                {
                    if (bytes > MaximumRenderRequestBytes)
                    {
                        throw RequestFailure(400, "Worker form exceeds limit");
                    }
                    return;
                }
                const auto id = headers.Headers.find("x-arvo-job");
                if (id == headers.Headers.end() || id->second.empty() || id->second.size() > 128)
                {
                    throw RequestFailure(400, "Native upload requires a job identifier");
                }
                if (!nativeLock.try_lock())
                {
                    throw RequestFailure(409, "Worker is busy");
                }
                constexpr int NativeUploadTimeoutSeconds = 600;
                bodyTimeout = NativeUploadTimeoutSeconds;
                std::lock_guard<std::mutex> status(state.StatusMutex);
                if (state.CancelledJobs.find(id->second) != state.CancelledJobs.end())
                {
                    throw RequestFailure(409, "Native job cancelled");
                }
                state.Cancellation = RayTracing::CancellationSource{};
                state.ActiveJobCancellations[id->second] = state.Cancellation;
                nativeJobId = id->second;
                nativeCancellation = state.Cancellation.GetToken();
                state.CurrentJob = id->second;
                state.Status = "Receiving complete temporal frame";
                nativeAdmitted = true;
            },
            [&]() { return nativeCancellation.IsCancellationRequested(); },
            30);

        if (MatchesHttpEndpoint(request.FirstLine, "GET /status"))
        {
            std::map<std::string, std::string> fields;
            {
                std::lock_guard<std::mutex> lock(state.StatusMutex);
                fields = {
                    {"version", Protocol::Version},
                    {"temporal_wire", TemporalWireVersion},
                    {"micropolygon_wire", MicropolygonWireVersion},
                    {"status", state.Status},
                    {"job", state.CurrentJob},
                    {"cpu", Protocol::Number(state.CpuPercent)},
                    {"gpu", Protocol::Number(state.GpuPercent)},
                    {"gpu_scope", "device0"},
                    {"cpu_scope", "process_normalized"},
                    {"completed", std::to_string(state.CompletedTiles)}
                };
                fields.merge(Capabilities(state.ActiveBackend, state.Traversal));
            }
            Http::Reply(socket, 200, Http::EncodeFields(fields));
        }
        else if (MatchesHttpEndpoint(request.FirstLine, "POST /render"))
        {
            Render(state, socket, Http::ParseFields(Http::Text(request.Body)));
        }
        else if (MatchesHttpEndpoint(request.FirstLine, "POST /micropolygon-plan"))
        {
            Render(state, socket, Http::ParseFields(Http::Text(request.Body)), true);
        }
        else if (MatchesHttpEndpoint(request.FirstLine, "POST /temporal"))
        {
            Temporal(state, socket, request, nativeCancellation);
            nativeSucceeded = true;
        }
        else if (MatchesHttpEndpoint(request.FirstLine, "POST /cancel"))
        {
            const std::map<std::string, std::string> fields = Http::ParseFields(Http::Text(request.Body));
            const std::string& job = fields.at("job");
            if (job.empty() || job.size() > 128)
            {
                throw std::runtime_error("Invalid cancellation identifier");
            }
            {
                std::lock_guard<std::mutex> lock(state.StatusMutex);
                RecordCancelledJobLocked(state, job);
            }
            Http::Reply(socket, 200, "Cancelled\n");
        }
        else
        {
            Http::Reply(socket, 404, "Unknown worker endpoint");
        }
    }
    catch (const RequestFailure& error)
    {
        try
        {
            Http::Reply(socket, error.Status, error.what());
        }
        catch (...)
        {
        }
    }
    catch (const std::exception& error)
    {
        try
        {
            Http::Reply(socket, nativeCancellation.IsCancellationRequested() ? 409 : 400, error.what());
        }
        catch (...)
        {
        }
    }
    if (nativeAdmitted)
    {
        std::lock_guard<std::mutex> lock(state.StatusMutex);
        if (!nativeJobId.empty())
        {
            state.ActiveJobCancellations.erase(nativeJobId);
        }
        state.CurrentJob.clear();
        state.Status = nativeSucceeded
            ? "Ready"
            : (nativeCancellation.IsCancellationRequested() ? "Native job cancelled" : "Native job failed");
    }
    Http::Close(socket);
    --state.Connections;
}

} // namespace

int RunWorker(const WorkerConfig& config)
{
    const std::shared_ptr<WorkerState> stateOwner = std::make_shared<WorkerState>(config);
    Arvo::Distributed::WorkerState& state = *stateOwner;
    GetBackend(state, config.Backend);
    state.Config.Backend = OfflineBackendName(state.ActiveBackend.Type);
    const Arvo::Distributed::Http::Socket listener = Http::Listen(config.BindAddress, config.Port);
    std::cout << "Arvo worker ready at http://" << config.BindAddress << ':' << config.Port
              << " backend=" << state.Config.Backend << " assets=" << config.ContentRoot.string() << std::endl;

    std::thread telemetry([stateOwner]()
    {
        Arvo::Distributed::WorkerState& worker = *stateOwner;
        GpuMeter gpu;
        Clock::time_point previousTime = Clock::now();
        double previousCpu = CpuSeconds();
        for (;;)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const Clock::time_point now = Clock::now();
            const double cpu = CpuSeconds();
            const double elapsed = std::chrono::duration<double>(now - previousTime).count();
            const double utilization = (cpu < 0.0 || previousCpu < 0.0)
                ? -1.0
                : std::clamp((cpu - previousCpu) / elapsed / std::max(1U, std::thread::hardware_concurrency()) * 100.0,
                             0.0, 100.0);
            {
                std::lock_guard<std::mutex> lock(worker.StatusMutex);
                worker.CpuPercent = utilization;
                worker.GpuPercent = gpu.Read();
            }
            previousCpu = cpu;
            previousTime = now;
        }
    });
    telemetry.detach();

    for (;;)
    {
        const Arvo::Distributed::Http::Socket connection = Http::Accept(listener);
        if (connection == Http::InvalidSocket)
        {
            continue;
        }
        if (state.Connections.fetch_add(1) >= 16)
        {
            --state.Connections;
            Http::ReplyBusy503(connection);
            Http::Close(connection);
            continue;
        }
        try
        {
            std::thread([stateOwner, connection]()
            {
                Handle(*stateOwner, connection);
            }).detach();
        }
        catch (...)
        {
            --state.Connections;
            Http::Close(connection);
        }
    }
}

} // namespace Arvo::Distributed
