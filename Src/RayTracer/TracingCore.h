#pragma once

#include "Renderer/RayTracingBackendCommon.h"
#include "Renderer/SubsurfaceValidation.h"

#include <cstdint>
#include <functional>
#include <memory>

namespace Arvo
{
namespace RayTracing
{
struct EnvironmentDistribution;
struct PreparedEmissionScene;
namespace Cpu { struct PreparedSpectralFrame; class SceneAccelerator; }
namespace Detail
{
    using UnitFunction = std::function<void(uint32_t)>;

    // A backend-owned persistent pool. No worker is created while rendering a frame.
    class PersistentExecutor
    {
    public:
        explicit PersistentExecutor(uint32_t workerCount);
        ~PersistentExecutor();

        PersistentExecutor(const PersistentExecutor&) = delete;
        PersistentExecutor& operator=(const PersistentExecutor&) = delete;

        uint32_t GetWorkerCount() const;
        void Execute(
            uint32_t unitCount,
            uint32_t requestedWorkers,
            const UnitFunction& function,
            const CancellationProbe& cancellation);

    private:
        struct Impl;
        std::unique_ptr<Impl> m_Impl;
    };

    // Each instance is scoped to one immutable scene lifetime and the serial
    // submission queue. Native work may share the completed read-only tables.
    struct CpuScenePreparation
    {
        const Scene* Source = nullptr;
        AccelerationOptions Options;
        std::shared_ptr<const Cpu::SceneAccelerator> Traversal;
        std::shared_ptr<const EnvironmentDistribution> Environment;
        std::shared_ptr<const PreparedEmissionScene> Emitters;
        CameraInteriorCache Interior;

        bool PrepareTraversal(const Scene& scene, AccelerationOptions options,
                              const CancellationProbe& cancelled);
    };

    RenderResult RenderCpuTiles(
        const Scene& scene,
        const Camera& camera,
        const RenderSettings& settings,
        PersistentExecutor& executor,
        const CancellationProbe& cancellation,
        const Cpu::PreparedSpectralFrame* spectral = nullptr,
        CpuScenePreparation* preparation = nullptr);

    // Fixed-time diagnostic queries have no light-transport schedule to validate.
    bool ValidateRenderInput(
        const Scene& scene,
        const Camera& camera,
        const RenderSettings& settings,
        std::string& error, bool validateMotionSchedule = true);
}
}
}
