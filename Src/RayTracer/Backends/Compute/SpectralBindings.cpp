#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::ComputeSpectralHost
{
    RenderStatus BuildGpuInputs(
        const Scene& scene,
        const MediumOptions& medium,
        const SpectralSceneData::Cancellation& cancel,
        SpectralSceneData::GpuScene& destination,
        std::string& error)
    {
        return HostBuilders::BuildSpectralGpuInputs(scene, medium, cancel, destination, error);
    }
}
