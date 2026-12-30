#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::CudaSpectralHost
{
    RenderStatus BuildSceneInputs(
        const Scene& scene,
        const SpectralSceneData::Cancellation& cancel,
        SpectralSceneData::Scene& output,
        std::string& error)
    {
        return HostBuilders::BuildSpectralSceneInputs(scene, cancel, output, error);
    }
}
