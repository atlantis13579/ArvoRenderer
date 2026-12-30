#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::CudaEmissionHost
{
    PreparedEmissionScene PrepareEmitters(const Scene& scene)
    {
        return HostBuilders::PrepareEmissionScene(scene, false);
    }
}
