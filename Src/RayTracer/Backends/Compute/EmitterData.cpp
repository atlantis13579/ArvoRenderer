#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::ComputeEmission
{
    PreparedEmissionScene PrepareEmitters(const Scene& scene)
    {
        return HostBuilders::PrepareEmissionScene(scene, false);
    }
}
