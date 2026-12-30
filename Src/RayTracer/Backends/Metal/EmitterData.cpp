#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::MetalEmission
{
    PreparedEmissionScene PrepareEmitters(const Scene& scene)
    {
        return HostBuilders::PrepareEmissionScene(scene, false);
    }
}
