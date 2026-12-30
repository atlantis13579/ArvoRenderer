#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::DxrEmission
{
    PreparedEmissionScene PrepareEmitters(const Scene& scene)
    {
        return HostBuilders::PrepareEmissionScene(scene, false);
    }
}
