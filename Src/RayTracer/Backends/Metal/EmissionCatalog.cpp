#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::MetalEmission
{
    EmissionCatalog BuildCatalog(const Scene& scene)
    {
        return HostBuilders::BuildEmissionCatalog(scene);
    }
}
