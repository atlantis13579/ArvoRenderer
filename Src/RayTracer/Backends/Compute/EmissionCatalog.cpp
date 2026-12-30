#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::ComputeEmission
{
    EmissionCatalog BuildCatalog(const Scene& scene)
    {
        return HostBuilders::BuildEmissionCatalog(scene);
    }
}
