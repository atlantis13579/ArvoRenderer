#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::CudaEmissionHost
{
    EmissionCatalog BuildCatalog(const Scene& scene)
    {
        return HostBuilders::BuildEmissionCatalog(scene);
    }
}
