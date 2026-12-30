#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::Cpu
{
    EmissionCatalog BuildEmissionCatalog(const Scene& scene)
    {
        return HostBuilders::BuildEmissionCatalog(scene);
    }
}
