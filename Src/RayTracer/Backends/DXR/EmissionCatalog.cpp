#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::DxrEmission
{
    EmissionCatalog BuildCatalog(const Scene& scene)
    {
        return HostBuilders::BuildEmissionCatalog(scene);
    }
}
