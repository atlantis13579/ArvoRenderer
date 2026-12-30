#include "RayTracer/HostBuilders/HostBuilders.h"

#include <utility>

namespace Arvo::RayTracing::Cpu
{
    PreparedEmissionScene PrepareEmitters(
        const Scene& scene,
        std::shared_ptr<const EnvironmentDistribution> environment)
    {
        return HostBuilders::PrepareEmissionScene(scene, true, std::move(environment));
    }
}
