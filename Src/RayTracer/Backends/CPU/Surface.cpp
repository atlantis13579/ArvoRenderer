#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "RayTracer/Backends/CPU/EnvironmentMap.h"
#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
Float3 Background(const Scene& scene, const Ray& ray)
{
    if (scene.Environment.Image.IsValid())
    {
        return EnvironmentRadiance(scene.Environment, ray.Direction);
    }
    const float blend = std::max(0.0f, std::min(1.0f, ray.Direction.Y * 0.5f + 0.5f));
    return scene.BackgroundBottom * (1.0f - blend) + scene.BackgroundTop * blend;
}
}
