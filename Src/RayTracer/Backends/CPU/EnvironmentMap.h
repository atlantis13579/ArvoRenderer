#pragma once
#include "Renderer/EnvironmentData.h"

namespace Arvo::RayTracing::Cpu
{
Float2 EnvironmentUv(Float3 direction, float rotation);
Float3 EnvironmentRadiance(const EnvironmentLight& light, Float3 direction);
float EnvironmentPdf(const EnvironmentDistribution& environment, Float3 direction);
Float3 SampleEnvironment(const EnvironmentDistribution& environment, Float2 variates, float& pdf);
}
