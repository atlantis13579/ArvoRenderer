#pragma once
#include "Renderer/EmitterData.h"
#include "RayTracer/Backends/CPU/CpuTransport.h"
#include <array>

namespace Arvo::RayTracing::Cpu
{
inline constexpr uint32_t ProgressivePhotonMaximumReflections = 32;
struct ProgressivePhotonPixel
{
    double RadiusSquared = 0, EffectiveCount = 0;
    std::array<double, 3> Flux{};
};
// Update the radius and flux after a photon pass.
void AdvanceProgressivePhotonPixel(ProgressivePhotonPixel&, uint64_t arrivals,
                                   const std::array<double, 3>& weightedFlux, double alpha);
using ProgressivePhotonDispatcher = std::function<void(uint32_t, const std::function<void(uint32_t)>&)>;
bool RenderProgressivePhotonFrame(const Scene&, const SceneAccelerator&,
                       const PreparedEmissionScene&, const CameraFrame&,
                                  const RenderSettings&, LinearFilm&, AtomicStatistics&,
                                  const CancellationProbe&, const ProgressivePhotonDispatcher&,
                                  std::string& error);
} // namespace Arvo::RayTracing::Cpu
