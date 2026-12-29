#pragma once
#include "Renderer/EmitterData.h"
#include "RayTracer/Backends/CPU/CpuTransport.h"

namespace Arvo::RayTracing::Cpu
{
inline constexpr uint32_t PhotonMaximumReflections = 32;
using PhotonDispatcher = std::function<void(uint32_t, const std::function<void(uint32_t)>&)>;
// One global seeded photon population is reused for every camera sample.
// Crops regenerate that population, then evaluate only their own camera pixels.
bool RenderPhotonFrame(const Scene&, const SceneAccelerator&,
                       const PreparedEmissionScene&, const CameraFrame&, const RenderSettings&,
                       LinearFilm&, AtomicStatistics&, const CancellationProbe&, const PhotonDispatcher&,
                       std::string& error);
} // namespace Arvo::RayTracing::Cpu
