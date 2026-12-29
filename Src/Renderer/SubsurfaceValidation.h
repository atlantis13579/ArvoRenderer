#pragma once
#include "Renderer/RayTracing.h"
#include <array>

namespace Arvo::RayTracing
{
// Classify a common camera or analytic emitter origin against closed dielectric
// boundaries. The path integrators handle subsequent boundary crossings.
bool HasAttenuatingInterior(const Scene&);
// The initial medium plus one enclosing medium per supported transmission.
using InteriorParents = std::array<uint32_t, 32>;
using InteriorStack = std::array<uint32_t, 1 + InteriorParents{}.size()>;
InteriorStack InitialInterior(const Scene&, Float3 origin);

// Scoped to a prepared scene. Multiple tiles or pilot passes at the same
// camera position share one boundary query, including a miss.
class CameraInteriorCache
{
public:
    uint32_t Resolve(const Scene& scene, const Camera& camera, InteriorParents& parents);

private:
    Float3 Origin;
    InteriorStack Layers{};
    bool Valid = false;
};

// The single-scattering-region contract accepts closed, outward,
// homogeneous solids with separating convex bounds and no foreign inclusions.
bool HasSubsurfaceMaterials(const Scene&);
bool ValidateSubsurfaceScene(const Scene&, const RenderSettings&, std::string& error);
} // namespace Arvo::RayTracing
