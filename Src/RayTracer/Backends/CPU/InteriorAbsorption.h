#pragma once
#include "Renderer/RayTracing.h"
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
// One link per bounce. At depth d a transmitted branch writes slot d;
// deferred Whitted siblings refer only to slots at shallower depths.
// Parent values 0..32 count exits from solids containing the origin.
// Higher values refer to the saved link at depth (parent - 33).
struct InteriorLayers
{
    uint32_t Material[33];
    uint32_t Parent[33];
};
inline bool CrossInterior(InteriorLayers& layers, uint32_t& current, uint32_t& parent,
                   uint32_t depth, bool entering, uint32_t boundary)
{
    if (entering)
    {
        layers.Material[depth] = current;
        layers.Parent[depth] = parent;
        parent = depth + 33u;
        current = boundary;
    }
    else if (parent >= 33u)
    {
        const uint32_t slot = parent - 33u;
        current = layers.Material[slot];
        parent = layers.Parent[slot];
    }
    else
    {
        current = ~0u;
        return true;
    }
    return false;
}

// A deterministic connection on the outside of a back face must use
// the enclosing layer without consuming the continuation's stack.
inline uint32_t CameraParent(const InteriorLayers& layers, uint32_t parent, const uint32_t* cameraParents)
{
    if (parent >= 33u)
    {
        return layers.Material[parent - 33u];
    }
    if (cameraParents && parent < 32u)
    {
        return cameraParents[parent];
    }
    return ~0u;
}

inline void CrossCameraInterior(InteriorLayers& layers, uint32_t& current, uint32_t& parent,
                         uint32_t depth, bool entering, uint32_t boundary,
                         const uint32_t* cameraParents)
{
    if (CrossInterior(layers, current, parent, depth, entering, boundary) && cameraParents && parent < 32u)
    {
        current = cameraParents[parent];
        ++parent;
    }
}

inline bool HasInteriorAbsorption(Float3 coefficient)
{
    return coefficient.X > 0 || coefficient.Y > 0 || coefficient.Z > 0;
}

inline bool HasMaterialInterior(const Material& material)
{
    return material.SubsurfaceMeanFreePath > 0 || HasInteriorAbsorption(material.InteriorAbsorption);
}

inline Float3 InteriorTransmittance(Float3 coefficient, float distance)
{
    return {float(std::exp(-double(coefficient.X) * distance)),
            float(std::exp(-double(coefficient.Y) * distance)),
            float(std::exp(-double(coefficient.Z) * distance))};
}
// Free-flight sampling already accounts for the scattering extinction on
// random walks. A deterministic connection must carry both Beer factors.
inline Float3 InteriorBeam(const Material& material, float distance)
{
    const Float3 beer = InteriorTransmittance(material.InteriorAbsorption, distance);
    if (material.SubsurfaceMeanFreePath > 0)
    {
        return beer * std::exp(-distance / material.SubsurfaceMeanFreePath);
    }
    return beer;
}
} // namespace Arvo::RayTracing::Cpu
