#pragma once
#include "Renderer/RayTracing.h"
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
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
} // namespace Arvo::RayTracing::Cpu
