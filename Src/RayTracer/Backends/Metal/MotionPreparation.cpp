#include "RayTracer/Backends/Metal/MotionPreparation.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::MetalInstances
{
    bool BoundMotion(
        const MotionData::RigidMotion& motion,
        const std::array<double, 3>& minimum,
        const std::array<double, 3>& maximum,
        std::array<double, 3>& sweptMinimum,
        std::array<double, 3>& sweptMaximum)
    {
        return HostBuilders::ComputeSweptRigidBounds(motion, minimum, maximum, sweptMinimum, sweptMaximum);
    }
}
