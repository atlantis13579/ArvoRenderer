#include "RayTracer/Backends/Compute/MotionPreparation.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::ComputeInstances
{
    bool SweptBounds(
        const MotionData::RigidMotion& motion,
        const std::array<double, 3>& minimum,
        const std::array<double, 3>& maximum,
        std::array<double, 3>& resultMinimum,
        std::array<double, 3>& resultMaximum)
    {
        return HostBuilders::ComputeSweptRigidBounds(motion, minimum, maximum, resultMinimum, resultMaximum);
    }
}
