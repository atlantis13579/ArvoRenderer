#include "RayTracer/Backends/DXR/MotionPreparation.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::DxrInstances
{
    bool SweptLocalBounds(
        const MotionData::RigidMotion& motion,
        const std::array<double, 3>& low,
        const std::array<double, 3>& high,
        std::array<double, 3>& resultLow,
        std::array<double, 3>& resultHigh)
    {
        return HostBuilders::ComputeSweptRigidBounds(motion, low, high, resultLow, resultHigh);
    }
}
