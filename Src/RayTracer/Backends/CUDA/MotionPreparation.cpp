#include "RayTracer/Backends/CUDA/MotionPreparation.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::CudaInstances
{
    bool MotionBounds(
        const MotionData::RigidMotion& motion,
        const std::array<double, 3>& lower,
        const std::array<double, 3>& upper,
        std::array<double, 3>& sweptLower,
        std::array<double, 3>& sweptUpper)
    {
        return HostBuilders::ComputeSweptRigidBounds(motion, lower, upper, sweptLower, sweptUpper);
    }
}
