#include "Renderer/DX11CameraExposure.h"
#include "Maths/Quaternion.h"
#include <algorithm>
#include <cmath>

namespace Arvo::Renderer
{
namespace
{
Maths::Quaternion NormalizeMotionQuaternion(RayTracing::MotionData::Quaternion value)
{
    const float scale = std::max({std::abs(value.X), std::abs(value.Y), std::abs(value.Z), std::abs(value.W)});
    return Maths::Quaternion(value.X / scale, value.Y / scale, value.Z / scale, value.W / scale).Normalized();
}

RayTracing::Float3 RotateCameraVector(const Maths::Quaternion& rotation, RayTracing::Float3 value)
{
    const Maths::Vector3 result = rotation.Rotate({value.X, value.Y, value.Z});
    return {result.x, result.y, result.z};
}
} // namespace

RayTracing::Camera CameraAtExposureMidpoint(const RayTracing::Camera& camera)
{
    if (!camera.Motion.Enabled)
        return camera;
    // Raster preview uses the shutter centre pose. It does not claim to integrate
    // visibility over exposure. Offline paths integrate time; DXR preview also
    // supplies a zero-width midpoint shutter to its shared camera estimator.
    const float time = (camera.Motion.Interval.Open + camera.Motion.Interval.Close) / 2;
    const Maths::Quaternion rotation = Maths::Quaternion::Slerp(
        NormalizeMotionQuaternion(camera.Motion.Motion.Start.Rotation),
        NormalizeMotionQuaternion(camera.Motion.Motion.End.Rotation), time);
    Arvo::RayTracing::Camera result = camera;
    result.Position = camera.Position + camera.Motion.Motion.Start.Translation * (1 - time) +
                      camera.Motion.Motion.End.Translation * time;
    result.Target = result.Position + RotateCameraVector(rotation, camera.Target - camera.Position);
    result.Up = RotateCameraVector(rotation, camera.Up);
    result.Motion.Enabled = 0;
    return result;
}
} // namespace Arvo::Renderer
