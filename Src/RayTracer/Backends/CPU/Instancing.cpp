#include "MotionPreparation.h"
#include "Motion.h"
#include "MotionInstancing.h"
#include "CpuTransport.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace Arvo::RayTracing::Cpu
{
    namespace
    {
        constexpr uint32_t Dimensions = 3;
        constexpr uint32_t AffineColumns = 4;
        using Matrix = std::array<double, Dimensions * AffineColumns>;
        using Vector = std::array<double, Dimensions>;

        Vector Coordinates(Float3 p)
        {
            return { p.X, p.Y, p.Z };
        }

        Vector TransformVec(const Matrix& matrix, Float3 value, bool point)
        {
            const Vector v = Coordinates(value);
            Vector result{};
            for (uint32_t row = 0; row < Dimensions; ++row)
            {
                const uint32_t at = row * AffineColumns;
                double sum = point ? matrix[at + Dimensions] : 0.0;
                for (uint32_t column = 0; column < Dimensions; ++column)
                {
                    sum += matrix[at + column] * v[column];
                }
                result[row] = sum;
            }
            return result;
        }

        Float3 TransformNormal(const Matrix& inverse, Float3 normal)
        {
            const Vector n = Coordinates(normal);
            Vector result{};
            for (uint32_t row = 0; row < Dimensions; ++row)
            {
                for (uint32_t column = 0; column < Dimensions; ++column)
                {
                    result[row] += inverse[column * AffineColumns + row] * n[column];
                }
            }
            const double length = std::hypot(result[0], result[1], result[2]);
            if (!(length > 0.0))
            {
                return { 0.0f, 1.0f, 0.0f };
            }
            return {
                static_cast<float>(result[0] / length),
                static_cast<float>(result[1] / length),
                static_cast<float>(result[2] / length)
            };
        }

        bool Overlaps(
            const std::array<double, 3>& lowBounds,
            const std::array<double, 3>& highBounds,
            const Ray& ray,
            float closest)
        {
            const Vector origin = Coordinates(ray.Origin);
            const Vector direction = Coordinates(ray.Direction);
            double low = ray.MinDistance;
            double high = std::min(ray.MaxDistance, closest);
            for (uint32_t axis = 0; axis < Dimensions; ++axis)
            {
                if (direction[axis] == 0.0)
                {
                    if (origin[axis] < lowBounds[axis] || origin[axis] > highBounds[axis])
                    {
                        return false;
                    }
                    continue;
                }
                double nearDist = (lowBounds[axis] - origin[axis]) / direction[axis];
                double farDist = (highBounds[axis] - origin[axis]) / direction[axis];
                if (nearDist > farDist)
                {
                    std::swap(nearDist, farDist);
                }
                low = std::max(low, nearDist);
                high = std::min(high, farDist);
                if (low > high)
                {
                    return false;
                }
            }
            return true;
        }

        float ScaledDistance(float distance, double scale)
        {
            const double scaled = static_cast<double>(distance) * scale;
            if (scaled > static_cast<double>(std::numeric_limits<float>::max()))
            {
                return std::numeric_limits<float>::infinity();
            }
            return static_cast<float>(scaled);
        }
    }

    bool ValidateInstances(const Scene& scene, std::string& error)
    {
        return HostBuilders::ValidateInstancing(scene, HostBuilders::InstancingLimits::ForCpu(), error);
    }

    struct InstancedScene::Impl
    {
        CancellationProbe Cancellation;
        const Scene& Appearance;
        HostBuilders::InstancingHierarchy Hierarchy;
        std::vector<std::unique_ptr<SceneAccelerator>> ObjectAccelerators;
        bool Cancelled = false;

        Impl(const Scene& scene, AccelerationOptions options, CancellationProbe cancellation)
            : Cancellation(std::move(cancellation))
            , Appearance(scene)
        {
            std::string error;
            if (!ValidateAcceleration(options, error))
            {
                throw std::invalid_argument(error);
            }
            if (!HostBuilders::BuildInstancing(
                scene,
                HostBuilders::InstancingLimits::ForCpu(),
                Cancellation,
                Hierarchy,
                error,
                &Cancelled))
            {
                Hierarchy = {};
                if (!Cancelled)
                {
                    throw std::invalid_argument(error);
                }
                return;
            }
            ObjectAccelerators.reserve(Hierarchy.Objects.size());
            for (std::size_t index = 0; index < Hierarchy.Objects.size(); ++index)
            {
                if (Cancellation && Cancellation())
                {
                    Cancelled = true;
                    break;
                }
                std::unique_ptr<SceneAccelerator> blas = BuildGeometryAccelerator(
                    *Hierarchy.Objects[index].Geometry,
                    Appearance,
                    options,
                    Cancellation);
                if (blas->WasCancelled())
                {
                    Cancelled = true;
                    break;
                }
                ObjectAccelerators.push_back(std::move(blas));
            }
            if (Cancelled)
            {
                Hierarchy = {};
                ObjectAccelerators.clear();
            }
        }

        bool Intersect(const Ray& ray, SurfaceHit& hit, uint64_t& tests, bool anyHit, float sceneTime = 0.0f) const
        {
            bool found = false;
            uint32_t nodeIndex = 0;
            while (nodeIndex < Hierarchy.Nodes.size())
            {
                const HostBuilders::InstancingNode& node = Hierarchy.Nodes[nodeIndex];
                if (!Overlaps(node.MinimumDouble, node.MaximumDouble, ray, hit.Distance))
                {
                    nodeIndex = node.Count != 0 ? (nodeIndex + 1) : node.FirstOrEscape;
                    continue;
                }
                if (node.Count == 0)
                {
                    ++nodeIndex;
                    continue;
                }
                for (uint32_t offset = 0; offset < node.Count; ++offset)
                {
                    const HostBuilders::InstancingRecord& instance = Hierarchy.Records[node.FirstOrEscape + offset];
                    if (!Overlaps(instance.WorldMinimumDouble, instance.WorldMaximumDouble, ray, hit.Distance))
                    {
                        continue;
                    }
                    Ray localRay = ray;
                    Vector origin = TransformVec(instance.Inverse, ray.Origin, true);
                    Vector direction = TransformVec(instance.Inverse, ray.Direction, false);
                    MotionData::Pose pose{};
                    if (instance.Motion.Enabled != 0)
                    {
                        pose = InterpolateMotion(instance.Motion.Transform, sceneTime);
                        InverseInstanceMotion(pose, origin, direction);
                    }
                    for (std::size_t coordIdx = 0; coordIdx < origin.size(); ++coordIdx)
                    {
                        const double coordinate = origin[coordIdx];
                        if (!std::isfinite(coordinate)
                            || std::abs(coordinate) > static_cast<double>(std::numeric_limits<float>::max()))
                        {
                            throw std::invalid_argument("Instance ray origin exceeds object-space float coordinates.");
                        }
                    }
                    localRay.Origin = {
                        static_cast<float>(origin[0]),
                        static_cast<float>(origin[1]),
                        static_cast<float>(origin[2])
                    };

                    const double magnitude = std::max({
                        std::abs(direction[0]),
                        std::abs(direction[1]),
                        std::abs(direction[2])
                    });
                    constexpr double DirectionHeadroom = 4.0;
                    double parameterScale = 1.0;
                    if (magnitude > static_cast<double>(std::numeric_limits<float>::max()) / DirectionHeadroom
                        || magnitude < static_cast<double>(std::numeric_limits<float>::min()) * DirectionHeadroom)
                    {
                        if (magnitude == 0.0)
                        {
                            throw std::invalid_argument("Instance ray lost its object-space direction.");
                        }
                        int exponent = 0;
                        std::frexp(magnitude, &exponent);
                        parameterScale = std::ldexp(1.0, exponent);
                    }
                    localRay.Direction = {
                        static_cast<float>(direction[0] / parameterScale),
                        static_cast<float>(direction[1] / parameterScale),
                        static_cast<float>(direction[2] / parameterScale)
                    };
                    localRay.MinDistance = ScaledDistance(ray.MinDistance, parameterScale);
                    localRay.MaxDistance = ScaledDistance(ray.MaxDistance, parameterScale);

                    SurfaceHit localHit;
                    localHit.Distance = ScaledDistance(hit.Distance, parameterScale);
                    if (!ObjectAccelerators[instance.ObjectIndex]->IntersectAtTime(
                        localRay,
                        localHit,
                        tests,
                        sceneTime,
                        anyHit))
                    {
                        continue;
                    }

                    const double worldDistance = static_cast<double>(localHit.Distance) / parameterScale;
                    if (!std::isfinite(worldDistance) || worldDistance > static_cast<double>(hit.Distance))
                    {
                        continue;
                    }
                    localHit.Distance = static_cast<float>(worldDistance);
                    if (!std::isfinite(localHit.Distance)
                        || localHit.Distance <= ray.MinDistance
                        || localHit.Distance >= ray.MaxDistance
                        || localHit.Distance > hit.Distance)
                    {
                        continue;
                    }
                    if (anyHit)
                    {
                        return true;
                    }

                    localHit.PrimitiveIndex += instance.FirstPrimitive;
                    if (localHit.Distance == hit.Distance && localHit.PrimitiveIndex >= hit.PrimitiveIndex)
                    {
                        continue;
                    }
                    if (instance.Motion.Enabled != 0)
                    {
                        localHit.Normal = TransformMotionVector(pose, localHit.Normal);
                        localHit.GeometricNormal = TransformMotionVector(pose, localHit.GeometricNormal);
                    }
                    localHit.Normal = TransformNormal(instance.Inverse, localHit.Normal);
                    localHit.GeometricNormal = TransformNormal(instance.Inverse, localHit.GeometricNormal);

                    // Keep shading normal in the same geometric hemisphere so grazing hits never invert it inward.
                    const Float3 orientedGeometric = localHit.FrontFace
                        ? localHit.GeometricNormal
                        : -localHit.GeometricNormal;
                    if (Dot(localHit.Normal, orientedGeometric) < 0.0f)
                    {
                        localHit.Normal = -localHit.Normal;
                    }
                    const float viewCosine = -Dot(localHit.Normal, ray.Direction);
                    if (viewCosine <= 0.0f)
                    {
                        localHit.Normal = Normalize(
                            localHit.Normal + ray.Direction * (viewCosine - 1.0e-4f) + orientedGeometric * 1.0e-4f);
                        if (Dot(localHit.Normal, orientedGeometric) <= 0.0f)
                        {
                            localHit.Normal = orientedGeometric;
                        }
                    }
                    hit = localHit;
                    found = true;
                }
                ++nodeIndex;
            }
            return found;
        }
    };

    InstancedScene::InstancedScene(const Scene& scene, AccelerationOptions options, CancellationProbe cancellation)
        : Implementation(std::make_unique<Impl>(scene, options, std::move(cancellation)))
    {
    }

    InstancedScene::~InstancedScene() = default;

    bool InstancedScene::WasCancelled() const
    {
        return Implementation->Cancelled;
    }

    bool InstancedScene::Intersect(const Ray& ray, SurfaceHit& hit, uint64_t& tests, bool anyHit) const
    {
        return Implementation->Intersect(ray, hit, tests, anyHit);
    }

    bool InstancedScene::IntersectAtTime(
        const Ray& ray,
        SurfaceHit& hit,
        uint64_t& tests,
        float sceneTime,
        bool anyHit) const
    {
        return Implementation->Intersect(ray, hit, tests, anyHit, sceneTime);
    }

    bool InstancedScene::Occluded(const Ray& ray, uint64_t& tests) const
    {
        SurfaceHit hit;
        hit.Distance = ray.MaxDistance;
        return Intersect(ray, hit, tests, true);
    }

    std::size_t InstancedScene::GeometryBuildCount() const
    {
        return Implementation->ObjectAccelerators.size();
    }

    std::size_t InstancedScene::StoredPrimitiveCount() const
    {
        std::size_t count = 0;
        for (std::size_t index = 0; index < Implementation->Hierarchy.Objects.size(); ++index)
        {
            const HostBuilders::InstancingObjectInfo& obj = Implementation->Hierarchy.Objects[index];
            count += static_cast<std::size_t>(obj.TriangleCount) + obj.SphereCount;
        }
        return count;
    }
}
