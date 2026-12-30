#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace Arvo::RayTracing::Cpu
{
    namespace
    {
        constexpr uint32_t LocalStackCapacity = 64;
        constexpr uint32_t CancellationPollInterval = 4096;

        float Component(const Float3& value, uint32_t axis)
        {
            if (axis == 0)
            {
                return value.X;
            }
            if (axis == 1)
            {
                return value.Y;
            }
            return value.Z;
        }

        bool IntersectBounds(
            const std::array<float, 3>& minimum,
            const std::array<float, 3>& maximum,
            const Ray& ray,
            float closestDistance)
        {
            float nearDistance = ray.MinDistance;
            float farDistance = std::min(ray.MaxDistance, closestDistance);
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                const float origin = Component(ray.Origin, axis);
                const float direction = Component(ray.Direction, axis);
                if (direction == 0.0f)
                {
                    if (origin < minimum[axis] || origin > maximum[axis])
                    {
                        return false;
                    }
                    continue;
                }
                float distance0 = (minimum[axis] - origin) / direction;
                float distance1 = (maximum[axis] - origin) / direction;
                if (distance0 > distance1)
                {
                    std::swap(distance0, distance1);
                }
                nearDistance = std::max(nearDistance, distance0);
                farDistance = std::min(farDistance, distance1);
                if (nearDistance > farDistance)
                {
                    return false;
                }
            }
            return true;
        }
    }

    struct BVH::Impl
    {
        const SceneGeometry& SceneRef;
        const Scene& Appearance;
        CancellationProbe Cancellation;
        HostBuilders::BvhTree Tree;
        bool WasCancelledFlag = false;

        Impl(const SceneGeometry& scene, const Scene& appearance, CancellationProbe cancellation)
            : SceneRef(scene)
            , Appearance(appearance)
            , Cancellation(std::move(cancellation))
        {
            std::vector<HostBuilders::BvhPrimitive> primitives;
            primitives.reserve(scene.Triangles.size() + scene.Spheres.size());
            for (uint32_t index = 0; index < scene.Triangles.size(); ++index)
            {
                if ((index % CancellationPollInterval) == 0 && Cancellation && Cancellation())
                {
                    WasCancelledFlag = true;
                    return;
                }
                const Triangle& triangle = scene.Triangles[index];
                HostBuilders::BvhPrimitive item{};
                item.Minimum = {
                    std::min({ triangle.Position0.X, triangle.Position1.X, triangle.Position2.X }),
                    std::min({ triangle.Position0.Y, triangle.Position1.Y, triangle.Position2.Y }),
                    std::min({ triangle.Position0.Z, triangle.Position1.Z, triangle.Position2.Z })
                };
                item.Maximum = {
                    std::max({ triangle.Position0.X, triangle.Position1.X, triangle.Position2.X }),
                    std::max({ triangle.Position0.Y, triangle.Position1.Y, triangle.Position2.Y }),
                    std::max({ triangle.Position0.Z, triangle.Position1.Z, triangle.Position2.Z })
                };
                item.Centroid = {
                    (item.Minimum[0] + item.Maximum[0]) * 0.5f,
                    (item.Minimum[1] + item.Maximum[1]) * 0.5f,
                    (item.Minimum[2] + item.Maximum[2]) * 0.5f
                };
                item.Reference = index;
                primitives.push_back(item);
            }
            const uint32_t sphereBase = static_cast<uint32_t>(scene.Triangles.size());
            for (uint32_t index = 0; index < scene.Spheres.size(); ++index)
            {
                if ((index % CancellationPollInterval) == 0 && Cancellation && Cancellation())
                {
                    WasCancelledFlag = true;
                    return;
                }
                const Sphere& sphere = scene.Spheres[index];
                HostBuilders::BvhPrimitive item{};
                HostBuilders::ComputeSphereBoundsOutward(sphere.Center, sphere.Radius, item.Minimum, item.Maximum);
                item.Centroid = { sphere.Center.X, sphere.Center.Y, sphere.Center.Z };
                item.Reference = sphereBase + index;
                primitives.push_back(item);
            }
            HostBuilders::BvhOptions options;
            options.LeafPrimitiveLimit = 4;
            options.MaxDepth = 64;
            std::string error;
            if (!HostBuilders::BuildBvh(primitives, options, Cancellation, Tree, error, &WasCancelledFlag))
            {
                Tree = {};
            }
        }

        bool Intersect(const Ray& ray, Hit& closestHit, uint64_t& primitiveTests, bool anyHit) const
        {
            if (Tree.Nodes.empty())
            {
                return false;
            }
            bool found = false;
            std::array<uint32_t, LocalStackCapacity + 1> stack{};
            uint32_t stackSize = 1;
            stack[0] = 0;
            const uint32_t triangleCount = static_cast<uint32_t>(SceneRef.Triangles.size());

            while (stackSize != 0)
            {
                --stackSize;
                const HostBuilders::BvhNode& node = Tree.Nodes[stack[stackSize]];
                if (!IntersectBounds(node.Minimum, node.Maximum, ray, closestHit.Distance))
                {
                    continue;
                }
                if (node.PrimitiveCount == 0)
                {
                    stack[stackSize++] = node.RightChild;
                    stack[stackSize++] = node.LeftChild;
                    continue;
                }
                for (uint32_t offset = 0; offset < node.PrimitiveCount; ++offset)
                {
                    ++primitiveTests;
                    const uint32_t primitive = Tree.References[node.FirstReference + offset];
                    Hit candidate;
                    candidate.Distance = closestHit.Distance;
                    candidate.PrimitiveIndex = closestHit.PrimitiveIndex;
                    bool primitiveHit = false;
                    if (primitive < triangleCount)
                    {
                        primitiveHit = IntersectTriangle(
                            Appearance,
                            SceneRef.Triangles[primitive],
                            primitive,
                            ray,
                            candidate);
                    }
                    else
                    {
                        primitiveHit = IntersectSphere(
                            Appearance,
                            SceneRef.Spheres[primitive - triangleCount],
                            primitive,
                            ray,
                            candidate);
                    }
                    if (primitiveHit)
                    {
                        if (anyHit)
                        {
                            return true;
                        }
                        closestHit = candidate;
                        found = true;
                    }
                }
            }
            return found;
        }
    };

    BVH::BVH(const SceneGeometry& scene, const Scene& appearance, CancellationProbe cancellation)
        : Implementation(std::make_unique<Impl>(scene, appearance, std::move(cancellation)))
    {
    }

    BVH::~BVH() = default;

    bool BVH::WasCancelled() const
    {
        return Implementation->WasCancelledFlag;
    }

    bool BVH::Intersect(const Ray& ray, Hit& hit, uint64_t& tests, bool anyHit) const
    {
        return Implementation->Intersect(ray, hit, tests, anyHit);
    }

    bool BVH::Occluded(const Ray& ray, uint64_t& tests) const
    {
        Hit hit;
        hit.Distance = ray.MaxDistance;
        return Implementation->Intersect(ray, hit, tests, true);
    }
}
