#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace Arvo::RayTracing::Cpu
{
    namespace
    {
        constexpr uint32_t MaximumDepth = 48;
        constexpr uint32_t LeafAxis = 3;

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

        struct Visit
        {
            uint32_t Index;
            float Near;
            float Far;
        };

        bool ClipRoot(
            const std::array<float, 3>& low,
            const std::array<float, 3>& high,
            const Ray& ray,
            Visit& interval)
        {
            interval = { 0, ray.MinDistance, ray.MaxDistance };
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                const float origin = Component(ray.Origin, axis);
                const float direction = Component(ray.Direction, axis);
                if (direction == 0.0f)
                {
                    if (origin < low[axis] || origin > high[axis])
                    {
                        return false;
                    }
                }
                else
                {
                    float nearDist = (low[axis] - origin) / direction;
                    float farDist = (high[axis] - origin) / direction;
                    if (nearDist > farDist)
                    {
                        std::swap(nearDist, farDist);
                    }
                    interval.Near = std::max(interval.Near, nearDist);
                    interval.Far = std::min(interval.Far, farDist);
                    if (interval.Near > interval.Far)
                    {
                        return false;
                    }
                }
            }
            return true;
        }
    }

    struct Bih::Impl
    {
        const SceneGeometry& Source;
        const Scene& Appearance;
        HostBuilders::BihOutput Tree;
        bool Cancelled = false;

        Impl(const SceneGeometry& scene, const Scene& appearance, CancellationProbe cancellation)
            : Source(scene)
            , Appearance(appearance)
        {
            const uint64_t count = static_cast<uint64_t>(scene.Triangles.size()) + scene.Spheres.size();
            if (count >= InvalidRayPrimitiveIndex)
            {
                throw std::invalid_argument("CPU BIH exceeds 32-bit primitive indexing");
            }
            HostBuilders::BihOptions options;
            options.MaxDepth = MaximumDepth;
            options.LeafPrimitiveLimit = 6;
            options.Layout = HostBuilders::TreeChildLayout::SiblingPairs;
            std::string error;
            if (!HostBuilders::BuildBihFromGeometry(scene, options, cancellation, Tree, error, &Cancelled))
            {
                Tree = {};
                if (!Cancelled)
                {
                    throw std::invalid_argument(error);
                }
            }
        }

        bool Intersect(const Ray& ray, SurfaceHit& closest, uint64_t& tests, bool anyHit) const
        {
            Visit root{};
            if (Tree.Nodes.empty() || !ClipRoot(Tree.Minimum, Tree.Maximum, ray, root))
            {
                return false;
            }
            std::array<Visit, MaximumDepth + 1> stack{};
            uint32_t size = 0;
            stack[size++] = root;
            bool found = false;
            const uint32_t triangleCount = static_cast<uint32_t>(Source.Triangles.size());

            while (size != 0)
            {
                const Visit parent = stack[--size];
                if (parent.Near > closest.Distance)
                {
                    continue;
                }
                const HostBuilders::BihNode& node = Tree.Nodes[parent.Index];
                if (node.Axis == LeafAxis)
                {
                    for (uint32_t offset = 0; offset < node.PrimitiveCount; ++offset)
                    {
                        const uint32_t index = Tree.References[node.FirstReference + offset];
                        ++tests;
                        const bool accepted = index < triangleCount
                            ? IntersectTriangle(Appearance, Source.Triangles[index], index, ray, closest)
                            : IntersectSphere(Appearance, Source.Spheres[index - triangleCount], index, ray, closest);
                        if (accepted)
                        {
                            found = true;
                            if (anyHit)
                            {
                                return true;
                            }
                        }
                    }
                    continue;
                }

                Visit left = { node.ChildIndex, parent.Near, parent.Far };
                Visit right = { node.ChildIndex + 1, parent.Near, parent.Far };
                const float origin = Component(ray.Origin, node.Axis);
                const float direction = Component(ray.Direction, node.Axis);
                bool visitLeft = true;
                bool visitRight = true;
                if (direction == 0.0f)
                {
                    visitLeft = origin <= node.LeftMaximum;
                    visitRight = origin >= node.RightMinimum;
                }
                else
                {
                    const float leftPlane = (node.LeftMaximum - origin) / direction;
                    const float rightPlane = (node.RightMinimum - origin) / direction;
                    if (direction > 0.0f)
                    {
                        left.Far = std::min(left.Far, leftPlane);
                        right.Near = std::max(right.Near, rightPlane);
                    }
                    else
                    {
                        left.Near = std::max(left.Near, leftPlane);
                        right.Far = std::min(right.Far, rightPlane);
                    }
                    visitLeft = left.Near <= left.Far;
                    visitRight = right.Near <= right.Far;
                }

                if (visitLeft && visitRight)
                {
                    if (left.Near > right.Near)
                    {
                        std::swap(left, right);
                    }
                    stack[size++] = right;
                    stack[size++] = left;
                }
                else if (visitLeft)
                {
                    stack[size++] = left;
                }
                else if (visitRight)
                {
                    stack[size++] = right;
                }
            }
            return found;
        }
    };

    Bih::Bih(const SceneGeometry& scene, const Scene& appearance, CancellationProbe cancellation)
        : Implementation(std::make_unique<Impl>(scene, appearance, std::move(cancellation)))
    {
    }

    Bih::~Bih() = default;

    bool Bih::WasCancelled() const
    {
        return Implementation->Cancelled;
    }

    bool Bih::Intersect(const Ray& ray, SurfaceHit& hit, uint64_t& tests, bool anyHit) const
    {
        return Implementation->Intersect(ray, hit, tests, anyHit);
    }

    bool Bih::Occluded(const Ray& ray, uint64_t& tests) const
    {
        SurfaceHit hit;
        hit.Distance = ray.MaxDistance;
        return Intersect(ray, hit, tests, true);
    }
}
