#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <array>
#include <utility>

namespace Arvo::RayTracing::Cpu
{
    namespace
    {
        constexpr uint32_t MaximumDepth = 48;
        constexpr uint32_t LeafAxis = 3;

        float AxisValue(const Float3& value, uint32_t axis)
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
            uint32_t NodeIndex;
            float Near;
            float Far;
        };

        bool RootInterval(
            const std::array<float, 3>& low,
            const std::array<float, 3>& high,
            const Ray& ray,
            float& nearDist,
            float& farDist)
        {
            nearDist = ray.MinDistance;
            farDist = ray.MaxDistance;
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                const float origin = AxisValue(ray.Origin, axis);
                const float direction = AxisValue(ray.Direction, axis);
                if (direction == 0.0f)
                {
                    if (origin < low[axis] || origin > high[axis])
                    {
                        return false;
                    }
                    continue;
                }
                float first = (low[axis] - origin) / direction;
                float second = (high[axis] - origin) / direction;
                if (first > second)
                {
                    std::swap(first, second);
                }
                nearDist = std::max(nearDist, first);
                farDist = std::min(farDist, second);
                if (nearDist > farDist)
                {
                    return false;
                }
            }
            return true;
        }
    }

    struct KdTree::Impl
    {
        const SceneGeometry& Source;
        const Scene& Appearance;
        HostBuilders::KdTreeOutput Tree;
        bool Cancelled = false;

        Impl(const SceneGeometry& scene, const Scene& appearance, CancellationProbe cancellation)
            : Source(scene)
            , Appearance(appearance)
        {
            HostBuilders::KdTreeOptions options;
            options.MaxDepth = MaximumDepth;
            options.LeafPrimitiveLimit = 4;
            options.ReferenceMultiplier = 4;
            options.Layout = HostBuilders::TreeChildLayout::SiblingPairs;
            std::string error;
            if (!HostBuilders::BuildKdTreeFromGeometry(scene, options, cancellation, Tree, error, &Cancelled))
            {
                Tree = {};
            }
        }

        bool Intersect(const Ray& ray, SurfaceHit& hit, uint64_t& tests, bool anyHit) const
        {
            if (Tree.Nodes.empty())
            {
                return false;
            }
            float nearDist = 0.0f;
            float farDist = 0.0f;
            if (!RootInterval(Tree.Minimum, Tree.Maximum, ray, nearDist, farDist))
            {
                return false;
            }
            std::array<Visit, MaximumDepth + 1> pending{};
            uint32_t count = 0;
            pending[count++] = { 0, nearDist, farDist };
            bool found = false;
            const uint32_t triangleCount = static_cast<uint32_t>(Source.Triangles.size());

            while (count != 0)
            {
                const Visit visit = pending[--count];
                if (visit.Near > hit.Distance || visit.Near > visit.Far)
                {
                    continue;
                }
                const HostBuilders::KdTreeNode& node = Tree.Nodes[visit.NodeIndex];
                if (node.SplitAxis == LeafAxis)
                {
                    for (uint32_t offset = 0; offset < node.PrimitiveCount; ++offset)
                    {
                        const uint32_t primitive = Tree.References[node.FirstReference + offset];
                        ++tests;
                        const bool accepted = primitive < triangleCount
                            ? IntersectTriangle(Appearance, Source.Triangles[primitive], primitive, ray, hit)
                            : IntersectSphere(Appearance, Source.Spheres[primitive - triangleCount], primitive, ray, hit);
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

                const float origin = AxisValue(ray.Origin, node.SplitAxis);
                const float direction = AxisValue(ray.Direction, node.SplitAxis);
                if (direction == 0.0f)
                {
                    if (origin <= node.SplitPosition)
                    {
                        pending[count++] = { node.ChildIndex, visit.Near, visit.Far };
                    }
                    if (origin >= node.SplitPosition)
                    {
                        pending[count++] = { node.ChildIndex + 1, visit.Near, visit.Far };
                    }
                    continue;
                }

                const uint32_t first = direction > 0.0f ? node.ChildIndex : node.ChildIndex + 1;
                const uint32_t second = direction > 0.0f ? node.ChildIndex + 1 : node.ChildIndex;
                const float plane = (node.SplitPosition - origin) / direction;
                if (plane < visit.Near)
                {
                    pending[count++] = { second, visit.Near, visit.Far };
                }
                else if (plane > visit.Far)
                {
                    pending[count++] = { first, visit.Near, visit.Far };
                }
                else
                {
                    pending[count++] = { second, plane, visit.Far };
                    pending[count++] = { first, visit.Near, plane };
                }
            }
            return found;
        }
    };

    KdTree::KdTree(const SceneGeometry& scene, const Scene& appearance, CancellationProbe cancellation)
        : Implementation(std::make_unique<Impl>(scene, appearance, std::move(cancellation)))
    {
    }

    KdTree::~KdTree() = default;

    bool KdTree::WasCancelled() const
    {
        return Implementation->Cancelled;
    }

    bool KdTree::Intersect(const Ray& ray, SurfaceHit& hit, uint64_t& tests, bool anyHit) const
    {
        return Implementation->Intersect(ray, hit, tests, anyHit);
    }

    bool KdTree::Occluded(const Ray& ray, uint64_t& tests) const
    {
        SurfaceHit hit;
        hit.Distance = ray.MaxDistance;
        return Intersect(ray, hit, tests, true);
    }
}
