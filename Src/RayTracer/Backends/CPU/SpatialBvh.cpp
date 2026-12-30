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
        float Coordinate(const Float3& value, uint32_t axis)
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

        bool Overlaps(
            const std::array<float, 3>& low,
            const std::array<float, 3>& high,
            const Ray& ray,
            float closest)
        {
            float nearDist = ray.MinDistance;
            float farDist = std::min(ray.MaxDistance, closest);
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                const float origin = Coordinate(ray.Origin, axis);
                const float direction = Coordinate(ray.Direction, axis);
                if (direction == 0.0f)
                {
                    if (origin < low[axis] || origin > high[axis])
                    {
                        return false;
                    }
                }
                else
                {
                    const float a = (low[axis] - origin) / direction;
                    const float b = (high[axis] - origin) / direction;
                    nearDist = std::max(nearDist, std::min(a, b));
                    farDist = std::min(farDist, std::max(a, b));
                    if (nearDist > farDist)
                    {
                        return false;
                    }
                }
            }
            return true;
        }
    }

    struct SpatialBvh::Impl
    {
        const SceneGeometry& SceneData;
        const Scene& Appearance;
        HostBuilders::SpatialBvhTree Tree;
        bool Cancelled = false;

        Impl(const SceneGeometry& scene, const Scene& appearance, CancellationProbe cancellation)
            : SceneData(scene)
            , Appearance(appearance)
        {
            const uint64_t count = static_cast<uint64_t>(scene.Triangles.size()) + scene.Spheres.size();
            if (count >= InvalidRayPrimitiveIndex)
            {
                throw std::invalid_argument("CPU spatial BVH exceeds primitive indexing limits");
            }
            HostBuilders::SpatialBvhOptions options;
            options.LeafPrimitiveLimit = 4;
            options.MaxDepth = 48;
            options.RelativeTraversalCost = 0.5;
            std::string error;
            if (!HostBuilders::BuildSpatialBvhFromGeometry(scene, options, cancellation, Tree, error, &Cancelled))
            {
                Tree = {};
                if (!Cancelled)
                {
                    throw std::invalid_argument(error);
                }
            }
        }

        bool Intersect(const Ray& ray, SurfaceHit& hit, uint64_t& tests, bool anyHit) const
        {
            bool found = false;
            uint32_t index = 0;
            const uint32_t triangleCount = static_cast<uint32_t>(SceneData.Triangles.size());
            while (index < Tree.Nodes.size())
            {
                const HostBuilders::SpatialBvhNode& node = Tree.Nodes[index];
                if (!Overlaps(node.Minimum, node.Maximum, ray, hit.Distance))
                {
                    index = node.PrimitiveCount == 0 ? node.FirstOrEscape : index + 1;
                    continue;
                }
                for (uint32_t offset = 0; offset < node.PrimitiveCount; ++offset)
                {
                    ++tests;
                    const uint32_t primitive = Tree.References[node.FirstOrEscape + offset];
                    const bool accepted = primitive < triangleCount
                        ? IntersectTriangle(Appearance, SceneData.Triangles[primitive], primitive, ray, hit)
                        : IntersectSphere(Appearance, SceneData.Spheres[primitive - triangleCount], primitive, ray, hit);
                    if (accepted)
                    {
                        found = true;
                        if (anyHit)
                        {
                            return true;
                        }
                    }
                }
                ++index;
            }
            return found;
        }
    };

    SpatialBvh::SpatialBvh(const SceneGeometry& scene, const Scene& appearance, CancellationProbe cancellation)
        : Implementation(std::make_unique<Impl>(scene, appearance, std::move(cancellation)))
    {
    }

    SpatialBvh::~SpatialBvh() = default;

    bool SpatialBvh::WasCancelled() const
    {
        return Implementation->Cancelled;
    }

    bool SpatialBvh::Intersect(const Ray& ray, SurfaceHit& hit, uint64_t& tests, bool anyHit) const
    {
        return Implementation->Intersect(ray, hit, tests, anyHit);
    }

    bool SpatialBvh::Occluded(const Ray& ray, uint64_t& tests) const
    {
        SurfaceHit hit;
        hit.Distance = ray.MaxDistance;
        return Intersect(ray, hit, tests, true);
    }

    uint64_t SpatialBvh::SpatialSplitCount() const
    {
        return Implementation->Tree.SpatialSplits;
    }

    std::size_t SpatialBvh::ReferenceCount() const
    {
        return Implementation->Tree.References.size();
    }
}
