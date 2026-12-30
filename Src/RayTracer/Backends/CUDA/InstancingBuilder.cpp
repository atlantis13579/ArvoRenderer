#include "InstancingBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>

namespace Arvo::RayTracing::CudaInstances
{
    bool Validate(const Scene& scene, std::string& error)
    {
        return HostBuilders::ValidateInstancing(scene, HostBuilders::InstancingLimits::ForCuda(), error);
    }

    bool Build(
        const Scene& scene,
        const std::function<bool()>& cancelled,
        Hierarchy& hierarchy,
        std::string& error)
    {
        hierarchy = {};
        HostBuilders::InstancingHierarchy built;
        if (!HostBuilders::BuildInstancing(
            scene,
            HostBuilders::InstancingLimits::ForCuda(),
            cancelled,
            built,
            error))
        {
            return false;
        }
        hierarchy.Objects.reserve(built.Objects.size());
        for (std::size_t index = 0; index < built.Objects.size(); ++index)
        {
            hierarchy.Objects.push_back(built.Objects[index].Geometry);
        }
        hierarchy.Records.reserve(built.Records.size());
        for (std::size_t index = 0; index < built.Records.size(); ++index)
        {
            const HostBuilders::InstancingRecord& src = built.Records[index];
            Record rec{};
            std::copy(src.Inverse.begin(), src.Inverse.end(), rec.WorldToObject);
            rec.TriangleCount = built.Objects[src.ObjectIndex].TriangleCount;
            rec.FirstPrimitive = src.FirstPrimitive;
            rec.ObjectIndex = src.ObjectIndex;
            std::copy(src.Minimum.begin(), src.Minimum.end(), rec.Minimum);
            rec.Placement = src.Placement;
            std::copy(src.Maximum.begin(), src.Maximum.end(), rec.Maximum);
            rec.Motion = src.Motion;
            hierarchy.Records.push_back(rec);
        }
        hierarchy.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::InstancingNode& src = built.Nodes[index];
            Node node{};
            std::copy(src.Minimum.begin(), src.Minimum.end(), node.Minimum);
            node.FirstOrEscape = src.FirstOrEscape;
            std::copy(src.Maximum.begin(), src.Maximum.end(), node.Maximum);
            node.Count = src.Count;
            hierarchy.Nodes.push_back(node);
        }
        return true;
    }
}
