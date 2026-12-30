#include "InstancingBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>

namespace Arvo::RayTracing::ComputeInstances
{
    bool Validate(const Scene& scene, std::string& error)
    {
        return HostBuilders::ValidateInstancing(scene, HostBuilders::InstancingLimits::ForCompute(), error);
    }

    bool Build(
        const Scene& scene,
        const std::function<bool()>& cancelled,
        Hierarchy& result,
        std::string& error)
    {
        result = {};
        HostBuilders::InstancingHierarchy built;
        if (!HostBuilders::BuildInstancing(
            scene,
            HostBuilders::InstancingLimits::ForCompute(),
            cancelled,
            built,
            error))
        {
            return false;
        }
        result.Objects.reserve(built.Objects.size());
        for (std::size_t index = 0; index < built.Objects.size(); ++index)
        {
            result.Objects.push_back(built.Objects[index].Geometry);
        }
        result.Instances.reserve(built.Records.size());
        for (std::size_t index = 0; index < built.Records.size(); ++index)
        {
            const HostBuilders::InstancingRecord& src = built.Records[index];
            Instance inst{};
            std::copy(src.Inverse.begin(), src.Inverse.end(), inst.Inverse);
            inst.Geometry.TriangleCount = built.Objects[src.ObjectIndex].TriangleCount;
            inst.Geometry.FirstPrimitive = src.FirstPrimitive;
            std::copy(src.Minimum.begin(), src.Minimum.end(), inst.Minimum);
            inst.ObjectIndex = src.ObjectIndex;
            std::copy(src.Maximum.begin(), src.Maximum.end(), inst.Maximum);
            inst.Motion = src.Motion;
            result.Instances.push_back(inst);
        }
        result.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::InstancingNode& src = built.Nodes[index];
            Node node{};
            std::copy(src.Minimum.begin(), src.Minimum.end(), node.Minimum);
            node.FirstOrEscape = src.FirstOrEscape;
            std::copy(src.Maximum.begin(), src.Maximum.end(), node.Maximum);
            node.Count = src.Count;
            result.Nodes.push_back(node);
        }
        return true;
    }
}
