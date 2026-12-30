#include "InstancingBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>

namespace Arvo::RayTracing::DxrInstances
{
    bool Validate(const Scene& scene, std::string& error)
    {
        return HostBuilders::ValidateInstancing(scene, HostBuilders::InstancingLimits::ForDxr(), error);
    }

    bool Build(
        const Scene& scene,
        const std::function<bool()>& cancelled,
        Hierarchy& output,
        std::string& error)
    {
        output = {};
        HostBuilders::InstancingHierarchy built;
        if (!HostBuilders::BuildInstancing(
            scene,
            HostBuilders::InstancingLimits::ForDxr(),
            cancelled,
            built,
            error))
        {
            return false;
        }
        output.BoundedTransforms = built.BoundedTransforms;
        output.Objects.reserve(built.Objects.size());
        output.Ranges.reserve(built.Objects.size());
        for (std::size_t index = 0; index < built.Objects.size(); ++index)
        {
            const HostBuilders::InstancingObjectInfo& info = built.Objects[index];
            output.Objects.push_back(info.Geometry);
            GeometryRange range{};
            range.ObjectIndex = static_cast<uint32_t>(index);
            range.TriangleCount = info.TriangleCount;
            range.SphereCount = info.SphereCount;
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                range.Minimum[axis] = static_cast<float>(info.RestMinimum[axis]);
                range.Maximum[axis] = static_cast<float>(info.RestMaximum[axis]);
            }
            output.Ranges.push_back(range);
        }
        output.Records.reserve(built.Records.size());
        output.Transforms.reserve(built.Records.size());
        for (std::size_t index = 0; index < built.Records.size(); ++index)
        {
            const HostBuilders::InstancingRecord& src = built.Records[index];
            Record rec{};
            std::copy(src.Inverse.begin(), src.Inverse.end(), rec.Inverse);
            rec.Geometry = output.Ranges[src.ObjectIndex];
            rec.Geometry.FirstPrimitive = src.FirstPrimitive;
            std::copy(src.Minimum.begin(), src.Minimum.end(), rec.Minimum);
            std::copy(src.Maximum.begin(), src.Maximum.end(), rec.Maximum);
            rec.Motion = src.Motion;
            output.Records.push_back(rec);
            output.Transforms.push_back(src.Transform);
        }
        output.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::InstancingNode& src = built.Nodes[index];
            Node node{};
            std::copy(src.Minimum.begin(), src.Minimum.end(), node.Minimum);
            node.FirstOrEscape = src.FirstOrEscape;
            std::copy(src.Maximum.begin(), src.Maximum.end(), node.Maximum);
            node.Count = src.Count;
            output.Nodes.push_back(node);
        }
        return true;
    }
}
