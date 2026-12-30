#include "SpatialBvhBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::MetalSpatial
{
    bool Build(
        const std::vector<Reference>& references,
        const std::function<bool()>& cancelled,
        Hierarchy& hierarchy,
        std::string& error)
    {
        hierarchy = {};
        std::vector<HostBuilders::SpatialBvhPrimitive> input;
        input.reserve(references.size());
        for (std::size_t index = 0; index < references.size(); ++index)
        {
            const Reference& r = references[index];
            input.push_back({ r.Lower, r.Upper, r.EncodedIndex });
        }
        HostBuilders::SpatialBvhOptions options;
        options.LeafPrimitiveLimit = 4;
        options.MaxDepth = 48;
        HostBuilders::SpatialBvhTree built;
        if (!HostBuilders::BuildSpatialBvh(input, options, cancelled, built, error))
        {
            return false;
        }
        hierarchy.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::SpatialBvhNode& n = built.Nodes[index];
            hierarchy.Nodes.push_back({ n.Minimum, n.Maximum, n.FirstOrEscape, n.PrimitiveCount });
        }
        hierarchy.References = std::move(built.References);
        hierarchy.SpatialSplits = built.SpatialSplits;
        return true;
    }
}
