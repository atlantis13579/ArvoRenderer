#include "SpatialBvhBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::ComputeAcceleration
{
    bool BuildSpatialBvh(
        const std::vector<SpatialPrimitive>& primitives,
        const std::function<bool()>& cancelled,
        SpatialTree& tree,
        std::string& error)
    {
        tree = {};
        std::vector<HostBuilders::SpatialBvhPrimitive> input;
        input.reserve(primitives.size());
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            const SpatialPrimitive& p = primitives[index];
            input.push_back({
                { p.Minimum.X, p.Minimum.Y, p.Minimum.Z },
                { p.Maximum.X, p.Maximum.Y, p.Maximum.Z },
                p.Reference
            });
        }
        HostBuilders::SpatialBvhOptions options;
        options.LeafPrimitiveLimit = 8;
        options.MaxDepth = 48;
        options.MaxNodes = std::numeric_limits<uint32_t>::max() / sizeof(SpatialNode);
        HostBuilders::SpatialBvhTree built;
        if (!HostBuilders::BuildSpatialBvh(input, options, cancelled, built, error))
        {
            return false;
        }
        tree.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::SpatialBvhNode& n = built.Nodes[index];
            tree.Nodes.push_back({
                { n.Minimum[0], n.Minimum[1], n.Minimum[2] },
                n.FirstOrEscape,
                { n.Maximum[0], n.Maximum[1], n.Maximum[2] },
                n.PrimitiveCount
            });
        }
        tree.References = std::move(built.References);
        tree.SpatialSplits = built.SpatialSplits;
        return true;
    }
}
