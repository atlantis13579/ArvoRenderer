#include "SpatialBvhBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::CudaSpatial
{
    bool Build(
        const std::vector<Primitive>& primitives,
        const std::function<bool()>& cancelled,
        Tree& tree,
        std::string& error)
    {
        tree = {};
        std::vector<HostBuilders::SpatialBvhPrimitive> input;
        input.reserve(primitives.size());
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            const Primitive& p = primitives[index];
            input.push_back({ p.Minimum, p.Maximum, p.Reference });
        }
        HostBuilders::SpatialBvhOptions options;
        options.LeafPrimitiveLimit = 6;
        options.MaxDepth = 48;
        HostBuilders::SpatialBvhTree built;
        if (!HostBuilders::BuildSpatialBvh(input, options, cancelled, built, error))
        {
            return false;
        }
        tree.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::SpatialBvhNode& n = built.Nodes[index];
            tree.Nodes.push_back({ n.Minimum, n.Maximum, n.FirstOrEscape, n.PrimitiveCount });
        }
        tree.References = std::move(built.References);
        tree.SpatialSplits = built.SpatialSplits;
        return true;
    }
}
