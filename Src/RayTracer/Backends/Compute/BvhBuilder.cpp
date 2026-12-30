#include "BvhBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::ComputeBvh
{
    bool Build(
        const std::vector<Primitive>& input,
        const std::function<bool()>& cancelled,
        Tree& tree,
        std::string& error)
    {
        tree = {};
        std::vector<HostBuilders::BvhPrimitive> primitives;
        primitives.reserve(input.size());
        for (std::size_t index = 0; index < input.size(); ++index)
        {
            const Primitive& p = input[index];
            primitives.push_back({ p.Minimum, p.Maximum, p.Centroid, p.EncodedIndex });
        }
        HostBuilders::BvhTree built;
        if (!HostBuilders::BuildBvh(primitives, HostBuilders::BvhOptions{}, cancelled, built, error))
        {
            return false;
        }
        tree.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::BvhNode& n = built.Nodes[index];
            const uint32_t firstOrEscape = n.PrimitiveCount != 0 ? n.FirstReference : n.EscapeIndex;
            tree.Nodes.push_back({
                n.Minimum[0], n.Minimum[1], n.Minimum[2], firstOrEscape,
                n.Maximum[0], n.Maximum[1], n.Maximum[2], n.PrimitiveCount
            });
        }
        tree.References = std::move(built.References);
        return true;
    }
}
