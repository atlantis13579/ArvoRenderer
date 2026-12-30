#include "BihBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::CudaBih
{
    bool Build(
        const std::vector<Primitive>& primitives,
        std::vector<Node>& nodes,
        std::vector<std::uint32_t>& references,
        const std::function<bool()>& cancelled,
        std::string& error)
    {
        nodes.clear();
        references.clear();
        std::vector<HostBuilders::BihPrimitive> input;
        input.reserve(primitives.size());
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            const Primitive& p = primitives[index];
            input.push_back({ p.Minimum, p.Maximum, p.Reference });
        }
        HostBuilders::BihOptions options;
        options.MaxDepth = 48;
        options.LeafPrimitiveLimit = 6;
        options.Layout = HostBuilders::TreeChildLayout::PreorderRightChild;
        HostBuilders::BihOutput built;
        if (!HostBuilders::BuildBih(input, options, cancelled, built, error))
        {
            return false;
        }
        nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::BihNode& n = built.Nodes[index];
            Node packed{};
            packed.Minimum = n.Minimum;
            packed.Maximum = n.Maximum;
            packed.FirstReference = n.FirstReference;
            packed.ReferenceCount = n.PrimitiveCount;
            packed.Axis = n.Axis;
            packed.AboveChild = n.ChildIndex;
            packed.LeftMaximum = n.LeftMaximum;
            packed.RightMinimum = n.RightMinimum;
            nodes.push_back(packed);
        }
        references = std::move(built.References);
        return true;
    }
}
