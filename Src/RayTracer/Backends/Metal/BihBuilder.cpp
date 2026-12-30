#include "BihBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::MetalBih
{
    bool Build(
        const std::vector<Object>& objects,
        const std::function<bool()>& cancelled,
        std::vector<IntervalNode>& nodes,
        std::vector<std::uint32_t>& references,
        std::string& error)
    {
        nodes.clear();
        references.clear();
        std::vector<HostBuilders::BihPrimitive> input;
        input.reserve(objects.size());
        for (std::size_t index = 0; index < objects.size(); ++index)
        {
            const Object& o = objects[index];
            input.push_back({ o.Lower, o.Upper, o.EncodedIndex });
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
            IntervalNode packed{};
            packed.Lower = n.Minimum;
            packed.Upper = n.Maximum;
            packed.Axis = n.Axis;
            packed.RightChild = n.ChildIndex;
            packed.ReferenceBegin = n.FirstReference;
            packed.ReferenceCount = n.PrimitiveCount;
            packed.LeftMaximum = n.LeftMaximum;
            packed.RightMinimum = n.RightMinimum;
            nodes.push_back(packed);
        }
        references = std::move(built.References);
        return true;
    }
}
