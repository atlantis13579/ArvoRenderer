#include "BihBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::ComputeAcceleration
{
    bool BuildBih(
        const std::vector<BihPrimitive>& primitives,
        const Detail::CancellationProbe& cancellation,
        BihTree& output,
        std::string& error)
    {
        output = {};
        std::vector<HostBuilders::BihPrimitive> input;
        input.reserve(primitives.size());
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            const BihPrimitive& p = primitives[index];
            input.push_back({
                { p.Minimum.X, p.Minimum.Y, p.Minimum.Z },
                { p.Maximum.X, p.Maximum.Y, p.Maximum.Z },
                p.EncodedReference
            });
        }
        HostBuilders::BihOptions options;
        options.MaxDepth = 48;
        options.LeafPrimitiveLimit = 8;
        options.MaxNodes = (std::numeric_limits<uint32_t>::max() - sizeof(BihBounds)) / sizeof(BihNode);
        options.ExpandRootOutward = true;
        options.Layout = HostBuilders::TreeChildLayout::PreorderRightChild;
        HostBuilders::BihOutput built;
        if (!HostBuilders::BuildBih(input, options, cancellation, built, error))
        {
            return false;
        }
        output.Bounds.Minimum = { built.Minimum[0], built.Minimum[1], built.Minimum[2] };
        output.Bounds.Maximum = { built.Maximum[0], built.Maximum[1], built.Maximum[2] };
        output.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::BihNode& n = built.Nodes[index];
            BihNode packed{};
            packed.LeftMaximum = n.LeftMaximum;
            packed.RightMinimum = n.RightMinimum;
            packed.Axis = n.Axis;
            packed.RightChildOrFirstReference = n.Axis == 3 ? n.FirstReference : n.ChildIndex;
            packed.PrimitiveCount = n.PrimitiveCount;
            output.Nodes.push_back(packed);
        }
        output.References = std::move(built.References);
        return true;
    }
}
