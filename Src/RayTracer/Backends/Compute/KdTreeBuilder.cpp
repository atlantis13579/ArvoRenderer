#include "KdTreeBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::ComputeAcceleration
{
    bool BuildKdTree(
        const std::vector<KdPrimitive>& primitives,
        const Detail::CancellationProbe& cancellation,
        KdTree& output,
        std::string& error)
    {
        output = {};
        std::vector<HostBuilders::KdTreePrimitive> input;
        input.reserve(primitives.size());
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            const KdPrimitive& p = primitives[index];
            input.push_back({
                { p.Minimum.X, p.Minimum.Y, p.Minimum.Z },
                { p.Maximum.X, p.Maximum.Y, p.Maximum.Z },
                p.EncodedReference
            });
        }
        HostBuilders::KdTreeOptions options;
        options.MaxDepth = 48;
        options.LeafPrimitiveLimit = 8;
        options.MaxNodes = (std::numeric_limits<uint32_t>::max() - sizeof(KdBounds)) / sizeof(KdNode);
        options.ExpandRootOutward = true;
        options.Layout = HostBuilders::TreeChildLayout::PreorderRightChild;
        HostBuilders::KdTreeOutput built;
        if (!HostBuilders::BuildKdTree(input, options, cancellation, built, error))
        {
            return false;
        }
        output.Bounds.Minimum = { built.Minimum[0], built.Minimum[1], built.Minimum[2] };
        output.Bounds.Maximum = { built.Maximum[0], built.Maximum[1], built.Maximum[2] };
        output.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::KdTreeNode& n = built.Nodes[index];
            KdNode packed{};
            packed.SplitPosition = n.SplitPosition;
            packed.SplitAxis = n.SplitAxis;
            packed.AboveChildOrFirstReference = n.SplitAxis == 3 ? n.FirstReference : n.ChildIndex;
            packed.PrimitiveCount = n.PrimitiveCount;
            output.Nodes.push_back(packed);
        }
        output.References = std::move(built.References);
        return true;
    }
}
