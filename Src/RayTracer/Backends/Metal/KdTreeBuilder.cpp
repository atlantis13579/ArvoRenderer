#include "KdTreeBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::MetalKd
{
    bool Build(
        const std::vector<PrimitiveBounds>& primitives,
        const std::function<bool()>& cancelled,
        std::vector<SpatialNode>& nodes,
        std::vector<std::uint32_t>& references,
        std::string& error)
    {
        nodes.clear();
        references.clear();
        std::vector<HostBuilders::KdTreePrimitive> input;
        input.reserve(primitives.size());
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            const PrimitiveBounds& p = primitives[index];
            input.push_back({ p.Lower, p.Upper, p.EncodedIndex });
        }
        HostBuilders::KdTreeOptions options;
        options.MaxDepth = 48;
        options.LeafPrimitiveLimit = 8;
        options.Layout = HostBuilders::TreeChildLayout::PreorderRightChild;
        HostBuilders::KdTreeOutput built;
        if (!HostBuilders::BuildKdTree(input, options, cancelled, built, error))
        {
            return false;
        }
        nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::KdTreeNode& n = built.Nodes[index];
            SpatialNode packed{};
            packed.Lower = n.Minimum;
            packed.Upper = n.Maximum;
            packed.Plane = n.SplitPosition;
            packed.Axis = n.SplitAxis;
            packed.UpperChild = n.ChildIndex;
            packed.ReferenceBegin = n.FirstReference;
            packed.ReferenceCount = n.PrimitiveCount;
            nodes.push_back(packed);
        }
        references = std::move(built.References);
        return true;
    }
}
