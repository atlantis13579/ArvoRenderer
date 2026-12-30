#include "KdTreeBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::CudaKd
{
    bool Build(
        const std::vector<Primitive>& primitives,
        std::vector<Node>& nodes,
        std::vector<std::uint32_t>& references,
        const std::function<bool()>& cancellation,
        std::string& error)
    {
        nodes.clear();
        references.clear();
        std::vector<HostBuilders::KdTreePrimitive> input;
        input.reserve(primitives.size());
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            const Primitive& p = primitives[index];
            input.push_back({ p.Minimum, p.Maximum, p.Reference });
        }
        HostBuilders::KdTreeOptions options;
        options.MaxDepth = 32;
        options.LeafPrimitiveLimit = 8;
        options.Layout = HostBuilders::TreeChildLayout::PreorderRightChild;
        HostBuilders::KdTreeOutput built;
        if (!HostBuilders::BuildKdTree(input, options, cancellation, built, error))
        {
            return false;
        }
        nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::KdTreeNode& n = built.Nodes[index];
            Node packed{};
            packed.Minimum = n.Minimum;
            packed.Maximum = n.Maximum;
            packed.FirstReference = n.FirstReference;
            packed.ReferenceCount = n.PrimitiveCount;
            packed.SplitPosition = n.SplitPosition;
            packed.SplitAxis = n.SplitAxis;
            packed.AboveChild = n.ChildIndex;
            nodes.push_back(packed);
        }
        references = std::move(built.References);
        return true;
    }
}
