#include "KdTreeBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::Dxr
{
    bool BuildKdTree(
        const SceneGeometry& scene,
        const std::function<bool()>& cancelled,
        KdTreeData& tree,
        std::string& error)
    {
        tree = {};
        HostBuilders::KdTreeOptions options;
        options.MaxDepth = KdMaximumDepth;
        options.LeafPrimitiveLimit = 8;
        options.MaxNodes = std::numeric_limits<uint32_t>::max() / sizeof(KdNode);
        options.ExpandRootOutward = true;
        options.Layout = HostBuilders::TreeChildLayout::SiblingPairs;
        HostBuilders::KdTreeOutput built;
        if (!HostBuilders::BuildKdTreeFromGeometry(scene, options, cancelled, built, error))
        {
            return false;
        }
        tree.Minimum = { built.Minimum[0], built.Minimum[1], built.Minimum[2] };
        tree.Maximum = { built.Maximum[0], built.Maximum[1], built.Maximum[2] };
        tree.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::KdTreeNode& n = built.Nodes[index];
            KdNode packed{};
            packed.Split = n.SplitPosition;
            packed.First = n.SplitAxis == KdLeafAxis ? n.FirstReference : n.ChildIndex;
            packed.Count = n.PrimitiveCount;
            packed.Axis = n.SplitAxis;
            tree.Nodes.push_back(packed);
        }
        tree.PrimitiveIndices = std::move(built.References);
        return true;
    }
}
