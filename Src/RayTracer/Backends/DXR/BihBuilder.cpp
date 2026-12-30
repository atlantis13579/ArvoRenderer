#include "BihBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::Dxr
{
    bool BuildBih(
        const SceneGeometry& scene,
        const std::function<bool()>& cancelled,
        BihData& hierarchy,
        std::string& error)
    {
        hierarchy = {};
        HostBuilders::BihOptions options;
        options.MaxDepth = BihMaximumDepth;
        options.LeafPrimitiveLimit = 8;
        options.MaxNodes = std::numeric_limits<uint32_t>::max() / sizeof(BihNode);
        options.ExpandRootOutward = true;
        options.Layout = HostBuilders::TreeChildLayout::SiblingPairs;
        HostBuilders::BihOutput built;
        if (!HostBuilders::BuildBihFromGeometry(scene, options, cancelled, built, error))
        {
            return false;
        }
        hierarchy.Minimum = { built.Minimum[0], built.Minimum[1], built.Minimum[2] };
        hierarchy.Maximum = { built.Maximum[0], built.Maximum[1], built.Maximum[2] };
        hierarchy.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::BihNode& n = built.Nodes[index];
            BihNode packed{};
            packed.LeftMaximum = n.LeftMaximum;
            packed.RightMinimum = n.RightMinimum;
            packed.First = n.Axis == BihLeafAxis ? n.FirstReference : n.ChildIndex;
            packed.Count = n.PrimitiveCount;
            packed.Axis = n.Axis;
            hierarchy.Nodes.push_back(packed);
        }
        hierarchy.PrimitiveIndices = std::move(built.References);
        return true;
    }
}
