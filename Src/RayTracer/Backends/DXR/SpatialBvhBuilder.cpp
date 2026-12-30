#include "SpatialBvhBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

namespace Arvo::RayTracing::Dxr
{
    bool BuildSpatialBvh(
        const SceneGeometry& scene,
        const std::function<bool()>& cancelled,
        SpatialBvhData& tree,
        std::string& error)
    {
        tree = {};
        HostBuilders::SpatialBvhOptions options;
        options.LeafPrimitiveLimit = 8;
        options.MaxDepth = SpatialBvhMaximumDepth;
        options.MaxNodes = std::numeric_limits<uint32_t>::max() / sizeof(SpatialBvhNode);
        HostBuilders::SpatialBvhTree built;
        if (!HostBuilders::BuildSpatialBvhFromGeometry(scene, options, cancelled, built, error))
        {
            return false;
        }
        tree.Minimum = { built.Minimum[0], built.Minimum[1], built.Minimum[2] };
        tree.Maximum = { built.Maximum[0], built.Maximum[1], built.Maximum[2] };
        tree.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::SpatialBvhNode& n = built.Nodes[index];
            tree.Nodes.push_back({
                { n.Minimum[0], n.Minimum[1], n.Minimum[2] },
                n.FirstOrEscape,
                { n.Maximum[0], n.Maximum[1], n.Maximum[2] },
                n.PrimitiveCount
            });
        }
        tree.PrimitiveIndices = std::move(built.References);
        tree.SpatialSplits = built.SpatialSplits;
        return true;
    }
}
