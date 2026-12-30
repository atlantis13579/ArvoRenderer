#include "PointGiGeometry.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>

namespace Arvo::RayTracing::ComputePointGi
{
    bool BuildGeometry(
        const Scene& scene,
        const PointGiOptions& options,
        const Detail::CancellationProbe& cancelled,
        Geometry& result,
        std::string& error)
    {
        result = {};
        HostBuilders::PointGiGeometryOutput built;
        if (!HostBuilders::BuildPointGiGeometry(
            scene,
            options,
            HostBuilders::InstancingLimits::ForCompute(),
            cancelled,
            built,
            error))
        {
            return false;
        }
        result.Surfaces.reserve(built.Surfels.size());
        for (std::size_t index = 0; index < built.Surfels.size(); ++index)
        {
            const HostBuilders::PointGiSurfel& s = built.Surfels[index];
            Surface dst{};
            dst.Position = { s.Position.X, s.Position.Y, s.Position.Z };
            dst.Material = s.Material;
            dst.Geometry = { s.GeometricNormal.X, s.GeometricNormal.Y, s.GeometricNormal.Z };
            dst.Primitive = s.Primitive;
            dst.Normal = { s.ShadingNormal.X, s.ShadingNormal.Y, s.ShadingNormal.Z };
            dst.HasTexCoord = s.HasTexCoord;
            dst.Color = { s.Color.X, s.Color.Y, s.Color.Z };
            dst.Patch = s.Patch;
            dst.TexCoord[0] = s.TexCoord.X;
            dst.TexCoord[1] = s.TexCoord.Y;
            dst.Area = s.Area;
            dst.Radius = s.Radius;
            result.Surfaces.push_back(dst);
        }
        result.Hierarchy.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::PointGiNode& n = built.Nodes[index];
            Bounds dst{};
            std::copy(n.Minimum.begin(), n.Minimum.end(), dst.Minimum);
            dst.Begin = n.Begin;
            dst.Count = n.Count;
            std::copy(n.Maximum.begin(), n.Maximum.end(), dst.Maximum);
            dst.Escape = n.Left == Invalid ? 0u : n.Escape;
            result.Hierarchy.push_back(dst);
        }
        result.Indices = std::move(built.Indices);
        return true;
    }
}
