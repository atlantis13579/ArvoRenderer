#include "PointGiGeometry.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>

namespace Arvo::RayTracing::CudaPointGi
{
    bool BuildGeometry(
        const Scene& scene,
        const PointGiOptions& options,
        GeometryCache& result,
        const Detail::CancellationProbe& cancelled,
        std::string& error)
    {
        result = {};
        HostBuilders::PointGiGeometryOutput built;
        if (!HostBuilders::BuildPointGiGeometry(
            scene,
            options,
            HostBuilders::InstancingLimits::ForCuda(),
            cancelled,
            built,
            error))
        {
            return false;
        }
        result.Surfels.reserve(built.Surfels.size());
        for (std::size_t index = 0; index < built.Surfels.size(); ++index)
        {
            const HostBuilders::PointGiSurfel& s = built.Surfels[index];
            Surfel dst{};
            dst.Position = { s.Position.X, s.Position.Y, s.Position.Z };
            dst.Material = s.Material;
            dst.GeometryNormal = { s.GeometricNormal.X, s.GeometricNormal.Y, s.GeometricNormal.Z };
            dst.Primitive = s.Primitive;
            dst.ShadingNormal = { s.ShadingNormal.X, s.ShadingNormal.Y, s.ShadingNormal.Z };
            dst.HasTexCoord = s.HasTexCoord;
            dst.Color = { s.Color.X, s.Color.Y, s.Color.Z };
            dst.Patch = s.Patch;
            dst.TexCoord[0] = s.TexCoord.X;
            dst.TexCoord[1] = s.TexCoord.Y;
            dst.Area = s.Area;
            dst.Radius = s.Radius;
            result.Surfels.push_back(dst);
        }
        result.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::PointGiNode& n = built.Nodes[index];
            Node dst{};
            std::copy(n.Minimum.begin(), n.Minimum.end(), dst.Low);
            dst.Begin = n.Begin;
            dst.Count = n.Count;
            std::copy(n.Maximum.begin(), n.Maximum.end(), dst.High);
            dst.Left = n.Left;
            dst.Right = n.Right;
            result.Nodes.push_back(dst);
        }
        result.Order = std::move(built.Indices);
        return true;
    }
}
