#include "PointGiGeometry.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <cmath>

namespace Arvo::RayTracing::MetalPointGi
{
    namespace
    {
        Number PackNumber(double value)
        {
            if (value == 0.0)
            {
                return {};
            }
            int exponent = 0;
            const double mantissa = std::frexp(value, &exponent);
            float high = static_cast<float>(mantissa);
            float low = static_cast<float>(mantissa - static_cast<double>(high));
            if (std::abs(high) >= 1.0f)
            {
                high *= 0.5f;
                low *= 0.5f;
                ++exponent;
            }
            return { high, low, exponent, 0 };
        }
    }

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
            HostBuilders::InstancingLimits::ForMetal(),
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
            dst.GeometricNormal = { s.GeometricNormal.X, s.GeometricNormal.Y, s.GeometricNormal.Z };
            dst.Primitive = s.Primitive;
            dst.ShadingNormal = { s.ShadingNormal.X, s.ShadingNormal.Y, s.ShadingNormal.Z };
            dst.HasTexCoord = s.HasTexCoord;
            dst.Color = { s.Color.X, s.Color.Y, s.Color.Z };
            dst.Patch = s.Patch;
            dst.TexCoord[0] = s.TexCoord.X;
            dst.TexCoord[1] = s.TexCoord.Y;
            dst.Area = PackNumber(s.Area);
            dst.RadiusSquared = PackNumber(s.RadiusSquared);
            result.Surfaces.push_back(dst);
        }
        result.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::PointGiNode& n = built.Nodes[index];
            Node dst{};
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                dst.Minimum[axis] = PackNumber(n.Minimum[axis]);
                dst.Maximum[axis] = PackNumber(n.Maximum[axis]);
            }
            dst.Begin = n.Begin;
            dst.Count = n.Count;
            dst.Escape = n.Left == Invalid ? 0u : n.Escape;
            result.Nodes.push_back(dst);
        }
        result.Indices = std::move(built.Indices);
        return true;
    }
}
