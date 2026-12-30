#include "InstancingBuilder.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::MetalInstances
{
    namespace
    {
        Coefficient EncodeDouble(double value)
        {
            Coefficient result{};
            int exponent = 0;
            const double significand = std::frexp(value, &exponent);
            result.High = static_cast<float>(significand);
            result.Low = static_cast<float>(significand - static_cast<double>(result.High));
            result.Exponent = exponent;
            return result;
        }
    }

    bool Validate(const Scene& scene, std::string& error)
    {
        return HostBuilders::ValidateInstancing(scene, HostBuilders::InstancingLimits::ForMetal(), error);
    }

    bool Build(
        const Scene& scene,
        const std::function<bool()>& cancelled,
        Hierarchy& output,
        std::string& error)
    {
        output = {};
        HostBuilders::InstancingHierarchy built;
        if (!HostBuilders::BuildInstancing(
            scene,
            HostBuilders::InstancingLimits::ForMetal(),
            cancelled,
            built,
            error))
        {
            return false;
        }
        output.Objects.reserve(built.Objects.size());
        for (std::size_t index = 0; index < built.Objects.size(); ++index)
        {
            output.Objects.push_back(built.Objects[index].Geometry);
        }
        output.Records.reserve(built.Records.size());
        for (std::size_t index = 0; index < built.Records.size(); ++index)
        {
            const HostBuilders::InstancingRecord& src = built.Records[index];
            Record rec{};
            for (std::size_t entry = 0; entry < 12; ++entry)
            {
                rec.Inverse[entry] = EncodeDouble(src.Inverse[entry]);
            }
            rec.Geometry.TriangleCount = built.Objects[src.ObjectIndex].TriangleCount;
            rec.Geometry.FirstPrimitive = src.FirstPrimitive;
            std::copy(src.Minimum.begin(), src.Minimum.end(), rec.Minimum);
            rec.ObjectIndex = src.ObjectIndex;
            std::copy(src.Maximum.begin(), src.Maximum.end(), rec.Maximum);
            rec.Motion = src.Motion;
            output.Records.push_back(rec);
        }
        output.Nodes.reserve(built.Nodes.size());
        for (std::size_t index = 0; index < built.Nodes.size(); ++index)
        {
            const HostBuilders::InstancingNode& src = built.Nodes[index];
            Node node{};
            std::copy(src.Minimum.begin(), src.Minimum.end(), node.Minimum);
            node.FirstOrEscape = src.FirstOrEscape;
            std::copy(src.Maximum.begin(), src.Maximum.end(), node.Maximum);
            node.Count = src.Count;
            output.Nodes.push_back(node);
        }
        return true;
    }
}
