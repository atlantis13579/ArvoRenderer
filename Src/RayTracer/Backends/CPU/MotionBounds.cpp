#include "RayTracer/Backends/CPU/Motion.h"
#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace Arvo::RayTracing::Cpu
{
    namespace
    {
        using Box = MotionData::Bounds;

        bool ValidBox(const Box& b)
        {
            return b.Valid != 0
                && std::isfinite(b.Minimum.X) && std::isfinite(b.Minimum.Y) && std::isfinite(b.Minimum.Z)
                && std::isfinite(b.Maximum.X) && std::isfinite(b.Maximum.Y) && std::isfinite(b.Maximum.Z)
                && b.Minimum.X <= b.Maximum.X && b.Minimum.Y <= b.Maximum.Y && b.Minimum.Z <= b.Maximum.Z;
        }

        Float3 MinimumVec(Float3 a, Float3 b)
        {
            return { std::min(a.X, b.X), std::min(a.Y, b.Y), std::min(a.Z, b.Z) };
        }

        Float3 MaximumVec(Float3 a, Float3 b)
        {
            return { std::max(a.X, b.X), std::max(a.Y, b.Y), std::max(a.Z, b.Z) };
        }

        Box Inflated(Float3 low, Float3 high, float magnitude)
        {
            constexpr float ArithmeticSteps = 64.0f;
            constexpr float Epsilon = std::numeric_limits<float>::epsilon();
            constexpr float Gamma = ArithmeticSteps * Epsilon / (1.0f - ArithmeticSteps * Epsilon);
            const float margin = std::max(magnitude * Gamma, ArithmeticSteps * std::numeric_limits<float>::min());
            const Float3 padding{ margin, margin, margin };
            Box result{ low - padding, 1, high + padding, 0 };
            result.Valid = ValidBox(result) ? 1u : 0u;
            return result;
        }

        float Magnitude(Float3 p)
        {
            return std::max({ std::abs(p.X), std::abs(p.Y), std::abs(p.Z) });
        }
    }

    Box LinearMotionBounds(const Box& start, const Box& end, MotionData::Shutter shutter)
    {
        if (!ValidBox(start) || !ValidBox(end) || !ValidShutter(shutter))
        {
            return { {}, 0, {}, 0 };
        }
        const Float3 low = MinimumVec(
            InterpolateMotionPoint(start.Minimum, end.Minimum, shutter.Open),
            InterpolateMotionPoint(start.Minimum, end.Minimum, shutter.Close));
        const Float3 high = MaximumVec(
            InterpolateMotionPoint(start.Maximum, end.Maximum, shutter.Open),
            InterpolateMotionPoint(start.Maximum, end.Maximum, shutter.Close));
        return Inflated(
            low,
            high,
            std::max({ Magnitude(start.Minimum), Magnitude(start.Maximum), Magnitude(end.Minimum), Magnitude(end.Maximum) }));
    }

    Box RigidMotionBounds(const Box& box, const MotionData::Track& track, MotionData::Shutter shutter)
    {
        if (!ValidBox(box) || !ValidMotionTrack(track) || !ValidShutter(shutter))
        {
            return { {}, 0, {}, 0 };
        }
        MotionData::RigidMotion intervalMotion{};
        intervalMotion.Enabled = 1;
        intervalMotion.Transform.Start = InterpolateMotion(track, shutter.Open);
        intervalMotion.Transform.End = InterpolateMotion(track, shutter.Close);
        const std::array<double, 3> low{ box.Minimum.X, box.Minimum.Y, box.Minimum.Z };
        const std::array<double, 3> high{ box.Maximum.X, box.Maximum.Y, box.Maximum.Z };
        std::array<double, 3> sweptLow{};
        std::array<double, 3> sweptHigh{};
        if (!HostBuilders::ComputeSweptRigidBounds(intervalMotion, low, high, sweptLow, sweptHigh))
        {
            return { {}, 0, {}, 0 };
        }
        Box result{};
        result.Minimum = {
            std::nextafter(static_cast<float>(sweptLow[0]), std::numeric_limits<float>::lowest()),
            std::nextafter(static_cast<float>(sweptLow[1]), std::numeric_limits<float>::lowest()),
            std::nextafter(static_cast<float>(sweptLow[2]), std::numeric_limits<float>::lowest())
        };
        result.Maximum = {
            std::nextafter(static_cast<float>(sweptHigh[0]), std::numeric_limits<float>::max()),
            std::nextafter(static_cast<float>(sweptHigh[1]), std::numeric_limits<float>::max()),
            std::nextafter(static_cast<float>(sweptHigh[2]), std::numeric_limits<float>::max())
        };
        result.Valid = 1u;
        if (!ValidBox(result))
        {
            return { {}, 0, {}, 0 };
        }
        return result;
    }
}
