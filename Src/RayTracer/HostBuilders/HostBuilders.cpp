#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace Arvo::RayTracing::HostBuilders
{
    namespace
    {
        constexpr uint32_t AxisCount = 3;
        constexpr uint32_t MatrixStride = 4;
        constexpr uint32_t CornerCount = 1u << AxisCount;
        constexpr double PiDouble = 3.1415926535897932384626433832795;
        constexpr float PiFloat = 3.14159265358979323846f;

        using Double3 = std::array<double, AxisCount>;
        using Double4 = std::array<double, 4>;
        using AffineDouble = std::array<double, AxisCount * MatrixStride>;

        Double3 CrossDouble(const Double3& a, const Double3& b)
        {
            return {
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0]
            };
        }

        double DotDouble(const Double3& a, const Double3& b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        float QuaternionPeak(const MotionData::Quaternion& q)
        {
            return std::max({ std::abs(q.X), std::abs(q.Y), std::abs(q.Z), std::abs(q.W) });
        }

        bool NormalizeQuaternionDouble(const MotionData::Quaternion& source, Double4& result)
        {
            result = { source.X, source.Y, source.Z, source.W };
            double peak = 0.0;
            for (std::size_t index = 0; index < result.size(); ++index)
            {
                const double value = result[index];
                if (!std::isfinite(value))
                {
                    return false;
                }
                peak = std::max(peak, std::abs(value));
            }
            if (peak < static_cast<double>(std::numeric_limits<float>::min()))
            {
                return false;
            }
            double square = 0.0;
            for (std::size_t index = 0; index < result.size(); ++index)
            {
                result[index] /= peak;
                square += result[index] * result[index];
            }
            const double length = std::sqrt(square);
            if (!(length > 0.0) || !std::isfinite(length))
            {
                return false;
            }
            for (std::size_t index = 0; index < result.size(); ++index)
            {
                result[index] /= length;
            }
            return true;
        }

        MotionData::Quaternion UnitQuaternionFloat(const MotionData::Quaternion& q)
        {
            const double scale = static_cast<double>(QuaternionPeak(q));
            const double x = static_cast<double>(q.X) / scale;
            const double y = static_cast<double>(q.Y) / scale;
            const double z = static_cast<double>(q.Z) / scale;
            const double w = static_cast<double>(q.W) / scale;
            const double inverse = 1.0 / std::sqrt(x * x + y * y + z * z + w * w);
            return {
                static_cast<float>(x * inverse),
                static_cast<float>(y * inverse),
                static_cast<float>(z * inverse),
                static_cast<float>(w * inverse)
            };
        }

        bool ValidRigidPose(const MotionData::Pose& pose)
        {
            const MotionData::Quaternion q = pose.Rotation;
            const Float3 t = pose.Translation;
            return std::isfinite(q.X) && std::isfinite(q.Y) && std::isfinite(q.Z) && std::isfinite(q.W)
                && QuaternionPeak(q) >= std::numeric_limits<float>::min()
                && std::isfinite(t.X) && std::isfinite(t.Y) && std::isfinite(t.Z);
        }

        Double3 RotateDouble(const Double4& rotation, const Double3& point)
        {
            const Double3 axis{ rotation[0], rotation[1], rotation[2] };
            const Double3 first = CrossDouble(axis, point);
            const Double3 second = CrossDouble(axis, first);
            Double3 result{};
            for (uint32_t coordinate = 0; coordinate < AxisCount; ++coordinate)
            {
                result[coordinate] = point[coordinate] + 2.0 * (rotation[3] * first[coordinate] + second[coordinate]);
            }
            return result;
        }

        Float3 LerpMotionPoint(Float3 a, Float3 b, float time)
        {
            if (time == 0.0f)
            {
                return a;
            }
            if (time == 1.0f)
            {
                return b;
            }
            return a * (1.0f - time) + b * time;
        }

        bool IsSingularMatrix3x3(const std::array<float, 12>& matrix)
        {
            // Shewchuk exact determinant expansion prevents row scaling from masking exact singularity.
            constexpr uint32_t ProductTerms = AxisCount * 2;
            constexpr uint32_t ExpansionCapacity = ProductTerms * 2;
            std::array<double, ExpansionCapacity> expansion{};
            uint32_t length = 0;
            struct ExpansionAdder
            {
                uint32_t& Length;
                std::array<double, ExpansionCapacity>& Data;

                void Add(double value) const
                {
                    uint32_t written = 0;
                    for (uint32_t index = 0; index < Length; ++index)
                    {
                        const double entry = Data[index];
                        const double sum = value + entry;
                        const double recovered = sum - value;
                        const double residual = (value - (sum - recovered)) + (entry - recovered);
                        if (residual != 0.0)
                        {
                            Data[written++] = residual;
                        }
                        value = sum;
                    }
                    if (value != 0.0)
                    {
                        Data[written++] = value;
                    }
                    Length = written;
                }
            };
            const ExpansionAdder adder{ length, expansion };
            for (uint32_t column = 0; column < AxisCount; ++column)
            {
                const uint32_t next = (column + 1) % AxisCount;
                const uint32_t last = (column + AxisCount - 1) % AxisCount;
                const bool signs[2] = { true, false };
                for (std::size_t signIndex = 0; signIndex < 2; ++signIndex)
                {
                    const bool positive = signs[signIndex];
                    const double pair = static_cast<double>(matrix[column]) * matrix[MatrixStride + (positive ? next : last)];
                    const double finalFactor = static_cast<double>(matrix[MatrixStride * 2 + (positive ? last : next)]);
                    const double product = pair * finalFactor;
                    const double residual = std::fma(pair, finalFactor, -product);
                    adder.Add(positive ? residual : -residual);
                    adder.Add(positive ? product : -product);
                }
            }
            return length == 0;
        }

        uint32_t CanonicalFloatBits(float value)
        {
            uint32_t bits = 0;
            if (value != 0.0f)
            {
                std::memcpy(&bits, &value, sizeof(bits));
            }
            return bits;
        }

        float CanonicalFloat(float value)
        {
            if (value == 0.0f)
            {
                return 0.0f;
            }
            return value;
        }

        struct Array4Hash
        {
            std::size_t operator()(const std::array<uint32_t, 4>& key) const noexcept
            {
                std::uint64_t hash = 14695981039346656037ull;
                for (std::size_t index = 0; index < key.size(); ++index)
                {
                    hash ^= static_cast<std::uint64_t>(key[index]);
                    hash *= 1099511628211ull;
                }
                return static_cast<std::size_t>(hash);
            }
        };
    }

    bool ValidRigidMotionTrack(const MotionData::Track& track)
    {
        return ValidRigidPose(track.Start) && ValidRigidPose(track.End);
    }

    MotionData::Pose InterpolateRigidMotion(const MotionData::Track& track, float time)
    {
        const MotionData::Quaternion a = UnitQuaternionFloat(track.Start.Rotation);
        MotionData::Quaternion b = UnitQuaternionFloat(track.End.Rotation);
        double cosine = static_cast<double>(a.X) * b.X
            + static_cast<double>(a.Y) * b.Y
            + static_cast<double>(a.Z) * b.Z
            + static_cast<double>(a.W) * b.W;
        if (cosine < 0.0)
        {
            b = { -b.X, -b.Y, -b.Z, -b.W };
            cosine = -cosine;
        }
        cosine = std::min(cosine, 1.0);
        constexpr double ParallelThreshold = 1.0 - 32.0 * static_cast<double>(std::numeric_limits<float>::epsilon());
        double firstWeight = 1.0 - static_cast<double>(time);
        double secondWeight = static_cast<double>(time);
        if (cosine < ParallelThreshold)
        {
            const double angle = std::acos(cosine);
            const double denominator = std::sin(angle);
            firstWeight = std::sin((1.0 - static_cast<double>(time)) * angle) / denominator;
            secondWeight = std::sin(static_cast<double>(time) * angle) / denominator;
        }
        const MotionData::Quaternion rotation = UnitQuaternionFloat({
            static_cast<float>(firstWeight * a.X + secondWeight * b.X),
            static_cast<float>(firstWeight * a.Y + secondWeight * b.Y),
            static_cast<float>(firstWeight * a.Z + secondWeight * b.Z),
            static_cast<float>(firstWeight * a.W + secondWeight * b.W)
        });
        return { rotation, LerpMotionPoint(track.Start.Translation, track.End.Translation, time), 0.0f };
    }

    bool TryComposeAffineWithRigidPose(
        const std::array<float, 12>& objectToWorld,
        const MotionData::Pose& pose,
        std::array<double, 12>& outComposed)
    {
        for (std::size_t index = 0; index < objectToWorld.size(); ++index)
        {
            if (!std::isfinite(objectToWorld[index]))
            {
                return false;
            }
        }
        Double4 q{};
        if (!NormalizeQuaternionDouble(pose.Rotation, q))
        {
            return false;
        }
        if (!std::isfinite(pose.Translation.X) || !std::isfinite(pose.Translation.Y) || !std::isfinite(pose.Translation.Z))
        {
            return false;
        }
        const Double3 basisX = RotateDouble(q, { 1.0, 0.0, 0.0 });
        const Double3 basisY = RotateDouble(q, { 0.0, 1.0, 0.0 });
        const Double3 basisZ = RotateDouble(q, { 0.0, 0.0, 1.0 });
        const Double3 columns[3] = { basisX, basisY, basisZ };
        const Double3 localTranslation{ pose.Translation.X, pose.Translation.Y, pose.Translation.Z };

        for (uint32_t row = 0; row < AxisCount; ++row)
        {
            const uint32_t rowBase = row * MatrixStride;
            const double a0 = static_cast<double>(objectToWorld[rowBase + 0]);
            const double a1 = static_cast<double>(objectToWorld[rowBase + 1]);
            const double a2 = static_cast<double>(objectToWorld[rowBase + 2]);
            const double a3 = static_cast<double>(objectToWorld[rowBase + 3]);
            for (uint32_t col = 0; col < AxisCount; ++col)
            {
                const double entry = a0 * columns[col][0] + a1 * columns[col][1] + a2 * columns[col][2];
                if (!std::isfinite(entry))
                {
                    return false;
                }
                outComposed[rowBase + col] = entry;
            }
            const double translated = a0 * localTranslation[0] + a1 * localTranslation[1] + a2 * localTranslation[2] + a3;
            if (!std::isfinite(translated))
            {
                return false;
            }
            outComposed[rowBase + 3] = translated;
        }
        return true;
    }

    bool TryComposeAffineFloatWithRigidPose(
        const std::array<float, 12>& objectToWorld,
        const MotionData::Pose& pose,
        std::array<float, 12>& outComposed)
    {
        std::array<double, 12> wide{};
        if (!TryComposeAffineWithRigidPose(objectToWorld, pose, wide))
        {
            return false;
        }
        for (std::size_t index = 0; index < wide.size(); ++index)
        {
            if (!std::isfinite(wide[index]) || std::abs(wide[index]) > static_cast<double>(std::numeric_limits<float>::max()))
            {
                return false;
            }
            outComposed[index] = static_cast<float>(wide[index]);
        }
        return true;
    }

    bool ComputeSweptRigidBounds(
        const MotionData::RigidMotion& motion,
        const std::array<double, 3>& low,
        const std::array<double, 3>& high,
        std::array<double, 3>& resultLow,
        std::array<double, 3>& resultHigh)
    {
        resultLow = low;
        resultHigh = high;
        if (motion.Enabled == 0)
        {
            for (uint32_t axis = 0; axis < AxisCount; ++axis)
            {
                if (!std::isfinite(low[axis]) || !std::isfinite(high[axis]) || low[axis] > high[axis])
                {
                    return false;
                }
            }
            return true;
        }
        Double4 from{};
        Double4 to{};
        if (!NormalizeQuaternionDouble(motion.Transform.Start.Rotation, from)
            || !NormalizeQuaternionDouble(motion.Transform.End.Rotation, to))
        {
            return false;
        }
        double cosine = 0.0;
        for (std::size_t component = 0; component < from.size(); ++component)
        {
            cosine += from[component] * to[component];
        }
        if (cosine < 0.0)
        {
            for (std::size_t component = 0; component < to.size(); ++component)
            {
                to[component] = -to[component];
            }
            cosine = -cosine;
        }
        const Double3 startAxis{ from[0], from[1], from[2] };
        const Double3 endAxis{ to[0], to[1], to[2] };
        Double3 axis = CrossDouble(startAxis, endAxis);
        for (uint32_t coordinate = 0; coordinate < AxisCount; ++coordinate)
        {
            axis[coordinate] += from[3] * endAxis[coordinate] - to[3] * startAxis[coordinate];
        }
        const double sine = std::hypot(axis[0], axis[1], axis[2]);
        const double angle = 2.0 * std::atan2(sine, cosine);
        if (sine > 0.0)
        {
            for (uint32_t coordinate = 0; coordinate < AxisCount; ++coordinate)
            {
                axis[coordinate] /= sine;
            }
        }
        double radius = 0.0;
        for (uint32_t coordinate = 0; coordinate < AxisCount; ++coordinate)
        {
            if (low[coordinate] > high[coordinate]
                || !std::isfinite(low[coordinate])
                || !std::isfinite(high[coordinate]))
            {
                return false;
            }
            radius += std::max(std::abs(low[coordinate]), std::abs(high[coordinate]));
        }
        resultLow.fill(std::numeric_limits<double>::infinity());
        resultHigh.fill(-std::numeric_limits<double>::infinity());
        for (uint32_t corner = 0; corner < CornerCount; ++corner)
        {
            Double3 point{};
            for (uint32_t coordinate = 0; coordinate < AxisCount; ++coordinate)
            {
                point[coordinate] = (corner & (1u << coordinate)) != 0 ? high[coordinate] : low[coordinate];
            }
            const Double3 first = RotateDouble(from, point);
            const Double3 last = RotateDouble(to, point);
            const Double3 tangent = CrossDouble(axis, first);
            const double projection = DotDouble(axis, first);
            for (uint32_t coordinate = 0; coordinate < AxisCount; ++coordinate)
            {
                double minimum = std::min(first[coordinate], last[coordinate]);
                double maximum = std::max(first[coordinate], last[coordinate]);
                if (sine > 0.0)
                {
                    const double parallel = axis[coordinate] * projection;
                    const double radial = first[coordinate] - parallel;
                    double extremum = std::atan2(tangent[coordinate], radial);
                    if (extremum < 0.0)
                    {
                        extremum += PiDouble;
                    }
                    if (extremum > 0.0 && extremum < angle)
                    {
                        const double value = parallel
                            + radial * std::cos(extremum)
                            + tangent[coordinate] * std::sin(extremum);
                        minimum = std::min(minimum, value);
                        maximum = std::max(maximum, value);
                    }
                }
                resultLow[coordinate] = std::min(resultLow[coordinate], minimum);
                resultHigh[coordinate] = std::max(resultHigh[coordinate], maximum);
            }
        }
        const Float3 a = motion.Transform.Start.Translation;
        const Float3 b = motion.Transform.End.Translation;
        const double startTranslation[3] = { a.X, a.Y, a.Z };
        const double endTranslation[3] = { b.X, b.Y, b.Z };
        constexpr double FloatOperationBudget = 64.0;
        constexpr double ErrorProduct = FloatOperationBudget * static_cast<double>(std::numeric_limits<float>::epsilon());
        constexpr double RelativeMargin = ErrorProduct / (1.0 - ErrorProduct);
        for (uint32_t coordinate = 0; coordinate < AxisCount; ++coordinate)
        {
            if (!std::isfinite(startTranslation[coordinate]) || !std::isfinite(endTranslation[coordinate]))
            {
                return false;
            }
            const double motionMagnitude = std::max(std::abs(startTranslation[coordinate]), std::abs(endTranslation[coordinate]));
            const double margin = std::max(
                (radius + motionMagnitude) * RelativeMargin,
                FloatOperationBudget * static_cast<double>(std::numeric_limits<float>::min()));
            resultLow[coordinate] += std::min(startTranslation[coordinate], endTranslation[coordinate]) - margin;
            resultHigh[coordinate] += std::max(startTranslation[coordinate], endTranslation[coordinate]) + margin;
            if (!std::isfinite(resultLow[coordinate]) || !std::isfinite(resultHigh[coordinate]))
            {
                return false;
            }
        }
        return true;
    }

    bool InvertAffineTransform(
        const std::array<float, 12>& objectToWorld,
        std::array<double, 12>& outInverse)
    {
        for (std::size_t index = 0; index < objectToWorld.size(); ++index)
        {
            if (!std::isfinite(objectToWorld[index]))
            {
                return false;
            }
        }
        if (IsSingularMatrix3x3(objectToWorld))
        {
            return false;
        }
        constexpr uint32_t AugmentedColumns = AxisCount * 2;
        double augmented[AxisCount][AugmentedColumns]{};
        for (uint32_t row = 0; row < AxisCount; ++row)
        {
            double scale = 0.0;
            for (uint32_t column = 0; column < AxisCount; ++column)
            {
                scale = std::max(scale, std::abs(static_cast<double>(objectToWorld[row * MatrixStride + column])));
            }
            if (scale == 0.0)
            {
                return false;
            }
            for (uint32_t column = 0; column < AxisCount; ++column)
            {
                augmented[row][column] = static_cast<double>(objectToWorld[row * MatrixStride + column]) / scale;
            }
            augmented[row][AxisCount + row] = 1.0 / scale;
        }
        for (uint32_t column = 0; column < AxisCount; ++column)
        {
            uint32_t pivot = column;
            for (uint32_t row = column + 1; row < AxisCount; ++row)
            {
                if (std::abs(augmented[row][column]) > std::abs(augmented[pivot][column]))
                {
                    pivot = row;
                }
            }
            const double divisor = augmented[pivot][column];
            if (divisor == 0.0 || !std::isfinite(divisor))
            {
                return false;
            }
            for (uint32_t entry = 0; entry < AugmentedColumns; ++entry)
            {
                std::swap(augmented[pivot][entry], augmented[column][entry]);
            }
            for (uint32_t entry = 0; entry < AugmentedColumns; ++entry)
            {
                augmented[column][entry] /= divisor;
            }
            augmented[column][column] = 1.0;
            for (uint32_t row = 0; row < AxisCount; ++row)
            {
                if (row == column)
                {
                    continue;
                }
                const double multiple = augmented[row][column];
                for (uint32_t entry = 0; entry < AugmentedColumns; ++entry)
                {
                    augmented[row][entry] = std::fma(-multiple, augmented[column][entry], augmented[row][entry]);
                }
                augmented[row][column] = 0.0;
            }
        }
        for (uint32_t row = 0; row < AxisCount; ++row)
        {
            double translation = 0.0;
            for (uint32_t column = 0; column < AxisCount; ++column)
            {
                const double value = augmented[row][AxisCount + column];
                outInverse[row * MatrixStride + column] = value;
                translation = std::fma(-value, static_cast<double>(objectToWorld[column * MatrixStride + AxisCount]), translation);
            }
            outInverse[row * MatrixStride + AxisCount] = translation;
        }
        constexpr double FloatLimit = static_cast<double>(std::numeric_limits<float>::max());
        for (std::size_t index = 0; index < outInverse.size(); ++index)
        {
            if (!std::isfinite(outInverse[index]) || std::abs(outInverse[index]) > FloatLimit)
            {
                return false;
            }
        }
        return true;
    }

    void ComputeSphereBoundsOutward(
        Float3 center,
        float radius,
        std::array<float, 3>& outMin,
        std::array<float, 3>& outMax)
    {
        const double c[3] = { center.X, center.Y, center.Z };
        const double r = static_cast<double>(radius);
        for (uint32_t axis = 0; axis < AxisCount; ++axis)
        {
            outMin[axis] = std::nextafter(
                static_cast<float>(c[axis] - r),
                std::numeric_limits<float>::lowest());
            outMax[axis] = std::nextafter(
                static_cast<float>(c[axis] + r),
                std::numeric_limits<float>::max());
        }
    }

    namespace
    {
        void RequireFiniteFloat3(Float3 value)
        {
            if (!std::isfinite(value.X) || !std::isfinite(value.Y) || !std::isfinite(value.Z))
            {
                throw std::invalid_argument("Nonfinite emission input.");
            }
        }

        bool IsNonblackEmissionColor(Float3 color)
        {
            RequireFiniteFloat3(color);
            if (color.X < 0.0f || color.Y < 0.0f || color.Z < 0.0f)
            {
                throw std::invalid_argument("Invalid negative emission color.");
            }
            return color.X > 0.0f || color.Y > 0.0f || color.Z > 0.0f;
        }

        void RequireNonzeroDirection(Float3 axis)
        {
            RequireFiniteFloat3(axis);
            const double length = std::hypot(static_cast<double>(axis.X), static_cast<double>(axis.Y), static_cast<double>(axis.Z));
            if (!(length > 0.0) || !std::isfinite(length))
            {
                throw std::invalid_argument("Zero or nonfinite emission direction.");
            }
        }

        Float3 NormalizeEmissionDirection(Float3 direction)
        {
            RequireFiniteFloat3(direction);
            const double length = std::hypot(static_cast<double>(direction.X), static_cast<double>(direction.Y), static_cast<double>(direction.Z));
            if (!(length > 0.0) || !std::isfinite(length))
            {
                throw std::invalid_argument("Zero or nonfinite emission direction.");
            }
            return {
                static_cast<float>(static_cast<double>(direction.X) / length),
                static_cast<float>(static_cast<double>(direction.Y) / length),
                static_cast<float>(static_cast<double>(direction.Z) / length)
            };
        }

        bool IsActiveAnalyticLight(Float3 color, float intensity)
        {
            if (!std::isfinite(intensity) || intensity < 0.0f)
            {
                throw std::invalid_argument("Invalid light intensity.");
            }
            const bool positive = IsNonblackEmissionColor(color);
            const double peak = static_cast<double>(std::max({ color.X, color.Y, color.Z })) * static_cast<double>(intensity);
            if (!std::isfinite(peak) || peak > static_cast<double>(std::numeric_limits<float>::max()))
            {
                throw std::overflow_error("Light intensity exceeds float emission range.");
            }
            return positive && intensity > 0.0f;
        }

        float CheckedFloat(double value)
        {
            if (!std::isfinite(value) || std::abs(value) > static_cast<double>(std::numeric_limits<float>::max()))
            {
                throw std::overflow_error("Emitter data exceeds finite float coordinates.");
            }
            return static_cast<float>(value);
        }

        Float3 ApplyAffineDouble(const AffineDouble& matrix, const Double3& point, bool translate)
        {
            std::array<float, AxisCount> result{};
            for (uint32_t row = 0; row < AxisCount; ++row)
            {
                const uint32_t base = row * MatrixStride;
                double sum = translate ? matrix[base + AxisCount] : 0.0;
                for (uint32_t column = 0; column < AxisCount; ++column)
                {
                    sum += matrix[base + column] * point[column];
                }
                result[row] = CheckedFloat(sum);
            }
            return { result[0], result[1], result[2] };
        }

        Double3 TransformPointDouble(const std::array<float, 12>& matrix, Float3 value)
        {
            RequireFiniteFloat3(value);
            Double3 p{};
            for (uint32_t row = 0; row < AxisCount; ++row)
            {
                const uint32_t offset = row * MatrixStride;
                p[row] = static_cast<double>(matrix[offset]) * value.X
                    + static_cast<double>(matrix[offset + 1]) * value.Y
                    + static_cast<double>(matrix[offset + 2]) * value.Z
                    + static_cast<double>(matrix[offset + 3]);
            }
            return p;
        }

        void ValidateEmitterTransform(const std::array<float, 12>& m)
        {
            for (std::size_t index = 0; index < m.size(); ++index)
            {
                if (!std::isfinite(m[index]))
                {
                    throw std::invalid_argument("Nonfinite emitter instance transform.");
                }
            }
            if (IsSingularMatrix3x3(m))
            {
                throw std::invalid_argument("Singular emitter instance transform.");
            }
        }

        bool TriangleHasArea(const Triangle& triangle)
        {
            const Double3 a{ triangle.Position0.X, triangle.Position0.Y, triangle.Position0.Z };
            Double3 b{ triangle.Position1.X, triangle.Position1.Y, triangle.Position1.Z };
            Double3 c{ triangle.Position2.X, triangle.Position2.Y, triangle.Position2.Z };
            for (uint32_t axis = 0; axis < AxisCount; ++axis)
            {
                b[axis] -= a[axis];
                c[axis] -= a[axis];
            }
            return b[1] * c[2] != b[2] * c[1]
                || b[2] * c[0] != b[0] * c[2]
                || b[0] * c[1] != b[1] * c[0];
        }

        struct CatalogBounds
        {
            Double3 Low{ std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity() };
            Double3 High{ -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity() };
            bool Empty = true;

            void Include(const Double3& point)
            {
                Empty = false;
                for (uint32_t axis = 0; axis < AxisCount; ++axis)
                {
                    Low[axis] = std::min(Low[axis], point[axis]);
                    High[axis] = std::max(High[axis], point[axis]);
                }
            }
        };
    }

    EmissionCatalog BuildEmissionCatalog(const Scene& scene)
    {
        EmissionCatalog catalog;
        CatalogBounds bounds;
        struct CatalogAppender
        {
            EmissionCatalog& Target;

            void Add(
                EmitterKind kind,
                std::size_t index,
                uint32_t instance = InvalidEmitterIndex,
                uint64_t primitive = InvalidRayPrimitiveIndex) const
            {
                if (index > std::numeric_limits<uint32_t>::max() || Target.Sources.size() >= MaximumUniformEmitters)
                {
                    throw std::overflow_error("Emission catalog exceeds uniform selection capacity.");
                }
                Target.Sources.push_back({ kind, static_cast<uint32_t>(index), instance, static_cast<uint32_t>(primitive) });
            }
        };
        const CatalogAppender appender{ catalog };

        for (std::size_t index = 0; index < scene.DirectionalLights.size(); ++index)
        {
            const DirectionalLight& light = scene.DirectionalLights[index];
            RequireNonzeroDirection(light.DirectionToLight);
            if (IsActiveAnalyticLight(light.Color, light.Intensity))
            {
                appender.Add(EmitterKind::Directional, index);
            }
        }
        for (std::size_t index = 0; index < scene.PointLights.size(); ++index)
        {
            const PointLight& light = scene.PointLights[index];
            RequireFiniteFloat3(light.Position);
            if (IsActiveAnalyticLight(light.Color, light.Intensity))
            {
                appender.Add(EmitterKind::Point, index);
            }
        }
        for (std::size_t index = 0; index < scene.RectAreaLights.size(); ++index)
        {
            const RectAreaLight& light = scene.RectAreaLights[index];
            RequireFiniteFloat3(light.Position);
            RequireNonzeroDirection(light.Direction);
            if (!(std::isfinite(light.Size.X) && std::isfinite(light.Size.Y) && light.Size.X > 0.0f && light.Size.Y > 0.0f))
            {
                throw std::invalid_argument("Invalid rectangular emitter size.");
            }
            const float area = light.Size.X * light.Size.Y;
            if (!(area > 0.0f) || !std::isfinite(area) || !std::isfinite(1.0f / area))
            {
                throw std::overflow_error("Rectangular emitter area density is not representable.");
            }
            if (IsActiveAnalyticLight(light.Color, light.Intensity))
            {
                appender.Add(EmitterKind::Rectangle, index);
            }
        }

        const bool topActive = IsNonblackEmissionColor(scene.BackgroundTop);
        const bool bottomActive = IsNonblackEmissionColor(scene.BackgroundBottom);
        const bool hasEnvironment = scene.Environment.Image.IsValid()
            ? EnvironmentHasRadiance(scene.Environment)
            : (topActive || bottomActive);
        if (hasEnvironment)
        {
            appender.Add(EmitterKind::Environment, 0);
        }

        uint64_t primitiveBase = 0;
        const std::array<float, 12> identityTransform{ 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };

        struct ObjectProcessor
        {
            uint64_t& PrimitiveBase;
            const Scene& SceneRef;
            CatalogBounds& WorldBounds;
            const CatalogAppender& Appender;

            bool MaterialEmits(uint32_t materialIndex) const
            {
                if (materialIndex >= SceneRef.Materials.size())
                {
                    throw std::invalid_argument("Invalid emitter material index.");
                }
                const Material& material = SceneRef.Materials[materialIndex];
                const bool nonblack = IsNonblackEmissionColor(material.Emission);
                return nonblack && !material.SampledEmitter;
            }

            void Process(
                const SceneGeometry& object,
                const std::array<float, 12>& transform,
                const MotionData::RigidMotion* motion,
                uint32_t instanceIndex) const
            {
                const uint64_t count = static_cast<uint64_t>(object.Triangles.size()) + object.Spheres.size();
                if (count > InvalidRayPrimitiveIndex - PrimitiveBase)
                {
                    throw std::overflow_error("Emitter primitive ID overflow.");
                }
                const bool moving = (motion != nullptr) && (motion->Enabled != 0);
                CatalogBounds localBounds;

                for (std::size_t index = 0; index < object.Triangles.size(); ++index)
                {
                    const Triangle& triangle = object.Triangles[index];
                    if (moving)
                    {
                        RequireFiniteFloat3(triangle.Position0);
                        RequireFiniteFloat3(triangle.Position1);
                        RequireFiniteFloat3(triangle.Position2);
                        localBounds.Include({ triangle.Position0.X, triangle.Position0.Y, triangle.Position0.Z });
                        localBounds.Include({ triangle.Position1.X, triangle.Position1.Y, triangle.Position1.Z });
                        localBounds.Include({ triangle.Position2.X, triangle.Position2.Y, triangle.Position2.Z });
                    }
                    else
                    {
                        WorldBounds.Include(TransformPointDouble(transform, triangle.Position0));
                        WorldBounds.Include(TransformPointDouble(transform, triangle.Position1));
                        WorldBounds.Include(TransformPointDouble(transform, triangle.Position2));
                    }
                    if (MaterialEmits(triangle.MaterialIndex) && TriangleHasArea(triangle))
                    {
                        Appender.Add(EmitterKind::Triangle, index, instanceIndex, PrimitiveBase + index);
                    }
                }

                for (std::size_t index = 0; index < object.Spheres.size(); ++index)
                {
                    const Sphere& sphere = object.Spheres[index];
                    if (!(std::isfinite(sphere.Radius) && sphere.Radius > 0.0f))
                    {
                        throw std::invalid_argument("Invalid emitter sphere radius.");
                    }
                    if (moving)
                    {
                        RequireFiniteFloat3(sphere.Center);
                        const double r = static_cast<double>(sphere.Radius);
                        localBounds.Include({ static_cast<double>(sphere.Center.X) - r, static_cast<double>(sphere.Center.Y) - r, static_cast<double>(sphere.Center.Z) - r });
                        localBounds.Include({ static_cast<double>(sphere.Center.X) + r, static_cast<double>(sphere.Center.Y) + r, static_cast<double>(sphere.Center.Z) + r });
                    }
                    else
                    {
                        Double3 low = TransformPointDouble(transform, sphere.Center);
                        Double3 high = low;
                        for (uint32_t row = 0; row < AxisCount; ++row)
                        {
                            const uint32_t offset = row * MatrixStride;
                            const double extent = static_cast<double>(sphere.Radius) * std::hypot(
                                static_cast<double>(transform[offset]),
                                static_cast<double>(transform[offset + 1]),
                                static_cast<double>(transform[offset + 2]));
                            low[row] -= extent;
                            high[row] += extent;
                        }
                        WorldBounds.Include(low);
                        WorldBounds.Include(high);
                    }
                    if (MaterialEmits(sphere.MaterialIndex))
                    {
                        Appender.Add(EmitterKind::Sphere, index, instanceIndex, PrimitiveBase + object.Triangles.size() + index);
                    }
                }

                if (moving && !localBounds.Empty)
                {
                    Double3 sweptLow{};
                    Double3 sweptHigh{};
                    if (!ComputeSweptRigidBounds(*motion, localBounds.Low, localBounds.High, sweptLow, sweptHigh))
                    {
                        throw std::invalid_argument("Invalid emitter rigid motion track.");
                    }
                    Double3 center{};
                    Double3 extent{};
                    for (uint32_t axis = 0; axis < AxisCount; ++axis)
                    {
                        center[axis] = (sweptLow[axis] + sweptHigh[axis]) * 0.5;
                        extent[axis] = (sweptHigh[axis] - sweptLow[axis]) * 0.5;
                    }
                    Double3 worldLow{};
                    Double3 worldHigh{};
                    for (uint32_t row = 0; row < AxisCount; ++row)
                    {
                        const uint32_t rowOffset = row * MatrixStride;
                        double midpoint = static_cast<double>(transform[rowOffset + AxisCount]);
                        double radius = 0.0;
                        for (uint32_t col = 0; col < AxisCount; ++col)
                        {
                            const double coeff = static_cast<double>(transform[rowOffset + col]);
                            midpoint += coeff * center[col];
                            radius += std::abs(coeff) * extent[col];
                        }
                        worldLow[row] = midpoint - radius;
                        worldHigh[row] = midpoint + radius;
                    }
                    WorldBounds.Include(worldLow);
                    WorldBounds.Include(worldHigh);
                }

                PrimitiveBase += count;
            }
        };

        const ObjectProcessor processor{ primitiveBase, scene, bounds, appender };
        processor.Process(scene, identityTransform, nullptr, InvalidEmitterIndex);
        for (std::size_t index = 0; index < scene.Instances.size(); ++index)
        {
            const GeometryInstance& instance = scene.Instances[index];
            if (index >= InvalidEmitterIndex
                || instance.GeometryIndex >= scene.Geometries.size()
                || !scene.Geometries[instance.GeometryIndex])
            {
                throw std::invalid_argument("Invalid emitter geometry instance.");
            }
            ValidateEmitterTransform(instance.ObjectToWorld);
            if (instance.Motion.Enabled != 0)
            {
                std::string motionError;
                if (!ValidateRigidMotion(instance.Motion, motionError))
                {
                    throw std::invalid_argument(motionError);
                }
            }
            processor.Process(
                *scene.Geometries[instance.GeometryIndex],
                instance.ObjectToWorld,
                &instance.Motion,
                static_cast<uint32_t>(index));
        }

        if (!bounds.Empty)
        {
            Double3 center{};
            Double3 extent{};
            for (uint32_t axis = 0; axis < AxisCount; ++axis)
            {
                center[axis] = static_cast<double>(static_cast<float>((bounds.Low[axis] + bounds.High[axis]) * 0.5));
                extent[axis] = std::max(center[axis] - bounds.Low[axis], bounds.High[axis] - center[axis]);
            }
            catalog.Center = {
                static_cast<float>(center[0]),
                static_cast<float>(center[1]),
                static_cast<float>(center[2])
            };
            catalog.Radius = std::nextafter(
                static_cast<float>(std::hypot(extent[0], extent[1], extent[2])),
                std::numeric_limits<float>::infinity());
            const float diskArea = PiFloat * catalog.Radius * catalog.Radius;
            if (!std::isfinite(diskArea) || !(diskArea > 0.0f) || !std::isfinite(1.0f / diskArea))
            {
                throw std::overflow_error("Scene emission domain cannot be represented in float densities.");
            }
        }
        return catalog;
    }

    PreparedEmissionScene PrepareEmissionScene(
        const Scene& scene,
        bool prepareEnvironment,
        std::shared_ptr<const EnvironmentDistribution> environment)
    {
        const EmissionCatalog catalog = BuildEmissionCatalog(scene);
        PreparedEmissionScene prepared{ catalog.Center, catalog.Radius, {} };
        if (prepareEnvironment)
        {
            if (environment)
            {
                prepared.Environment = std::move(environment);
            }
            else
            {
                prepared.Environment = std::make_shared<const EnvironmentDistribution>(
                    PrepareEnvironmentDistribution(scene.Environment));
            }
        }
        const AffineDouble identityMatrix{ 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0 };
        prepared.Sources.reserve(catalog.Sources.size());

        for (std::size_t sourceSlot = 0; sourceSlot < catalog.Sources.size(); ++sourceSlot)
        {
            const EmitterReference& reference = catalog.Sources[sourceSlot];
            PackedEmitter emitter;
            emitter.Kind = reference.Kind;
            emitter.Primitive = reference.Primitive;
            emitter.SourceIndex = reference.Index;
            emitter.Instance = reference.Instance;

            switch (reference.Kind)
            {
            case EmitterKind::Directional:
            {
                const DirectionalLight& light = scene.DirectionalLights[reference.Index];
                emitter.Direction = NormalizeEmissionDirection(light.DirectionToLight);
                emitter.Strength = {
                    CheckedFloat(static_cast<double>(light.Color.X) * light.Intensity),
                    CheckedFloat(static_cast<double>(light.Color.Y) * light.Intensity),
                    CheckedFloat(static_cast<double>(light.Color.Z) * light.Intensity)
                };
                emitter.Flags = light.CastShadows ? EmitterCastsShadows : 0u;
                break;
            }
            case EmitterKind::Point:
            {
                const PointLight& light = scene.PointLights[reference.Index];
                emitter.Origin = light.Position;
                emitter.Strength = {
                    CheckedFloat(static_cast<double>(light.Color.X) * light.Intensity),
                    CheckedFloat(static_cast<double>(light.Color.Y) * light.Intensity),
                    CheckedFloat(static_cast<double>(light.Color.Z) * light.Intensity)
                };
                emitter.Flags = light.CastShadows ? EmitterCastsShadows : 0u;
                break;
            }
            case EmitterKind::Rectangle:
            {
                const RectAreaLight& light = scene.RectAreaLights[reference.Index];
                emitter.Origin = light.Position;
                emitter.Direction = NormalizeEmissionDirection(light.Direction);
                emitter.Strength = {
                    CheckedFloat(static_cast<double>(light.Color.X) * light.Intensity),
                    CheckedFloat(static_cast<double>(light.Color.Y) * light.Intensity),
                    CheckedFloat(static_cast<double>(light.Color.Z) * light.Intensity)
                };
                emitter.Width = light.Size.X;
                emitter.Height = light.Size.Y;
                emitter.Flags = light.CastShadows ? EmitterCastsShadows : 0u;
                break;
            }
            case EmitterKind::Environment:
            {
                emitter.BackgroundTop = scene.BackgroundTop;
                emitter.BackgroundBottom = scene.BackgroundBottom;
                emitter.Flags = EmitterCastsShadows;
                break;
            }
            case EmitterKind::Triangle:
            case EmitterKind::Sphere:
            {
                const SceneGeometry* geometry = &scene;
                AffineDouble matrix = identityMatrix;
                if (reference.Instance != InvalidEmitterIndex)
                {
                    const GeometryInstance& instance = scene.Instances[reference.Instance];
                    geometry = scene.Geometries[instance.GeometryIndex].get();
                    if (instance.Motion.Enabled != 0)
                    {
                        const MotionData::Pose midpointPose = InterpolateRigidMotion(instance.Motion.Transform, 0.5f);
                        if (!TryComposeAffineWithRigidPose(instance.ObjectToWorld, midpointPose, matrix))
                        {
                            throw std::invalid_argument("Invalid moving emitter instance transform.");
                        }
                    }
                    else
                    {
                        for (std::size_t entry = 0; entry < matrix.size(); ++entry)
                        {
                            matrix[entry] = static_cast<double>(instance.ObjectToWorld[entry]);
                        }
                    }
                }
                uint32_t materialIndex = 0;
                if (reference.Kind == EmitterKind::Triangle)
                {
                    const Triangle& triangle = geometry->Triangles[reference.Index];
                    materialIndex = triangle.MaterialIndex;
                    emitter.TexCoord0 = triangle.TexCoord0;
                    emitter.TexCoord1 = triangle.TexCoord1;
                    emitter.TexCoord2 = triangle.TexCoord2;
                    emitter.Origin = ApplyAffineDouble(
                        matrix,
                        { triangle.Position0.X, triangle.Position0.Y, triangle.Position0.Z },
                        true);
                    emitter.AxisX = ApplyAffineDouble(
                        matrix,
                        {
                            static_cast<double>(triangle.Position1.X) - triangle.Position0.X,
                            static_cast<double>(triangle.Position1.Y) - triangle.Position0.Y,
                            static_cast<double>(triangle.Position1.Z) - triangle.Position0.Z
                        },
                        false);
                    emitter.AxisY = ApplyAffineDouble(
                        matrix,
                        {
                            static_cast<double>(triangle.Position2.X) - triangle.Position0.X,
                            static_cast<double>(triangle.Position2.Y) - triangle.Position0.Y,
                            static_cast<double>(triangle.Position2.Z) - triangle.Position0.Z
                        },
                        false);
                }
                else
                {
                    const Sphere& sphere = geometry->Spheres[reference.Index];
                    materialIndex = sphere.MaterialIndex;
                    emitter.Origin = ApplyAffineDouble(
                        matrix,
                        { sphere.Center.X, sphere.Center.Y, sphere.Center.Z },
                        true);
                    emitter.AxisX = ApplyAffineDouble(matrix, { sphere.Radius, 0.0, 0.0 }, false);
                    emitter.AxisY = ApplyAffineDouble(matrix, { 0.0, sphere.Radius, 0.0 }, false);
                    emitter.AxisZ = ApplyAffineDouble(matrix, { 0.0, 0.0, sphere.Radius }, false);
                }
                emitter.MaterialIndex = materialIndex;
                emitter.Strength = scene.Materials[materialIndex].Emission;
                emitter.Flags = EmitterCastsShadows | EmitterTwoSided;
                break;
            }
            }
            prepared.Sources.push_back(emitter);
        }

        PrepareEmitterDistribution(scene, prepared);
        return prepared;
    }

    namespace
    {
        struct CancelledSpectralBuild
        {
        };

        class SpectralPaletteCollector
        {
        public:
            explicit SpectralPaletteCollector(const SpectralSceneData::Cancellation& cancellation)
                : m_Cancellation(cancellation)
            {
            }

            SpectralSceneData::Scene Data;

            void Poll() const
            {
                if (m_Cancellation && m_Cancellation())
                {
                    throw CancelledSpectralBuild{};
                }
            }

            uint32_t Intern(Float3 color, SpectralSceneData::Role role)
            {
                const float raw[3] = { color.X, color.Y, color.Z };
                for (uint32_t channel = 0; channel < 3; ++channel)
                {
                    if (!std::isfinite(raw[channel]) || raw[channel] < 0.0f
                        || (role == SpectralSceneData::Role::Reflectance && raw[channel] > 1.0f))
                    {
                        throw std::runtime_error("Spectral scene color is outside its physical input domain.");
                    }
                }
                const Float3 canonical{
                    CanonicalFloat(color.X),
                    CanonicalFloat(color.Y),
                    CanonicalFloat(color.Z)
                };
                const std::array<uint32_t, 4> key{
                    static_cast<uint32_t>(role),
                    CanonicalFloatBits(canonical.X),
                    CanonicalFloatBits(canonical.Y),
                    CanonicalFloatBits(canonical.Z)
                };
                const auto found = m_Palette.find(key);
                if (found != m_Palette.end())
                {
                    return found->second;
                }
                if (Data.Requests.size() >= SpectralSceneData::InvalidIndex)
                {
                    throw std::runtime_error("Spectral palette exceeds 32-bit indexing.");
                }
                const uint32_t slot = static_cast<uint32_t>(Data.Requests.size());
                Data.Requests.push_back({ canonical, role });
                m_Palette.emplace(key, slot);
                return slot;
            }

            void AddGeometry(const SceneGeometry& geometry)
            {
                if (geometry.Triangles.size() > SpectralSceneData::InvalidIndex - Data.Triangles.size())
                {
                    throw std::runtime_error("Spectral geometry exceeds 32-bit indexing.");
                }
                Data.Geometries.push_back({
                    static_cast<uint32_t>(Data.Triangles.size()),
                    static_cast<uint32_t>(geometry.Triangles.size())
                });
                for (std::size_t index = 0; index < geometry.Triangles.size(); ++index)
                {
                    Poll();
                    const Triangle& triangle = geometry.Triangles[index];
                    SpectralSceneData::Triangle record{};
                    record.Color[0] = Intern(triangle.Color0, SpectralSceneData::Role::Reflectance);
                    record.Color[1] = Intern(triangle.Color1, SpectralSceneData::Role::Reflectance);
                    record.Color[2] = Intern(triangle.Color2, SpectralSceneData::Role::Reflectance);
                    Data.Triangles.push_back(record);
                }
            }

            void AddTexture(const RayTexture& texture)
            {
                Poll();
                SpectralSceneData::Texture descriptor{};
                if (texture.IsValid())
                {
                    constexpr std::size_t PixelStride = 4;
                    constexpr std::size_t PollInterval = 1024;
                    const std::size_t texelCount = static_cast<std::size_t>(texture.Width) * texture.Height;
                    if (texelCount > SpectralSceneData::InvalidIndex - Data.Texels.size())
                    {
                        throw std::runtime_error("Spectral texture atlas exceeds 32-bit indexing.");
                    }
                    descriptor = { static_cast<uint32_t>(Data.Texels.size()), texture.Width, texture.Height, 0 };
                    for (std::size_t texel = 0; texel < texelCount; ++texel)
                    {
                        if (texel % PollInterval == 0)
                        {
                            Poll();
                        }
                        const std::size_t first = texel * PixelStride;
                        if (texture.PixelsRGBA32F)
                        {
                            const float* values = texture.PixelsRGBA32F->data() + first;
                            if (!std::isfinite(values[0]) || !std::isfinite(values[1]) || !std::isfinite(values[2]))
                            {
                                throw std::runtime_error("Spectral floating-point texture contains nonfinite texels.");
                            }
                            const Float3 linear{
                                std::clamp(values[0], 0.0f, 1.0f),
                                std::clamp(values[1], 0.0f, 1.0f),
                                std::clamp(values[2], 0.0f, 1.0f)
                            };
                            Data.Texels.push_back(Intern(linear, SpectralSceneData::Role::Reflectance));
                            continue;
                        }
                        const std::vector<uint8_t>& bytes = *texture.PixelsRGBA8;
                        const uint32_t rgbKey = static_cast<uint32_t>(bytes[first])
                            | (static_cast<uint32_t>(bytes[first + 1]) << 8)
                            | (static_cast<uint32_t>(bytes[first + 2]) << 16);
                        auto found = m_BytePalette.find(rgbKey);
                        if (found == m_BytePalette.end())
                        {
                            const Float3 linear{
                                DecodeSrgbByte(bytes[first]),
                                DecodeSrgbByte(bytes[first + 1]),
                                DecodeSrgbByte(bytes[first + 2])
                            };
                            found = m_BytePalette.emplace(rgbKey, Intern(linear, SpectralSceneData::Role::Reflectance)).first;
                        }
                        Data.Texels.push_back(found->second);
                    }
                }
                Data.Textures.push_back(descriptor);
            }

        private:
            static float DecodeSrgbByte(uint8_t byte)
            {
                constexpr float Threshold = 0.04045f;
                constexpr float LinearSlope = 12.92f;
                constexpr float Offset = 0.055f;
                constexpr float Scale = 1.055f;
                constexpr float Exponent = 2.4f;
                const float value = static_cast<float>(byte) / 255.0f;
                if (value <= Threshold)
                {
                    return value / LinearSlope;
                }
                return std::pow((value + Offset) / Scale, Exponent);
            }

            const SpectralSceneData::Cancellation& m_Cancellation;
            std::unordered_map<std::array<uint32_t, 4>, uint32_t, Array4Hash> m_Palette;
            std::unordered_map<uint32_t, uint32_t> m_BytePalette;
        };
    }

    RenderStatus BuildSpectralSceneInputs(
        const Scene& scene,
        const SpectralSceneData::Cancellation& cancel,
        SpectralSceneData::Scene& output,
        std::string& error)
    {
        namespace S = SpectralSceneData;
        try
        {
            SpectralPaletteCollector collector(cancel);
            collector.Poll();
            S::Scene& data = collector.Data;
            data.WhiteReflectance = collector.Intern({ 1.0f, 1.0f, 1.0f }, S::Role::Reflectance);
            data.Materials.reserve(scene.Materials.size());
            for (std::size_t index = 0; index < scene.Materials.size(); ++index)
            {
                collector.Poll();
                const Material& material = scene.Materials[index];
                data.Materials.push_back({
                    collector.Intern(material.Albedo, S::Role::Reflectance),
                    collector.Intern(material.AmbientColor, S::Role::Reflectance),
                    collector.Intern(material.SpecularColor, S::Role::Reflectance),
                    collector.Intern(material.Emission, S::Role::Illuminant),
                    collector.Intern(material.ConductorIndex, S::Role::Nonnegative),
                    collector.Intern(material.ConductorExtinction, S::Role::Nonnegative),
                    collector.Intern(material.InteriorAbsorption, S::Role::Nonnegative)
                });
            }
            collector.AddGeometry(scene);
            for (std::size_t index = 0; index < scene.Geometries.size(); ++index)
            {
                const std::shared_ptr<const SceneGeometry>& geometry = scene.Geometries[index];
                if (!geometry)
                {
                    throw std::runtime_error("Spectral scene contains null shared geometry.");
                }
                collector.AddGeometry(*geometry);
            }
            for (std::size_t index = 0; index < scene.Textures.size(); ++index)
            {
                collector.AddTexture(scene.Textures[index]);
            }

            const RayTexture& environment = scene.Environment.Image;
            if (environment.IsValid())
            {
                const std::size_t count = static_cast<std::size_t>(environment.Width) * environment.Height;
                if (count > S::InvalidIndex - data.Texels.size())
                {
                    throw std::overflow_error("Spectral environment indices exceed 32-bit range.");
                }
                data.Textures.push_back({ static_cast<uint32_t>(data.Texels.size()), environment.Width, environment.Height, 1 });
                for (uint32_t y = 0; y < environment.Height; ++y)
                {
                    for (uint32_t x = 0; x < environment.Width; ++x)
                    {
                        if ((x & 1023u) == 0u)
                        {
                            collector.Poll();
                        }
                        const Float3 rgb = EnvironmentImageTexel(environment, x, y);
                        data.Texels.push_back(collector.Intern(rgb, S::Role::Illuminant));
                    }
                }
            }
            else
            {
                data.Textures.push_back({});
            }

            for (std::size_t index = 0; index < scene.Materials.size(); ++index)
            {
                collector.Poll();
                const Material& material = scene.Materials[index];
                S::Texture descriptor{};
                if (material.EmissionTextureIndex < scene.Textures.size()
                    && scene.Textures[material.EmissionTextureIndex].IsValid())
                {
                    const RayTexture& image = scene.Textures[material.EmissionTextureIndex];
                    const std::size_t count = static_cast<std::size_t>(image.Width) * image.Height;
                    if (count > S::InvalidIndex - data.Texels.size())
                    {
                        throw std::overflow_error("Spectral emission texture indices exceed 32-bit range.");
                    }
                    descriptor = {
                        static_cast<uint32_t>(data.Texels.size()),
                        image.Width,
                        image.Height,
                        static_cast<uint32_t>(S::Role::Illuminant)
                    };
                    for (uint32_t y = 0; y < image.Height; ++y)
                    {
                        for (uint32_t x = 0; x < image.Width; ++x)
                        {
                            if ((x & 1023u) == 0u)
                            {
                                collector.Poll();
                            }
                            const Float3 texel = EnvironmentImageTexel(image, x, y);
                            const Float3 rgb{
                                material.Emission.X * texel.X,
                                material.Emission.Y * texel.Y,
                                material.Emission.Z * texel.Z
                            };
                            data.Texels.push_back(collector.Intern(rgb, S::Role::Illuminant));
                        }
                    }
                }
                data.Textures.push_back(descriptor);
            }

            for (std::size_t index = 0; index < scene.DirectionalLights.size(); ++index)
            {
                collector.Poll();
                data.DirectionalLights.push_back(collector.Intern(scene.DirectionalLights[index].Color, S::Role::Illuminant));
            }
            for (std::size_t index = 0; index < scene.PointLights.size(); ++index)
            {
                collector.Poll();
                data.PointLights.push_back(collector.Intern(scene.PointLights[index].Color, S::Role::Illuminant));
            }
            for (std::size_t index = 0; index < scene.RectAreaLights.size(); ++index)
            {
                collector.Poll();
                data.RectAreaLights.push_back(collector.Intern(scene.RectAreaLights[index].Color, S::Role::Illuminant));
            }

            data.BackgroundTop = collector.Intern(scene.BackgroundTop, S::Role::Illuminant);
            data.BackgroundBottom = collector.Intern(scene.BackgroundBottom, S::Role::Illuminant);
            collector.Poll();
            output = std::move(data);
            error.clear();
            return RenderStatus::Completed;
        }
        catch (const CancelledSpectralBuild&)
        {
            error = "Spectral scene preparation was cancelled.";
            return RenderStatus::Cancelled;
        }
        catch (const std::exception& failure)
        {
            error = failure.what();
            return RenderStatus::Failed;
        }
    }

    RenderStatus BuildSpectralGpuInputs(
        const Scene& scene,
        const MediumOptions& medium,
        const SpectralSceneData::Cancellation& cancel,
        SpectralSceneData::GpuScene& output,
        std::string& error)
    {
        namespace S = SpectralSceneData;
        if (!ValidateMediumOptions(Algorithm::PathTracing, medium, error))
        {
            return RenderStatus::Failed;
        }
        S::Scene collected;
        const RenderStatus status = BuildSpectralSceneInputs(scene, cancel, collected, error);
        if (status != RenderStatus::Completed)
        {
            return status;
        }
        try
        {
            constexpr uint64_t MaterialWords = sizeof(S::Material) / sizeof(uint32_t);
            constexpr uint64_t TextureWords = sizeof(S::Texture) / sizeof(uint32_t);
            constexpr uint64_t TriangleWords = sizeof(S::Triangle) / sizeof(uint32_t);
            constexpr uint32_t MediumSources = 2;
            constexpr std::size_t PollInterval = 1024;

            const uint64_t totalWords = S::HeaderWords
                + static_cast<uint64_t>(collected.Materials.size()) * MaterialWords
                + static_cast<uint64_t>(collected.Textures.size()) * TextureWords
                + static_cast<uint64_t>(collected.Triangles.size()) * TriangleWords
                + collected.Texels.size()
                + collected.DirectionalLights.size()
                + collected.PointLights.size()
                + collected.RectAreaLights.size();
            if (totalWords > S::InvalidIndex || collected.Requests.size() > S::InvalidIndex - MediumSources)
            {
                throw std::overflow_error("Spectral bindings exceed 32-bit indexing.");
            }

            S::GpuScene candidate;
            candidate.SceneSourceCount = static_cast<uint32_t>(collected.Requests.size());
            candidate.Sources = std::move(collected.Requests);

            const Float3 absorption = medium.Enabled
                ? Float3{ CanonicalFloat(medium.Absorption.X), CanonicalFloat(medium.Absorption.Y), CanonicalFloat(medium.Absorption.Z) }
                : Float3{};
            const Float3 scattering = medium.Enabled
                ? Float3{ CanonicalFloat(medium.Scattering.X), CanonicalFloat(medium.Scattering.Y), CanonicalFloat(medium.Scattering.Z) }
                : Float3{};
            candidate.Sources.push_back({ absorption, S::Role::Nonnegative });
            candidate.Sources.push_back({ scattering, S::Role::Nonnegative });

            std::vector<uint32_t>& refs = candidate.References;
            refs.assign(S::HeaderWords, 0u);
            refs[S::BackgroundTop] = collected.BackgroundTop;
            refs[S::BackgroundBottom] = collected.BackgroundBottom;
            refs[S::Absorption] = candidate.SceneSourceCount;
            refs[S::Scattering] = candidate.SceneSourceCount + 1;

            refs[S::MaterialTable] = static_cast<uint32_t>(refs.size());
            for (std::size_t index = 0; index < collected.Materials.size(); ++index)
            {
                const S::Material& m = collected.Materials[index];
                refs.insert(refs.end(), {
                    m.Albedo, m.Ambient, m.Specular, m.Emission,
                    m.ConductorIndex, m.ConductorExtinction, m.InteriorAbsorption
                });
            }

            refs[S::LightTable] = static_cast<uint32_t>(refs.size());
            refs.insert(refs.end(), collected.DirectionalLights.begin(), collected.DirectionalLights.end());
            refs.insert(refs.end(), collected.PointLights.begin(), collected.PointLights.end());
            refs.insert(refs.end(), collected.RectAreaLights.begin(), collected.RectAreaLights.end());

            refs[S::TextureTable] = static_cast<uint32_t>(refs.size());
            for (std::size_t index = 0; index < collected.Textures.size(); ++index)
            {
                const S::Texture& texture = collected.Textures[index];
                refs.insert(refs.end(), { texture.FirstTexel, texture.Width, texture.Height, texture.Reserved });
            }

            refs[S::TexelTable] = static_cast<uint32_t>(refs.size());
            refs.insert(refs.end(), collected.Texels.begin(), collected.Texels.end());

            for (std::size_t index = 0; index < collected.Triangles.size(); ++index)
            {
                if (index % PollInterval == 0 && cancel && cancel())
                {
                    error = "Spectral binding preparation was cancelled.";
                    return RenderStatus::Cancelled;
                }
                const S::Triangle& triangle = collected.Triangles[index];
                const Float3 a = candidate.Sources[triangle.Color[0]].Color;
                const Float3 b = candidate.Sources[triangle.Color[1]].Color;
                const Float3 c = candidate.Sources[triangle.Color[2]].Color;
                const std::array<float, 9> key{ a.X, a.Y, a.Z, b.X, b.Y, b.Z, c.X, c.Y, c.Z };
                if (candidate.TriangleReferences.emplace(key, static_cast<uint32_t>(refs.size())).second)
                {
                    refs.push_back(triangle.Color[0]);
                    refs.push_back(triangle.Color[1]);
                    refs.push_back(triangle.Color[2]);
                }
            }

            if (cancel && cancel())
            {
                error = "Spectral binding publication was cancelled.";
                return RenderStatus::Cancelled;
            }
            output = std::move(candidate);
            error.clear();
            return RenderStatus::Completed;
        }
        catch (const std::exception& failure)
        {
            error = failure.what();
            return RenderStatus::Failed;
        }
    }

} // namespace Arvo::RayTracing::HostBuilders
