#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <array>
#include <cmath>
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
        constexpr uint32_t InstanceLeafSize = 4;
        constexpr uint32_t MaxInstanceTreeDepth = 48;
        constexpr std::size_t PollPeriod = 1024;
        constexpr double PiDouble = 3.1415926535897932384626433832795;
        constexpr double GoldenRatioConjugate = 0.61803398874989484820;

        using Double3 = std::array<double, AxisCount>;

        uint64_t ObjectPrimitiveCount(const SceneGeometry& geometry)
        {
            return static_cast<uint64_t>(geometry.Triangles.size()) + geometry.Spheres.size();
        }

        bool FiniteFloat3(Float3 v)
        {
            return std::isfinite(v.X) && std::isfinite(v.Y) && std::isfinite(v.Z);
        }

        bool ValidateGeometryContents(const SceneGeometry& geometry, std::string& error)
        {
            for (std::size_t index = 0; index < geometry.Triangles.size(); ++index)
            {
                const Triangle& t = geometry.Triangles[index];
                if (!FiniteFloat3(t.Position0) || !FiniteFloat3(t.Position1) || !FiniteFloat3(t.Position2)
                    || !FiniteFloat3(t.Normal0) || !FiniteFloat3(t.Normal1) || !FiniteFloat3(t.Normal2)
                    || !FiniteFloat3(t.Color0) || !FiniteFloat3(t.Color1) || !FiniteFloat3(t.Color2)
                    || !std::isfinite(t.TexCoord0.X) || !std::isfinite(t.TexCoord0.Y)
                    || !std::isfinite(t.TexCoord1.X) || !std::isfinite(t.TexCoord1.Y)
                    || !std::isfinite(t.TexCoord2.X) || !std::isfinite(t.TexCoord2.Y))
                {
                    error = "Instance geometry contains nonfinite triangle attributes.";
                    return false;
                }
            }
            for (std::size_t index = 0; index < geometry.Spheres.size(); ++index)
            {
                const Sphere& s = geometry.Spheres[index];
                if (!FiniteFloat3(s.Center) || !std::isfinite(s.Radius) || !(s.Radius > 0.0f))
                {
                    error = "Instance geometry contains an invalid sphere.";
                    return false;
                }
            }
            return true;
        }

        float SampleOpacityHost(const Scene& scene, const Material& material, Float2 uv)
        {
            const float baseOpacity = std::clamp(material.Opacity, 0.0f, 1.0f);
            if (!(baseOpacity > 0.0f))
            {
                return 0.0f;
            }
            if (material.OpacityTextureIndex >= scene.Textures.size())
            {
                return baseOpacity;
            }
            const RayTexture& texture = scene.Textures[material.OpacityTextureIndex];
            if (!texture.IsValid() || !std::isfinite(uv.X) || !std::isfinite(uv.Y))
            {
                return baseOpacity;
            }
            float u = uv.X - std::floor(uv.X);
            float v = 1.0f - (uv.Y - std::floor(uv.Y));
            if (u < 0.0f)
            {
                u += 1.0f;
            }
            if (v < 0.0f)
            {
                v += 1.0f;
            }
            const float fx = u * static_cast<float>(texture.Width) - 0.5f;
            const float fy = v * static_cast<float>(texture.Height) - 0.5f;
            const int x0 = static_cast<int>(std::floor(fx));
            const int y0 = static_cast<int>(std::floor(fy));
            const float tx = fx - static_cast<float>(x0);
            const float ty = fy - static_cast<float>(y0);

            struct AlphaTap
            {
                const RayTexture& Image;

                float At(int x, int y) const
                {
                    const int w = static_cast<int>(Image.Width);
                    const int h = static_cast<int>(Image.Height);
                    int wx = x % w;
                    int wy = y % h;
                    if (wx < 0)
                    {
                        wx += w;
                    }
                    if (wy < 0)
                    {
                        wy += h;
                    }
                    const std::size_t pixel = (static_cast<std::size_t>(wy) * Image.Width + static_cast<std::size_t>(wx)) * 4u;
                    if (Image.PixelsRGBA32F)
                    {
                        return std::clamp((*Image.PixelsRGBA32F)[pixel + 3u], 0.0f, 1.0f);
                    }
                    return static_cast<float>((*Image.PixelsRGBA8)[pixel + 3u]) / 255.0f;
                }
            };
            const AlphaTap tap{ texture };
            const float top = tap.At(x0, y0) * (1.0f - tx) + tap.At(x0 + 1, y0) * tx;
            const float bottom = tap.At(x0, y0 + 1) * (1.0f - tx) + tap.At(x0 + 1, y0 + 1) * tx;
            return baseOpacity * std::clamp(top * (1.0f - ty) + bottom * ty, 0.0f, 1.0f);
        }
    }

    bool ValidateInstancing(
        const Scene& scene,
        const InstancingLimits& limits,
        std::string& error)
    {
        uint64_t totalPrimitives = ObjectPrimitiveCount(scene);
        if (scene.Instances.size() > limits.MaxInstances
            || scene.Geometries.size() > limits.MaxGeometries
            || totalPrimitives > limits.MaxLocalPrimitives
            || scene.Triangles.size() > limits.MaxLocalTriangles)
        {
            error = "Scene geometry exceeds instance or 32-bit primitive indexing limits.";
            return false;
        }
        if (limits.ValidateGeometryAttributes && !ValidateGeometryContents(scene, error))
        {
            return false;
        }

        uint64_t hardwareSubInstances = (scene.Triangles.empty() ? 0u : 1u) + (scene.Spheres.empty() ? 0u : 1u);

        for (std::size_t index = 0; index < scene.Geometries.size(); ++index)
        {
            const std::shared_ptr<const SceneGeometry>& geometry = scene.Geometries[index];
            if (!geometry
                || ObjectPrimitiveCount(*geometry) > limits.MaxLocalPrimitives
                || geometry->Triangles.size() > limits.MaxLocalTriangles)
            {
                error = "An instance geometry is null or exceeds primitive indexing limits.";
                return false;
            }
            if (limits.ValidateGeometryAttributes && !ValidateGeometryContents(*geometry, error))
            {
                return false;
            }
        }

        for (std::size_t index = 0; index < scene.Instances.size(); ++index)
        {
            const GeometryInstance& instance = scene.Instances[index];
            if (!ValidateRigidMotion(instance.Motion, error))
            {
                return false;
            }
            if (instance.GeometryIndex >= scene.Geometries.size() || !scene.Geometries[instance.GeometryIndex])
            {
                error = "An instance references an invalid geometry index.";
                return false;
            }
            const SceneGeometry& geometry = *scene.Geometries[instance.GeometryIndex];
            const uint64_t localCount = ObjectPrimitiveCount(geometry);
            if (localCount > InvalidRayPrimitiveIndex - totalPrimitives)
            {
                error = "Instance primitive IDs exceed 32-bit indexing.";
                return false;
            }
            totalPrimitives += localCount;
            hardwareSubInstances += (geometry.Triangles.empty() ? 0u : 1u) + (geometry.Spheres.empty() ? 0u : 1u);
            if (hardwareSubInstances > limits.MaxHardwareSubInstances)
            {
                error = "Scene exceeds hardware TLAS instance capacity.";
                return false;
            }

            std::array<double, 12> inverse{};
            if (!InvertAffineTransform(instance.ObjectToWorld, inverse))
            {
                error = "Instance transforms must be finite, invertible and have a representable inverse.";
                return false;
            }
        }
        return true;
    }

    bool BuildInstancing(
        const Scene& scene,
        const InstancingLimits& limits,
        const std::function<bool()>& cancelled,
        InstancingHierarchy& output,
        std::string& error,
        bool* outCancelled)
    {
        output = {};
        if (outCancelled != nullptr)
        {
            *outCancelled = false;
        }
        if (!ValidateInstancing(scene, limits, error))
        {
            return false;
        }
        if (cancelled && cancelled())
        {
            if (outCancelled != nullptr)
            {
                *outCancelled = true;
            }
            error = "Instance hierarchy construction was cancelled.";
            return false;
        }

        std::unordered_map<const SceneGeometry*, uint32_t> objectMap;
        std::vector<Double3> recordCenters;

        struct PlacementAdder
        {
            const std::function<bool()>& Cancelled;
            InstancingHierarchy& Output;
            std::unordered_map<const SceneGeometry*, uint32_t>& ObjectMap;
            std::vector<Double3>& Centers;
            std::string& Error;
            bool* CancelledFlag;

            bool Add(
                const SceneGeometry& geometry,
                const GeometryInstance& placement,
                uint32_t firstPrimitive,
                uint32_t placementId) const
            {
                if (Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "Instance hierarchy construction was cancelled.";
                    return false;
                }
                if (ObjectPrimitiveCount(geometry) == 0)
                {
                    return true;
                }

                std::unordered_map<const SceneGeometry*, uint32_t>::iterator found = ObjectMap.find(&geometry);
                if (found == ObjectMap.end())
                {
                    InstancingObjectInfo info{};
                    info.Geometry = &geometry;
                    info.TriangleCount = static_cast<uint32_t>(geometry.Triangles.size());
                    info.SphereCount = static_cast<uint32_t>(geometry.Spheres.size());
                    info.RestMinimum.fill(std::numeric_limits<double>::infinity());
                    info.RestMaximum.fill(-std::numeric_limits<double>::infinity());

                    std::size_t visited = 0;
                    for (std::size_t index = 0; index < geometry.Triangles.size(); ++index)
                    {
                        if ((visited++ % PollPeriod) == 0 && Cancelled && Cancelled())
                        {
                            if (CancelledFlag != nullptr)
                            {
                                *CancelledFlag = true;
                            }
                            Error = "Instance hierarchy construction was cancelled.";
                            return false;
                        }
                        const Triangle& t = geometry.Triangles[index];
                        const Float3 corners[3] = { t.Position0, t.Position1, t.Position2 };
                        for (uint32_t c = 0; c < 3; ++c)
                        {
                            if (!FiniteFloat3(corners[c]))
                            {
                                Error = "Instance triangle vertex is nonfinite.";
                                return false;
                            }
                            const double coords[3] = { corners[c].X, corners[c].Y, corners[c].Z };
                            for (uint32_t axis = 0; axis < AxisCount; ++axis)
                            {
                                info.RestMinimum[axis] = std::min(info.RestMinimum[axis], coords[axis]);
                                info.RestMaximum[axis] = std::max(info.RestMaximum[axis], coords[axis]);
                            }
                        }
                    }

                    for (std::size_t index = 0; index < geometry.Spheres.size(); ++index)
                    {
                        if ((visited++ % PollPeriod) == 0 && Cancelled && Cancelled())
                        {
                            if (CancelledFlag != nullptr)
                            {
                                *CancelledFlag = true;
                            }
                            Error = "Instance hierarchy construction was cancelled.";
                            return false;
                        }
                        const Sphere& s = geometry.Spheres[index];
                        if (!FiniteFloat3(s.Center) || !std::isfinite(s.Radius) || !(s.Radius > 0.0f))
                        {
                            Error = "Instance sphere primitive is invalid.";
                            return false;
                        }
                        const double coords[3] = { s.Center.X, s.Center.Y, s.Center.Z };
                        const double r = static_cast<double>(s.Radius);
                        for (uint32_t axis = 0; axis < AxisCount; ++axis)
                        {
                            info.RestMinimum[axis] = std::min(info.RestMinimum[axis], coords[axis] - r);
                            info.RestMaximum[axis] = std::max(info.RestMaximum[axis], coords[axis] + r);
                        }
                    }

                    const uint32_t objIdx = static_cast<uint32_t>(Output.Objects.size());
                    Output.Objects.push_back(info);
                    found = ObjectMap.emplace(&geometry, objIdx).first;
                }

                InstancingRecord record{};
                record.ObjectIndex = found->second;
                record.FirstPrimitive = firstPrimitive;
                record.Placement = placementId;
                record.Transform = placement.ObjectToWorld;
                record.Motion = placement.Motion;
                if (!InvertAffineTransform(placement.ObjectToWorld, record.Inverse))
                {
                    Error = "Instance transform is not invertible.";
                    return false;
                }

                constexpr double HardwareTransformBound = 1.0e6;
                if (record.Motion.Enabled != 0)
                {
                    Output.BoundedTransforms = false;
                }
                for (std::size_t entry = 0; entry < 12; ++entry)
                {
                    if (std::abs(static_cast<double>(record.Transform[entry])) > HardwareTransformBound
                        || std::abs(record.Inverse[entry]) > HardwareTransformBound)
                    {
                        Output.BoundedTransforms = false;
                    }
                }

                const InstancingObjectInfo& objectInfo = Output.Objects[record.ObjectIndex];
                Double3 sweptLow{};
                Double3 sweptHigh{};
                if (!ComputeSweptRigidBounds(
                    placement.Motion,
                    objectInfo.RestMinimum,
                    objectInfo.RestMaximum,
                    sweptLow,
                    sweptHigh))
                {
                    Error = "Instance motion has invalid swept bounds.";
                    return false;
                }

                Double3 center{};
                for (uint32_t row = 0; row < AxisCount; ++row)
                {
                    double low = static_cast<double>(placement.ObjectToWorld[row * MatrixStride + AxisCount]);
                    double high = low;
                    for (uint32_t col = 0; col < AxisCount; ++col)
                    {
                        const double coeff = static_cast<double>(placement.ObjectToWorld[row * MatrixStride + col]);
                        const double a = coeff * sweptLow[col];
                        const double b = coeff * sweptHigh[col];
                        low += std::min(a, b);
                        high += std::max(a, b);
                    }
                    if (!std::isfinite(low) || !std::isfinite(high)
                        || std::max(std::abs(low), std::abs(high)) > static_cast<double>(std::numeric_limits<float>::max()))
                    {
                        Error = "Instance world bounds exceed finite float coordinates.";
                        return false;
                    }
                    constexpr double BoundRoundingUlps = 8.0;
                    const double padding = BoundRoundingUlps
                        * static_cast<double>(std::numeric_limits<float>::epsilon())
                        * std::max({ 1.0, std::abs(low), std::abs(high) });
                    record.WorldMinimumDouble[row] = low - padding;
                    record.WorldMaximumDouble[row] = high + padding;
                    record.Minimum[row] = std::nextafter(
                        static_cast<float>(record.WorldMinimumDouble[row]),
                        std::numeric_limits<float>::lowest());
                    record.Maximum[row] = std::nextafter(
                        static_cast<float>(record.WorldMaximumDouble[row]),
                        std::numeric_limits<float>::max());
                    if (!std::isfinite(record.Minimum[row]) || !std::isfinite(record.Maximum[row]))
                    {
                        Error = "Instance padded world bounds overflow float32.";
                        return false;
                    }
                    center[row] = (low + high) * 0.5;
                }

                Output.Records.push_back(record);
                Centers.push_back(center);
                return true;
            }
        };

        const PlacementAdder adder{ cancelled, output, objectMap, recordCenters, error, outCancelled };
        if (!adder.Add(scene, GeometryInstance{}, 0, 0))
        {
            output = {};
            return false;
        }

        uint64_t nextFirstPrimitive = ObjectPrimitiveCount(scene);
        for (std::size_t index = 0; index < scene.Instances.size(); ++index)
        {
            const GeometryInstance& instance = scene.Instances[index];
            const SceneGeometry& geometry = *scene.Geometries[instance.GeometryIndex];
            if (!adder.Add(
                geometry,
                instance,
                static_cast<uint32_t>(nextFirstPrimitive),
                static_cast<uint32_t>(index + 1)))
            {
                output = {};
                return false;
            }
            nextFirstPrimitive += ObjectPrimitiveCount(geometry);
        }

        if (output.Records.empty())
        {
            return true;
        }

        std::vector<uint32_t> order(output.Records.size());
        std::iota(order.begin(), order.end(), 0u);
        std::vector<InstancingRecord> orderedRecords;
        orderedRecords.reserve(output.Records.size());
        output.Nodes.reserve(output.Records.size() * 2);

        struct TlasBuilder
        {
            const std::vector<InstancingRecord>& SourceRecords;
            const std::vector<Double3>& Centers;
            const std::function<bool()>& Cancelled;
            std::vector<uint32_t>& Order;
            std::vector<InstancingRecord>& OrderedRecords;
            std::vector<InstancingNode>& Nodes;
            std::string& Error;
            bool* CancelledFlag;

            bool Build(uint32_t begin, uint32_t end, uint32_t depth)
            {
                if (Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "Instance TLAS construction was cancelled.";
                    return false;
                }

                const uint32_t nodeIndex = static_cast<uint32_t>(Nodes.size());
                Nodes.emplace_back();
                InstancingNode boundsNode{};
                boundsNode.MinimumDouble.fill(std::numeric_limits<double>::infinity());
                boundsNode.MaximumDouble.fill(-std::numeric_limits<double>::infinity());
                boundsNode.Minimum.fill(std::numeric_limits<float>::max());
                boundsNode.Maximum.fill(std::numeric_limits<float>::lowest());

                Double3 cMin{
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()
                };
                Double3 cMax{
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()
                };

                for (uint32_t offset = begin; offset < end; ++offset)
                {
                    const uint32_t idx = Order[offset];
                    const InstancingRecord& rec = SourceRecords[idx];
                    for (uint32_t axis = 0; axis < AxisCount; ++axis)
                    {
                        boundsNode.MinimumDouble[axis] = std::min(boundsNode.MinimumDouble[axis], rec.WorldMinimumDouble[axis]);
                        boundsNode.MaximumDouble[axis] = std::max(boundsNode.MaximumDouble[axis], rec.WorldMaximumDouble[axis]);
                        boundsNode.Minimum[axis] = std::min(boundsNode.Minimum[axis], rec.Minimum[axis]);
                        boundsNode.Maximum[axis] = std::max(boundsNode.Maximum[axis], rec.Maximum[axis]);
                        cMin[axis] = std::min(cMin[axis], Centers[idx][axis]);
                        cMax[axis] = std::max(cMax[axis], Centers[idx][axis]);
                    }
                }
                Nodes[nodeIndex] = boundsNode;

                const uint32_t count = end - begin;
                if (count <= InstanceLeafSize || depth >= MaxInstanceTreeDepth)
                {
                    Nodes[nodeIndex].FirstOrEscape = static_cast<uint32_t>(OrderedRecords.size());
                    Nodes[nodeIndex].Count = count;
                    for (uint32_t offset = begin; offset < end; ++offset)
                    {
                        OrderedRecords.push_back(SourceRecords[Order[offset]]);
                    }
                    return true;
                }

                uint32_t splitAxis = 0;
                for (uint32_t axis = 1; axis < AxisCount; ++axis)
                {
                    if (cMax[axis] - cMin[axis] > cMax[splitAxis] - cMin[splitAxis])
                    {
                        splitAxis = axis;
                    }
                }
                const uint32_t middle = begin + count / 2;
                std::nth_element(
                    Order.begin() + begin,
                    Order.begin() + middle,
                    Order.begin() + end,
                    [&](uint32_t a, uint32_t b)
                    {
                        const double ca = Centers[a][splitAxis];
                        const double cb = Centers[b][splitAxis];
                        return ca == cb ? a < b : ca < cb;
                    });

                if (!Build(begin, middle, depth + 1) || !Build(middle, end, depth + 1))
                {
                    return false;
                }
                Nodes[nodeIndex].FirstOrEscape = static_cast<uint32_t>(Nodes.size());
                Nodes[nodeIndex].Count = 0;
                return true;
            }
        };

        TlasBuilder tlasBuilder{
            output.Records,
            recordCenters,
            cancelled,
            order,
            orderedRecords,
            output.Nodes,
            error,
            outCancelled
        };
        if (!tlasBuilder.Build(0, static_cast<uint32_t>(order.size()), 0))
        {
            output = {};
            return false;
        }
        output.Records = std::move(orderedRecords);
        return true;
    }

    bool BuildPointGiGeometry(
        const Scene& scene,
        const PointGiOptions& options,
        const InstancingLimits& limits,
        const std::function<bool()>& cancelled,
        PointGiGeometryOutput& output,
        std::string& error)
    {
        output = {};
        if (!ValidatePointGiOptions(options, error) || !ValidateInstancing(scene, limits, error))
        {
            return false;
        }

        struct AffineFrame
        {
            std::array<Double3, 3> Columns{ { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } } };
            std::array<Double3, 3> Cofactors{ { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } } };
            Double3 Offset{ 0.0, 0.0, 0.0 };
            double Sign = 1.0;

            explicit AffineFrame(const GeometryInstance* instance)
            {
                if (instance == nullptr)
                {
                    return;
                }
                std::array<double, 12> m{};
                if (instance->Motion.Enabled != 0)
                {
                    const MotionData::Pose midpointPose = InterpolateRigidMotion(instance->Motion.Transform, 0.5f);
                    if (!TryComposeAffineWithRigidPose(instance->ObjectToWorld, midpointPose, m))
                    {
                        throw std::runtime_error("Point GI moving instance transform is invalid.");
                    }
                }
                else
                {
                    for (std::size_t idx = 0; idx < 12; ++idx)
                    {
                        m[idx] = static_cast<double>(instance->ObjectToWorld[idx]);
                    }
                }
                for (uint32_t col = 0; col < 3; ++col)
                {
                    Columns[col] = { m[col], m[col + 4], m[col + 8] };
                }
                Offset = { m[3], m[7], m[11] };
                Cofactors[0] = {
                    Columns[1][1] * Columns[2][2] - Columns[1][2] * Columns[2][1],
                    Columns[1][2] * Columns[2][0] - Columns[1][0] * Columns[2][2],
                    Columns[1][0] * Columns[2][1] - Columns[1][1] * Columns[2][0]
                };
                Cofactors[1] = {
                    Columns[2][1] * Columns[0][2] - Columns[2][2] * Columns[0][1],
                    Columns[2][2] * Columns[0][0] - Columns[2][0] * Columns[0][2],
                    Columns[2][0] * Columns[0][1] - Columns[2][1] * Columns[0][0]
                };
                Cofactors[2] = {
                    Columns[0][1] * Columns[1][2] - Columns[0][2] * Columns[1][1],
                    Columns[0][2] * Columns[1][0] - Columns[0][0] * Columns[1][2],
                    Columns[0][0] * Columns[1][1] - Columns[0][1] * Columns[1][0]
                };
                const double det = Columns[0][0] * Cofactors[0][0]
                    + Columns[0][1] * Cofactors[0][1]
                    + Columns[0][2] * Cofactors[0][2];
                if (!std::isfinite(det) || det == 0.0)
                {
                    throw std::runtime_error("Point GI instance transform is singular.");
                }
                Sign = det < 0.0 ? -1.0 : 1.0;
            }

            Double3 TransformVector(const Double3& v) const
            {
                return {
                    Columns[0][0] * v[0] + Columns[1][0] * v[1] + Columns[2][0] * v[2],
                    Columns[0][1] * v[0] + Columns[1][1] * v[1] + Columns[2][1] * v[2],
                    Columns[0][2] * v[0] + Columns[1][2] * v[1] + Columns[2][2] * v[2]
                };
            }

            Double3 TransformPoint(const Double3& p) const
            {
                const Double3 v = TransformVector(p);
                return { Offset[0] + v[0], Offset[1] + v[1], Offset[2] + v[2] };
            }

            Double3 TransformAreaVector(const Double3& n) const
            {
                return {
                    Cofactors[0][0] * n[0] + Cofactors[1][0] * n[1] + Cofactors[2][0] * n[2],
                    Cofactors[0][1] * n[0] + Cofactors[1][1] * n[1] + Cofactors[2][1] * n[2],
                    Cofactors[0][2] * n[0] + Cofactors[1][2] * n[1] + Cofactors[2][2] * n[2]
                };
            }

            Float3 OrientedUnitNormal(const Double3& n, const Float3* fallback) const
            {
                const Double3 transformed = TransformAreaVector(n);
                const double length = std::hypot(transformed[0], transformed[1], transformed[2]);
                if (!(length > 0.0) || !std::isfinite(length))
                {
                    if (fallback != nullptr)
                    {
                        return *fallback;
                    }
                    throw std::runtime_error("Point GI encountered a zero-length normal.");
                }
                const double inv = Sign / length;
                const Double3 unit{ transformed[0] * inv, transformed[1] * inv, transformed[2] * inv };
                for (uint32_t axis = 0; axis < AxisCount; ++axis)
                {
                    if (!std::isfinite(unit[axis]) || std::abs(unit[axis]) > static_cast<double>(std::numeric_limits<float>::max()))
                    {
                        throw std::runtime_error("Point GI normal is not representable in float32.");
                    }
                }
                return { static_cast<float>(unit[0]), static_cast<float>(unit[1]), static_cast<float>(unit[2]) };
            }
        };

        struct CancelledPointGi
        {
        };

        try
        {
            uint64_t workCounter = 0;
            struct Poller
            {
                uint64_t& Work;
                const std::function<bool()>& Cancel;

                void Check() const
                {
                    if ((Work++ % PollPeriod) == 0 && Cancel && Cancel())
                    {
                        throw CancelledPointGi{};
                    }
                }
            };
            const Poller poller{ workCounter, cancelled };

            struct SurfelEmitter
            {
                const Scene& SceneRef;
                const PointGiOptions& Opts;
                const Poller& PollRef;
                std::vector<PointGiSurfel>& Dest;

                static Float3 CheckedStore(const Double3& v)
                {
                    for (uint32_t axis = 0; axis < AxisCount; ++axis)
                    {
                        if (!std::isfinite(v[axis]) || std::abs(v[axis]) > static_cast<double>(std::numeric_limits<float>::max()))
                        {
                            throw std::runtime_error("Point GI attribute exceeds finite float32 range.");
                        }
                    }
                    return { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) };
                }

                void Emit(PointGiSurfel surfel) const
                {
                    PollRef.Check();
                    if (Dest.size() >= Opts.MaximumSurfels)
                    {
                        throw std::runtime_error("Point GI surface budget exceeded; increase patch area or maximum surfels.");
                    }
                    if (!(surfel.Area > 0.0) || !std::isfinite(surfel.Area) || surfel.Material >= SceneRef.Materials.size())
                    {
                        throw std::runtime_error("Point GI surface area or material index is invalid.");
                    }
                    const float opacity = SampleOpacityHost(SceneRef, SceneRef.Materials[surfel.Material], surfel.TexCoord);
                    surfel.Area *= static_cast<double>(opacity);
                    if (!(surfel.Area > 0.0))
                    {
                        return;
                    }
                    surfel.RadiusSquared = surfel.Area / PiDouble;
                    surfel.Radius = std::sqrt(surfel.RadiusSquared);
                    if (!(surfel.Radius > 0.0) || !(surfel.RadiusSquared > 0.0)
                        || !std::isfinite(surfel.Radius) || !std::isfinite(surfel.RadiusSquared))
                    {
                        throw std::runtime_error("Point GI disk radius underflowed or overflowed.");
                    }
                    Dest.push_back(surfel);
                }

                void AddObject(const SceneGeometry& geometry, const AffineFrame& frame, uint32_t primitiveBase) const
                {
                    constexpr uint32_t SplitLimit = 64;
                    constexpr uint32_t MinSphereSamples = 32;

                    struct BaryCell
                    {
                        std::array<Double3, 3> Bary{ { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } } };
                        uint32_t Depth = 0;
                    };

                    for (std::size_t triIdx = 0; triIdx < geometry.Triangles.size(); ++triIdx)
                    {
                        PollRef.Check();
                        const Triangle& tri = geometry.Triangles[triIdx];
                        const Double3 p0{ tri.Position0.X, tri.Position0.Y, tri.Position0.Z };
                        const Double3 e1{
                            static_cast<double>(tri.Position1.X) - p0[0],
                            static_cast<double>(tri.Position1.Y) - p0[1],
                            static_cast<double>(tri.Position1.Z) - p0[2]
                        };
                        const Double3 e2{
                            static_cast<double>(tri.Position2.X) - p0[0],
                            static_cast<double>(tri.Position2.Y) - p0[1],
                            static_cast<double>(tri.Position2.Z) - p0[2]
                        };
                        const Double3 we1 = frame.TransformVector(e1);
                        const Double3 we2 = frame.TransformVector(e2);
                        const Double3 wcross{
                            we1[1] * we2[2] - we1[2] * we2[1],
                            we1[2] * we2[0] - we1[0] * we2[2],
                            we1[0] * we2[1] - we1[1] * we2[0]
                        };
                        const double triArea = std::hypot(wcross[0], wcross[1], wcross[2]) * 0.5;
                        if (!std::isfinite(triArea))
                        {
                            throw std::runtime_error("Point GI triangle area is nonfinite.");
                        }
                        if (triArea == 0.0)
                        {
                            continue;
                        }
                        const Double3 localCross{
                            e1[1] * e2[2] - e1[2] * e2[1],
                            e1[2] * e2[0] - e1[0] * e2[2],
                            e1[0] * e2[1] - e1[1] * e2[0]
                        };
                        const Float3 geoNormal = frame.OrientedUnitNormal(localCross, nullptr);
                        const Double3 worldP0 = frame.TransformPoint(p0);

                        std::vector<BaryCell> stack(1);
                        uint32_t patchOrdinal = 0;
                        while (!stack.empty())
                        {
                            PollRef.Check();
                            const BaryCell cell = stack.back();
                            stack.pop_back();
                            const double cellArea = std::ldexp(triArea, -static_cast<int>(cell.Depth));
                            if (cellArea > Opts.MaximumArea)
                            {
                                if (cell.Depth >= SplitLimit
                                    || Dest.size() + stack.size() + 2 > Opts.MaximumSurfels)
                                {
                                    throw std::runtime_error("Point GI triangle refinement exhausted surface budget.");
                                }
                                uint32_t bestEdge = 0;
                                double longest = -1.0;
                                for (uint32_t corner = 0; corner < 3; ++corner)
                                {
                                    const uint32_t next = (corner + 1) % 3;
                                    const double db1 = cell.Bary[next][1] - cell.Bary[corner][1];
                                    const double db2 = cell.Bary[next][2] - cell.Bary[corner][2];
                                    const Double3 edgeVec{
                                        we1[0] * db1 + we2[0] * db2,
                                        we1[1] * db1 + we2[1] * db2,
                                        we1[2] * db1 + we2[2] * db2
                                    };
                                    const double len = std::hypot(edgeVec[0], edgeVec[1], edgeVec[2]);
                                    if (len > longest)
                                    {
                                        longest = len;
                                        bestEdge = corner;
                                    }
                                }
                                const uint32_t nextCorner = (bestEdge + 1) % 3;
                                const uint32_t oppCorner = (bestEdge + 2) % 3;
                                const Double3 mid{
                                    (cell.Bary[bestEdge][0] + cell.Bary[nextCorner][0]) * 0.5,
                                    (cell.Bary[bestEdge][1] + cell.Bary[nextCorner][1]) * 0.5,
                                    (cell.Bary[bestEdge][2] + cell.Bary[nextCorner][2]) * 0.5
                                };
                                BaryCell firstHalf = cell;
                                BaryCell secondHalf = cell;
                                firstHalf.Bary = { cell.Bary[oppCorner], cell.Bary[bestEdge], mid };
                                secondHalf.Bary = { cell.Bary[oppCorner], mid, cell.Bary[nextCorner] };
                                firstHalf.Depth = cell.Depth + 1;
                                secondHalf.Depth = cell.Depth + 1;
                                stack.push_back(secondHalf);
                                stack.push_back(firstHalf);
                                continue;
                            }

                            const Double3 w{
                                (cell.Bary[0][0] + cell.Bary[1][0] + cell.Bary[2][0]) / 3.0,
                                (cell.Bary[0][1] + cell.Bary[1][1] + cell.Bary[2][1]) / 3.0,
                                (cell.Bary[0][2] + cell.Bary[1][2] + cell.Bary[2][2]) / 3.0
                            };
                            const Double3 worldPos{
                                worldP0[0] + we1[0] * w[1] + we2[0] * w[2],
                                worldP0[1] + we1[1] * w[1] + we2[1] * w[2],
                                worldP0[2] + we1[2] * w[1] + we2[2] * w[2]
                            };
                            Float3 shading = geoNormal;
                            if (tri.SmoothNormals)
                            {
                                const Double3 interpN{
                                    tri.Normal0.X * w[0] + tri.Normal1.X * w[1] + tri.Normal2.X * w[2],
                                    tri.Normal0.Y * w[0] + tri.Normal1.Y * w[1] + tri.Normal2.Y * w[2],
                                    tri.Normal0.Z * w[0] + tri.Normal1.Z * w[1] + tri.Normal2.Z * w[2]
                                };
                                shading = frame.OrientedUnitNormal(interpN, &geoNormal);
                                if (Dot(shading, geoNormal) < 0.0f)
                                {
                                    shading = { -shading.X, -shading.Y, -shading.Z };
                                }
                            }
                            const Double3 interpColor{
                                std::max(0.0, tri.Color0.X * w[0] + tri.Color1.X * w[1] + tri.Color2.X * w[2]),
                                std::max(0.0, tri.Color0.Y * w[0] + tri.Color1.Y * w[1] + tri.Color2.Y * w[2]),
                                std::max(0.0, tri.Color0.Z * w[0] + tri.Color1.Z * w[1] + tri.Color2.Z * w[2])
                            };
                            const bool hasUv = true;
                            Float2 uv{ 0.0f, 0.0f };
                            if (hasUv)
                            {
                                uv = {
                                    static_cast<float>(tri.TexCoord0.X * w[0] + tri.TexCoord1.X * w[1] + tri.TexCoord2.X * w[2]),
                                    static_cast<float>(tri.TexCoord0.Y * w[0] + tri.TexCoord1.Y * w[1] + tri.TexCoord2.Y * w[2])
                                };
                                if (!std::isfinite(uv.X) || !std::isfinite(uv.Y))
                                {
                                    throw std::runtime_error("Point GI interpolated UV is nonfinite.");
                                }
                            }

                            PointGiSurfel surfel{};
                            surfel.Position = CheckedStore(worldPos);
                            surfel.GeometricNormal = geoNormal;
                            surfel.ShadingNormal = shading;
                            surfel.Color = CheckedStore(interpColor);
                            surfel.TexCoord = uv;
                            surfel.Material = tri.MaterialIndex;
                            surfel.Primitive = primitiveBase + static_cast<uint32_t>(triIdx);
                            surfel.Patch = patchOrdinal++;
                            surfel.HasTexCoord = hasUv ? 1u : 0u;
                            surfel.Area = cellArea;
                            Emit(surfel);
                        }
                    }

                    const uint32_t sphereBase = primitiveBase + static_cast<uint32_t>(geometry.Triangles.size());
                    for (std::size_t sphIdx = 0; sphIdx < geometry.Spheres.size(); ++sphIdx)
                    {
                        PollRef.Check();
                        const Sphere& sphere = geometry.Spheres[sphIdx];
                        double maxCofactorNorm = 0.0;
                        for (uint32_t col = 0; col < 3; ++col)
                        {
                            maxCofactorNorm += std::hypot(
                                frame.Cofactors[col][0],
                                frame.Cofactors[col][1],
                                frame.Cofactors[col][2]);
                        }
                        const double r2 = static_cast<double>(sphere.Radius) * sphere.Radius;
                        const double estimatedArea = 4.0 * PiDouble * r2 * std::max(maxCofactorNorm, 1.0);
                        const double rawSamples = std::ceil(estimatedArea / Opts.MaximumArea);
                        if (!std::isfinite(rawSamples)
                            || rawSamples > static_cast<double>(Opts.MaximumSurfels - Dest.size()))
                        {
                            throw std::runtime_error("Point GI sphere surface budget exceeded.");
                        }
                        const uint32_t sampleCount = std::max(MinSphereSamples, static_cast<uint32_t>(rawSamples));
                        const double solidAngle = (4.0 * PiDouble) / static_cast<double>(sampleCount);

                        for (uint32_t s = 0; s < sampleCount; ++s)
                        {
                            const double z = 1.0 - (2.0 * (static_cast<double>(s) + 0.5)) / static_cast<double>(sampleCount);
                            const double radial = std::sqrt(std::max(0.0, 1.0 - z * z));
                            const double phi = 2.0 * PiDouble * std::fmod(static_cast<double>(s) * GoldenRatioConjugate, 1.0);
                            const Double3 unitLocal{ radial * std::cos(phi), z, radial * std::sin(phi) };
                            const Double3 localPos{
                                sphere.Center.X + sphere.Radius * unitLocal[0],
                                sphere.Center.Y + sphere.Radius * unitLocal[1],
                                sphere.Center.Z + sphere.Radius * unitLocal[2]
                            };
                            const Double3 areaVec = frame.TransformAreaVector(unitLocal);
                            const double jacobian = std::hypot(areaVec[0], areaVec[1], areaVec[2]);
                            const double patchArea = r2 * jacobian * solidAngle;
                            if (!(patchArea > 0.0) || !std::isfinite(patchArea))
                            {
                                throw std::runtime_error("Point GI sphere patch area is invalid.");
                            }
                            const Float3 normal = frame.OrientedUnitNormal(unitLocal, nullptr);
                            const float u = static_cast<float>(0.5 + std::atan2(unitLocal[2], unitLocal[0]) / (2.0 * PiDouble));
                            const float v = static_cast<float>(0.5 + std::asin(std::clamp(unitLocal[1], -1.0, 1.0)) / PiDouble);

                            PointGiSurfel surfel{};
                            surfel.Position = CheckedStore(frame.TransformPoint(localPos));
                            surfel.GeometricNormal = normal;
                            surfel.ShadingNormal = normal;
                            surfel.Color = { 1.0f, 1.0f, 1.0f };
                            surfel.TexCoord = { u, v };
                            surfel.Material = sphere.MaterialIndex;
                            surfel.Primitive = sphereBase + static_cast<uint32_t>(sphIdx);
                            surfel.Patch = s;
                            surfel.HasTexCoord = 1u;
                            surfel.Area = patchArea;
                            Emit(surfel);
                        }
                    }
                }
            };

            const SurfelEmitter emitter{ scene, options, poller, output.Surfels };
            emitter.AddObject(scene, AffineFrame(nullptr), 0);

            uint32_t primitiveBase = static_cast<uint32_t>(ObjectPrimitiveCount(scene));
            for (std::size_t instIdx = 0; instIdx < scene.Instances.size(); ++instIdx)
            {
                const GeometryInstance& instance = scene.Instances[instIdx];
                const SceneGeometry& geometry = *scene.Geometries[instance.GeometryIndex];
                emitter.AddObject(geometry, AffineFrame(&instance), primitiveBase);
                primitiveBase += static_cast<uint32_t>(ObjectPrimitiveCount(geometry));
            }

            output.Indices.resize(output.Surfels.size());
            std::iota(output.Indices.begin(), output.Indices.end(), 0u);
            if (output.Indices.empty())
            {
                error.clear();
                return true;
            }

            output.Nodes.reserve(output.Surfels.size() * 2);

            struct SurfelTreeBuilder
            {
                const std::vector<PointGiSurfel>& Surfels;
                const Poller& PollRef;
                std::vector<uint32_t>& Order;
                std::vector<PointGiNode>& Nodes;

                uint32_t Build(uint32_t begin, uint32_t end)
                {
                    PollRef.Check();
                    const uint32_t nodeIdx = static_cast<uint32_t>(Nodes.size());
                    Nodes.emplace_back();

                    Double3 low{
                        std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity()
                    };
                    Double3 high{
                        -std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity()
                    };
                    Double3 cMin = low;
                    Double3 cMax = high;

                    for (uint32_t offset = begin; offset < end; ++offset)
                    {
                        if ((offset % PollPeriod) == 0)
                        {
                            PollRef.Check();
                        }
                        const PointGiSurfel& s = Surfels[Order[offset]];
                        const double p[3] = { s.Position.X, s.Position.Y, s.Position.Z };
                        for (uint32_t axis = 0; axis < AxisCount; ++axis)
                        {
                            low[axis] = std::min(low[axis], p[axis] - s.Radius);
                            high[axis] = std::max(high[axis], p[axis] + s.Radius);
                            cMin[axis] = std::min(cMin[axis], p[axis]);
                            cMax[axis] = std::max(cMax[axis], p[axis]);
                        }
                    }

                    Nodes[nodeIdx].Minimum = low;
                    Nodes[nodeIdx].Maximum = high;
                    Nodes[nodeIdx].Begin = begin;
                    Nodes[nodeIdx].Count = end - begin;

                    constexpr uint32_t LeafLimit = 8;
                    if (end - begin <= LeafLimit)
                    {
                        Nodes[nodeIdx].Left = 0xffffffffu;
                        Nodes[nodeIdx].Right = 0xffffffffu;
                        Nodes[nodeIdx].Escape = static_cast<uint32_t>(Nodes.size());
                        return nodeIdx;
                    }

                    uint32_t splitAxis = 0;
                    for (uint32_t axis = 1; axis < AxisCount; ++axis)
                    {
                        if (cMax[axis] - cMin[axis] > cMax[splitAxis] - cMin[splitAxis])
                        {
                            splitAxis = axis;
                        }
                    }
                    const uint32_t mid = begin + (end - begin) / 2;
                    std::nth_element(
                        Order.begin() + begin,
                        Order.begin() + mid,
                        Order.begin() + end,
                        [&](uint32_t a, uint32_t b)
                        {
                            const float pa = splitAxis == 0 ? Surfels[a].Position.X : (splitAxis == 1 ? Surfels[a].Position.Y : Surfels[a].Position.Z);
                            const float pb = splitAxis == 0 ? Surfels[b].Position.X : (splitAxis == 1 ? Surfels[b].Position.Y : Surfels[b].Position.Z);
                            return pa == pb ? a < b : pa < pb;
                        });

                    const uint32_t leftChild = Build(begin, mid);
                    const uint32_t rightChild = Build(mid, end);
                    Nodes[nodeIdx].Left = leftChild;
                    Nodes[nodeIdx].Right = rightChild;
                    Nodes[nodeIdx].Escape = static_cast<uint32_t>(Nodes.size());
                    return nodeIdx;
                }
            };

            SurfelTreeBuilder treeBuilder{ output.Surfels, poller, output.Indices, output.Nodes };
            treeBuilder.Build(0, static_cast<uint32_t>(output.Indices.size()));
            poller.Check();
            error.clear();
            return true;
        }
        catch (const CancelledPointGi&)
        {
            output = {};
            error = "Point GI geometry preparation was cancelled.";
            return false;
        }
        catch (const std::exception& failure)
        {
            output = {};
            error = failure.what();
            return false;
        }
    }
} // namespace Arvo::RayTracing::HostBuilders
