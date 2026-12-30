#include "RayTracer/HostBuilders/HostBuilders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace Arvo::RayTracing::HostBuilders
{
    namespace
    {
        constexpr uint32_t AxisCount = 3;
        constexpr uint32_t BinCount = 16;
        constexpr std::size_t PollPeriod = 1024;

        struct BoxFloat
        {
            std::array<float, 3> Low{
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max()
            };
            std::array<float, 3> High{
                std::numeric_limits<float>::lowest(),
                std::numeric_limits<float>::lowest(),
                std::numeric_limits<float>::lowest()
            };

            void IncludePoint(const std::array<float, 3>& p)
            {
                for (uint32_t axis = 0; axis < AxisCount; ++axis)
                {
                    Low[axis] = std::min(Low[axis], p[axis]);
                    High[axis] = std::max(High[axis], p[axis]);
                }
            }

            void IncludeBox(const std::array<float, 3>& low, const std::array<float, 3>& high)
            {
                for (uint32_t axis = 0; axis < AxisCount; ++axis)
                {
                    Low[axis] = std::min(Low[axis], low[axis]);
                    High[axis] = std::max(High[axis], high[axis]);
                }
            }

            void Include(const BoxFloat& other)
            {
                IncludeBox(other.Low, other.High);
            }

            double Area() const
            {
                const double dx = static_cast<double>(High[0]) - Low[0];
                const double dy = static_cast<double>(High[1]) - Low[1];
                const double dz = static_cast<double>(High[2]) - Low[2];
                if (!(dx >= 0.0 && dy >= 0.0 && dz >= 0.0))
                {
                    return 0.0;
                }
                return 2.0 * (dx * dy + dy * dz + dz * dx);
            }

            void ExpandOutward()
            {
                for (uint32_t axis = 0; axis < AxisCount; ++axis)
                {
                    Low[axis] = std::nextafter(Low[axis], std::numeric_limits<float>::lowest());
                    High[axis] = std::nextafter(High[axis], std::numeric_limits<float>::max());
                }
            }
        };

        bool ValidBoundsPair(const std::array<float, 3>& low, const std::array<float, 3>& high)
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

        template <typename PrimitiveType>
        bool CollectGeometryPrimitives(
            const SceneGeometry& geometry,
            const std::function<bool()>& cancelled,
            std::vector<PrimitiveType>& outPrimitives,
            std::string& error,
            bool* outCancelled)
        {
            const uint64_t total = static_cast<uint64_t>(geometry.Triangles.size()) + geometry.Spheres.size();
            if (total >= InvalidRayPrimitiveIndex)
            {
                error = "Acceleration primitive count exceeds 32-bit indexing.";
                return false;
            }
            outPrimitives.clear();
            outPrimitives.reserve(static_cast<std::size_t>(total));

            for (std::size_t index = 0; index < geometry.Triangles.size(); ++index)
            {
                if ((index % PollPeriod) == 0 && cancelled && cancelled())
                {
                    if (outCancelled != nullptr)
                    {
                        *outCancelled = true;
                    }
                    error = "Acceleration build was cancelled.";
                    return false;
                }
                const Triangle& triangle = geometry.Triangles[index];
                BoxFloat bounds;
                bounds.IncludePoint({ triangle.Position0.X, triangle.Position0.Y, triangle.Position0.Z });
                bounds.IncludePoint({ triangle.Position1.X, triangle.Position1.Y, triangle.Position1.Z });
                bounds.IncludePoint({ triangle.Position2.X, triangle.Position2.Y, triangle.Position2.Z });
                if (!ValidBoundsPair(bounds.Low, bounds.High))
                {
                    error = "Triangle primitive bounds are nonfinite.";
                    return false;
                }
                PrimitiveType item{};
                item.Minimum = bounds.Low;
                item.Maximum = bounds.High;
                item.Reference = static_cast<uint32_t>(outPrimitives.size());
                outPrimitives.push_back(item);
            }

            for (std::size_t index = 0; index < geometry.Spheres.size(); ++index)
            {
                if ((index % PollPeriod) == 0 && cancelled && cancelled())
                {
                    if (outCancelled != nullptr)
                    {
                        *outCancelled = true;
                    }
                    error = "Acceleration build was cancelled.";
                    return false;
                }
                const Sphere& sphere = geometry.Spheres[index];
                if (!std::isfinite(sphere.Radius) || !(sphere.Radius > 0.0f))
                {
                    error = "Sphere primitive radius is invalid.";
                    return false;
                }
                PrimitiveType item{};
                ComputeSphereBoundsOutward(sphere.Center, sphere.Radius, item.Minimum, item.Maximum);
                if (!ValidBoundsPair(item.Minimum, item.Maximum))
                {
                    error = "Sphere primitive bounds are nonfinite.";
                    return false;
                }
                item.Reference = static_cast<uint32_t>(outPrimitives.size());
                outPrimitives.push_back(item);
            }
            return true;
        }
    }

    bool BuildBvh(
        const std::vector<BvhPrimitive>& primitives,
        const BvhOptions& options,
        const std::function<bool()>& cancelled,
        BvhTree& tree,
        std::string& error,
        bool* outCancelled)
    {
        tree = {};
        if (outCancelled != nullptr)
        {
            *outCancelled = false;
        }
        if (cancelled && cancelled())
        {
            if (outCancelled != nullptr)
            {
                *outCancelled = true;
            }
            error = "BVH construction was cancelled.";
            return false;
        }
        if (primitives.size() >= std::numeric_limits<uint32_t>::max())
        {
            error = "BVH primitive count exceeds 32-bit indexing.";
            return false;
        }
        if (primitives.empty())
        {
            return true;
        }

        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            if ((index % PollPeriod) == 0 && cancelled && cancelled())
            {
                if (outCancelled != nullptr)
                {
                    *outCancelled = true;
                }
                error = "BVH construction was cancelled.";
                return false;
            }
            if (!ValidBoundsPair(primitives[index].Minimum, primitives[index].Maximum)
                || !ValidBoundsPair(primitives[index].Centroid, primitives[index].Centroid))
            {
                error = "Invalid primitive bounds in BVH construction.";
                return false;
            }
        }

        std::vector<uint32_t> order(primitives.size());
        std::iota(order.begin(), order.end(), 0u);
        tree.Nodes.reserve(primitives.size() * 2);
        tree.References.reserve(primitives.size());

        struct RecursiveBuilder
        {
            const std::vector<BvhPrimitive>& Primitives;
            const BvhOptions& Options;
            const std::function<bool()>& Cancelled;
            std::vector<uint32_t>& Order;
            BvhTree& Output;
            std::string& Error;
            bool* CancelledFlag;
            std::size_t Operations = 0;

            bool Poll()
            {
                ++Operations;
                if ((Operations % PollPeriod) == 0 && Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "BVH construction was cancelled.";
                    return true;
                }
                return false;
            }

            bool BuildNode(uint32_t begin, uint32_t end, uint32_t depth, uint32_t& outNode)
            {
                if (Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "BVH construction was cancelled.";
                    return false;
                }

                outNode = static_cast<uint32_t>(Output.Nodes.size());
                Output.Nodes.emplace_back();

                BoxFloat bounds;
                std::array<double, 3> cMin{
                    std::numeric_limits<double>::max(),
                    std::numeric_limits<double>::max(),
                    std::numeric_limits<double>::max()
                };
                std::array<double, 3> cMax{
                    std::numeric_limits<double>::lowest(),
                    std::numeric_limits<double>::lowest(),
                    std::numeric_limits<double>::lowest()
                };
                for (uint32_t index = begin; index < end; ++index)
                {
                    if (Poll())
                    {
                        return false;
                    }
                    const BvhPrimitive& p = Primitives[Order[index]];
                    bounds.IncludeBox(p.Minimum, p.Maximum);
                    for (uint32_t axis = 0; axis < AxisCount; ++axis)
                    {
                        const double c = static_cast<double>(p.Centroid[axis]);
                        cMin[axis] = std::min(cMin[axis], c);
                        cMax[axis] = std::max(cMax[axis], c);
                    }
                }

                Output.Nodes[outNode].Minimum = bounds.Low;
                Output.Nodes[outNode].Maximum = bounds.High;

                const uint32_t count = end - begin;
                const double parentArea = bounds.Area();
                if (count <= Options.LeafPrimitiveLimit || depth >= Options.MaxDepth || !(parentArea > 0.0))
                {
                    Output.Nodes[outNode].FirstReference = static_cast<uint32_t>(Output.References.size());
                    Output.Nodes[outNode].PrimitiveCount = count;
                    for (uint32_t index = begin; index < end; ++index)
                    {
                        Output.References.push_back(Primitives[Order[index]].Reference);
                    }
                    Output.Nodes[outNode].EscapeIndex = static_cast<uint32_t>(Output.Nodes.size());
                    return true;
                }

                struct Bin
                {
                    BoxFloat Box;
                    uint32_t Count = 0;
                };

                double bestCost = static_cast<double>(count);
                uint32_t bestAxis = AxisCount;
                uint32_t bestCut = 0;

                for (uint32_t axis = 0; axis < AxisCount; ++axis)
                {
                    const double span = cMax[axis] - cMin[axis];
                    if (!(span > 0.0))
                    {
                        continue;
                    }
                    std::array<Bin, BinCount> bins{};
                    const double scale = static_cast<double>(BinCount) / span;
                    for (uint32_t index = begin; index < end; ++index)
                    {
                        if (Poll())
                        {
                            return false;
                        }
                        const BvhPrimitive& p = Primitives[Order[index]];
                        const double offset = (static_cast<double>(p.Centroid[axis]) - cMin[axis]) * scale;
                        const uint32_t slot = std::min(BinCount - 1u, static_cast<uint32_t>(std::max(0.0, offset)));
                        bins[slot].Box.IncludeBox(p.Minimum, p.Maximum);
                        ++bins[slot].Count;
                    }

                    std::array<double, BinCount - 1> rightAreas{};
                    std::array<uint32_t, BinCount - 1> rightCounts{};
                    BoxFloat accumRight;
                    uint32_t countRight = 0;
                    for (uint32_t rev = BinCount - 1; rev > 0; --rev)
                    {
                        if (bins[rev].Count > 0)
                        {
                            accumRight.Include(bins[rev].Box);
                            countRight += bins[rev].Count;
                        }
                        rightAreas[rev - 1] = accumRight.Area();
                        rightCounts[rev - 1] = countRight;
                    }

                    BoxFloat accumLeft;
                    uint32_t countLeft = 0;
                    for (uint32_t cut = 0; cut < BinCount - 1; ++cut)
                    {
                        if (bins[cut].Count > 0)
                        {
                            accumLeft.Include(bins[cut].Box);
                            countLeft += bins[cut].Count;
                        }
                        if (countLeft == 0 || rightCounts[cut] == 0)
                        {
                            continue;
                        }
                        const double cost = 0.5 + (accumLeft.Area() * countLeft + rightAreas[cut] * rightCounts[cut]) / parentArea;
                        if (cost < bestCost)
                        {
                            bestCost = cost;
                            bestAxis = axis;
                            bestCut = cut;
                        }
                    }
                }

                uint32_t middle = begin + count / 2;
                if (bestAxis < AxisCount)
                {
                    const double span = cMax[bestAxis] - cMin[bestAxis];
                    const double scale = static_cast<double>(BinCount) / span;
                    const std::vector<uint32_t>::iterator midIt = std::partition(
                        Order.begin() + begin,
                        Order.begin() + end,
                        [&](uint32_t idx)
                        {
                            const double offset = (static_cast<double>(Primitives[idx].Centroid[bestAxis]) - cMin[bestAxis]) * scale;
                            const uint32_t slot = std::min(BinCount - 1u, static_cast<uint32_t>(std::max(0.0, offset)));
                            return slot <= bestCut;
                        });
                    middle = static_cast<uint32_t>(midIt - Order.begin());
                }

                if (middle == begin || middle == end)
                {
                    uint32_t fallbackAxis = 0;
                    for (uint32_t axis = 1; axis < AxisCount; ++axis)
                    {
                        if (cMax[axis] - cMin[axis] > cMax[fallbackAxis] - cMin[fallbackAxis])
                        {
                            fallbackAxis = axis;
                        }
                    }
                    if (!(cMax[fallbackAxis] > cMin[fallbackAxis]) && count <= Options.LeafPrimitiveLimit * 2)
                    {
                        Output.Nodes[outNode].FirstReference = static_cast<uint32_t>(Output.References.size());
                        Output.Nodes[outNode].PrimitiveCount = count;
                        for (uint32_t index = begin; index < end; ++index)
                        {
                            Output.References.push_back(Primitives[Order[index]].Reference);
                        }
                        Output.Nodes[outNode].EscapeIndex = static_cast<uint32_t>(Output.Nodes.size());
                        return true;
                    }
                    middle = begin + count / 2;
                    std::nth_element(
                        Order.begin() + begin,
                        Order.begin() + middle,
                        Order.begin() + end,
                        [&](uint32_t a, uint32_t b)
                        {
                            const float ca = Primitives[a].Centroid[fallbackAxis];
                            const float cb = Primitives[b].Centroid[fallbackAxis];
                            return ca == cb ? a < b : ca < cb;
                        });
                }

                uint32_t leftChild = 0;
                uint32_t rightChild = 0;
                if (!BuildNode(begin, middle, depth + 1, leftChild)
                    || !BuildNode(middle, end, depth + 1, rightChild))
                {
                    return false;
                }
                Output.Nodes[outNode].LeftChild = leftChild;
                Output.Nodes[outNode].RightChild = rightChild;
                Output.Nodes[outNode].EscapeIndex = static_cast<uint32_t>(Output.Nodes.size());
                return true;
            }
        };

        RecursiveBuilder builder{ primitives, options, cancelled, order, tree, error, outCancelled };
        uint32_t rootIndex = 0;
        if (!builder.BuildNode(0, static_cast<uint32_t>(primitives.size()), 0, rootIndex))
        {
            tree = {};
            return false;
        }
        return true;
    }

    bool BuildSpatialBvh(
        const std::vector<SpatialBvhPrimitive>& primitives,
        const SpatialBvhOptions& options,
        const std::function<bool()>& cancelled,
        SpatialBvhTree& tree,
        std::string& error,
        bool* outCancelled)
    {
        tree = {};
        if (outCancelled != nullptr)
        {
            *outCancelled = false;
        }
        if (cancelled && cancelled())
        {
            if (outCancelled != nullptr)
            {
                *outCancelled = true;
            }
            error = "Spatial BVH construction was cancelled.";
            return false;
        }
        if (primitives.size() >= InvalidRayPrimitiveIndex)
        {
            error = "Spatial BVH exceeds primitive indexing limits.";
            return false;
        }
        if (primitives.empty())
        {
            return true;
        }

        BoxFloat rootBox;
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            if ((index % PollPeriod) == 0 && cancelled && cancelled())
            {
                if (outCancelled != nullptr)
                {
                    *outCancelled = true;
                }
                error = "Spatial BVH construction was cancelled.";
                return false;
            }
            if (!ValidBoundsPair(primitives[index].Minimum, primitives[index].Maximum))
            {
                error = "Invalid spatial BVH primitive bounds.";
                return false;
            }
            rootBox.IncludeBox(primitives[index].Minimum, primitives[index].Maximum);
        }
        tree.Minimum = rootBox.Low;
        tree.Maximum = rootBox.High;

        struct SpatialBuilder
        {
            const SpatialBvhOptions& Options;
            const std::function<bool()>& Cancelled;
            SpatialBvhTree& Output;
            std::string& Error;
            bool* CancelledFlag;
            uint64_t ReferenceBudget = 0;
            uint64_t ReservedReferences = 0;
            uint64_t ReservedNodes = 1;
            std::size_t Operations = 0;

            bool Poll()
            {
                ++Operations;
                if ((Operations % PollPeriod) == 0 && Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "Spatial BVH construction was cancelled.";
                    return true;
                }
                return false;
            }

            bool MakeLeaf(uint32_t nodeIndex, const std::vector<SpatialBvhPrimitive>& refs)
            {
                Output.Nodes[nodeIndex].FirstOrEscape = static_cast<uint32_t>(Output.References.size());
                Output.Nodes[nodeIndex].PrimitiveCount = static_cast<uint32_t>(refs.size());
                for (std::size_t index = 0; index < refs.size(); ++index)
                {
                    if (Poll())
                    {
                        return false;
                    }
                    Output.References.push_back(refs[index].Reference);
                }
                return true;
            }

            bool Subdivide(const std::vector<SpatialBvhPrimitive>& refs, uint32_t depth)
            {
                if (Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "Spatial BVH construction was cancelled.";
                    return false;
                }

                BoxFloat bounds;
                std::array<double, 3> cMin{
                    std::numeric_limits<double>::max(),
                    std::numeric_limits<double>::max(),
                    std::numeric_limits<double>::max()
                };
                std::array<double, 3> cMax{
                    std::numeric_limits<double>::lowest(),
                    std::numeric_limits<double>::lowest(),
                    std::numeric_limits<double>::lowest()
                };
                for (std::size_t index = 0; index < refs.size(); ++index)
                {
                    if (Poll())
                    {
                        return false;
                    }
                    bounds.IncludeBox(refs[index].Minimum, refs[index].Maximum);
                    for (uint32_t axis = 0; axis < AxisCount; ++axis)
                    {
                        const double center = (static_cast<double>(refs[index].Minimum[axis]) + refs[index].Maximum[axis]) * 0.5;
                        cMin[axis] = std::min(cMin[axis], center);
                        cMax[axis] = std::max(cMax[axis], center);
                    }
                }

                const uint32_t nodeIndex = static_cast<uint32_t>(Output.Nodes.size());
                Output.Nodes.push_back({ bounds.Low, bounds.High, 0, 0 });

                const double parentArea = bounds.Area();
                if (refs.size() <= Options.LeafPrimitiveLimit
                    || depth >= Options.MaxDepth
                    || !(parentArea > 0.0)
                    || ReservedNodes + 2 > Options.MaxNodes)
                {
                    return MakeLeaf(nodeIndex, refs);
                }

                struct Bin
                {
                    BoxFloat Box;
                    uint64_t Count = 0;
                };

                bool bestValid = false;
                bool bestSpatial = false;
                uint32_t bestAxis = 0;
                uint32_t bestObjectCut = 0;
                float bestSpatialPlane = 0.0f;
                double bestCost = static_cast<double>(refs.size());

                for (uint32_t axis = 0; axis < AxisCount; ++axis)
                {
                    const double cSpan = cMax[axis] - cMin[axis];
                    if (cSpan > 0.0)
                    {
                        std::array<Bin, BinCount> objectBins{};
                        const double scale = static_cast<double>(BinCount) / cSpan;
                        for (std::size_t index = 0; index < refs.size(); ++index)
                        {
                            if (Poll())
                            {
                                return false;
                            }
                            const double center = (static_cast<double>(refs[index].Minimum[axis]) + refs[index].Maximum[axis]) * 0.5;
                            const uint32_t slot = std::min(BinCount - 1u, static_cast<uint32_t>(std::max(0.0, (center - cMin[axis]) * scale)));
                            objectBins[slot].Box.IncludeBox(refs[index].Minimum, refs[index].Maximum);
                            ++objectBins[slot].Count;
                        }

                        std::array<double, BinCount - 1> suffixArea{};
                        std::array<uint64_t, BinCount - 1> suffixCount{};
                        BoxFloat rightAccum;
                        uint64_t rightCount = 0;
                        for (uint32_t rev = BinCount - 1; rev > 0; --rev)
                        {
                            if (objectBins[rev].Count > 0)
                            {
                                rightAccum.Include(objectBins[rev].Box);
                                rightCount += objectBins[rev].Count;
                            }
                            suffixArea[rev - 1] = rightAccum.Area();
                            suffixCount[rev - 1] = rightCount;
                        }

                        BoxFloat leftAccum;
                        uint64_t leftCount = 0;
                        for (uint32_t cut = 0; cut < BinCount - 1; ++cut)
                        {
                            if (objectBins[cut].Count > 0)
                            {
                                leftAccum.Include(objectBins[cut].Box);
                                leftCount += objectBins[cut].Count;
                            }
                            if (leftCount == 0 || suffixCount[cut] == 0)
                            {
                                continue;
                            }
                            const double cost = Options.RelativeTraversalCost
                                + (leftAccum.Area() * leftCount + suffixArea[cut] * suffixCount[cut]) / parentArea;
                            if (cost < bestCost)
                            {
                                bestValid = true;
                                bestSpatial = false;
                                bestAxis = axis;
                                bestObjectCut = cut;
                                bestCost = cost;
                            }
                        }
                    }

                    const double bStart = static_cast<double>(bounds.Low[axis]);
                    const double bSpan = static_cast<double>(bounds.High[axis]) - bStart;
                    if (bSpan > 0.0)
                    {
                        std::array<BoxFloat, BinCount> spatialBins{};
                        std::array<uint64_t, BinCount> enterCounts{};
                        std::array<uint64_t, BinCount> exitCounts{};
                        const double invSpan = static_cast<double>(BinCount) / bSpan;

                        for (std::size_t index = 0; index < refs.size(); ++index)
                        {
                            if (Poll())
                            {
                                return false;
                            }
                            const SpatialBvhPrimitive& ref = refs[index];
                            const uint32_t firstBin = std::min(
                                BinCount - 1u,
                                static_cast<uint32_t>(std::max(0.0, (static_cast<double>(ref.Minimum[axis]) - bStart) * invSpan)));
                            const uint32_t lastBin = std::min(
                                BinCount - 1u,
                                static_cast<uint32_t>(std::max(0.0, (static_cast<double>(ref.Maximum[axis]) - bStart) * invSpan)));
                            ++enterCounts[firstBin];
                            ++exitCounts[lastBin];
                            for (uint32_t b = firstBin; b <= lastBin; ++b)
                            {
                                std::array<float, 3> clippedLow = ref.Minimum;
                                std::array<float, 3> clippedHigh = ref.Maximum;
                                if (b > firstBin)
                                {
                                    const float leftPlane = static_cast<float>(bStart + bSpan * b / BinCount);
                                    clippedLow[axis] = std::max(clippedLow[axis], leftPlane);
                                }
                                if (b < lastBin)
                                {
                                    const float rightPlane = static_cast<float>(bStart + bSpan * (b + 1) / BinCount);
                                    clippedHigh[axis] = std::min(clippedHigh[axis], rightPlane);
                                }
                                if (clippedLow[axis] <= clippedHigh[axis])
                                {
                                    spatialBins[b].IncludeBox(clippedLow, clippedHigh);
                                }
                            }
                        }

                        std::array<double, BinCount - 1> suffixArea{};
                        std::array<uint64_t, BinCount - 1> suffixCount{};
                        BoxFloat rightAccum;
                        uint64_t rightPrims = 0;
                        for (uint32_t rev = BinCount - 1; rev > 0; --rev)
                        {
                            rightPrims += exitCounts[rev];
                            if (rightPrims > 0)
                            {
                                rightAccum.Include(spatialBins[rev]);
                            }
                            suffixArea[rev - 1] = rightAccum.Area();
                            suffixCount[rev - 1] = rightPrims;
                        }

                        BoxFloat leftAccum;
                        uint64_t leftPrims = 0;
                        for (uint32_t cut = 0; cut < BinCount - 1; ++cut)
                        {
                            leftPrims += enterCounts[cut];
                            if (leftPrims > 0)
                            {
                                leftAccum.Include(spatialBins[cut]);
                            }
                            const uint64_t rightTotal = suffixCount[cut];
                            if (leftPrims == 0 || rightTotal == 0)
                            {
                                continue;
                            }
                            const float plane = static_cast<float>(bStart + bSpan * (cut + 1) / BinCount);
                            if (!(plane > bounds.Low[axis] && plane < bounds.High[axis]))
                            {
                                continue;
                            }
                            const uint64_t extra = (leftPrims + rightTotal > refs.size())
                                ? (leftPrims + rightTotal - refs.size())
                                : 0u;
                            if (extra > ReferenceBudget - ReservedReferences)
                            {
                                continue;
                            }
                            const double cost = Options.RelativeTraversalCost
                                + (leftAccum.Area() * leftPrims + suffixArea[cut] * rightTotal) / parentArea;
                            if (cost < bestCost)
                            {
                                bestValid = true;
                                bestSpatial = true;
                                bestAxis = axis;
                                bestSpatialPlane = plane;
                                bestCost = cost;
                            }
                        }
                    }
                }

                if (!bestValid)
                {
                    return MakeLeaf(nodeIndex, refs);
                }

                std::vector<SpatialBvhPrimitive> leftRefs;
                std::vector<SpatialBvhPrimitive> rightRefs;
                leftRefs.reserve(refs.size());
                rightRefs.reserve(refs.size());

                if (!bestSpatial)
                {
                    const double cSpan = cMax[bestAxis] - cMin[bestAxis];
                    const double scale = static_cast<double>(BinCount) / cSpan;
                    for (std::size_t index = 0; index < refs.size(); ++index)
                    {
                        if (Poll())
                        {
                            return false;
                        }
                        const double center = (static_cast<double>(refs[index].Minimum[bestAxis]) + refs[index].Maximum[bestAxis]) * 0.5;
                        const uint32_t slot = std::min(BinCount - 1u, static_cast<uint32_t>(std::max(0.0, (center - cMin[bestAxis]) * scale)));
                        if (slot <= bestObjectCut)
                        {
                            leftRefs.push_back(refs[index]);
                        }
                        else
                        {
                            rightRefs.push_back(refs[index]);
                        }
                    }
                }
                else
                {
                    for (std::size_t index = 0; index < refs.size(); ++index)
                    {
                        if (Poll())
                        {
                            return false;
                        }
                        const SpatialBvhPrimitive& ref = refs[index];
                        if (ref.Maximum[bestAxis] <= bestSpatialPlane)
                        {
                            leftRefs.push_back(ref);
                        }
                        else if (ref.Minimum[bestAxis] >= bestSpatialPlane)
                        {
                            rightRefs.push_back(ref);
                        }
                        else
                        {
                            SpatialBvhPrimitive lowPiece = ref;
                            SpatialBvhPrimitive highPiece = ref;
                            lowPiece.Maximum[bestAxis] = bestSpatialPlane;
                            highPiece.Minimum[bestAxis] = bestSpatialPlane;
                            leftRefs.push_back(lowPiece);
                            rightRefs.push_back(highPiece);
                        }
                    }
                }

                if (leftRefs.empty() || rightRefs.empty())
                {
                    return MakeLeaf(nodeIndex, refs);
                }

                const uint64_t added = leftRefs.size() + rightRefs.size() - refs.size();
                if (added > ReferenceBudget - ReservedReferences)
                {
                    return MakeLeaf(nodeIndex, refs);
                }

                ReservedReferences += added;
                ReservedNodes += 2;
                if (bestSpatial)
                {
                    ++Output.SpatialSplits;
                }

                if (!Subdivide(leftRefs, depth + 1) || !Subdivide(rightRefs, depth + 1))
                {
                    return false;
                }
                Output.Nodes[nodeIndex].FirstOrEscape = static_cast<uint32_t>(Output.Nodes.size());
                return true;
            }
        };

        constexpr uint64_t ReferenceMultiplier = 8;
        SpatialBuilder builder{
            options,
            cancelled,
            tree,
            error,
            outCancelled,
            std::min<uint64_t>(InvalidRayPrimitiveIndex, static_cast<uint64_t>(primitives.size()) * ReferenceMultiplier),
            static_cast<uint64_t>(primitives.size()),
            1,
            0
        };

        if (!builder.Subdivide(primitives, 0))
        {
            tree = {};
            return false;
        }
        return true;
    }

    bool BuildSpatialBvhFromGeometry(
        const SceneGeometry& geometry,
        const SpatialBvhOptions& options,
        const std::function<bool()>& cancelled,
        SpatialBvhTree& tree,
        std::string& error,
        bool* outCancelled)
    {
        std::vector<SpatialBvhPrimitive> primitives;
        if (!CollectGeometryPrimitives(geometry, cancelled, primitives, error, outCancelled))
        {
            tree = {};
            return false;
        }
        return BuildSpatialBvh(primitives, options, cancelled, tree, error, outCancelled);
    }

    bool BuildKdTree(
        const std::vector<KdTreePrimitive>& primitives,
        const KdTreeOptions& options,
        const std::function<bool()>& cancelled,
        KdTreeOutput& tree,
        std::string& error,
        bool* outCancelled)
    {
        tree = {};
        if (outCancelled != nullptr)
        {
            *outCancelled = false;
        }
        if (cancelled && cancelled())
        {
            if (outCancelled != nullptr)
            {
                *outCancelled = true;
            }
            error = "Kd-tree construction was cancelled.";
            return false;
        }
        if (primitives.size() >= InvalidRayPrimitiveIndex)
        {
            error = "Kd-tree exceeds 32-bit primitive indexing.";
            return false;
        }
        if (primitives.empty())
        {
            return true;
        }

        BoxFloat rootBox;
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            if ((index % PollPeriod) == 0 && cancelled && cancelled())
            {
                if (outCancelled != nullptr)
                {
                    *outCancelled = true;
                }
                error = "Kd-tree construction was cancelled.";
                return false;
            }
            if (!ValidBoundsPair(primitives[index].Minimum, primitives[index].Maximum))
            {
                error = "Invalid primitive bounds in kd-tree construction.";
                return false;
            }
            rootBox.IncludeBox(primitives[index].Minimum, primitives[index].Maximum);
        }
        if (options.ExpandRootOutward)
        {
            rootBox.ExpandOutward();
        }
        tree.Minimum = rootBox.Low;
        tree.Maximum = rootBox.High;

        const uint64_t refBudget = std::min<uint64_t>(
            InvalidRayPrimitiveIndex,
            static_cast<uint64_t>(primitives.size()) * options.ReferenceMultiplier);
        const uint64_t nodeBudget = std::min<uint64_t>(
            options.MaxNodes,
            refBudget * 2 + static_cast<uint64_t>(options.MaxDepth) * 2 + 1);

        struct KdBuilder
        {
            const std::vector<KdTreePrimitive>& Primitives;
            const KdTreeOptions& Options;
            const std::function<bool()>& Cancelled;
            KdTreeOutput& Output;
            std::string& Error;
            bool* CancelledFlag;
            uint64_t ReferenceBudget;
            uint64_t NodeBudget;
            uint64_t AllocatedReferences;
            uint64_t PlannedNodes = 1;
            std::size_t Operations = 0;

            bool Poll()
            {
                ++Operations;
                if ((Operations % PollPeriod) == 0 && Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "Kd-tree construction was cancelled.";
                    return true;
                }
                return false;
            }

            bool MakeLeaf(uint32_t nodeIndex, const BoxFloat& cell, const std::vector<uint32_t>& indices)
            {
                Output.Nodes[nodeIndex].Minimum = cell.Low;
                Output.Nodes[nodeIndex].Maximum = cell.High;
                Output.Nodes[nodeIndex].SplitAxis = 3;
                Output.Nodes[nodeIndex].FirstReference = static_cast<uint32_t>(Output.References.size());
                Output.Nodes[nodeIndex].PrimitiveCount = static_cast<uint32_t>(indices.size());
                for (std::size_t index = 0; index < indices.size(); ++index)
                {
                    if (Poll())
                    {
                        return false;
                    }
                    Output.References.push_back(Primitives[indices[index]].Reference);
                }
                return true;
            }

            bool BuildNode(uint32_t nodeIndex, const BoxFloat& cell, const std::vector<uint32_t>& indices, uint32_t depth)
            {
                if (Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "Kd-tree construction was cancelled.";
                    return false;
                }
                Output.Nodes[nodeIndex].Minimum = cell.Low;
                Output.Nodes[nodeIndex].Maximum = cell.High;

                const double area = cell.Area();
                if (indices.size() <= Options.LeafPrimitiveLimit
                    || depth >= Options.MaxDepth
                    || !(area > 0.0)
                    || PlannedNodes + 2 > NodeBudget)
                {
                    return MakeLeaf(nodeIndex, cell, indices);
                }

                constexpr double RelativeTraversalCost = 0.25;
                double bestCost = static_cast<double>(indices.size());
                uint32_t bestAxis = 3;
                float bestPlane = 0.0f;

                for (uint32_t axis = 0; axis < AxisCount; ++axis)
                {
                    const double start = static_cast<double>(cell.Low[axis]);
                    const double span = static_cast<double>(cell.High[axis]) - start;
                    if (!(span > 0.0))
                    {
                        continue;
                    }

                    std::array<uint64_t, BinCount> enterCounts{};
                    std::array<uint64_t, BinCount> exitCounts{};
                    const double invSpan = static_cast<double>(BinCount) / span;

                    for (std::size_t offset = 0; offset < indices.size(); ++offset)
                    {
                        if (Poll())
                        {
                            return false;
                        }
                        const KdTreePrimitive& p = Primitives[indices[offset]];
                        const uint32_t firstBin = std::min(
                            BinCount - 1u,
                            static_cast<uint32_t>(std::max(0.0, (static_cast<double>(p.Minimum[axis]) - start) * invSpan)));
                        const uint32_t lastBin = std::min(
                            BinCount - 1u,
                            static_cast<uint32_t>(std::max(0.0, (static_cast<double>(p.Maximum[axis]) - start) * invSpan)));
                        ++enterCounts[firstBin];
                        ++exitCounts[lastBin];
                    }

                    std::array<uint64_t, BinCount - 1> aboveTotals{};
                    uint64_t runningAbove = 0;
                    for (uint32_t rev = BinCount - 1; rev > 0; --rev)
                    {
                        runningAbove += exitCounts[rev];
                        aboveTotals[rev - 1] = runningAbove;
                    }

                    uint64_t belowCount = 0;
                    for (uint32_t cut = 0; cut < BinCount - 1; ++cut)
                    {
                        belowCount += enterCounts[cut];
                        const uint64_t aboveCount = aboveTotals[cut];
                        if (belowCount == indices.size() && aboveCount == indices.size())
                        {
                            continue;
                        }
                        const float plane = static_cast<float>(start + span * (cut + 1) / BinCount);
                        if (!(plane > cell.Low[axis] && plane < cell.High[axis]))
                        {
                            continue;
                        }
                        const uint64_t duplication = (belowCount + aboveCount > indices.size())
                            ? (belowCount + aboveCount - indices.size())
                            : 0u;
                        if (duplication > ReferenceBudget - AllocatedReferences)
                        {
                            continue;
                        }

                        BoxFloat lower = cell;
                        BoxFloat upper = cell;
                        lower.High[axis] = plane;
                        upper.Low[axis] = plane;
                        const double cost = RelativeTraversalCost
                            + (lower.Area() * belowCount + upper.Area() * aboveCount) / area;
                        if (cost < bestCost)
                        {
                            bestCost = cost;
                            bestAxis = axis;
                            bestPlane = plane;
                        }
                    }
                }

                if (bestAxis == 3)
                {
                    return MakeLeaf(nodeIndex, cell, indices);
                }

                std::vector<uint32_t> below;
                std::vector<uint32_t> above;
                below.reserve(indices.size());
                above.reserve(indices.size());
                for (std::size_t offset = 0; offset < indices.size(); ++offset)
                {
                    const uint32_t idx = indices[offset];
                    if (Primitives[idx].Minimum[bestAxis] <= bestPlane)
                    {
                        below.push_back(idx);
                    }
                    if (Primitives[idx].Maximum[bestAxis] >= bestPlane)
                    {
                        above.push_back(idx);
                    }
                }
                if (below.size() == indices.size() && above.size() == indices.size())
                {
                    return MakeLeaf(nodeIndex, cell, indices);
                }
                const uint64_t duplication = below.size() + above.size() - indices.size();
                if (duplication > ReferenceBudget - AllocatedReferences)
                {
                    return MakeLeaf(nodeIndex, cell, indices);
                }

                AllocatedReferences += duplication;
                PlannedNodes += 2;

                BoxFloat lowerCell = cell;
                BoxFloat upperCell = cell;
                lowerCell.High[bestAxis] = bestPlane;
                upperCell.Low[bestAxis] = bestPlane;

                Output.Nodes[nodeIndex].SplitAxis = bestAxis;
                Output.Nodes[nodeIndex].SplitPosition = bestPlane;
                Output.Nodes[nodeIndex].PrimitiveCount = 0;

                if (Options.Layout == TreeChildLayout::SiblingPairs)
                {
                    const uint32_t firstChild = static_cast<uint32_t>(Output.Nodes.size());
                    Output.Nodes.resize(Output.Nodes.size() + 2);
                    Output.Nodes[nodeIndex].ChildIndex = firstChild;
                    return BuildNode(firstChild, lowerCell, below, depth + 1)
                        && BuildNode(firstChild + 1, upperCell, above, depth + 1);
                }

                const uint32_t leftChild = static_cast<uint32_t>(Output.Nodes.size());
                Output.Nodes.emplace_back();
                if (!BuildNode(leftChild, lowerCell, below, depth + 1))
                {
                    return false;
                }
                const uint32_t rightChild = static_cast<uint32_t>(Output.Nodes.size());
                Output.Nodes.emplace_back();
                Output.Nodes[nodeIndex].ChildIndex = rightChild;
                return BuildNode(rightChild, upperCell, above, depth + 1);
            }
        };

        std::vector<uint32_t> indices(primitives.size());
        std::iota(indices.begin(), indices.end(), 0u);
        tree.Nodes.emplace_back();

        KdBuilder builder{
            primitives,
            options,
            cancelled,
            tree,
            error,
            outCancelled,
            refBudget,
            nodeBudget,
            static_cast<uint64_t>(primitives.size())
        };
        if (!builder.BuildNode(0, rootBox, indices, 0))
        {
            tree = {};
            return false;
        }
        return true;
    }

    bool BuildKdTreeFromGeometry(
        const SceneGeometry& geometry,
        const KdTreeOptions& options,
        const std::function<bool()>& cancelled,
        KdTreeOutput& tree,
        std::string& error,
        bool* outCancelled)
    {
        std::vector<KdTreePrimitive> primitives;
        if (!CollectGeometryPrimitives(geometry, cancelled, primitives, error, outCancelled))
        {
            tree = {};
            return false;
        }
        return BuildKdTree(primitives, options, cancelled, tree, error, outCancelled);
    }

    bool BuildBih(
        const std::vector<BihPrimitive>& primitives,
        const BihOptions& options,
        const std::function<bool()>& cancelled,
        BihOutput& tree,
        std::string& error,
        bool* outCancelled)
    {
        tree = {};
        if (outCancelled != nullptr)
        {
            *outCancelled = false;
        }
        if (cancelled && cancelled())
        {
            if (outCancelled != nullptr)
            {
                *outCancelled = true;
            }
            error = "BIH construction was cancelled.";
            return false;
        }
        if (primitives.size() >= InvalidRayPrimitiveIndex)
        {
            error = "BIH exceeds 32-bit primitive indexing.";
            return false;
        }
        if (primitives.empty())
        {
            return true;
        }

        BoxFloat rootBox;
        for (std::size_t index = 0; index < primitives.size(); ++index)
        {
            if ((index % PollPeriod) == 0 && cancelled && cancelled())
            {
                if (outCancelled != nullptr)
                {
                    *outCancelled = true;
                }
                error = "BIH construction was cancelled.";
                return false;
            }
            if (!ValidBoundsPair(primitives[index].Minimum, primitives[index].Maximum))
            {
                error = "Invalid primitive bounds in BIH construction.";
                return false;
            }
            rootBox.IncludeBox(primitives[index].Minimum, primitives[index].Maximum);
        }
        if (options.ExpandRootOutward)
        {
            rootBox.ExpandOutward();
        }
        tree.Minimum = rootBox.Low;
        tree.Maximum = rootBox.High;

        std::vector<uint32_t> order(primitives.size());
        std::iota(order.begin(), order.end(), 0u);
        tree.References.reserve(primitives.size());
        tree.Nodes.emplace_back();

        struct BihBuilder
        {
            const std::vector<BihPrimitive>& Primitives;
            const BihOptions& Options;
            const std::function<bool()>& Cancelled;
            std::vector<uint32_t>& Order;
            BihOutput& Output;
            std::string& Error;
            bool* CancelledFlag;
            std::size_t Operations = 0;

            bool Poll()
            {
                ++Operations;
                if ((Operations % PollPeriod) == 0 && Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "BIH construction was cancelled.";
                    return true;
                }
                return false;
            }

            bool MakeLeaf(uint32_t nodeIndex, const BoxFloat& cell, uint32_t begin, uint32_t end)
            {
                Output.Nodes[nodeIndex].Minimum = cell.Low;
                Output.Nodes[nodeIndex].Maximum = cell.High;
                Output.Nodes[nodeIndex].Axis = 3;
                Output.Nodes[nodeIndex].FirstReference = static_cast<uint32_t>(Output.References.size());
                Output.Nodes[nodeIndex].PrimitiveCount = end - begin;
                for (uint32_t index = begin; index < end; ++index)
                {
                    if (Poll())
                    {
                        return false;
                    }
                    Output.References.push_back(Primitives[Order[index]].Reference);
                }
                return true;
            }

            bool BuildNode(uint32_t nodeIndex, const BoxFloat& cell, uint32_t begin, uint32_t end, uint32_t depth)
            {
                if (Cancelled && Cancelled())
                {
                    if (CancelledFlag != nullptr)
                    {
                        *CancelledFlag = true;
                    }
                    Error = "BIH construction was cancelled.";
                    return false;
                }

                Output.Nodes[nodeIndex].Minimum = cell.Low;
                Output.Nodes[nodeIndex].Maximum = cell.High;

                const uint32_t count = end - begin;
                if (count <= Options.LeafPrimitiveLimit
                    || depth >= Options.MaxDepth
                    || Output.Nodes.size() + 2 > Options.MaxNodes)
                {
                    return MakeLeaf(nodeIndex, cell, begin, end);
                }

                // Always choose the axis with the widest centroid spread so elongated
                // side-by-side primitives never degenerate into 100%-overlapping planes.
                std::array<double, 3> cMin{
                    std::numeric_limits<double>::max(),
                    std::numeric_limits<double>::max(),
                    std::numeric_limits<double>::max()
                };
                std::array<double, 3> cMax{
                    std::numeric_limits<double>::lowest(),
                    std::numeric_limits<double>::lowest(),
                    std::numeric_limits<double>::lowest()
                };
                for (uint32_t index = begin; index < end; ++index)
                {
                    if (Poll())
                    {
                        return false;
                    }
                    const BihPrimitive& p = Primitives[Order[index]];
                    for (uint32_t axis = 0; axis < AxisCount; ++axis)
                    {
                        const double center = (static_cast<double>(p.Minimum[axis]) + p.Maximum[axis]) * 0.5;
                        cMin[axis] = std::min(cMin[axis], center);
                        cMax[axis] = std::max(cMax[axis], center);
                    }
                }

                uint32_t splitAxis = 0;
                for (uint32_t axis = 1; axis < AxisCount; ++axis)
                {
                    if (cMax[axis] - cMin[axis] > cMax[splitAxis] - cMin[splitAxis])
                    {
                        splitAxis = axis;
                    }
                }
                if (!(cMax[splitAxis] > cMin[splitAxis]))
                {
                    return MakeLeaf(nodeIndex, cell, begin, end);
                }

                const double midpoint = (cMin[splitAxis] + cMax[splitAxis]) * 0.5;
                const std::vector<uint32_t>::iterator firstIt = Order.begin() + begin;
                const std::vector<uint32_t>::iterator lastIt = Order.begin() + end;
                std::vector<uint32_t>::iterator midIt = std::partition(
                    firstIt,
                    lastIt,
                    [&](uint32_t idx)
                    {
                        const double center = (static_cast<double>(Primitives[idx].Minimum[splitAxis])
                            + Primitives[idx].Maximum[splitAxis]) * 0.5;
                        return center < midpoint;
                    });
                if (midIt == firstIt || midIt == lastIt)
                {
                    midIt = firstIt + count / 2;
                    std::nth_element(
                        firstIt,
                        midIt,
                        lastIt,
                        [&](uint32_t a, uint32_t b)
                        {
                            const double ca = (static_cast<double>(Primitives[a].Minimum[splitAxis])
                                + Primitives[a].Maximum[splitAxis]) * 0.5;
                            const double cb = (static_cast<double>(Primitives[b].Minimum[splitAxis])
                                + Primitives[b].Maximum[splitAxis]) * 0.5;
                            return ca == cb ? a < b : ca < cb;
                        });
                }

                const uint32_t middle = static_cast<uint32_t>(midIt - Order.begin());
                float leftMaximum = std::numeric_limits<float>::lowest();
                float rightMinimum = std::numeric_limits<float>::max();
                for (uint32_t index = begin; index < middle; ++index)
                {
                    leftMaximum = std::max(leftMaximum, Primitives[Order[index]].Maximum[splitAxis]);
                }
                for (uint32_t index = middle; index < end; ++index)
                {
                    rightMinimum = std::min(rightMinimum, Primitives[Order[index]].Minimum[splitAxis]);
                }
                leftMaximum = std::min(cell.High[splitAxis], leftMaximum);
                rightMinimum = std::max(cell.Low[splitAxis], rightMinimum);

                BoxFloat leftCell = cell;
                BoxFloat rightCell = cell;
                leftCell.High[splitAxis] = leftMaximum;
                rightCell.Low[splitAxis] = rightMinimum;

                Output.Nodes[nodeIndex].Axis = splitAxis;
                Output.Nodes[nodeIndex].LeftMaximum = leftMaximum;
                Output.Nodes[nodeIndex].RightMinimum = rightMinimum;
                Output.Nodes[nodeIndex].PrimitiveCount = 0;

                if (Options.Layout == TreeChildLayout::SiblingPairs)
                {
                    const uint32_t firstChild = static_cast<uint32_t>(Output.Nodes.size());
                    Output.Nodes.resize(Output.Nodes.size() + 2);
                    Output.Nodes[nodeIndex].ChildIndex = firstChild;
                    return BuildNode(firstChild, leftCell, begin, middle, depth + 1)
                        && BuildNode(firstChild + 1, rightCell, middle, end, depth + 1);
                }

                const uint32_t leftChild = static_cast<uint32_t>(Output.Nodes.size());
                Output.Nodes.emplace_back();
                if (!BuildNode(leftChild, leftCell, begin, middle, depth + 1))
                {
                    return false;
                }
                const uint32_t rightChild = static_cast<uint32_t>(Output.Nodes.size());
                Output.Nodes.emplace_back();
                Output.Nodes[nodeIndex].ChildIndex = rightChild;
                return BuildNode(rightChild, rightCell, middle, end, depth + 1);
            }
        };

        BihBuilder builder{ primitives, options, cancelled, order, tree, error, outCancelled };
        if (!builder.BuildNode(0, rootBox, 0, static_cast<uint32_t>(primitives.size()), 0))
        {
            tree = {};
            return false;
        }
        return true;
    }

    bool BuildBihFromGeometry(
        const SceneGeometry& geometry,
        const BihOptions& options,
        const std::function<bool()>& cancelled,
        BihOutput& tree,
        std::string& error,
        bool* outCancelled)
    {
        std::vector<BihPrimitive> primitives;
        if (!CollectGeometryPrimitives(geometry, cancelled, primitives, error, outCancelled))
        {
            tree = {};
            return false;
        }
        return BuildBih(primitives, options, cancelled, tree, error, outCancelled);
    }
} // namespace Arvo::RayTracing::HostBuilders
