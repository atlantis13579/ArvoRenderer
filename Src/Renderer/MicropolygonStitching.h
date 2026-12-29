#pragma once

#include "Renderer/MicropolygonData.h"
#include "Renderer/RayTracing.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace Arvo::RayTracing::MicropolygonData
{
// A directed side is encoded as 3 * patch + local edge. Every incident
// side of a non-manifold edge uses the same finest grid.
struct EdgeLevels
{
    std::vector<uint32_t> EdgeIds;
    std::vector<uint32_t> FinestSide;

    void Balance(std::vector<uint32_t>& levels)
    {
        bool changed;
        do
        {
            changed = false;
            for (uint32_t side = 0; side < EdgeIds.size(); ++side)
            {
                uint32_t& finest = FinestSide[EdgeIds[side]];
                if ((levels[side / 3] & LevelMask) > (levels[finest / 3] & LevelMask))
                {
                    finest = side;
                }
            }
            for (uint32_t side = 0; side < EdgeIds.size(); ++side)
            {
                const uint32_t target = levels[FinestSide[EdgeIds[side]] / 3] & LevelMask;
                uint32_t& word = levels[side / 3];
                if ((word & LevelMask) + 1 < target)
                {
                    word = target - 1;
                    changed = true;
                }
            }
        } while (changed);
    }

    uint32_t Neighbor(uint32_t side) const
    {
        return FinestSide[EdgeIds[side]];
    }
};

inline uint32_t BoundaryTriangle(const Range& range, uint32_t edge, uint32_t sample)
{
    // The upright triangle at (row, column) starts at row * (2n - row) + 2 * column.
    const uint32_t n = range.Segments;
    const uint32_t row = edge == 0 ? sample : edge == 1 ? n - 1 - sample : 0;
    const uint32_t column = edge == 0 ? 0 : edge == 1 ? sample : n - 1 - sample;
    return range.First + row * (2 * n - row) + 2 * column;
}

struct EdgeSplit
{
    uint32_t Triangle, Edge;
    Float4 Position;
};

inline void CollectSplits(std::vector<EdgeSplit>& splits, uint32_t patch, const EdgeLevels& levels,
                          const std::vector<Patch>& patches, const std::vector<Range>& ranges,
                          const std::vector<uint32_t>& words)
{
    splits.clear();
    const Range& coarse = ranges[patch];
    for (uint32_t edge = 0; edge < 3; ++edge)
    {
        const uint32_t side = levels.Neighbor(3 * patch + edge);
        const Range& fine = ranges[side / 3];
        if (fine.Segments <= coarse.Segments)
        {
            continue;
        }
        const UInt4 a = patches[patch].CornerIds, b = patches[side / 3].CornerIds;
        const uint32_t left[]{a.X, a.Y, a.Z}, right[]{b.X, b.Y, b.Z};
        const bool reverse = left[edge] != right[side % 3];
        for (uint32_t i = 0; i < coarse.Segments; ++i)
        {
            const uint32_t sample = 2 * (reverse ? coarse.Segments - i - 1 : i) + 1;
            const uint32_t index = BoundaryTriangle(fine, side % 3, sample);
            OutputTriangle source;
            std::memcpy(&source, words.data() + size_t(index) * OutputTriangleWords, sizeof(source));
            splits.push_back({BoundaryTriangle(coarse, edge, i), edge, source.Corners[side % 3].Position});
        }
    }
    std::sort(splits.begin(), splits.end(), [](const EdgeSplit& a, const EdgeSplit& b) {
        return a.Triangle < b.Triangle;
    });
}

inline Float4 Average(Float4 a, Float4 b)
{
    return {a.X * 0.5f + b.X * 0.5f, a.Y * 0.5f + b.Y * 0.5f,
            a.Z * 0.5f + b.Z * 0.5f, a.W * 0.5f + b.W * 0.5f};
}

// Copy the displaced position bit for bit. Interpolate the coarse side's
// attributes independently so that normals, colors and UV seams remain local.
template<class Emit>
void Stitch(const OutputTriangle& triangle, const EdgeSplit* splits, size_t count, const Emit& emit)
{
    Vertex mid[3];
    uint32_t mask = 0;
    for (size_t i = 0; i < count; ++i)
    {
        const uint32_t edge = splits[i].Edge;
        const Vertex& a = triangle.Corners[edge];
        const Vertex& b = triangle.Corners[(edge + 1) % 3];
        const Float4 n = Average(a.Normal, b.Normal);
        const Float3 normal = Normalize(Float3{n.X, n.Y, n.Z});
        mid[edge] = {splits[i].Position, {normal.X, normal.Y, normal.Z, 0},
                     Average(a.Color, b.Color), Average(a.TexCoord, b.TexCoord)};
        mask |= 1u << edge;
    }
    if (count == 3)
    {
        for (uint32_t i = 0; i < 3; ++i)
        {
            emit(OutputTriangle{{triangle.Corners[i], mid[i], mid[(i + 2) % 3]}});
        }
        emit(OutputTriangle{{mid[0], mid[1], mid[2]}});
        return;
    }
    // Rotate two marked sides into AB and BC.
    const uint32_t i = count == 1 ? splits[0].Edge : mask == 3 ? 0 : mask == 6 ? 1 : 2;
    const uint32_t j = (i + 1) % 3;
    const Vertex& a = triangle.Corners[i];
    const Vertex& b = triangle.Corners[j];
    const Vertex& c = triangle.Corners[(i + 2) % 3];
    emit(OutputTriangle{{a, mid[i], c}});
    if (count == 1)
    {
        emit(OutputTriangle{{mid[i], b, c}});
    }
    else
    {
        emit(OutputTriangle{{mid[i], b, mid[j]}});
        emit(OutputTriangle{{mid[i], mid[j], c}});
    }
}
}
