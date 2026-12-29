#include "RayTracer/Backends/CPU/CpuTransport.h"
#include <cmath>
#include <algorithm>

namespace Arvo::RayTracing::Cpu
{
// A keyed permutation on the next power of two keeps the two axes of
// different sample domains from sharing the same low-bit strata. Cycle
// walking preserves the bijection for ragged grids and prime counts.
Float2 StratifiedSample(const SampleContext& context, uint32_t dimension)
{
    constexpr float OneMinusEpsilon = 1.0f - 1.0f / 16777216.0f;
    const uint32_t count = context.SampleCount;
    const uint32_t key = Hash(context.PixelSeed ^ dimension);
    uint32_t mask = count - 1u;
    mask |= mask >> 1u;
    mask |= mask >> 2u;
    mask |= mask >> 4u;
    mask |= mask >> 8u;
    mask |= mask >> 16u;
    uint32_t stratum = context.SampleIndex;
    do
    {
        stratum = (stratum + key) & mask;
        stratum ^= stratum >> 8u;
        stratum = ((stratum ^ (stratum >> 4u)) * 0x85ebca6bu) & mask;
        stratum ^= stratum >> 2u;
        stratum = ((stratum ^ (key >> 16u)) * 0xc2b2ae35u) & mask;
        stratum ^= stratum >> 1u;
        stratum = (stratum * 0x9e3779b9u + (key >> 8u)) & mask;
        stratum ^= stratum >> 5u;
        stratum ^= stratum >> 3u;
    } while (stratum >= count);
    const uint32_t rows = static_cast<uint32_t>(std::sqrt(static_cast<float>(count)));
    const uint32_t columns = count / rows, wideRows = count % rows;
    const uint32_t wideCells = wideRows * (columns + 1u);
    const bool wide = stratum < wideCells;
    const uint32_t rowColumns = columns + (wide ? 1u : 0u);
    const uint32_t offset = wide ? stratum : stratum - wideCells;
    const uint32_t row = offset / rowColumns, column = offset % rowColumns;
    const uint32_t precedingCells = (wide ? 0u : wideCells) + row * rowColumns;
    const uint32_t seed = (context.PixelSeed + context.SampleIndex * SampleSeedMultiplier) ^ dimension;
    return {std::min(OneMinusEpsilon, (static_cast<float>(column) + Random01(seed)) / rowColumns),
        std::min(OneMinusEpsilon, (static_cast<float>(precedingCells) + Random01(seed ^ SecondDimensionScramble) * rowColumns) / count)};
}
}
