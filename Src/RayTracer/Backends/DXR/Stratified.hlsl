// A keyed permutation on the next power of two keeps the two axes of
// different sample domains from sharing the same low-bit strata. Cycle
// walking preserves the bijection for ragged grids and prime counts.
float2 StratifiedSample(SampleContext context, uint dimension)
{
    const float OneMinusEpsilon = 1.0f - 1.0f / 16777216.0f;
    const uint count = context.SampleCount;
    const uint key = Hash(context.PixelSeed ^ dimension);
    uint mask = count - 1u;
    mask |= mask >> 1u;
    mask |= mask >> 2u;
    mask |= mask >> 4u;
    mask |= mask >> 8u;
    mask |= mask >> 16u;
    uint stratum = context.SampleIndex;
    [loop] do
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
    const uint rows = uint(sqrt(float(count))), columns = count / rows;
    const uint wideCells = (count % rows) * (columns + 1u);
    const bool wide = stratum < wideCells;
    const uint rowColumns = columns + (wide ? 1u : 0u);
    const uint offset = wide ? stratum : stratum - wideCells;
    const uint preceding = (wide ? 0u : wideCells) + (offset / rowColumns) * rowColumns;
    const uint counter = (context.PixelSeed + context.SampleIndex * SampleSeedMultiplier) ^ dimension;
    return min(float2(OneMinusEpsilon, OneMinusEpsilon), float2((float(offset % rowColumns) + Random01(counter)) / rowColumns,
        (float(preceding) + Random01(counter ^ SecondDimensionScramble) * rowColumns) / count));
}
