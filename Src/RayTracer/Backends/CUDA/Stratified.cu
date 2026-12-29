// A keyed permutation on the next power of two keeps the two axes of
// different sample domains from sharing the same low-bit strata. Cycle
// walking preserves the bijection for ragged grids and prime counts.
__device__ float2 StratifiedSample(SampleContext context, unsigned int dimension)
{
    constexpr float OneMinusEpsilon = 1.0f - 1.0f / 16777216.0f;
    const unsigned int count = context.SampleCount;
    const unsigned int key = Hash(context.PixelSeed ^ dimension);
    unsigned int mask = count - 1u;
    mask |= mask >> 1u;
    mask |= mask >> 2u;
    mask |= mask >> 4u;
    mask |= mask >> 8u;
    mask |= mask >> 16u;
    unsigned int stratum = context.SampleIndex;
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
    const unsigned int rows = static_cast<unsigned int>(sqrtf(static_cast<float>(count)));
    const unsigned int columns = count / rows;
    const unsigned int wideCells = (count % rows) * (columns + 1u);
    const bool wide = stratum < wideCells;
    const unsigned int rowColumns = columns + (wide ? 1u : 0u);
    const unsigned int offset = wide ? stratum : stratum - wideCells;
    const unsigned int row = offset / rowColumns, column = offset % rowColumns;
    const unsigned int preceding = (wide ? 0u : wideCells) + row * rowColumns;
    const unsigned int seed = (context.PixelSeed + context.SampleIndex * SampleSeedMultiplier) ^ dimension;
    return make_float2(fminf(OneMinusEpsilon, (column + Random01(seed)) / rowColumns),
        fminf(OneMinusEpsilon, (preceding + Random01(seed ^ SecondDimensionScramble) * rowColumns) / count));
}
