#include "EmitterData.metal"
// Native Metal CDF inversion. Keep the discrete source mass separate from
// conditional area and direction densities in emission and path-space MIS.
constant uint MaximumUniformSources = 1u << 24;
constant uint InvalidSourceSelection = 0xffffffffu;
struct EmitterSelection { uint Index; float Probability; };
EmitterSelection SelectEmitter(device const PackedEmitter* sources, uint count, float variate)
{
    EmitterSelection result{InvalidSourceSelection, 0};
    if (count == 0 || count > MaximumUniformSources || !(variate >= 0 && variate < 1))
    {
        return result;
    }
    uint lower = 0, upper = count;
    while (lower < upper)
    {
        const uint middle = lower + (upper - lower) / 2;
        if (variate < sources[middle].SelectionCdf)
        {
            upper = middle;
        }
        else
        {
            lower = middle + 1;
        }
    }
    if (lower < count)
    {
        result.Index = lower;
        result.Probability = sources[lower].SelectionProbability;
    }
    return result;
}
float EmitterProbability(device const PackedEmitter* sources, uint count, uint index)
{
    if (count > MaximumUniformSources || index >= count)
    {
        return 0;
    }
    return sources[index].SelectionProbability;
}
