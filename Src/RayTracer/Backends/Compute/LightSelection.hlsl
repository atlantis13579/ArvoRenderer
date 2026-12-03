#include "EmitterData.hlsl"
// Native source CDF inversion. Emission divides by this discrete PMF;
// path-space MIS multiplies by the same stored interval probability.
// PBRT 4e, "Light Sampling": https://pbr-book.org/4ed/Light_Sources/Light_Sampling
static const uint MaximumUniformEmitterCount = 1u << 24;
static const uint InvalidSelectedEmitter = 0xffffffffu;
struct EmitterSelection { uint Index; float Probability; };
EmitterSelection SelectEmitter(StructuredBuffer<PackedEmitter> sources, uint count, float variate)
{
    EmitterSelection result;
    result.Index = InvalidSelectedEmitter;
    result.Probability = 0;
    if (count == 0 || count > MaximumUniformEmitterCount || !(variate >= 0 && variate < 1))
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
float EmitterProbability(StructuredBuffer<PackedEmitter> sources, uint count, uint index)
{
    if (count > MaximumUniformEmitterCount || index >= count)
    {
        return 0;
    }
    return sources[index].SelectionProbability;
}
