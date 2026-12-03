#include "EmitterData.cuh"
namespace ArvoCudaSelection
{
// Native CUDA source CDF. The stored interval mass is used by both emission
// throughput and endpoint MIS, including null samples without resampling.
constexpr unsigned MaximumSources = 1u << 24;
constexpr unsigned InvalidSource = 0xffffffffu;
struct Selection { unsigned Index; float Probability; };
__device__ Selection Select(const ArvoCudaEndpoint::PackedEmitter* sources, unsigned count, float u)
{
    Selection result{InvalidSource, 0};
    if (!count || count > MaximumSources || !(u >= 0 && u < 1))
    {
        return result;
    }
    unsigned lower = 0, upper = count;
    while (lower < upper)
    {
        const unsigned middle = lower + (upper - lower) / 2;
        if (u < sources[middle].SelectionCdf)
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
__device__ float Probability(const ArvoCudaEndpoint::PackedEmitter* sources, unsigned count, unsigned index)
{
    if (count > MaximumSources || index >= count)
    {
        return 0;
    }
    return sources[index].SelectionProbability;
}
} // namespace ArvoCudaSelection
