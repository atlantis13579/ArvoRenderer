#pragma once
#include <cuda_runtime.h>
namespace ArvoCudaEndpoint
{
// Data ABI only. float3 occupies 12 bytes; each scalar completes a 16-byte lane.
constexpr unsigned Directional = 0, Point = 1, Rectangle = 2, Environment = 3, Triangle = 4, Sphere = 5;
struct alignas(16) PackedEmitter
{
    float3 Origin;
    unsigned Kind;
    float3 Direction;
    float Width;
    float3 Strength;
    float Height;
    float3 BackgroundTop;
    unsigned Primitive;
    float3 BackgroundBottom;
    unsigned SourceIndex;
    float3 AxisX;
    unsigned Instance;
    float3 AxisY;
    unsigned Flags;
    float3 AxisZ;
    float SelectionCdf;
    float2 TexCoord0, TexCoord1, TexCoord2;
    unsigned MaterialIndex;
    float SelectionProbability;
};
} // namespace ArvoCudaEndpoint

// Analytic groups precede the optional environment. The geometry suffix is
// ordered by virtual primitive ID even across instances and mixed shape types.
__device__ inline unsigned EmitterGroupBegin(const ArvoCudaEndpoint::PackedEmitter* sources, unsigned count, unsigned group)
{
    unsigned first = 0, last = count;
    while (first < last)
    {
        const unsigned middle = first + (last - first) / 2;
        if (sources[middle].Kind < group)
        {
            first = middle + 1;
        }
        else
        {
            last = middle;
        }
    }
    return first;
}

__device__ inline unsigned LookupEmitter(const ArvoCudaEndpoint::PackedEmitter* sources, unsigned count, bool environment, unsigned primitive)
{
    if (environment)
    {
        const unsigned index = EmitterGroupBegin(sources, count, ArvoCudaEndpoint::Environment);
        if (index < count && sources[index].Kind == ArvoCudaEndpoint::Environment)
        {
            return index;
        }
        return ~0u;
    }
    if (primitive == ~0u)
    {
        return ~0u;
    }
    unsigned first = 0, last = count;
    while (first < last)
    {
        const unsigned middle = first + (last - first) / 2;
        const unsigned id = sources[middle].Primitive;
        if (id == primitive)
        {
            return middle;
        }
        if (id == ~0u || id < primitive)
        {
            first = middle + 1;
        }
        else
        {
            last = middle;
        }
    }
    return ~0u;
}
