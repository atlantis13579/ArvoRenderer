#pragma once
// packed_float3 is essential: ordinary MSL float3 would not fit beside the
// scalar in each 16-byte lane. This is the Renderer/EmitterData.h upload ABI.
constant uint PackedEmitterDirectional = 0, PackedEmitterPoint = 1, PackedEmitterRectangle = 2;
constant uint PackedEmitterEnvironment = 3, PackedEmitterTriangle = 4, PackedEmitterSphere = 5;
struct PackedEmitter
{
    packed_float3 Origin;
    uint Kind;
    packed_float3 Direction;
    float Width;
    packed_float3 Strength;
    float Height;
    packed_float3 BackgroundTop;
    uint Primitive;
    packed_float3 BackgroundBottom;
    uint SourceIndex;
    packed_float3 AxisX;
    uint Instance;
    packed_float3 AxisY;
    uint Flags;
    packed_float3 AxisZ;
    float SelectionCdf;
    float2 TexCoord0, TexCoord1, TexCoord2;
    uint MaterialIndex;
    float SelectionProbability;
};

// Analytic groups precede the optional environment. The geometry suffix is
// ordered by virtual primitive ID even across instances and mixed shape types.
inline uint EmitterGroupBegin(device const PackedEmitter* sources, uint count, uint group)
{
    uint first = 0, last = count;
    while (first < last)
    {
        const uint middle = first + (last - first) / 2;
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

inline uint LookupEmitter(device const PackedEmitter* sources, uint count, bool environment, uint primitive)
{
    if (environment)
    {
        const uint index = EmitterGroupBegin(sources, count, PackedEmitterEnvironment);
        if (index < count && sources[index].Kind == PackedEmitterEnvironment)
        {
            return index;
        }
        return ~0u;
    }
    if (primitive == ~0u)
    {
        return ~0u;
    }
    uint first = 0, last = count;
    while (first < last)
    {
        const uint middle = first + (last - first) / 2;
        const uint id = sources[middle].Primitive;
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
