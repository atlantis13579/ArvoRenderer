#pragma once
// DXR source upload schema. Catalog slot, scene source index and virtual
// primitive ID are distinct. See Renderer/EmitterData.h for the host layout.
static const uint PackedEmitterDirectional = 0, PackedEmitterPoint = 1, PackedEmitterRectangle = 2;
static const uint PackedEmitterEnvironment = 3, PackedEmitterTriangle = 4, PackedEmitterSphere = 5;
struct PackedEmitter
{
    float3 Origin;
    uint Kind;
    float3 Direction;
    float Width;
    float3 Strength;
    float Height;
    float3 BackgroundTop;
    uint Primitive;
    float3 BackgroundBottom;
    uint SourceIndex;
    float3 AxisX;
    uint Instance;
    float3 AxisY;
    uint Flags;
    float3 AxisZ;
    float SelectionCdf;
    float2 TexCoord0, TexCoord1, TexCoord2;
    uint MaterialIndex;
    float SelectionProbability;
};

// Analytic groups precede the optional environment. The geometry suffix is
// ordered by virtual primitive ID even across instances and mixed shape types.
uint EmitterGroupBegin(StructuredBuffer<PackedEmitter> sources, uint count, uint group)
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

uint LookupEmitter(StructuredBuffer<PackedEmitter> sources, uint count, bool environment, uint primitive)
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
