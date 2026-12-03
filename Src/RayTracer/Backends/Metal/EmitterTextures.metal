#ifndef ARVO_EMITTER_TEXTURES
#define ARVO_EMITTER_TEXTURES
#include "EmitterData.metal"
bool IsSurfaceEmitter(PackedEmitter source)
{
    return source.Kind == PackedEmitterTriangle || source.Kind == PackedEmitterSphere;
}
float2 EmitterTexCoord(PackedEmitter source, float2 variates)
{
    float2 uv;
    if (source.Kind == PackedEmitterTriangle)
    {
        const float root = sqrt(variates.x);
        uv = source.TexCoord0 * (1 - root) + source.TexCoord1 * (root * (1 - variates.y)) +
             source.TexCoord2 * (root * variates.y);
    }
    else
    {
        uv = float2(0.5f + variates.y, 1 - acos(clamp(1 - 2 * variates.x, -1.0f, 1.0f)) / 3.14159265358979323846f);
    }
    return uv;
}
float EmitterOpacity(SurfaceTextureView scene, PackedEmitter source, float2 variates)
{
    return SurfaceOpacity(scene, source.MaterialIndex, EmitterTexCoord(source, variates));
}
float3 EmitterTextureScale(SurfaceTextureView scene, PackedEmitter source, float2 variates)
{
    return SurfaceEmissionModulation(scene, source.MaterialIndex, EmitterTexCoord(source, variates));
}
float3 EmitterHitValue(SurfaceTextureView scene, PackedEmitter source, float2 uv, uint hasTexCoord)
{
    return float3(source.Strength) * (hasTexCoord != 0 ?
        SurfaceEmissionModulation(scene, source.MaterialIndex, uv) : float3(1));
}
#endif
