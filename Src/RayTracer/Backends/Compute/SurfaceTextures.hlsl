#ifndef ARVO_COMPUTE_SURFACE_TEXTURES
#define ARVO_COMPUTE_SURFACE_TEXTURES
// Filter radiance after sRGB decoding; data maps retain linear UNORM channels.
float4 SurfaceTextureSample(uint index, float2 uv, bool radiance)
{
    if (index >= TextureCount || !all(isfinite(uv)))
    {
        return 1.0f.xxxx;
    }
    const uint width = Textures[index].Width;
    const uint height = Textures[index].Height;
    if (width == 0 || height == 0)
    {
        return 1.0f.xxxx;
    }
    const float2 position = frac(float2(uv.x, 1 - uv.y)) * float2(width, height) - 0.5f;
    const int2 base = int2(floor(position));
    const float2 blend = frac(position);
    float4 value = 0;
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            const uint x = uint((base.x + column + int(width)) % int(width));
            const uint y = uint((base.y + row + int(height)) % int(height));
            const float4 texel = radiance ? float4(TextureReadRadiance(TextureTexels, Textures[index].OffsetTexels +
                (y * width + x) * TextureWordStride(Textures[index].Format), Textures[index].Format), 1)
                : TextureReadData(TextureTexels, Textures[index].OffsetTexels +
                (y * width + x) * TextureWordStride(Textures[index].Format), Textures[index].Format);
            const float weight = (column != 0 ? blend.x : 1 - blend.x) *
                                 (row != 0 ? blend.y : 1 - blend.y);
            value += texel * weight;
        }
    }
    return value;
}

float4 SurfaceDataTexture(uint index, float2 uv)
{
    return SurfaceTextureSample(index, uv, false);
}
float3 SurfaceEmissionTexture(uint index, float2 uv)
{
    return SurfaceTextureSample(index, uv, true).rgb;
}
float3 SurfaceEmissionValue(PackedMaterial material, float2 uv, uint hasTexCoord)
{
    return material.Emission.xyz * (hasTexCoord != 0 ?
        SurfaceEmissionTexture(material.EmissionTextureIndex, uv) : float3(1, 1, 1));
}

PackedMaterial ApplyEmissionTexture(PackedMaterial material, float2 uv, uint hasTexCoord)
{
    material.Emission.xyz = SurfaceEmissionValue(material, uv, hasTexCoord);
    return material;
}

float3 SurfaceEmissionModulation(uint index, float2 uv)
{
    return index < MaterialCount ? SurfaceEmissionTexture(Materials[index].EmissionTextureIndex, uv) : float3(1, 1, 1);
}

float SurfaceOpacity(uint materialIndex, float2 uv)
{
    if (materialIndex >= MaterialCount)
    {
        return 1;
    }
    const PackedMaterial material = Materials[materialIndex];
    const float alpha = clamp(material.Opacity * SurfaceDataTexture(material.DiffuseTextureIndex, uv).w *
                              SurfaceDataTexture(material.OpacityTextureIndex, uv).x, 0.0f, 1.0f);
    return material.AlphaCutoff > 0 ? float(alpha >= material.AlphaCutoff) : alpha;
}

bool SurfaceCovered(uint materialIndex, float2 uv, float3 origin, float3 direction, float distance)
{
    const float alpha = SurfaceOpacity(materialIndex, uv);
    if (alpha >= 1)
    {
        return true;
    }
    if (!(alpha > 0))
    {
        return false;
    }
    const float3 hitPoint = origin + direction * distance;
    const float values[5] = {
        floor(hitPoint.x * 65536.0f + 0.5f),
        floor(hitPoint.y * 65536.0f + 0.5f),
        floor(hitPoint.z * 65536.0f + 0.5f),
        floor(uv.x * 1048576.0f + 0.5f),
        floor(uv.y * 1048576.0f + 0.5f)};
    uint hash = 2166136261u;
    for (uint component = 0; component < 5; ++component)
    {
        const uint bits = values[component] == 0 ? 0u : asuint(values[component]);
        hash = (hash ^ bits) * 16777619u;
    }
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16;
    return float(hash & 0xffffffu) * (1.0f / 16777216) < alpha;
}

float3 SurfaceMappedNormal(uint materialIndex, float2 uv, float3 normal, float3 tangent, float3 bitangent)
{
    if (materialIndex >= MaterialCount)
    {
        return normal;
    }
    const PackedMaterial material = Materials[materialIndex];
    if (material.NormalTextureIndex >= TextureCount)
    {
        return normal;
    }
    if (Textures[material.NormalTextureIndex].Width == 0 ||
        Textures[material.NormalTextureIndex].Height == 0)
    {
        return normal;
    }
    tangent -= normal * dot(normal, tangent);
    if (dot(tangent, tangent) <= 1.0e-20f)
    {
        return normal;
    }
    tangent = normalize(tangent);
    bitangent = cross(normal, tangent) * (dot(cross(normal, tangent), bitangent) < 0 ? -1 : 1);
    const float3 texel = SurfaceDataTexture(material.NormalTextureIndex, uv).xyz * 2 - 1;
    const float3 mapped = tangent * (texel.x * material.NormalScale) +
                          bitangent * (texel.y * material.NormalScale) + normal * texel.z;
    return dot(mapped, mapped) > 1.0e-20f ? normalize(mapped) : normal;
}
#include "EnvironmentMap.hlsl"
#endif
