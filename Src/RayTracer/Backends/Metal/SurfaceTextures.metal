#ifndef ARVO_METAL_SURFACE_TEXTURES
#define ARVO_METAL_SURFACE_TEXTURES
// Filter radiance after sRGB decoding; data maps retain linear UNORM channels.
float4 SurfaceTextureSample(SurfaceTextureView scene, uint index, float2 uv, bool radiance)
{
    if (index >= scene.TextureCount || !all(isfinite(uv)))
    {
        return float4(1);
    }
    const uint width = scene.Textures[index].Width;
    const uint height = scene.Textures[index].Height;
    if (width == 0 || height == 0)
    {
        return float4(1);
    }
    const float2 position = fract(float2(uv.x, 1 - uv.y)) * float2(width, height) - 0.5f;
    const int2 base = int2(floor(position));
    const float2 blend = fract(position);
    float4 value = 0;
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            const uint x = uint((base.x + column + int(width)) % int(width));
            const uint y = uint((base.y + row + int(height)) % int(height));
            const float4 texel = radiance ? float4(TextureReadRadiance(scene.TextureTexels, scene.Textures[index].OffsetTexels +
                (y * width + x) * TextureWordStride(scene.Textures[index].Format), scene.Textures[index].Format), 1)
                : TextureReadData(scene.TextureTexels, scene.Textures[index].OffsetTexels +
                (y * width + x) * TextureWordStride(scene.Textures[index].Format), scene.Textures[index].Format);
            const float weight = (column != 0 ? blend.x : 1 - blend.x) *
                                 (row != 0 ? blend.y : 1 - blend.y);
            value += texel * weight;
        }
    }
    return value;
}

float4 SurfaceDataTexture(SurfaceTextureView scene, uint index, float2 uv)
{
    return SurfaceTextureSample(scene, index, uv, false);
}
float3 SurfaceEmissionTexture(SurfaceTextureView scene, uint index, float2 uv)
{
    return SurfaceTextureSample(scene, index, uv, true).rgb;
}
float3 SurfaceEmissionValue(SurfaceTextureView scene, PackedMaterial material, float2 uv, uint hasTexCoord)
{
    return material.Emission.xyz * (hasTexCoord != 0 ?
        SurfaceEmissionTexture(scene, material.EmissionTextureIndex, uv) : float3(1, 1, 1));
}

PackedMaterial ApplyEmissionTexture(SurfaceTextureView scene, PackedMaterial material, float2 uv, uint hasTexCoord)
{
    material.Emission.xyz = SurfaceEmissionValue(scene, material, uv, hasTexCoord);
    return material;
}

float3 SurfaceEmissionModulation(SurfaceTextureView scene, uint index, float2 uv)
{
    return index < scene.MaterialCount ? SurfaceEmissionTexture(scene, scene.Materials[index].EmissionTextureIndex, uv) : float3(1);
}

float SurfaceOpacity(SurfaceTextureView scene, uint materialIndex, float2 uv)
{
    if (materialIndex >= scene.MaterialCount)
    {
        return 1;
    }
    const PackedMaterial material = scene.Materials[materialIndex];
    const float alpha = clamp(material.Opacity * SurfaceDataTexture(scene, material.DiffuseTextureIndex, uv).w *
                              SurfaceDataTexture(scene, material.OpacityTextureIndex, uv).x, 0.0f, 1.0f);
    return material.AlphaCutoff > 0 ? float(alpha >= material.AlphaCutoff) : alpha;
}

bool SurfaceCovered(SurfaceTextureView scene, uint materialIndex, float2 uv, float3 origin, float3 direction, float distance)
{
    const float alpha = SurfaceOpacity(scene, materialIndex, uv);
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
        const uint bits = values[component] == 0 ? 0u : as_type<uint>(values[component]);
        hash = (hash ^ bits) * 16777619u;
    }
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16;
    return float(hash & 0xffffffu) * (1.0f / 16777216) < alpha;
}

float3 SurfaceMappedNormal(SurfaceTextureView scene, uint materialIndex, float2 uv, float3 normal, float3 tangent, float3 bitangent)
{
    if (materialIndex >= scene.MaterialCount)
    {
        return normal;
    }
    const PackedMaterial material = scene.Materials[materialIndex];
    if (material.NormalTextureIndex >= scene.TextureCount)
    {
        return normal;
    }
    if (scene.Textures[material.NormalTextureIndex].Width == 0 ||
        scene.Textures[material.NormalTextureIndex].Height == 0)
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
    const float3 texel = SurfaceDataTexture(scene, material.NormalTextureIndex, uv).xyz * 2 - 1;
    const float3 mapped = tangent * (texel.x * material.NormalScale) +
                          bitangent * (texel.y * material.NormalScale) + normal * texel.z;
    return dot(mapped, mapped) > 1.0e-20f ? normalize(mapped) : normal;
}
#endif
