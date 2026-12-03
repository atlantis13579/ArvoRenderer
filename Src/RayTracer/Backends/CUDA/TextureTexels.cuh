#pragma once
// Float and encoded textures share a word-addressed atlas.
namespace ArvoCudaTexture
{
__device__ unsigned WordStride(unsigned format)
{
    return format == 1u ? 4u : 1u;
}
__device__ float4 ReadData(const unsigned* words, unsigned address, unsigned format)
{
    if (format == 1u)
    {
        return make_float4(__uint_as_float(words[address]), __uint_as_float(words[address + 1]),
                           __uint_as_float(words[address + 2]), __uint_as_float(words[address + 3]));
    }
    const unsigned packed = words[address];
    return make_float4(float(packed & 255u) / 255, float((packed >> 8) & 255u) / 255,
                       float((packed >> 16) & 255u) / 255, float(packed >> 24) / 255);
}
__device__ float LinearChannel(float encoded)
{
    return encoded <= 0.04045f ? encoded / 12.92f : powf((encoded + 0.055f) / 1.055f, 2.4f);
}
__device__ float3 ReadRadiance(const unsigned* words, unsigned address, unsigned format)
{
    const float4 rgb = ReadData(words, address, format);
    if (format == 1u)
    {
        return make_float3(fmaxf(0, rgb.x), fmaxf(0, rgb.y), fmaxf(0, rgb.z));
    }
    return make_float3(LinearChannel(rgb.x), LinearChannel(rgb.y), LinearChannel(rgb.z));
}
__device__ float3 ReadReflectance(const unsigned* words, unsigned address, unsigned format)
{
    const float4 rgb = ReadData(words, address, format);
    if (format == 1u)
    {
        return make_float3(fminf(1, fmaxf(0, rgb.x)), fminf(1, fmaxf(0, rgb.y)), fminf(1, fmaxf(0, rgb.z)));
    }
    return make_float3(LinearChannel(rgb.x), LinearChannel(rgb.y), LinearChannel(rgb.z));
}
}
