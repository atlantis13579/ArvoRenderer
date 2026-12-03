// Atlas addresses count 32-bit words. Float images retain linear radiance.
#ifndef ARVO_TEXTURE_TEXELS
#define ARVO_TEXTURE_TEXELS
uint TextureWordStride(uint format)
{
    return format == 1u ? 4u : 1u;
}
float4 TextureReadData(StructuredBuffer<uint> words, uint address, uint format)
{
    if (format == 1u)
    {
        return asfloat(uint4(words[address], words[address + 1], words[address + 2], words[address + 3]));
    }
    const uint packed = words[address];
    return float4(packed & 255u, (packed >> 8) & 255u, (packed >> 16) & 255u, packed >> 24) / 255.0f;
}
float TextureLinearChannel(float encoded)
{
    return encoded <= 0.04045f ? encoded / 12.92f : pow((encoded + 0.055f) / 1.055f, 2.4f);
}
float3 TextureReadReflectance(StructuredBuffer<uint> words, uint address, uint format)
{
    const float3 rgb = TextureReadData(words, address, format).rgb;
    if (format == 1u)
    {
        return saturate(rgb);
    }
    return float3(TextureLinearChannel(rgb.x), TextureLinearChannel(rgb.y), TextureLinearChannel(rgb.z));
}
float3 TextureReadRadiance(StructuredBuffer<uint> words, uint address, uint format)
{
    const float3 rgb = TextureReadData(words, address, format).rgb;
    if (format == 1u)
    {
        return max(rgb, 0.0f);
    }
    return float3(TextureLinearChannel(rgb.x), TextureLinearChannel(rgb.y), TextureLinearChannel(rgb.z));
}
#endif
