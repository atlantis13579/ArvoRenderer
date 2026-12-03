#ifndef ARVO_ENVIRONMENT_MAP
#define ARVO_ENVIRONMENT_MAP
// The reserved descriptor follows the material table. Header/CDF addresses
// count uint words; all environment pixels are linear RGBA32F.
constant float EnvironmentPi = 3.14159265358979323846f;
constant float EnvironmentOpenUnit = 5.960464477539063e-8f;
struct EnvironmentMapData
{
    device const uint* Words;
    uint Width, Height, Pixels, Rows, Columns;
    float Rotation, Intensity;
};
EnvironmentMapData ReadEnvironmentMap(device const PackedTextureDescriptor* textures,
                                      device const uint* words, uint textureCount)
{
    EnvironmentMapData map{};
    map.Words = words;
    map.Width = textures[textureCount].Width;
    map.Height = textures[textureCount].Height;
    if (map.Width != 0 && map.Height != 0)
    {
        map.Pixels = textures[textureCount].OffsetTexels;
        map.Rotation = as_type<float>(words[map.Pixels - 4]);
        map.Intensity = as_type<float>(words[map.Pixels - 3]);
        map.Rows = words[map.Pixels - 2];
        map.Columns = words[map.Pixels - 1];
    }
    return map;
}
bool HasEnvironmentMap(EnvironmentMapData map)
{
    return map.Width != 0 && map.Height != 0;
}
float2 EnvironmentMapUv(float3 direction, float rotation)
{
    const float longitude = (atan2(direction.z, direction.x) + rotation) / (2 * EnvironmentPi);
    const float radial = length(direction.xz);
    const float latitude = direction.y >= 0 ? atan2(radial, direction.y) / EnvironmentPi
                                           : 1 - atan2(radial, -direction.y) / EnvironmentPi;
    return float2(fract(longitude), saturate(latitude));
}
float3 EnvironmentMapRadiance(EnvironmentMapData map, float3 direction)
{
    if (map.Width == 0 || map.Height == 0 || map.Intensity == 0)
    {
        return 0;
    }
    const float2 position = EnvironmentMapUv(direction, map.Rotation) * float2(map.Width, map.Height) - 0.5f;
    const int2 first = int2(floor(position));
    const float2 blend = fract(position);
    float3 result = 0;
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            const uint x = uint((first.x + column + int(map.Width)) % int(map.Width));
            const uint y = uint(clamp(first.y + row, 0, int(map.Height) - 1));
            const float weight = (column != 0 ? blend.x : 1 - blend.x) * (row != 0 ? blend.y : 1 - blend.y);
            result += TextureReadData(map.Words, map.Pixels + (y * map.Width + x) * 4, 1).rgb * weight;
        }
    }
    return result * map.Intensity;
}
float EnvironmentMapPdf(EnvironmentMapData map, float3 direction)
{
    if (map.Width == 0 || map.Height == 0)
    {
        return 0;
    }
    const float2 uv = EnvironmentMapUv(direction, map.Rotation);
    const uint x = min(uint(uv.x * map.Width), map.Width - 1);
    const uint y = min(uint(uv.y * map.Height), map.Height - 1);
    const uint column = map.Columns + y * (map.Width + 1) + x;
    const float mass = (as_type<float>(map.Words[map.Rows + y + 1]) - as_type<float>(map.Words[map.Rows + y])) *
                       (as_type<float>(map.Words[column + 1]) - as_type<float>(map.Words[column]));
    const float middle = (min(y, map.Height - 1 - y) + 0.5f) * EnvironmentPi / map.Height;
    const float band = 2 * sin(middle) * sin(EnvironmentPi / (2 * map.Height));
    return mass / ((2 * EnvironmentPi / map.Width) * band);
}
uint EnvironmentMapCell(EnvironmentMapData map, uint first, uint count, thread float& variate)
{
    uint lower = 0, upper = count;
    while (lower + 1 < upper)
    {
        const uint middle = lower + (upper - lower) / 2;
        if (as_type<float>(map.Words[first + middle]) <= variate)
        {
            lower = middle;
        }
        else
        {
            upper = middle;
        }
    }
    const float begin = as_type<float>(map.Words[first + lower]);
    const float end = as_type<float>(map.Words[first + lower + 1]);
    variate = clamp((variate - begin) / (end - begin), EnvironmentOpenUnit, 1 - EnvironmentOpenUnit);
    return lower;
}
float3 SampleEnvironmentMap(EnvironmentMapData map, float2 variates, thread float& pdf)
{
    pdf = 0;
    if (map.Width == 0 || map.Height == 0)
    {
        return 0;
    }
    const uint row = EnvironmentMapCell(map, map.Rows, map.Height, variates.y);
    const uint column = EnvironmentMapCell(map, map.Columns + row * (map.Width + 1), map.Width, variates.x);
    const bool south = row >= (map.Height + 1) / 2;
    const uint folded = south ? map.Height - 1 - row : row;
    const float a = sin((EnvironmentPi * 0.5f) * folded / map.Height);
    const float b = sin((EnvironmentPi * 0.5f) * (folded + 1) / map.Height);
    const float t = south ? 1 - variates.y : variates.y;
    const float square = saturate(a * a * (1 - t) + b * b * t);
    const float y = (south ? -1.0f : 1.0f) * (1 - 2 * square);
    const float radial = 2 * sqrt(square * (1 - square));
    const float longitude = 2 * EnvironmentPi * ((column + variates.x) / map.Width) - map.Rotation;
    const float3 direction = float3(radial * cos(longitude), y, radial * sin(longitude));
    pdf = EnvironmentMapPdf(map, direction);
    return direction;
}
float3 EnvironmentRadiance(EnvironmentMapData map, float3 bottom, float3 top, float3 direction)
{
    if (HasEnvironmentMap(map))
    {
        return EnvironmentMapRadiance(map, direction);
    }
    return mix(bottom, top, saturate((direction.y + 1) * 0.5f));
}
#endif
