#pragma once
#include "TextureTexels.cuh"
namespace ArvoCudaEnvironment
{
constexpr float Pi = 3.14159265358979323846f, OpenUnit = 5.960464477539063e-8f;
struct View
{
    const unsigned* Words;
    unsigned Width, Height, Pixels, Rows, Columns;
    float Rotation, Intensity;
};
template <class Frame>
__device__ View Read(const Frame& frame)
{
    View map{};
    map.Words = frame.SurfaceTextureTexels;
    map.Width = frame.SurfaceTextureDescriptors[frame.TextureCount].Width;
    map.Height = frame.SurfaceTextureDescriptors[frame.TextureCount].Height;
    if (map.Width && map.Height)
    {
        map.Pixels = frame.SurfaceTextureDescriptors[frame.TextureCount].OffsetTexels;
        map.Rotation = __uint_as_float(map.Words[map.Pixels - 4]);
        map.Intensity = __uint_as_float(map.Words[map.Pixels - 3]);
        map.Rows = map.Words[map.Pixels - 2];
        map.Columns = map.Words[map.Pixels - 1];
    }
    return map;
}
__device__ bool Has(View map)
{
    return map.Width != 0 && map.Height != 0;
}
__device__ float2 Uv(float3 direction, float rotation)
{
    const float longitude = (atan2f(direction.z, direction.x) + rotation) / (2 * Pi);
    const float radial = hypotf(direction.x, direction.z);
    const float latitude = direction.y >= 0 ? atan2f(radial, direction.y) / Pi
                                           : 1 - atan2f(radial, -direction.y) / Pi;
    return make_float2(longitude - floorf(longitude), fminf(1, fmaxf(0, latitude)));
}
__device__ float3 Radiance(View map, float3 direction)
{
    float3 result = make_float3(0, 0, 0);
    if (!Has(map) || map.Intensity == 0)
    {
        return result;
    }
    const float2 uv = Uv(direction, map.Rotation);
    const float x = uv.x * map.Width - 0.5f, y = uv.y * map.Height - 0.5f;
    const int firstX = int(floorf(x)), firstY = int(floorf(y));
    const float tx = x - floorf(x), ty = y - floorf(y);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            const unsigned px = unsigned((firstX + column + int(map.Width)) % int(map.Width));
            const unsigned py = unsigned(min(max(firstY + row, 0), int(map.Height) - 1));
            const float4 value = ArvoCudaTexture::ReadData(map.Words, map.Pixels + (py * map.Width + px) * 4, 1);
            const float weight = (column ? tx : 1 - tx) * (row ? ty : 1 - ty);
            result.x += value.x * weight;
            result.y += value.y * weight;
            result.z += value.z * weight;
        }
    }
    return make_float3(result.x * map.Intensity, result.y * map.Intensity, result.z * map.Intensity);
}
__device__ float Pdf(View map, float3 direction)
{
    if (!Has(map))
    {
        return 0;
    }
    const float2 uv = Uv(direction, map.Rotation);
    const unsigned x = min(unsigned(uv.x * map.Width), map.Width - 1);
    const unsigned y = min(unsigned(uv.y * map.Height), map.Height - 1);
    const unsigned column = map.Columns + y * (map.Width + 1) + x;
    const float mass = (__uint_as_float(map.Words[map.Rows + y + 1]) - __uint_as_float(map.Words[map.Rows + y])) *
                       (__uint_as_float(map.Words[column + 1]) - __uint_as_float(map.Words[column]));
    const float middle = (min(y, map.Height - 1 - y) + 0.5f) * Pi / map.Height;
    const float band = 2 * sinf(middle) * sinf(Pi / (2 * map.Height));
    return mass / ((2 * Pi / map.Width) * band);
}
__device__ unsigned Cell(View map, unsigned first, unsigned count, float& variate)
{
    unsigned lower = 0, upper = count;
    while (lower + 1 < upper)
    {
        const unsigned middle = lower + (upper - lower) / 2;
        if (__uint_as_float(map.Words[first + middle]) <= variate)
        {
            lower = middle;
        }
        else
        {
            upper = middle;
        }
    }
    const float begin = __uint_as_float(map.Words[first + lower]);
    const float end = __uint_as_float(map.Words[first + lower + 1]);
    variate = fminf(1 - OpenUnit, fmaxf(OpenUnit, (variate - begin) / (end - begin)));
    return lower;
}
__device__ float3 Sample(View map, float2 variates, float& pdf)
{
    pdf = 0;
    if (!Has(map))
    {
        return make_float3(0, 0, 0);
    }
    const unsigned row = Cell(map, map.Rows, map.Height, variates.y);
    const unsigned column = Cell(map, map.Columns + row * (map.Width + 1), map.Width, variates.x);
    const bool south = row >= (map.Height + 1) / 2;
    const unsigned folded = south ? map.Height - 1 - row : row;
    const float a = sinf((Pi * 0.5f) * folded / map.Height);
    const float b = sinf((Pi * 0.5f) * (folded + 1) / map.Height);
    const float t = south ? 1 - variates.y : variates.y;
    const float square = fminf(1, fmaxf(0, a * a * (1 - t) + b * b * t));
    const float y = (south ? -1.f : 1.f) * (1 - 2 * square);
    const float radial = 2 * sqrtf(square * (1 - square));
    const float longitude = 2 * Pi * ((column + variates.x) / map.Width) - map.Rotation;
    const float3 direction = make_float3(radial * cosf(longitude), y, radial * sinf(longitude));
    pdf = Pdf(map, direction);
    return direction;
}
__device__ float3 Evaluate(View map, float3 bottom, float3 top, float3 direction)
{
    if (Has(map))
    {
        return Radiance(map, direction);
    }
    const float t = fminf(1, fmaxf(0, (direction.y + 1) * 0.5f));
    return make_float3(bottom.x * (1 - t) + top.x * t, bottom.y * (1 - t) + top.y * t,
                       bottom.z * (1 - t) + top.z * t);
}
}
