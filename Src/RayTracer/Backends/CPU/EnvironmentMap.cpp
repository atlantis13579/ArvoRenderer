#include "RayTracer/Backends/CPU/EnvironmentMap.h"
#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
namespace
{
constexpr float Pi = 3.14159265358979323846f;
constexpr float OpenUnit = 0x1p-24f;

uint32_t Cell(const std::vector<float>& cdf, size_t first, uint32_t count, float& variate)
{
    uint32_t lower = 0, upper = count;
    while (lower + 1 < upper)
    {
        const uint32_t middle = lower + (upper - lower) / 2;
        if (cdf[first + middle] <= variate)
        {
            lower = middle;
        }
        else
        {
            upper = middle;
        }
    }
    variate = std::clamp((variate - cdf[first + lower]) /
        (cdf[first + lower + 1] - cdf[first + lower]), OpenUnit, 1 - OpenUnit);
    return lower;
}

float BandHeight(uint32_t row, uint32_t height)
{
    const float middle = (std::min(row, height - 1 - row) + 0.5f) * Pi / height;
    return 2 * std::sin(middle) * std::sin(Pi / (2 * height));
}
}

Float2 EnvironmentUv(Float3 direction, float rotation)
{
    const float longitude = (std::atan2(direction.Z, direction.X) + rotation) / (2 * Pi);
    const float radial = std::hypot(direction.X, direction.Z);
    const float latitude = direction.Y >= 0 ? std::atan2(radial, direction.Y) / Pi
                                            : 1 - std::atan2(radial, -direction.Y) / Pi;
    return {longitude - std::floor(longitude), std::clamp(latitude, 0.f, 1.f)};
}

Float3 EnvironmentRadiance(const EnvironmentLight& light, Float3 direction)
{
    if (!light.Image.IsValid() || !(light.Intensity > 0))
    {
        return {};
    }
    const RayTexture& image = light.Image;
    const Float2 uv = EnvironmentUv(direction, static_cast<float>(std::remainder(double(light.RotationRadians), 6.28318530717958647692)));
    const float x = uv.X * image.Width - 0.5f, y = uv.Y * image.Height - 0.5f;
    const int64_t firstX = static_cast<int64_t>(std::floor(x)), firstY = static_cast<int64_t>(std::floor(y));
    const float tx = x - std::floor(x), ty = y - std::floor(y);
    Float3 result;
    for (unsigned row = 0; row < 2; ++row)
    {
        for (unsigned column = 0; column < 2; ++column)
        {
            const uint32_t px = static_cast<uint32_t>((firstX + column + image.Width) % image.Width);
            const uint32_t py = static_cast<uint32_t>(std::clamp<int64_t>(firstY + row, 0, image.Height - 1));
            const float weight = (column ? tx : 1 - tx) * (row ? ty : 1 - ty);
            result = result + EnvironmentImageTexel(image, px, py) * weight;
        }
    }
    return result * light.Intensity;
}

float EnvironmentPdf(const EnvironmentDistribution& environment, Float3 direction)
{
    const RayTexture& image = environment.Light.Image;
    if (!image.IsValid())
    {
        return 0;
    }
    const Float2 uv = EnvironmentUv(direction, environment.Light.RotationRadians);
    const uint32_t x = std::min(static_cast<uint32_t>(uv.X * image.Width), image.Width - 1);
    const uint32_t y = std::min(static_cast<uint32_t>(uv.Y * image.Height), image.Height - 1);
    const size_t column = static_cast<size_t>(y) * (static_cast<size_t>(image.Width) + 1) + x;
    const float mass = (environment.Rows[y + 1] - environment.Rows[y]) *
                       (environment.Columns[column + 1] - environment.Columns[column]);
    return mass / ((2 * Pi / image.Width) * BandHeight(y, image.Height));
}

Float3 SampleEnvironment(const EnvironmentDistribution& environment, Float2 variates, float& pdf)
{
    pdf = 0;
    const RayTexture& image = environment.Light.Image;
    if (!image.IsValid())
    {
        return {};
    }
    const uint32_t row = Cell(environment.Rows, 0, image.Height, variates.Y);
    const uint32_t column = Cell(environment.Columns, static_cast<size_t>(row) * (static_cast<size_t>(image.Width) + 1),
                                 image.Width, variates.X);
    // Sample cos(theta) uniformly inside a row. Half-angle coordinates avoid
    // subtracting nearly equal cosines in the polar rows of a large HDRI.
    const bool south = row >= (image.Height + 1) / 2;
    const uint32_t foldedRow = south ? image.Height - 1 - row : row;
    const float a = std::sin((Pi * 0.5f) * foldedRow / image.Height);
    const float b = std::sin((Pi * 0.5f) * (foldedRow + 1) / image.Height);
    const float t = std::clamp(south ? 1.0f - variates.Y : variates.Y, 1.0e-4f, 1.0f - 1.0e-4f);
    const float square = std::clamp(a * a * (1.0f - t) + b * b * t, 0.0f, 1.0f);
    const float y = (south ? -1.0f : 1.0f) * (1.0f - 2.0f * square);
    const float radial = 2.0f * std::sqrt(square * (1.0f - square));
    // Clamp inside the selected texel's float32 preimage so high column indices
    // cannot round into an adjacent dark texel during atan2 round-tripping.
    const double exactU = (static_cast<double>(column) + std::clamp(static_cast<double>(variates.X), 1.0e-4, 1.0 - 1.0e-4))
        / static_cast<double>(image.Width);
    const double longitude = 2.0 * static_cast<double>(Pi) * exactU - static_cast<double>(environment.Light.RotationRadians);
    const Float3 direction{
        radial * static_cast<float>(std::cos(longitude)),
        y,
        radial * static_cast<float>(std::sin(longitude))};
    const size_t cellOffset = static_cast<size_t>(row) * (static_cast<size_t>(image.Width) + 1) + column;
    const float mass = (environment.Rows[row + 1] - environment.Rows[row]) *
                       (environment.Columns[cellOffset + 1] - environment.Columns[cellOffset]);
    pdf = mass / ((2.0f * Pi / image.Width) * BandHeight(row, image.Height));
    return direction;
}
}
