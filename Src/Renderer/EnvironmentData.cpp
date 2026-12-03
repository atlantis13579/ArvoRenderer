#include "Renderer/EnvironmentData.h"
#include "Renderer/RayTracingBackendCommon.h"
#include "Maths/ColorSpace.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace Arvo::RayTracing
{
namespace
{
constexpr double Pi = 3.14159265358979323846;

void Cumulative(const std::vector<double>& weights, std::vector<float>& destination)
{
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    const size_t first = destination.size(), count = weights.size();
    destination.push_back(0);
    double sum = 0;
    bool collapsed = false;
    for (size_t index = 0; index < count; ++index)
    {
        // A small uniform component covers radiance introduced by filtering and
        // keeps dark rows/columns available to spectral transport and MIS.
        sum += total > 0 ? 0.95 * weights[index] / total + 0.05 / count : 1.0 / count;
        const float next = index + 1 == count ? 1.f : static_cast<float>(sum);
        collapsed |= !(next > destination.back());
        destination.push_back(next);
    }
    if (collapsed)
    {
        // Extremely unbalanced inputs can collapse binary32 CDF intervals.
        // Uniform cells preserve support; the native PDF uses these exact CDFs.
        for (size_t index = 0; index <= count; ++index)
        {
            destination[first + index] = static_cast<float>(static_cast<double>(index) / count);
        }
    }
}
}

Float3 EnvironmentImageTexel(const RayTexture& image, uint32_t x, uint32_t y)
{
    const size_t first = (static_cast<size_t>(y) * image.Width + x) * 4;
    Float3 color;
    if (image.PixelsRGBA32F)
    {
        const std::vector<float>& values = *image.PixelsRGBA32F;
        color = {values[first], values[first + 1], values[first + 2]};
    }
    else
    {
        const std::vector<uint8_t>& values = *image.PixelsRGBA8;
        color = {Maths::SRGBToLinear(values[first] / 255.f), Maths::SRGBToLinear(values[first + 1] / 255.f),
                 Maths::SRGBToLinear(values[first + 2] / 255.f)};
    }
    if (!std::isfinite(color.X) || !std::isfinite(color.Y) || !std::isfinite(color.Z))
    {
        throw std::invalid_argument("Environment image contains nonfinite radiance.");
    }
    return {std::max(0.f, color.X), std::max(0.f, color.Y), std::max(0.f, color.Z)};
}

EnvironmentDistribution PrepareEnvironmentDistribution(const EnvironmentLight& light)
{
    if (!std::isfinite(light.Intensity) || light.Intensity < 0 || !std::isfinite(light.RotationRadians))
    {
        throw std::invalid_argument("Invalid environment intensity or rotation.");
    }
    EnvironmentDistribution result;
    result.Light = light;
    result.Light.RotationRadians = static_cast<float>(std::remainder(static_cast<double>(light.RotationRadians), 2 * Pi));
    const RayTexture& image = light.Image;
    if (!image.IsValid())
    {
        if (image.Width || image.Height || image.PixelsRGBA8 || image.PixelsRGBA32F)
        {
            throw std::invalid_argument("Incomplete environment image.");
        }
        return result;
    }
    constexpr uint32_t MaximumCdfCells = 1u << 24;
    if (image.Width > MaximumCdfCells || image.Height > MaximumCdfCells)
    {
        throw std::overflow_error("Environment dimensions exceed binary32 CDF indexing.");
    }
    result.Rows.reserve(static_cast<size_t>(image.Height) + 1);
    result.Columns.reserve((static_cast<size_t>(image.Width) + 1) * image.Height);
    std::vector<double> rowWeights(image.Height), columnWeights(image.Width);
    for (uint32_t y = 0; y < image.Height; ++y)
    {
        double row = 0;
        for (uint32_t x = 0; x < image.Width; ++x)
        {
            const Float3 color = EnvironmentImageTexel(image, x, y);
            const double largest = std::max({color.X, color.Y, color.Z});
            if (largest * light.Intensity > std::numeric_limits<float>::max())
            {
                throw std::overflow_error("Scaled environment radiance exceeds float range.");
            }
            const double luminance = 0.2126 * color.X + 0.7152 * color.Y + 0.0722 * color.Z;
            columnWeights[x] = luminance;
            row += luminance;
        }
        Cumulative(columnWeights, result.Columns);
        const double midpoint = Pi * (static_cast<double>(y) + 0.5) / image.Height;
        const double halfAngle = Pi / (2 * image.Height);
        rowWeights[y] = row * (2 * std::sin(midpoint) * std::sin(halfAngle));
    }
    Cumulative(rowWeights, result.Rows);
    return result;
}

bool EnvironmentHasRadiance(const EnvironmentLight& light)
{
    if (!light.Image.IsValid())
    {
        return false;
    }
    return light.Intensity > 0;
}

namespace Detail
{
bool AppendEnvironmentTexture(const EnvironmentLight& light, PackedRayTextureAtlas& atlas, std::string& error)
{
    try
    {
        const EnvironmentDistribution environment = PrepareEnvironmentDistribution(light);
        PackedRayTextureDescriptor descriptor;
        if (environment.Light.Image.IsValid())
        {
            const RayTexture& image = environment.Light.Image;
            const uint64_t pixels = static_cast<uint64_t>(image.Width) * image.Height;
            const uint64_t words = EnvironmentHeaderWords + pixels * 4 + environment.Rows.size() + environment.Columns.size();
            if (words > std::numeric_limits<uint32_t>::max() - atlas.Texels.size())
            {
                throw std::overflow_error("Environment texture atlas exceeds 32-bit word offsets.");
            }
            atlas.Texels.reserve(atlas.Texels.size() + static_cast<size_t>(words));
            descriptor = {static_cast<uint32_t>(atlas.Texels.size()) + EnvironmentHeaderWords, image.Width, image.Height, 1};
            const uint32_t rows = descriptor.OffsetTexels + static_cast<uint32_t>(pixels * 4);
            const uint32_t columns = rows + static_cast<uint32_t>(environment.Rows.size());
            struct FloatWord
            {
                std::vector<uint32_t>& Words;
                void operator()(float value) const
                {
                    uint32_t bits;
                    std::memcpy(&bits, &value, sizeof(bits));
                    Words.push_back(bits);
                }
            };
            const FloatWord append{atlas.Texels};
            append(environment.Light.RotationRadians);
            append(environment.Light.Intensity);
            atlas.Texels.push_back(rows);
            atlas.Texels.push_back(columns);
            for (uint32_t y = 0; y < image.Height; ++y)
            {
                for (uint32_t x = 0; x < image.Width; ++x)
                {
                    const Float3 rgb = EnvironmentImageTexel(image, x, y);
                    append(rgb.X); append(rgb.Y); append(rgb.Z); append(1);
                }
            }
            for (float value : environment.Rows)
            {
                append(value);
            }
            for (float value : environment.Columns)
            {
                append(value);
            }
        }
        atlas.Descriptors.push_back(descriptor);
        return true;
    }
    catch (const std::exception& failure)
    {
        error = failure.what();
        return false;
    }
}
}
}
