#include "Editor/HdrImage.hpp"
#include "Maths/ColorSpace.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace Arvo::Editor
{
namespace
{
using Rgbe = std::array<std::uint8_t, 4>;

class ImageReader
{
public:
    explicit ImageReader(const std::filesystem::path& path) : Stream_(path, std::ios::binary), Path_(path)
    {
        if (!Stream_)
        {
            Fail("Cannot open image");
        }
    }

    [[noreturn]] void Fail(const char* message) const
    {
        throw std::runtime_error(std::string(message) + ": " + Path_.string());
    }

    void Bytes(void* destination, std::size_t count)
    {
        if (count > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) ||
            !Stream_.read(static_cast<char*>(destination), static_cast<std::streamsize>(count)))
        {
            Fail("Truncated image data");
        }
    }

    std::uint8_t Byte()
    {
        std::uint8_t value;
        Bytes(&value, 1);
        return value;
    }

    std::string Line()
    {
        std::string line;
        for (std::size_t length = 0; length < 4096; ++length)
        {
            const char value = static_cast<char>(Byte());
            if (value == '\n')
            {
                if (!line.empty() && line.back() == '\r')
                {
                    line.pop_back();
                }
                return line;
            }
            line.push_back(value);
        }
        Fail("Image header line is too long");
    }

    std::string PfmLine()
    {
        for (unsigned line = 0; line < 128; ++line)
        {
            const std::string text = Line();
            const std::size_t first = text.find_first_not_of(" \t");
            if (first != std::string::npos && text[first] != '#')
            {
                return text.substr(first, text.find('#') - first);
            }
        }
        Fail("PFM header contains no image dimensions");
    }

private:
    std::ifstream Stream_;
    std::filesystem::path Path_;
};

void AllocateImage(ImageReader& reader, ImageAsset& image, std::int64_t width, std::int64_t height)
{
    if (width <= 0 || height <= 0 || width > std::numeric_limits<std::uint32_t>::max() ||
        height > std::numeric_limits<std::uint32_t>::max() ||
        static_cast<std::uint64_t>(width) > std::numeric_limits<std::size_t>::max() / 4 / sizeof(float) /
            static_cast<std::uint64_t>(height))
    {
        reader.Fail("Invalid floating-point image dimensions");
    }
    image.Width = static_cast<std::uint32_t>(width);
    image.Height = static_cast<std::uint32_t>(height);
    image.PixelsRGBA32F.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4);
}

void DecodeRgbeRow(ImageReader& reader, std::vector<Rgbe>& row)
{
    Rgbe first;
    reader.Bytes(first.data(), first.size());
    if (row.size() >= 8 && row.size() <= 32767 && first[0] == 2 && first[1] == 2 && !(first[2] & 128))
    {
        if ((static_cast<unsigned>(first[2]) << 8 | first[3]) != row.size())
        {
            reader.Fail("Radiance scanline width mismatch");
        }
        // Modern RGBE RLE encodes each of the four components independently.
        for (unsigned channel = 0; channel < 4; ++channel)
        {
            std::size_t position = 0;
            while (position < row.size())
            {
                const unsigned code = reader.Byte();
                const unsigned count = code > 128 ? code - 128 : code;
                if (count == 0 || count > row.size() - position)
                {
                    reader.Fail("Invalid Radiance RLE packet");
                }
                if (code > 128)
                {
                    const std::uint8_t value = reader.Byte();
                    for (unsigned offset = 0; offset < count; ++offset)
                    {
                        row[position++][channel] = value;
                    }
                }
                else
                {
                    for (unsigned offset = 0; offset < count; ++offset)
                    {
                        row[position++][channel] = reader.Byte();
                    }
                }
            }
        }
        return;
    }

    // Legacy packets repeat the preceding pixel; successive packets extend
    // the repeat count by another byte. Flat RGBE is the literal-only case.
    std::size_t position = 0;
    unsigned shift = 0;
    Rgbe pixel = first;
    while (position < row.size())
    {
        if (pixel[0] == 1 && pixel[1] == 1 && pixel[2] == 1)
        {
            if (position == 0 || shift >= 32)
            {
                reader.Fail("Invalid legacy Radiance repeat");
            }
            const std::uint64_t count = static_cast<std::uint64_t>(pixel[3]) << shift;
            if (count > row.size() - position)
            {
                reader.Fail("Legacy Radiance repeat exceeds scanline");
            }
            const Rgbe previous = row[position - 1];
            for (std::uint64_t offset = 0; offset < count; ++offset)
            {
                row[position++] = previous;
            }
            shift += 8;
        }
        else
        {
            row[position++] = pixel;
            shift = 0;
        }
        if (position < row.size())
        {
            reader.Bytes(pixel.data(), pixel.size());
        }
    }
}

bool IsAxis(const std::string& axis)
{
    return axis.size() == 2 && (axis[0] == '+' || axis[0] == '-') && (axis[1] == 'X' || axis[1] == 'Y');
}

std::uint32_t AxisCoordinate(const std::string& axis, std::uint32_t value, std::uint32_t count)
{
    const bool forward = axis[1] == 'X' ? axis[0] == '+' : axis[0] == '-';
    return forward ? value : count - 1 - value;
}

void ReadRadiance(ImageReader& reader, ImageAsset& image)
{
    bool complete = false;
    double cumulativeExposure = 1.0;
    for (unsigned line = 0; line < 1024; ++line)
    {
        const std::string text = reader.Line();
        if (text.empty())
        {
            complete = true;
            break;
        }
        if (text.compare(0, 7, "FORMAT=") == 0 && text != "FORMAT=32-bit_rle_rgbe")
        {
            reader.Fail("Unsupported Radiance pixel format");
        }
        if (text.compare(0, 9, "EXPOSURE=") == 0)
        {
            const std::string exposureText = text.substr(9);
            char* end = nullptr;
            const double parsedExposure = std::strtod(exposureText.c_str(), &end);
            while (end != nullptr && (*end == ' ' || *end == '\t'))
            {
                ++end;
            }
            if (end != exposureText.c_str() && end != nullptr && *end == '\0' &&
                std::isfinite(parsedExposure) && parsedExposure > 0.0)
            {
                cumulativeExposure *= parsedExposure;
            }
        }
    }
    if (!complete)
    {
        reader.Fail("Radiance header is too long");
    }
    float exposureScale = 1.0f;
    if (std::isfinite(cumulativeExposure) && cumulativeExposure > 0.0)
    {
        const double invExposure = 1.0 / cumulativeExposure;
        if (std::isfinite(invExposure) && invExposure > 0.0 &&
            invExposure <= static_cast<double>(std::numeric_limits<float>::max()))
        {
            exposureScale = static_cast<float>(invExposure);
        }
    }
    std::istringstream resolution(reader.Line());
    std::string major, minor, trailing;
    std::int64_t majorCount = 0, minorCount = 0;
    if (!(resolution >> major >> majorCount >> minor >> minorCount) || (resolution >> trailing) ||
        !IsAxis(major) || !IsAxis(minor) || major[1] == minor[1])
    {
        reader.Fail("Invalid Radiance scan order");
    }
    const bool rows = major[1] == 'Y';
    AllocateImage(reader, image, rows ? minorCount : majorCount, rows ? majorCount : minorCount);
    std::vector<Rgbe> scanline(static_cast<std::size_t>(minorCount));
    for (std::uint32_t line = 0; line < static_cast<std::uint32_t>(majorCount); ++line)
    {
        DecodeRgbeRow(reader, scanline);
        const std::uint32_t majorCoordinate = AxisCoordinate(major, line, static_cast<std::uint32_t>(majorCount));
        for (std::uint32_t pixel = 0; pixel < static_cast<std::uint32_t>(minorCount); ++pixel)
        {
            const std::uint32_t minorCoordinate = AxisCoordinate(minor, pixel, static_cast<std::uint32_t>(minorCount));
            const std::uint32_t x = rows ? minorCoordinate : majorCoordinate;
            const std::uint32_t y = rows ? majorCoordinate : minorCoordinate;
            const std::size_t destination = (static_cast<std::size_t>(y) * image.Width + x) * 4;
            const Rgbe encoded = scanline[pixel];
            const float scale = encoded[3] == 0
                ? 0.0f
                : std::ldexp(1.0f, static_cast<int>(encoded[3]) - 136) * exposureScale;
            for (unsigned channel = 0; channel < 3; ++channel)
            {
                image.PixelsRGBA32F[destination + channel] = encoded[channel] * scale;
            }
            image.PixelsRGBA32F[destination + 3] = 1;
        }
    }
}

void ReadPfm(ImageReader& reader, ImageAsset& image, bool grayscale)
{
    std::istringstream dimensions(reader.PfmLine());
    std::int64_t width = 0, height = 0;
    std::string trailing;
    if (!(dimensions >> width >> height) || (dimensions >> trailing))
    {
        reader.Fail("Invalid PFM dimensions");
    }
    std::istringstream scaling(reader.PfmLine());
    float scale = 0;
    if (!(scaling >> scale) || (scaling >> trailing) || !std::isfinite(scale) || scale == 0)
    {
        reader.Fail("Invalid PFM scale");
    }
    AllocateImage(reader, image, width, height);
    const unsigned channels = grayscale ? 1 : 3;
    std::vector<std::uint8_t> row(static_cast<std::size_t>(image.Width) * channels * sizeof(float));
    for (std::uint32_t line = 0; line < image.Height; ++line)
    {
        reader.Bytes(row.data(), row.size());
        for (std::uint32_t x = 0; x < image.Width; ++x)
        {
            const std::size_t destination = (static_cast<std::size_t>(image.Height - 1 - line) * image.Width + x) * 4;
            for (unsigned channel = 0; channel < 3; ++channel)
            {
                const std::size_t source = (static_cast<std::size_t>(x) * channels + (grayscale ? 0 : channel)) * 4;
                std::uint32_t bits = 0;
                for (unsigned byte = 0; byte < 4; ++byte)
                {
                    const unsigned shift = (scale < 0 ? byte : 3 - byte) * 8;
                    bits |= static_cast<std::uint32_t>(row[source + byte]) << shift;
                }
                float value;
                std::memcpy(&value, &bits, sizeof(value));
                image.PixelsRGBA32F[destination + channel] = value * std::abs(scale);
            }
            image.PixelsRGBA32F[destination + 3] = 1;
        }
    }
}
}

std::shared_ptr<const ImageAsset> LoadFloatingPointImage(const std::filesystem::path& path)
{
    ImageReader reader(path);
    const std::string magic = reader.Line();
    std::shared_ptr<ImageAsset> image = std::make_shared<ImageAsset>();
    if (magic == "PF" || magic == "Pf")
    {
        ReadPfm(reader, *image, magic == "Pf");
    }
    else if (magic == "#?RADIANCE" || magic == "#?RGBE")
    {
        ReadRadiance(reader, *image);
    }
    else
    {
        reader.Fail("Unrecognized floating-point image header");
    }
    image->PixelsRGBA8.resize(image->PixelsRGBA32F.size());
    for (std::size_t component = 0; component < image->PixelsRGBA32F.size(); ++component)
    {
        const float value = image->PixelsRGBA32F[component];
        if (!std::isfinite(value))
        {
            reader.Fail("Image contains nonfinite linear values");
        }
        image->PixelsRGBA8[component] = component % 4 == 3 ? Maths::LinearToUNorm8(value) : Maths::LinearToSRGB8(value);
    }
    return image;
}
}
