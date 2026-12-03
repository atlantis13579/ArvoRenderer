#include "Editor/PreviewProgressImage.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace Arvo::Editor
{
namespace
{
using GlyphRows = std::array<std::uint8_t, 7>;
using PixelColor = std::array<std::uint8_t, 3>;

GlyphRows Glyph(char character)
{
    switch (character)
    {
    case 'A': return {14, 17, 17, 31, 17, 17, 17};
    case 'B': return {30, 17, 17, 30, 17, 17, 30};
    case 'C': return {14, 17, 16, 16, 16, 17, 14};
    case 'D': return {28, 18, 17, 17, 17, 18, 28};
    case 'E': return {31, 16, 16, 30, 16, 16, 31};
    case 'F': return {31, 16, 16, 30, 16, 16, 16};
    case 'G': return {14, 17, 16, 23, 17, 17, 15};
    case 'H': return {17, 17, 17, 31, 17, 17, 17};
    case 'I': return {14, 4, 4, 4, 4, 4, 14};
    case 'J': return {7, 2, 2, 2, 18, 18, 12};
    case 'K': return {17, 18, 20, 24, 20, 18, 17};
    case 'L': return {16, 16, 16, 16, 16, 16, 31};
    case 'M': return {17, 27, 21, 21, 17, 17, 17};
    case 'N': return {17, 25, 21, 19, 17, 17, 17};
    case 'O': return {14, 17, 17, 17, 17, 17, 14};
    case 'P': return {30, 17, 17, 30, 16, 16, 16};
    case 'Q': return {14, 17, 17, 17, 21, 18, 13};
    case 'R': return {30, 17, 17, 30, 20, 18, 17};
    case 'S': return {15, 16, 16, 14, 1, 1, 30};
    case 'T': return {31, 4, 4, 4, 4, 4, 4};
    case 'U': return {17, 17, 17, 17, 17, 17, 14};
    case 'V': return {17, 17, 17, 17, 17, 10, 4};
    case 'W': return {17, 17, 17, 21, 21, 21, 10};
    case 'X': return {17, 17, 10, 4, 10, 17, 17};
    case 'Y': return {17, 17, 10, 4, 4, 4, 4};
    case 'Z': return {31, 1, 2, 4, 8, 16, 31};
    case '0': return {14, 17, 19, 21, 25, 17, 14};
    case '1': return {4, 12, 4, 4, 4, 4, 14};
    case '2': return {14, 17, 1, 2, 4, 8, 31};
    case '3': return {30, 1, 1, 14, 1, 1, 30};
    case '4': return {2, 6, 10, 18, 31, 2, 2};
    case '5': return {31, 16, 16, 30, 1, 1, 30};
    case '6': return {14, 16, 16, 30, 17, 17, 14};
    case '7': return {31, 1, 2, 4, 8, 8, 8};
    case '8': return {14, 17, 17, 14, 17, 17, 14};
    case '9': return {14, 17, 17, 15, 1, 1, 14};
    case ':': return {0, 4, 4, 0, 4, 4, 0};
    case '.': return {0, 0, 0, 0, 0, 6, 6};
    case '/': return {1, 1, 2, 4, 8, 16, 16};
    case '-': return {0, 0, 0, 31, 0, 0, 0};
    case '_': return {0, 0, 0, 0, 0, 0, 31};
    case '(': return {2, 4, 8, 8, 8, 4, 2};
    case ')': return {8, 4, 2, 2, 2, 4, 8};
    case ',': return {0, 0, 0, 0, 6, 6, 4};
    case ' ': return {0, 0, 0, 0, 0, 0, 0};
    default: return {14, 17, 1, 2, 4, 0, 4};
    }
}

void BlendPixel(Image& image, int x, int y, PixelColor color, std::uint8_t opacity)
{
    if (x < 0 || y < 0 || x >= static_cast<int>(image.Width) || y >= static_cast<int>(image.Height))
        return;
    const std::size_t offset = (static_cast<std::size_t>(y) * image.Width + x) * 4U;
    for (std::size_t channel = 0; channel < 3; ++channel)
    {
        const unsigned oldValue = image.PixelsRGBA8[offset + channel];
        image.PixelsRGBA8[offset + channel] = static_cast<std::uint8_t>(
            (oldValue * (255U - opacity) + color[channel] * opacity) / 255U);
    }
    image.PixelsRGBA8[offset + 3] = 255;
}

void FillRect(Image& image, int x, int y, int width, int height, PixelColor color, std::uint8_t opacity)
{
    const int left = std::max(0, x);
    const int top = std::max(0, y);
    const int right = std::min(static_cast<int>(image.Width), x + width);
    const int bottom = std::min(static_cast<int>(image.Height), y + height);
    for (int row = top; row < bottom; ++row)
    {
        for (int column = left; column < right; ++column)
            BlendPixel(image, column, row, color, opacity);
    }
}

void DrawText(Image& image, std::string_view text, int x, int y, int scale, PixelColor color)
{
    for (char character : text)
    {
        const unsigned char ascii = static_cast<unsigned char>(character);
        const char upper = ascii < 128 ? static_cast<char>(std::toupper(ascii)) : '?';
        const GlyphRows rows = Glyph(upper);
        for (int row = 0; row < 7; ++row)
        {
            for (int column = 0; column < 5; ++column)
            {
                if ((rows[static_cast<std::size_t>(row)] & (1U << (4 - column))) != 0)
                    FillRect(image, x + column * scale, y + row * scale,
                             scale, scale, color, 255);
            }
        }
        x += 6 * scale;
    }
}

std::vector<std::string> WrapText(std::string_view text, std::size_t maximumCharacters)
{
    std::vector<std::string> lines;
    std::size_t offset = 0;
    while (offset < text.size() && lines.size() < 3)
    {
        std::size_t end = std::min(text.size(), offset + maximumCharacters);
        if (end < text.size())
        {
            const std::size_t space = text.rfind(' ', end);
            if (space != std::string_view::npos && space > offset)
                end = space;
        }
        lines.emplace_back(text.substr(offset, end - offset));
        offset = end;
        while (offset < text.size() && text[offset] == ' ')
            ++offset;
    }
    if (offset < text.size() && !lines.empty())
    {
        std::string& last = lines.back();
        if (last.size() > maximumCharacters - 3)
            last.resize(maximumCharacters - 3);
        last += "...";
    }
    if (lines.empty())
        lines.emplace_back();
    return lines;
}
}

Image BuildPreviewProgressImage(const Image& previous, std::uint32_t width, std::uint32_t height,
                                std::string_view status, bool active, std::uint32_t animationPhase)
{
    width = std::max(1U, width);
    height = std::max(1U, height);
    Image image;
    image.Width = width;
    image.Height = height;
    if (previous.IsValid() && previous.Width == width && previous.Height == height)
    {
        image.PixelsRGBA8 = previous.PixelsRGBA8;
    }
    else
    {
        image.PixelsRGBA8.resize(static_cast<std::size_t>(width) * height * 4U);
        for (std::uint32_t row = 0; row < height; ++row)
        {
            for (std::uint32_t column = 0; column < width; ++column)
            {
                const std::size_t offset = (static_cast<std::size_t>(row) * width + column) * 4U;
                image.PixelsRGBA8[offset] = 15;
                image.PixelsRGBA8[offset + 1] = static_cast<std::uint8_t>(22 + row * 8 / height);
                image.PixelsRGBA8[offset + 2] = static_cast<std::uint8_t>(33 + row * 11 / height);
                image.PixelsRGBA8[offset + 3] = 255;
            }
        }
    }

    const int imageWidth = static_cast<int>(width);
    const int imageHeight = static_cast<int>(height);
    const int cardWidth = std::min(580, std::max(80, imageWidth - 24));
    const int scale = cardWidth >= 430 ? 2 : 1;
    const std::size_t maximumCharacters = static_cast<std::size_t>(std::max(4, (cardWidth - 36) / (6 * scale)));
    const std::vector<std::string> lines = WrapText(status, maximumCharacters);
    const int lineHeight = 9 * scale;
    const int cardHeight = 60 + static_cast<int>(lines.size()) * lineHeight;
    const int cardX = (imageWidth - cardWidth) / 2;
    const int cardY = (imageHeight - cardHeight) / 2;
    FillRect(image, cardX, cardY, cardWidth, cardHeight, {13, 19, 29}, 230);
    FillRect(image, cardX, cardY, 4, cardHeight,
             active ? PixelColor{83, 176, 255} : PixelColor{239, 159, 90}, 255);
    const std::string_view title = active ? "PREPARING PREVIEW" : "PREVIEW STATUS";
    DrawText(image, title, cardX + 20, cardY + 14, scale, {127, 190, 255});
    for (std::size_t index = 0; index < lines.size(); ++index)
        DrawText(image, lines[index], cardX + 20,
                 cardY + 22 + lineHeight + static_cast<int>(index) * lineHeight,
                 scale, {238, 244, 250});
    if (active)
    {
        const int trackX = cardX + 20;
        const int trackWidth = cardWidth - 40;
        const int segmentWidth = std::max(12, trackWidth / 4);
        const int travel = std::max(0, trackWidth - segmentWidth);
        FillRect(image, trackX, cardY + cardHeight - 16, trackWidth, 5, {48, 62, 81}, 255);
        FillRect(image, trackX + travel * static_cast<int>(animationPhase % 8U) / 7,
                 cardY + cardHeight - 16, segmentWidth, 5, {93, 180, 255}, 255);
    }
    return image;
}
}
