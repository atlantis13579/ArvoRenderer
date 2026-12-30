#include "Editor/Resources.hpp"
#include "Editor/HdrImage.hpp"
#include "Editor/Displacement.hpp"
#include "Renderer/EnvironmentData.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <objbase.h>
#include <wincodec.h>
#include <wrl/client.h>
#undef LoadImage
#elif defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif

namespace Arvo::Editor
{
namespace
{

[[nodiscard]] std::string_view Trim(std::string_view value) noexcept
{
    const std::string_view::size_type first = value.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
    {
        return {};
    }
    const std::string_view::size_type last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

[[nodiscard]] std::string_view StripComment(std::string_view value) noexcept
{
    const std::string_view::size_type comment = value.find('#');
    return Trim(value.substr(0, comment));
}

[[nodiscard]] std::pair<std::string_view, std::string_view> SplitCommand(std::string_view line) noexcept
{
    line = StripComment(line);
    const std::string_view::size_type separator = line.find_first_of(" \t");
    if (separator == std::string_view::npos)
    {
        return {line, {}};
    }
    return {line.substr(0, separator), Trim(line.substr(separator + 1))};
}

[[nodiscard]] float ParseFloat(std::string_view value, std::size_t line)
{
    const std::string owned(value);
    char* end = nullptr;
    const float result = std::strtof(owned.c_str(), &end);
    if (end == owned.c_str() || *end != '\0' || !std::isfinite(result))
    {
        throw ResourceParseError(line, "Invalid floating-point value: " + owned);
    }
    return result;
}

[[nodiscard]] int ParseInteger(std::string_view value, std::size_t line)
{
    int result = 0;
    const char* begin = value.data();
    const char* end = begin + value.size();
    const std::from_chars_result parsed = std::from_chars(begin, end, result);
    if (parsed.ec != std::errc() || parsed.ptr != end)
    {
        throw ResourceParseError(line, "Invalid integer value: " + std::string(value));
    }
    return result;
}

[[nodiscard]] std::vector<std::string_view> Words(std::string_view value)
{
    std::vector<std::string_view> words;
    while (!value.empty())
    {
        const std::string_view::size_type first = value.find_first_not_of(" \t");
        if (first == std::string_view::npos)
        {
            break;
        }
        value.remove_prefix(first);
        const std::string_view::size_type end = value.find_first_of(" \t");
        words.push_back(value.substr(0, end));
        if (end == std::string_view::npos)
        {
            break;
        }
        value.remove_prefix(end);
    }
    return words;
}

[[nodiscard]] Float3 ParseFloat3(std::string_view arguments, std::size_t line)
{
    const std::vector<std::string_view> words = Words(arguments);
    if (words.size() < 3)
    {
        throw ResourceParseError(line, "Expected three floating-point components");
    }
    return {ParseFloat(words[0], line), ParseFloat(words[1], line), ParseFloat(words[2], line)};
}

[[nodiscard]] Float2 ParseFloat2(std::string_view arguments, std::size_t line)
{
    const std::vector<std::string_view> words = Words(arguments);
    if (words.size() < 2)
    {
        throw ResourceParseError(line, "Expected two floating-point components");
    }
    return {ParseFloat(words[0], line), ParseFloat(words[1], line)};
}

[[nodiscard]] float ParseScalar(std::string_view arguments, std::size_t line)
{
    const std::vector<std::string_view> words = Words(arguments);
    if (words.empty())
    {
        throw ResourceParseError(line, "Expected a floating-point value");
    }
    return ParseFloat(words[0], line);
}

[[nodiscard]] Float3 Subtract(const Float3& left, const Float3& right) noexcept
{
    return {left.X - right.X, left.Y - right.Y, left.Z - right.Z};
}

[[nodiscard]] Float3 Cross(const Float3& left, const Float3& right) noexcept
{
    return {
        left.Y * right.Z - left.Z * right.Y,
        left.Z * right.X - left.X * right.Z,
        left.X * right.Y - left.Y * right.X};
}

[[nodiscard]] Float3 Normalize(const Float3& value) noexcept
{
    const float lengthSquared = value.X * value.X + value.Y * value.Y + value.Z * value.Z;
    if (lengthSquared <= 1.0e-20f)
    {
        return {0.0f, 1.0f, 0.0f};
    }
    const float inverseLength = 1.0f / std::sqrt(lengthSquared);
    return {value.X * inverseLength, value.Y * inverseLength, value.Z * inverseLength};
}

struct FaceCorner
{
    std::size_t Position = 0;
    std::size_t TexCoord = 0;
    std::size_t Normal = 0;
    bool HasTexCoord = false;
    bool HasNormal = false;
};

[[nodiscard]] std::size_t ResolveIndex(
    int parsed,
    std::size_t elementCount,
    std::size_t line,
    std::string_view semantic)
{
    if (parsed == 0)
    {
        throw ResourceParseError(line, std::string(semantic) + " index cannot be zero");
    }

    const std::int64_t index = parsed > 0
                                   ? static_cast<std::int64_t>(parsed - 1)
                                   : static_cast<std::int64_t>(elementCount) + parsed;
    if (index < 0 || index >= static_cast<std::int64_t>(elementCount))
    {
        throw ResourceParseError(line, std::string(semantic) + " index is out of range");
    }
    return static_cast<std::size_t>(index);
}

[[nodiscard]] FaceCorner ParseFaceCorner(
    std::string_view value,
    std::size_t positionCount,
    std::size_t texCoordCount,
    std::size_t normalCount,
    std::size_t line)
{
    FaceCorner result;
    const std::string_view::size_type firstSlash = value.find('/');
    const size_t secondSlash = firstSlash == std::string_view::npos
                                 ? std::string_view::npos
                                 : value.find('/', firstSlash + 1);

    const std::string_view position = value.substr(0, firstSlash);
    if (position.empty())
    {
        throw ResourceParseError(line, "A face corner is missing its position index");
    }
    result.Position = ResolveIndex(ParseInteger(position, line), positionCount, line, "Position");

    if (firstSlash != std::string_view::npos)
    {
        const std::string_view texCoord = value.substr(
            firstSlash + 1,
            secondSlash == std::string_view::npos ? secondSlash : secondSlash - firstSlash - 1);
        if (!texCoord.empty())
        {
            result.TexCoord = ResolveIndex(
                ParseInteger(texCoord, line), texCoordCount, line, "Texture coordinate");
            result.HasTexCoord = true;
        }
    }

    if (secondSlash != std::string_view::npos)
    {
        const std::string_view normal = value.substr(secondSlash + 1);
        if (!normal.empty())
        {
            result.Normal = ResolveIndex(ParseInteger(normal, line), normalCount, line, "Normal");
            result.HasNormal = true;
        }
    }
    return result;
}

void EnsureSection(MeshAsset& mesh, const std::string& materialName)
{
    if (!mesh.Sections.empty() && mesh.Sections.back().MaterialName == materialName &&
        mesh.Sections.back().FirstIndex + mesh.Sections.back().IndexCount == mesh.Indices.size())
    {
        return;
    }
    mesh.Sections.push_back(
        {materialName, static_cast<std::uint32_t>(mesh.Indices.size()), 0});
}

struct VertexKey
{
    std::array<std::uint32_t, 12> Words{};

    bool operator==(const VertexKey& other) const noexcept
    {
        return Words == other.Words;
    }
};

struct VertexKeyHasher
{
    std::size_t operator()(const VertexKey& key) const noexcept
    {
        std::size_t hash = 1469598103934665603ull;
        for (const std::uint32_t word : key.Words)
        {
            hash = (hash ^ static_cast<std::size_t>(word)) * 1099511628211ull;
        }
        return hash;
    }
};

[[nodiscard]] VertexKey MakeVertexKey(const Vertex& vertex) noexcept
{
    const float components[12] = {
        vertex.Position.X,
        vertex.Position.Y,
        vertex.Position.Z,
        vertex.Normal.X,
        vertex.Normal.Y,
        vertex.Normal.Z,
        vertex.TexCoord.X,
        vertex.TexCoord.Y,
        vertex.VertexColor.R,
        vertex.VertexColor.G,
        vertex.VertexColor.B,
        vertex.VertexColor.A};
    VertexKey key;
    for (std::size_t index = 0; index < 12U; ++index)
    {
        const float canonical = components[index] == 0.0f ? 0.0f : components[index];
        std::memcpy(&key.Words[index], &canonical, sizeof(std::uint32_t));
    }
    return key;
}

using VertexDeduplicationMap = std::unordered_map<VertexKey, std::uint32_t, VertexKeyHasher>;

void AppendTriangle(
    MeshAsset& mesh,
    VertexDeduplicationMap& vertexLookup,
    const FaceCorner& corner0,
    const FaceCorner& corner1,
    const FaceCorner& corner2,
    const std::vector<Float3>& positions,
    const std::vector<Float2>& texCoords,
    const std::vector<Float3>& normals,
    const std::string& materialName,
    std::size_t line)
{
    EnsureSection(mesh, materialName);
    const Float3 flatNormal = Normalize(Cross(
        Subtract(positions[corner1.Position], positions[corner0.Position]),
        Subtract(positions[corner2.Position], positions[corner0.Position])));
    const FaceCorner corners[] = {corner0, corner1, corner2};
    for (const FaceCorner& corner : corners)
    {
        Vertex vertex;
        vertex.Position = positions[corner.Position];
        vertex.TexCoord = corner.HasTexCoord ? texCoords[corner.TexCoord] : Float2{};
        vertex.Normal = corner.HasNormal ? normals[corner.Normal] : flatNormal;
        const VertexKey key = MakeVertexKey(vertex);
        const auto existing = vertexLookup.find(key);
        if (existing != vertexLookup.end())
        {
            mesh.Indices.push_back(existing->second);
        }
        else
        {
            if (mesh.Vertices.size() >= std::numeric_limits<std::uint32_t>::max())
            {
                throw ResourceParseError(line, "OBJ mesh vertex count exceeds 32-bit index limit");
            }
            const std::uint32_t newIndex = static_cast<std::uint32_t>(mesh.Vertices.size());
            mesh.Vertices.push_back(vertex);
            vertexLookup.emplace(key, newIndex);
            mesh.Indices.push_back(newIndex);
        }
    }
    mesh.Sections.back().IndexCount += 3;
}

[[nodiscard]] Color ToColor(const Float3& value, float alpha = 1.0f) noexcept
{
    return {value.X, value.Y, value.Z, alpha};
}

[[nodiscard]] std::string StripOptionalQuotes(std::string_view value)
{
    value = Trim(value);
    if (value.size() >= 2U &&
        ((value.front() == '"' && value.back() == '"') ||
         (value.front() == '\'' && value.back() == '\'')))
    {
        value = Trim(value.substr(1U, value.size() - 2U));
    }
    return std::string(value);
}

[[nodiscard]] bool EndsWithMtlExtension(std::string_view token) noexcept
{
    if (!token.empty() && (token.back() == '"' || token.back() == '\''))
    {
        token.remove_suffix(1U);
    }
    if (token.size() < 4U)
    {
        return false;
    }
    const std::string_view suffix = token.substr(token.size() - 4U);
    return suffix[0] == '.' &&
        std::tolower(static_cast<unsigned char>(suffix[1])) == 'm' &&
        std::tolower(static_cast<unsigned char>(suffix[2])) == 't' &&
        std::tolower(static_cast<unsigned char>(suffix[3])) == 'l';
}

[[nodiscard]] std::vector<std::string> ParseMaterialLibraryList(std::string_view arguments)
{
    std::vector<std::string> libraries;
    arguments = Trim(arguments);
    if (arguments.empty())
    {
        return libraries;
    }

    // Preserve spaces inside library paths (e.g. "mtllib My Material.mtl") while still
    // splitting multi-library statements ("mtllib base.mtl detail.mtl") at .mtl boundaries.
    std::size_t segmentStart = 0U;
    std::size_t cursor = 0U;
    while (cursor < arguments.size())
    {
        const std::size_t tokenStart = arguments.find_first_not_of(" \t", cursor);
        if (tokenStart == std::string_view::npos)
        {
            break;
        }
        const std::size_t tokenEnd = arguments.find_first_of(" \t", tokenStart);
        const std::size_t actualEnd = tokenEnd == std::string_view::npos ? arguments.size() : tokenEnd;
        const std::string_view token = arguments.substr(tokenStart, actualEnd - tokenStart);
        if (tokenEnd != std::string_view::npos && EndsWithMtlExtension(token))
        {
            const std::size_t nextNonSpace = arguments.find_first_not_of(" \t", actualEnd);
            if (nextNonSpace != std::string_view::npos)
            {
                const std::string path = StripOptionalQuotes(
                    arguments.substr(segmentStart, actualEnd - segmentStart));
                if (!path.empty())
                {
                    libraries.push_back(path);
                }
                segmentStart = nextNonSpace;
            }
        }
        cursor = actualEnd;
    }

    if (segmentStart < arguments.size())
    {
        const std::string trailing = StripOptionalQuotes(arguments.substr(segmentStart));
        if (!trailing.empty())
        {
            libraries.push_back(trailing);
        }
    }
    return libraries;
}

[[nodiscard]] bool TryParseFiniteFloat(std::string_view token, float& outValue)
{
    if (token.empty())
    {
        return false;
    }
    const std::string owned(token);
    char* end = nullptr;
    const float parsed = std::strtof(owned.c_str(), &end);
    if (end == owned.c_str() || end == nullptr || *end != '\0' || !std::isfinite(parsed))
    {
        return false;
    }
    outValue = parsed;
    return true;
}

struct MtlTextureOptions
{
    std::string Path;
    float BumpMultiplier = 1.0f;
    bool HasBumpMultiplier = false;
};

[[nodiscard]] MtlTextureOptions ParseMtlTextureStatement(
    std::string_view arguments,
    std::size_t line,
    bool strictDisplacementBm = false)
{
    MtlTextureOptions result;
    std::string_view remaining = Trim(arguments);
    while (!remaining.empty() && remaining.front() == '-')
    {
        const std::size_t flagEnd = remaining.find_first_of(" \t");
        const std::string_view flag = remaining.substr(
            0U,
            flagEnd == std::string_view::npos ? remaining.size() : flagEnd);
        remaining = flagEnd == std::string_view::npos
            ? std::string_view{}
            : Trim(remaining.substr(flagEnd));

        auto consumeToken = [&remaining]() -> std::string_view
        {
            if (remaining.empty())
            {
                return {};
            }
            const std::size_t end = remaining.find_first_of(" \t");
            const std::string_view token = remaining.substr(
                0U,
                end == std::string_view::npos ? remaining.size() : end);
            remaining = end == std::string_view::npos
                ? std::string_view{}
                : Trim(remaining.substr(end));
            return token;
        };

        if (flag == "-bm")
        {
            const std::string_view scaleToken = consumeToken();
            if (scaleToken.empty() || remaining.empty())
            {
                if (strictDisplacementBm)
                {
                    throw ResourceParseError(line, "Displacement -bm requires scale and texture path");
                }
                throw ResourceParseError(line, "Texture -bm option requires scale and texture path");
            }
            result.BumpMultiplier = ParseFloat(scaleToken, line);
            result.HasBumpMultiplier = true;
        }
        else if (flag == "-mm")
        {
            (void)consumeToken();
            (void)consumeToken();
        }
        else if (flag == "-o" || flag == "-s" || flag == "-t")
        {
            (void)consumeToken();
            for (int extra = 0; extra < 2; ++extra)
            {
                if (remaining.empty())
                {
                    break;
                }
                const std::size_t nextEnd = remaining.find_first_of(" \t");
                if (nextEnd == std::string_view::npos)
                {
                    // Never consume the final remaining token; it is the texture filename.
                    break;
                }
                float unused = 0.0f;
                if (!TryParseFiniteFloat(remaining.substr(0U, nextEnd), unused))
                {
                    break;
                }
                remaining = Trim(remaining.substr(nextEnd));
            }
        }
        else if (flag == "-boost" || flag == "-texres" || flag == "-clamp" ||
                 flag == "-imfchan" || flag == "-type" || flag == "-blendu" ||
                 flag == "-blendv" || flag == "-cc")
        {
            (void)consumeToken();
        }
        else
        {
            // An unrecognized leading hyphen with no known flag may be a relative filename.
            break;
        }
    }
    result.Path = StripOptionalQuotes(remaining);
    return result;
}

[[nodiscard]] bool IsGrayscaleBumpImage(const ImageAsset& image) noexcept
{
    if (!image.IsValid())
    {
        return false;
    }
    for (std::size_t offset = 0U; offset + 3U < image.PixelsRGBA8.size(); offset += 4U)
    {
        const int r = static_cast<int>(image.PixelsRGBA8[offset]);
        const int g = static_cast<int>(image.PixelsRGBA8[offset + 1U]);
        const int b = static_cast<int>(image.PixelsRGBA8[offset + 2U]);
        if (std::abs(r - g) > 2 || std::abs(r - b) > 2 || std::abs(g - b) > 2)
        {
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::shared_ptr<const ImageAsset> ConvertHeightToNormalMap(
    const ImageAsset& heightImage,
    float bumpMultiplier)
{
    std::shared_ptr<ImageAsset> normalMap = std::make_shared<ImageAsset>();
    normalMap->Width = heightImage.Width;
    normalMap->Height = heightImage.Height;
    normalMap->PixelsRGBA8.resize(
        static_cast<std::size_t>(heightImage.Width) * heightImage.Height * 4U);

    const std::uint32_t width = heightImage.Width;
    const std::uint32_t height = heightImage.Height;
    const float strength = 4.0f * (std::isfinite(bumpMultiplier) ? bumpMultiplier : 1.0f);
    auto sampleHeight = [&heightImage, width](std::uint32_t x, std::uint32_t y) -> float
    {
        const std::size_t pixelOffset = (static_cast<std::size_t>(y) * width + x) * 4U;
        if (!heightImage.PixelsRGBA32F.empty())
        {
            return heightImage.PixelsRGBA32F[pixelOffset];
        }
        return static_cast<float>(heightImage.PixelsRGBA8[pixelOffset]) / 255.0f;
    };

    for (std::uint32_t y = 0U; y < height; ++y)
    {
        const std::uint32_t yPrev = y == 0U ? height - 1U : y - 1U;
        const std::uint32_t yNext = y + 1U == height ? 0U : y + 1U;
        for (std::uint32_t x = 0U; x < width; ++x)
        {
            const std::uint32_t xPrev = x == 0U ? width - 1U : x - 1U;
            const std::uint32_t xNext = x + 1U == width ? 0U : x + 1U;
            const float dhdx = (sampleHeight(xNext, y) - sampleHeight(xPrev, y)) * 0.5f * strength;
            const float dhdy = (sampleHeight(x, yNext) - sampleHeight(x, yPrev)) * 0.5f * strength;
            const Float3 normal = Normalize({-dhdx, -dhdy, 1.0f});
            const std::size_t target = (static_cast<std::size_t>(y) * width + x) * 4U;
            normalMap->PixelsRGBA8[target] = static_cast<std::uint8_t>(
                std::clamp(std::lround((normal.X * 0.5f + 0.5f) * 255.0f), 0L, 255L));
            normalMap->PixelsRGBA8[target + 1U] = static_cast<std::uint8_t>(
                std::clamp(std::lround((normal.Y * 0.5f + 0.5f) * 255.0f), 0L, 255L));
            normalMap->PixelsRGBA8[target + 2U] = static_cast<std::uint8_t>(
                std::clamp(std::lround((normal.Z * 0.5f + 0.5f) * 255.0f), 0L, 255L));
            normalMap->PixelsRGBA8[target + 3U] = 255U;
        }
    }
    return normalMap;
}

struct ParsedMtlMaterial
{
    Material Value;
    bool NormalFromBump = false;
    float BumpMultiplier = 1.0f;
};

[[nodiscard]] std::vector<ParsedMtlMaterial> ParseMtlInternal(std::string_view source)
{
    std::vector<ParsedMtlMaterial> materials;
    ParsedMtlMaterial* currentEntry = nullptr;
    Material* current = nullptr;
    bool authoredEmission = false;
    std::istringstream stream{std::string(source)};
    std::string ownedLine;
    std::size_t lineNumber = 0;
    while (std::getline(stream, ownedLine))
    {
        ++lineNumber;
        const std::pair<std::string_view, std::string_view> split = SplitCommand(ownedLine);
        const std::string_view command = split.first;
        const std::string_view arguments = split.second;
        if (command.empty())
        {
            continue;
        }
        if (command == "newmtl")
        {
            if (arguments.empty())
            {
                throw ResourceParseError(lineNumber, "A material must have a name");
            }
            materials.push_back({});
            currentEntry = &materials.back();
            current = &currentEntry->Value;
            authoredEmission = false;
            current->Name = std::string(arguments);
            continue;
        }
        if (current == nullptr)
        {
            continue;
        }

        if (command == "Ka")
        {
            current->Ambient = ToColor(ParseFloat3(arguments, lineNumber));
        }
        else if (command == "Kd")
        {
            current->Diffuse = ToColor(ParseFloat3(arguments, lineNumber), current->Opacity);
        }
        else if (command == "Ks")
        {
            current->Specular = ToColor(ParseFloat3(arguments, lineNumber));
        }
        else if (command == "Ke")
        {
            current->Emissive = ToColor(ParseFloat3(arguments, lineNumber));
            authoredEmission = true;
        }
        else if (command == "Ns")
        {
            current->Shininess = ParseScalar(arguments, lineNumber);
        }
        else if (command == "d")
        {
            current->Opacity = ParseScalar(arguments, lineNumber);
            current->Diffuse.A = current->Opacity;
        }
        else if (command == "Tr")
        {
            current->Opacity = 1.0f - ParseScalar(arguments, lineNumber);
            current->Diffuse.A = current->Opacity;
        }
        else if (command == "map_Kd")
        {
            current->DiffuseTexture = ParseMtlTextureStatement(arguments, lineNumber).Path;
        }
        else if (command == "map_Bump" || command == "bump" || command == "map_Disp")
        {
            const MtlTextureOptions parsed = ParseMtlTextureStatement(arguments, lineNumber);
            current->NormalTexture = parsed.Path;
            currentEntry->NormalFromBump = true;
            currentEntry->BumpMultiplier = parsed.HasBumpMultiplier ? parsed.BumpMultiplier : 1.0f;
        }
        else if (command == "norm" || command == "map_Kn")
        {
            const MtlTextureOptions parsed = ParseMtlTextureStatement(arguments, lineNumber);
            current->NormalTexture = parsed.Path;
            currentEntry->NormalFromBump = false;
            currentEntry->BumpMultiplier = parsed.HasBumpMultiplier ? parsed.BumpMultiplier : 1.0f;
        }
        else if (command == "disp")
        {
            if (Trim(arguments).empty())
            {
                throw ResourceParseError(lineNumber, "Displacement requires a texture path");
            }
            const MtlTextureOptions parsed = ParseMtlTextureStatement(arguments, lineNumber, true);
            if (parsed.Path.empty())
            {
                throw ResourceParseError(lineNumber, "Displacement requires a texture path");
            }
            if (parsed.HasBumpMultiplier)
            {
                current->DisplacementScale = parsed.BumpMultiplier;
            }
            current->DisplacementTexture = parsed.Path;
            if (std::abs(current->DisplacementScale) > 1.0f)
            {
                throw ResourceParseError(lineNumber, "Displacement scale must be in [-1,1]");
            }
        }
        else if (command == "map_Ke")
        {
            current->EmissionTexture = ParseMtlTextureStatement(arguments, lineNumber).Path;
            if (!authoredEmission)
            {
                current->Emissive = Color{1.0f, 1.0f, 1.0f, 1.0f};
            }
        }
        else if (command == "map_Pr")
        {
            current->RoughnessTexture = ParseMtlTextureStatement(arguments, lineNumber).Path;
        }
        else if (command == "map_d")
        {
            current->OpacityTexture = ParseMtlTextureStatement(arguments, lineNumber).Path;
        }
    }
    return materials;
}

[[nodiscard]] std::vector<std::uint8_t> ReadBinaryFile(
    const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
    {
        throw std::runtime_error("Failed to open image resource: " + path.string());
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    if (size < 0)
    {
        throw std::runtime_error("Failed to query image resource size: " + path.string());
    }
    stream.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> result(static_cast<std::size_t>(size));
    if (size > 0)
    {
        stream.read(
            reinterpret_cast<char*>(result.data()),
            static_cast<std::streamsize>(result.size()));
    }
    if (!stream && size > 0)
    {
        throw std::runtime_error("Failed to read image resource: " + path.string());
    }
    return result;
}

[[nodiscard]] std::shared_ptr<const ImageAsset> LoadTga(
    const std::filesystem::path& path)
{
    const std::vector<std::uint8_t> source = ReadBinaryFile(path);
    if (source.size() < 18U)
    {
        throw std::runtime_error("TGA header is truncated: " + path.string());
    }
    const std::uint8_t idLength = source[0];
    const std::uint8_t colorMapType = source[1];
    const std::uint8_t imageType = source[2];
    const std::uint32_t width =
        static_cast<std::uint32_t>(source[12]) |
        (static_cast<std::uint32_t>(source[13]) << 8U);
    const std::uint32_t height =
        static_cast<std::uint32_t>(source[14]) |
        (static_cast<std::uint32_t>(source[15]) << 8U);
    const std::uint8_t bitsPerPixel = source[16];
    const std::uint8_t descriptor = source[17];
    if (colorMapType != 0 || imageType != 2 ||
        (bitsPerPixel != 24 && bitsPerPixel != 32) ||
        width == 0 || height == 0)
    {
        throw std::runtime_error(
            "Only uncompressed 24-bit and 32-bit true-color TGA images are supported: " +
            path.string());
    }
    if (width > std::numeric_limits<std::size_t>::max() / height)
    {
        throw std::runtime_error("TGA dimensions overflow host memory: " + path.string());
    }
    const std::size_t bytesPerPixel = bitsPerPixel / 8U;
    const std::size_t pixelCount = static_cast<std::size_t>(width) * height;
    if (pixelCount > std::numeric_limits<std::size_t>::max() / bytesPerPixel)
    {
        throw std::runtime_error("TGA dimensions overflow host memory: " + path.string());
    }
    const std::size_t offset = 18U + idLength;
    const std::size_t sourceBytes = pixelCount * bytesPerPixel;
    if (offset > source.size() || sourceBytes > source.size() - offset)
    {
        throw std::runtime_error("TGA pixel data is truncated: " + path.string());
    }

    std::shared_ptr<ImageAsset> result = std::make_shared<ImageAsset>();
    result->Width = width;
    result->Height = height;
    result->PixelsRGBA8.resize(pixelCount * 4U);
    const bool topOrigin = (descriptor & 0x20U) != 0;
    const bool rightOrigin = (descriptor & 0x10U) != 0;
    for (std::uint32_t sourceY = 0; sourceY < height; ++sourceY)
    {
        const std::uint32_t targetY = topOrigin ? sourceY : height - 1U - sourceY;
        for (std::uint32_t sourceX = 0; sourceX < width; ++sourceX)
        {
            const std::uint32_t targetX = rightOrigin ? width - 1U - sourceX : sourceX;
            const std::size_t sourcePixel =
                offset + (static_cast<std::size_t>(sourceY) * width + sourceX) * bytesPerPixel;
            const std::size_t targetPixel =
                (static_cast<std::size_t>(targetY) * width + targetX) * 4U;
            result->PixelsRGBA8[targetPixel] = source[sourcePixel + 2U];
            result->PixelsRGBA8[targetPixel + 1U] = source[sourcePixel + 1U];
            result->PixelsRGBA8[targetPixel + 2U] = source[sourcePixel];
            result->PixelsRGBA8[targetPixel + 3U] =
                bytesPerPixel == 4U ? source[sourcePixel + 3U] : 255U;
        }
    }
    return result;
}

#if defined(_WIN32)
[[nodiscard]] std::shared_ptr<const ImageAsset> LoadWindowsImage(
    const std::filesystem::path& path)
{
    using Microsoft::WRL::ComPtr;
    const HRESULT apartmentResult = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool uninitialize = SUCCEEDED(apartmentResult);
    if (FAILED(apartmentResult) && apartmentResult != RPC_E_CHANGED_MODE)
    {
        throw std::runtime_error("Failed to initialize COM for image decoding");
    }

    ComPtr<IWICImagingFactory> factory;
    HRESULT result = CoCreateInstance(
        CLSID_WICImagingFactory,
        nullptr,
        CLSCTX_INPROC_SERVER,
        IID_PPV_ARGS(factory.GetAddressOf()));
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICFormatConverter> converter;
    if (SUCCEEDED(result))
    {
        result = factory->CreateDecoderFromFilename(
            path.c_str(),
            nullptr,
            GENERIC_READ,
            WICDecodeMetadataCacheOnLoad,
            decoder.GetAddressOf());
    }
    if (SUCCEEDED(result))
        result = decoder->GetFrame(0, frame.GetAddressOf());
    if (SUCCEEDED(result))
        result = factory->CreateFormatConverter(converter.GetAddressOf());
    if (SUCCEEDED(result))
    {
        result = converter->Initialize(
            frame.Get(),
            GUID_WICPixelFormat32bppRGBA,
            WICBitmapDitherTypeNone,
            nullptr,
            0.0,
            WICBitmapPaletteTypeCustom);
    }

    UINT width = 0;
    UINT height = 0;
    if (SUCCEEDED(result))
        result = converter->GetSize(&width, &height);
    std::shared_ptr<ImageAsset> image = std::make_shared<ImageAsset>();
    const std::uint64_t byteCount =
        static_cast<std::uint64_t>(width) * height * 4U;
    if (SUCCEEDED(result) && width > 0 && height > 0 &&
        width <= std::numeric_limits<UINT>::max() / 4U &&
        byteCount <= std::numeric_limits<std::size_t>::max() &&
        byteCount <= std::numeric_limits<UINT>::max())
    {
        image->Width = width;
        image->Height = height;
        image->PixelsRGBA8.resize(static_cast<std::size_t>(byteCount));
        result = converter->CopyPixels(
            nullptr,
            width * 4U,
            static_cast<UINT>(byteCount),
            image->PixelsRGBA8.data());
    }
    else if (SUCCEEDED(result))
    {
        result = E_OUTOFMEMORY;
    }
    // WIC objects must be released while their COM apartment is still active.
    converter.Reset();
    frame.Reset();
    decoder.Reset();
    factory.Reset();
    if (uninitialize)
        CoUninitialize();
    if (FAILED(result) || !image->IsValid())
    {
        throw std::runtime_error("Failed to decode image resource: " + path.string());
    }
    return image;
}
#elif defined(__APPLE__)
[[nodiscard]] std::shared_ptr<const ImageAsset> LoadAppleImage(
    const std::filesystem::path& path)
{
    const std::string utf8 = path.string();
    CFStringRef pathString = CFStringCreateWithBytes(
        nullptr,
        reinterpret_cast<const UInt8*>(utf8.data()),
        static_cast<CFIndex>(utf8.size()),
        kCFStringEncodingUTF8,
        false);
    CFURLRef url = pathString
        ? CFURLCreateWithFileSystemPath(nullptr, pathString, kCFURLPOSIXPathStyle, false)
        : nullptr;
    CGImageSourceRef source = url ? CGImageSourceCreateWithURL(url, nullptr) : nullptr;
    CGImageRef sourceImage = source
        ? CGImageSourceCreateImageAtIndex(source, 0, nullptr)
        : nullptr;
    if (pathString)
        CFRelease(pathString);
    if (url)
        CFRelease(url);
    if (source)
        CFRelease(source);
    if (!sourceImage)
    {
        throw std::runtime_error("Failed to decode image resource: " + path.string());
    }

    std::shared_ptr<ImageAsset> image = std::make_shared<ImageAsset>();
    image->Width = static_cast<std::uint32_t>(CGImageGetWidth(sourceImage));
    image->Height = static_cast<std::uint32_t>(CGImageGetHeight(sourceImage));
    image->PixelsRGBA8.resize(
        static_cast<std::size_t>(image->Width) * image->Height * 4U);
    CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!colorSpace)
    {
        colorSpace = CGColorSpaceCreateDeviceRGB();
    }
    CGContextRef context = CGBitmapContextCreate(
        image->PixelsRGBA8.data(),
        image->Width,
        image->Height,
        8,
        image->Width * 4U,
        colorSpace,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    if (context)
    {
        CGContextTranslateCTM(context, 0.0, image->Height);
        CGContextScaleCTM(context, 1.0, -1.0);
        CGContextDrawImage(
            context,
            CGRectMake(0.0, 0.0, image->Width, image->Height),
            sourceImage);
    }
    if (context)
    {
        CGContextRelease(context);
    }
    if (colorSpace)
    {
        CGColorSpaceRelease(colorSpace);
    }
    CGImageRelease(sourceImage);
    if (!context || !image->IsValid())
    {
        throw std::runtime_error("Failed to convert image resource: " + path.string());
    }
    // Un-premultiply straight alpha so macOS textures match Windows RGBA8 decoding.
    for (std::size_t offset = 0U; offset + 3U < image->PixelsRGBA8.size(); offset += 4U)
    {
        const int alpha = static_cast<int>(image->PixelsRGBA8[offset + 3U]);
        if (alpha > 0 && alpha < 255)
        {
            for (std::size_t channel = 0U; channel < 3U; ++channel)
            {
                const int premultiplied = static_cast<int>(image->PixelsRGBA8[offset + channel]);
                const int straight = std::min(255, (premultiplied * 255 + alpha / 2) / alpha);
                image->PixelsRGBA8[offset + channel] = static_cast<std::uint8_t>(straight);
            }
        }
    }
    return image;
}
#endif

} // namespace

ResourceParseError::ResourceParseError(std::size_t line, const std::string& message)
    : std::runtime_error("Resource parse error at line " + std::to_string(line) + ": " + message),
      Line_(line)
{
}

ObjDocument ResourceParser::ParseObj(std::string_view source)
{
    ObjDocument document;
    std::vector<Float3> positions;
    std::vector<Float2> texCoords;
    std::vector<Float3> normals;
    document.Meshes.push_back({"Default"});
    MeshAsset* currentMesh = &document.Meshes.back();
    VertexDeduplicationMap currentVertexLookup;
    std::string currentMaterial;

    std::istringstream stream{std::string(source)};
    std::string ownedLine;
    std::size_t lineNumber = 0;
    while (std::getline(stream, ownedLine))
    {
        ++lineNumber;
        const std::pair<std::string_view, std::string_view> split = SplitCommand(ownedLine);
        const std::string_view command = split.first;
        const std::string_view arguments = split.second;
        if (command.empty())
        {
            continue;
        }

        if (command == "v")
        {
            positions.push_back(ParseFloat3(arguments, lineNumber));
        }
        else if (command == "vt")
        {
            texCoords.push_back(ParseFloat2(arguments, lineNumber));
        }
        else if (command == "vn")
        {
            normals.push_back(Normalize(ParseFloat3(arguments, lineNumber)));
        }
        else if (command == "o" || command == "g")
        {
            const std::string name = arguments.empty() ? "Unnamed" : std::string(arguments);
            if (currentMesh->Indices.empty())
            {
                currentMesh->Name = name;
            }
            else
            {
                document.Meshes.push_back({name});
                currentMesh = &document.Meshes.back();
                currentVertexLookup.clear();
            }
        }
        else if (command == "usemtl")
        {
            currentMaterial = std::string(arguments);
        }
        else if (command == "mtllib")
        {
            for (std::string& library : ParseMaterialLibraryList(arguments))
            {
                document.MaterialLibraries.push_back(std::move(library));
            }
        }
        else if (command == "f")
        {
            const std::vector<std::string_view> faceWords = Words(arguments);
            if (faceWords.size() < 3)
            {
                throw ResourceParseError(lineNumber, "A face must contain at least three corners");
            }

            std::vector<FaceCorner> corners;
            corners.reserve(faceWords.size());
            for (const std::string_view faceWord : faceWords)
            {
                corners.push_back(ParseFaceCorner(
                    faceWord,
                    positions.size(),
                    texCoords.size(),
                    normals.size(),
                    lineNumber));
            }

            for (std::size_t index = 1; index + 1 < corners.size(); ++index)
            {
                AppendTriangle(
                    *currentMesh,
                    currentVertexLookup,
                    corners[0],
                    corners[index],
                    corners[index + 1],
                    positions,
                    texCoords,
                    normals,
                    currentMaterial,
                    lineNumber);
            }
        }
        else if (command != "s" && command != "l" && command != "p")
        {
            document.Warnings.push_back(
                "Line " + std::to_string(lineNumber) + ": ignored OBJ command " + std::string(command));
        }
    }

    document.Meshes.erase(
        std::remove_if(
            document.Meshes.begin(),
            document.Meshes.end(),
            [](const MeshAsset& mesh) { return mesh.Indices.empty(); }),
        document.Meshes.end());
    return document;
}

std::vector<Material> ResourceParser::ParseMtl(std::string_view source)
{
    std::vector<ParsedMtlMaterial> parsed = ParseMtlInternal(source);
    std::vector<Material> materials;
    materials.reserve(parsed.size());
    for (ParsedMtlMaterial& entry : parsed)
    {
        materials.push_back(std::move(entry.Value));
    }
    return materials;
}

std::string FileResourceLoader::ReadTextFile(const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
    {
        throw std::runtime_error("Failed to open resource: " + path.string());
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    if (size < 0)
    {
        throw std::runtime_error("Failed to query resource size: " + path.string());
    }
    stream.seekg(0, std::ios::beg);
    std::string result(static_cast<std::size_t>(size), '\0');
    if (size > 0)
    {
        stream.read(result.data(), size);
    }
    if (!stream && size > 0)
    {
        throw std::runtime_error("Failed to read resource: " + path.string());
    }
    return result;
}

RayTracing::EnvironmentLight FileResourceLoader::LoadEnvironment(
    const std::filesystem::path& path, float intensity, float rotationRadians)
{
    const std::shared_ptr<const ImageAsset> image = LoadImage(path);
    if (!image)
    {
        throw std::runtime_error("Cannot load environment image: " + path.string());
    }
    RayTracing::EnvironmentLight light;
    light.Intensity = intensity;
    light.RotationRadians = rotationRadians;
    light.Image.Width = image->Width;
    light.Image.Height = image->Height;
    if (!image->PixelsRGBA32F.empty())
    {
        light.Image.PixelsRGBA32F = std::shared_ptr<const std::vector<float>>(image, &image->PixelsRGBA32F);
    }
    else
    {
        light.Image.PixelsRGBA8 = std::shared_ptr<const std::vector<uint8_t>>(image, &image->PixelsRGBA8);
    }
    if (!light.Image.IsValid())
    {
        throw std::runtime_error("Incomplete environment image");
    }
    return RayTracing::PrepareEnvironmentDistribution(light).Light;
}

std::shared_ptr<const ImageAsset> FileResourceLoader::LoadImage(
    const std::filesystem::path& path)
{
    std::string extension = path.extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    if (extension == ".tga")
    {
        return LoadTga(path);
    }
    if (extension == ".hdr" || extension == ".rgbe" || extension == ".pic" || extension == ".pfm")
    {
        return LoadFloatingPointImage(path);
    }
#if defined(_WIN32)
    return LoadWindowsImage(path);
#elif defined(__APPLE__)
    return LoadAppleImage(path);
#else
    throw std::runtime_error(
        "This platform has no decoder for image format " + extension + ": " + path.string());
#endif
}

LoadedModel FileResourceLoader::LoadObj(const std::filesystem::path& path)
{
    LoadedModel model;
    model.Geometry = ResourceParser::ParseObj(ReadTextFile(path));
    std::unordered_map<std::string, std::size_t> materialIndices;
    std::unordered_map<std::string, std::shared_ptr<const ImageAsset>> imageCache;
    for (const std::string& library : model.Geometry.MaterialLibraries)
    {
        const std::filesystem::path libraryPath = path.parent_path() / std::filesystem::u8path(library);
        std::vector<ParsedMtlMaterial> loadedMaterials = ParseMtlInternal(ReadTextFile(libraryPath));
        for (ParsedMtlMaterial& entry : loadedMaterials)
        {
            Material& material = entry.Value;
            struct ResolveTextureCallable
            {
                const std::filesystem::path& libraryPath;
                std::unordered_map<std::string, std::shared_ptr<const ImageAsset>>& imageCache;

                void operator()(
                    std::string& textureName,
                    std::shared_ptr<const ImageAsset>& image,
                    bool decode) const
                {
                    if (textureName.empty())
                    {
                        return;
                    }
                    const std::filesystem::path resolved =
                        (libraryPath.parent_path() / std::filesystem::u8path(textureName))
                            .lexically_normal();
                    textureName = resolved.string();
                    if (!decode)
                    {
                        return;
                    }
                    const auto found = imageCache.find(textureName);
                    if (found != imageCache.end())
                    {
                        image = found->second;
                        return;
                    }
                    image = FileResourceLoader::LoadImage(resolved);
                    imageCache.emplace(textureName, image);
                }
            };
            const ResolveTextureCallable resolveTexture{libraryPath, imageCache};
            resolveTexture(material.DiffuseTexture, material.DiffuseImage, true);
            resolveTexture(material.OpacityTexture, material.OpacityImage, true);
            resolveTexture(material.RoughnessTexture, material.RoughnessImage, true);
            resolveTexture(material.EmissionTexture, material.EmissionImage, true);
            resolveTexture(material.NormalTexture, material.NormalImage, true);
            if (entry.NormalFromBump && material.NormalImage && IsGrayscaleBumpImage(*material.NormalImage))
            {
                const std::string bumpCacheKey =
                    "bump:" + std::to_string(entry.BumpMultiplier) + ":" + material.NormalTexture;
                const auto cachedBump = imageCache.find(bumpCacheKey);
                if (cachedBump != imageCache.end())
                {
                    material.NormalImage = cachedBump->second;
                }
                else
                {
                    std::shared_ptr<const ImageAsset> converted =
                        ConvertHeightToNormalMap(*material.NormalImage, entry.BumpMultiplier);
                    imageCache.emplace(bumpCacheKey, converted);
                    material.NormalImage = std::move(converted);
                }
            }
            resolveTexture(material.DisplacementTexture, material.DisplacementImage, true);

            const auto existing = materialIndices.find(material.Name);
            if (existing == materialIndices.end())
            {
                materialIndices.emplace(material.Name, model.Materials.size());
                model.Materials.push_back(std::move(material));
            }
            else
            {
                model.Materials[existing->second] = std::move(material);
            }
        }
    }
    ApplyHeightDisplacement(model);
    return model;
}

LoadedModel FileResourceLoader::LoadModel(const std::filesystem::path& path)
{
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    if (extension == ".obj")
    {
        return LoadObj(path);
    }
    if (extension == ".ply")
    {
        return LoadPly(path);
    }
    throw std::runtime_error("Unsupported mesh format: " + path.string());
}

} // namespace Arvo::Editor
