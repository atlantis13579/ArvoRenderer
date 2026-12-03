#include "Editor/Displacement.hpp"
#include "Editor/Resources.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace Arvo::Editor
{
namespace
{
constexpr std::uint32_t Segments = 8;
constexpr std::uint32_t MaximumTriangles = 4'000'000;

struct PositionKey
{
    std::array<std::uint32_t, 3> Bits{};

    bool operator==(const PositionKey& other) const
    {
        return Bits == other.Bits;
    }
};

struct PositionHasher
{
    std::size_t operator()(const PositionKey& key) const
    {
        std::size_t hash = 1469598103934665603ull;
        for (std::uint32_t word : key.Bits)
        {
            hash = (hash ^ word) * 1099511628211ull;
        }
        return hash;
    }
};

[[nodiscard]] PositionKey Key(const Float3& point)
{
    PositionKey key;
    const float components[]{point.X, point.Y, point.Z};
    for (std::size_t index = 0; index < 3; ++index)
    {
        float value = components[index] == 0 ? 0 : components[index];
        std::memcpy(&key.Bits[index], &value, sizeof(value));
    }
    return key;
}

[[nodiscard]] Float3 Subtract(const Float3& a, const Float3& b)
{
    return {a.X - b.X, a.Y - b.Y, a.Z - b.Z};
}

[[nodiscard]] Float3 Cross(const Float3& a, const Float3& b)
{
    return {a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X};
}

void Add(Float3& target, const Float3& value)
{
    target.X += value.X;
    target.Y += value.Y;
    target.Z += value.Z;
}

[[nodiscard]] Float3 Unit(const Float3& vector)
{
    const float scale = std::max({std::abs(vector.X), std::abs(vector.Y), std::abs(vector.Z)});
    if (!(scale > 0) || !std::isfinite(scale))
    {
        return {0, 1, 0};
    }
    const Float3 normalized{vector.X / scale, vector.Y / scale, vector.Z / scale};
    const float inverseLength = 1.0f / std::sqrt(normalized.X * normalized.X +
                                                 normalized.Y * normalized.Y + normalized.Z * normalized.Z);
    return {normalized.X * inverseLength, normalized.Y * inverseLength, normalized.Z * inverseLength};
}

[[nodiscard]] bool Finite(const Float3& vector)
{
    return std::isfinite(vector.X) && std::isfinite(vector.Y) && std::isfinite(vector.Z);
}

[[nodiscard]] float HeightTexel(const ImageAsset& image, std::uint32_t x, std::uint32_t y)
{
    const std::size_t offset = (std::size_t(y) * image.Width + x) * 4;
    const float value = image.PixelsRGBA32F.empty()
        ? image.PixelsRGBA8[offset] / 255.0f : image.PixelsRGBA32F[offset];
    if (!std::isfinite(value))
    {
        throw std::runtime_error("Displacement height image contains a nonfinite value");
    }
    return std::clamp(value, 0.0f, 1.0f);
}

[[nodiscard]] float SampleHeight(const ImageAsset& image, const Float2& uv)
{
    if (!std::isfinite(uv.X) || !std::isfinite(uv.Y))
    {
        throw std::runtime_error("Displacement requires finite mesh UVs");
    }
    const double u = double(uv.X) - std::floor(double(uv.X));
    const double v = double(-uv.Y) - std::floor(double(-uv.Y));
    const double px = u * image.Width - 0.5;
    const double py = v * image.Height - 0.5;
    const double fx = px - std::floor(px);
    const double fy = py - std::floor(py);
    const std::int64_t x0 = static_cast<std::int64_t>(std::floor(px));
    const std::int64_t y0 = static_cast<std::int64_t>(std::floor(py));
    const std::int64_t width = image.Width;
    const std::int64_t height = image.Height;
    const std::uint32_t xA = static_cast<std::uint32_t>((x0 % width + width) % width);
    const std::uint32_t xB = static_cast<std::uint32_t>(((x0 + 1) % width + width) % width);
    const std::uint32_t yA = static_cast<std::uint32_t>((y0 % height + height) % height);
    const std::uint32_t yB = static_cast<std::uint32_t>(((y0 + 1) % height + height) % height);
    const double a = HeightTexel(image, xA, yA) * (1 - fx) + HeightTexel(image, xB, yA) * fx;
    const double b = HeightTexel(image, xA, yB) * (1 - fx) + HeightTexel(image, xB, yB) * fx;
    return static_cast<float>(a * (1 - fy) + b * fy);
}

[[nodiscard]] const Material* TriangleMaterial(const MeshAsset& mesh,
                                                const std::vector<Material>& materials,
                                                std::size_t firstIndex)
{
    for (const MeshSection& section : mesh.Sections)
    {
        if (firstIndex >= section.FirstIndex &&
            firstIndex + 2 < std::size_t(section.FirstIndex) + section.IndexCount)
        {
            for (const Material& material : materials)
            {
                if (material.Name == section.MaterialName)
                {
                    return &material;
                }
            }
            break;
        }
    }
    return nullptr;
}

[[nodiscard]] float ModelExtent(const std::vector<MeshAsset>& meshes)
{
    Float3 minimum{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                   std::numeric_limits<float>::max()};
    Float3 maximum{-minimum.X, -minimum.Y, -minimum.Z};
    for (const MeshAsset& mesh : meshes)
    {
        for (const Vertex& vertex : mesh.Vertices)
        {
            if (!Finite(vertex.Position))
            {
                throw std::runtime_error("Displacement requires finite source positions");
            }
            minimum.X = std::min(minimum.X, vertex.Position.X);
            minimum.Y = std::min(minimum.Y, vertex.Position.Y);
            minimum.Z = std::min(minimum.Z, vertex.Position.Z);
            maximum.X = std::max(maximum.X, vertex.Position.X);
            maximum.Y = std::max(maximum.Y, vertex.Position.Y);
            maximum.Z = std::max(maximum.Z, vertex.Position.Z);
        }
    }
    const float extent = std::max({maximum.X - minimum.X, maximum.Y - minimum.Y,
                                   maximum.Z - minimum.Z});
    if (!(extent > 0) || !std::isfinite(extent))
    {
        throw std::runtime_error("Displacement requires a finite nonzero model extent");
    }
    return extent;
}

[[nodiscard]] std::unordered_map<PositionKey, Float3, PositionHasher> DisplacementDirections(
    const MeshAsset& mesh)
{
    std::unordered_map<PositionKey, Float3, PositionHasher> directions;
    for (std::size_t first = 0; first + 2 < mesh.Indices.size(); first += 3)
    {
        const Vertex& a = mesh.Vertices.at(mesh.Indices[first]);
        const Vertex& b = mesh.Vertices.at(mesh.Indices[first + 1]);
        const Vertex& c = mesh.Vertices.at(mesh.Indices[first + 2]);
        const Float3 normal = Cross(Subtract(b.Position, a.Position), Subtract(c.Position, a.Position));
        if (!Finite(normal))
        {
            throw std::runtime_error("Displacement source triangle has an invalid normal");
        }
        Add(directions[Key(a.Position)], normal);
        Add(directions[Key(b.Position)], normal);
        Add(directions[Key(c.Position)], normal);
    }
    for (std::pair<const PositionKey, Float3>& entry : directions)
    {
        if (!Finite(entry.second))
        {
            throw std::runtime_error("Displacement vertex has an invalid accumulated normal");
        }
        entry.second = Unit(entry.second);
    }
    return directions;
}

[[nodiscard]] Vertex Interpolate(const Vertex& a, const Vertex& b, const Vertex& c,
                                 const Float3& aDirection, const Float3& bDirection,
                                 const Float3& cDirection, std::uint32_t i, std::uint32_t j,
                                 const ImageAsset& image, float scale)
{
    const float u = float(i) / Segments;
    const float v = float(j) / Segments;
    const float w = 1.0f - u - v;
    Vertex result;
    result.Position = {w * a.Position.X + u * b.Position.X + v * c.Position.X,
                       w * a.Position.Y + u * b.Position.Y + v * c.Position.Y,
                       w * a.Position.Z + u * b.Position.Z + v * c.Position.Z};
    result.TexCoord = {w * a.TexCoord.X + u * b.TexCoord.X + v * c.TexCoord.X,
                       w * a.TexCoord.Y + u * b.TexCoord.Y + v * c.TexCoord.Y};
    result.VertexColor = {w * a.VertexColor.R + u * b.VertexColor.R + v * c.VertexColor.R,
                          w * a.VertexColor.G + u * b.VertexColor.G + v * c.VertexColor.G,
                          w * a.VertexColor.B + u * b.VertexColor.B + v * c.VertexColor.B,
                          w * a.VertexColor.A + u * b.VertexColor.A + v * c.VertexColor.A};
    const Float3 direction = Unit({w * aDirection.X + u * bDirection.X + v * cDirection.X,
                                   w * aDirection.Y + u * bDirection.Y + v * cDirection.Y,
                                   w * aDirection.Z + u * bDirection.Z + v * cDirection.Z});
    const float offset = (SampleHeight(image, result.TexCoord) - 0.5f) * scale;
    result.Position.X += direction.X * offset;
    result.Position.Y += direction.Y * offset;
    result.Position.Z += direction.Z * offset;
    result.Normal = {};
    if (!Finite(result.Position))
    {
        throw std::runtime_error("Displaced geometry exceeds the renderer float range");
    }
    return result;
}

void AppendFace(MeshAsset& destination, std::uint32_t a, std::uint32_t b, std::uint32_t c)
{
    const Float3 normal = Cross(
        Subtract(destination.Vertices[b].Position, destination.Vertices[a].Position),
        Subtract(destination.Vertices[c].Position, destination.Vertices[a].Position));
    Add(destination.Vertices[a].Normal, normal);
    Add(destination.Vertices[b].Normal, normal);
    Add(destination.Vertices[c].Normal, normal);
    destination.Indices.push_back(a);
    destination.Indices.push_back(b);
    destination.Indices.push_back(c);
}

} // namespace

void ApplyHeightDisplacement(LoadedModel& model)
{
    bool enabled = false;
    for (const Material& material : model.Materials)
    {
        if (!std::isfinite(material.DisplacementScale) || std::abs(material.DisplacementScale) > 1)
        {
            throw std::runtime_error("Displacement scale must be finite and in [-1,1]");
        }
        enabled |= material.DisplacementImage && material.DisplacementImage->IsValid() &&
                   material.DisplacementScale != 0;
    }
    if (!enabled)
    {
        return;
    }
    const float extent = ModelExtent(model.Geometry.Meshes);
    for (MeshAsset& mesh : model.Geometry.Meshes)
    {
        if (mesh.Indices.size() % 3 != 0)
        {
            throw std::runtime_error("Displacement requires triangle-list geometry");
        }
        bool meshEnabled = false;
        std::uint64_t outputTriangles = 0;
        for (std::size_t first = 0; first < mesh.Indices.size(); first += 3)
        {
            const Material* material = TriangleMaterial(mesh, model.Materials, first);
            const bool displaced = material && material->DisplacementImage &&
                material->DisplacementImage->IsValid() && material->DisplacementScale != 0;
            meshEnabled |= displaced;
            outputTriangles += displaced ? Segments * Segments : 1;
            if (outputTriangles > MaximumTriangles)
            {
                throw std::runtime_error("Displaced mesh exceeds the four-million-triangle limit");
            }
        }
        if (!meshEnabled)
        {
            continue;
        }
        const std::unordered_map<PositionKey, Float3, PositionHasher> directions =
            DisplacementDirections(mesh);
        MeshAsset output;
        output.Name = mesh.Name;
        output.Indices.reserve(std::size_t(outputTriangles) * 3);
        for (std::size_t first = 0; first < mesh.Indices.size(); first += 3)
        {
            const Material* material = TriangleMaterial(mesh, model.Materials, first);
            const bool displaced = material && material->DisplacementImage &&
                material->DisplacementImage->IsValid() && material->DisplacementScale != 0;
            const std::string name = material ? material->Name : std::string();
            if (output.Sections.empty() || output.Sections.back().MaterialName != name)
            {
                output.Sections.push_back({name, static_cast<std::uint32_t>(output.Indices.size()), 0});
            }
            const Vertex& a = mesh.Vertices.at(mesh.Indices[first]);
            const Vertex& b = mesh.Vertices.at(mesh.Indices[first + 1]);
            const Vertex& c = mesh.Vertices.at(mesh.Indices[first + 2]);
            if (!displaced)
            {
                const std::uint32_t base = static_cast<std::uint32_t>(output.Vertices.size());
                output.Vertices.push_back(a);
                output.Vertices.push_back(b);
                output.Vertices.push_back(c);
                output.Indices.insert(output.Indices.end(), {base, base + 1, base + 2});
                output.Sections.back().IndexCount += 3;
                continue;
            }
            if (material->SampledEmitter)
            {
                throw std::runtime_error("Analytic emitter proxy geometry cannot use height displacement");
            }
            const Float3 aDirection = directions.at(Key(a.Position));
            const Float3 bDirection = directions.at(Key(b.Position));
            const Float3 cDirection = directions.at(Key(c.Position));
            const ImageAsset& image = *material->DisplacementImage;
            const float scale = extent * material->DisplacementScale;
            std::array<std::array<std::uint32_t, Segments + 1>, Segments + 1> grid{};
            for (std::uint32_t i = 0; i <= Segments; ++i)
            {
                for (std::uint32_t j = 0; i + j <= Segments; ++j)
                {
                    if (output.Vertices.size() >= std::numeric_limits<std::uint32_t>::max())
                    {
                        throw std::runtime_error("Displaced mesh vertex count exceeds the renderer limit");
                    }
                    grid[i][j] = static_cast<std::uint32_t>(output.Vertices.size());
                    output.Vertices.push_back(Interpolate(a, b, c, aDirection, bDirection, cDirection,
                                                          i, j, image, scale));
                }
            }
            for (std::uint32_t i = 0; i < Segments; ++i)
            {
                for (std::uint32_t j = 0; i + j < Segments; ++j)
                {
                    AppendFace(output, grid[i][j], grid[i + 1][j], grid[i][j + 1]);
                    if (i + j + 1 < Segments)
                    {
                        AppendFace(output, grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]);
                    }
                }
            }
            output.Sections.back().IndexCount += Segments * Segments * 3;
            const std::uint32_t firstVertex = grid[0][0];
            for (std::uint32_t vertex = firstVertex; vertex < output.Vertices.size(); ++vertex)
            {
                output.Vertices[vertex].Normal = Unit(output.Vertices[vertex].Normal);
            }
        }
        mesh = std::move(output);
    }
}

} // namespace Arvo::Editor
