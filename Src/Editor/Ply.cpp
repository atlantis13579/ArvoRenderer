#include "Editor/Resources.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace Arvo::Editor
{
namespace
{

enum class PlyFormat { Ascii, LittleEndian, BigEndian };
enum class ScalarType { Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32, Float64 };

struct Property
{
    std::string Name;
    ScalarType Type = ScalarType::Float32;
    bool List = false;
    ScalarType CountType = ScalarType::UInt8;
};

struct Element
{
    std::string Name;
    std::size_t Count = 0;
    std::vector<Property> Properties;
};

[[nodiscard]] ScalarType ParseType(const std::string& name)
{
    if (name == "char" || name == "int8")
    {
        return ScalarType::Int8;
    }
    if (name == "uchar" || name == "uint8")
    {
        return ScalarType::UInt8;
    }
    if (name == "short" || name == "int16")
    {
        return ScalarType::Int16;
    }
    if (name == "ushort" || name == "uint16")
    {
        return ScalarType::UInt16;
    }
    if (name == "int" || name == "int32")
    {
        return ScalarType::Int32;
    }
    if (name == "uint" || name == "uint32")
    {
        return ScalarType::UInt32;
    }
    if (name == "float" || name == "float32")
    {
        return ScalarType::Float32;
    }
    if (name == "double" || name == "float64")
    {
        return ScalarType::Float64;
    }
    throw std::runtime_error("Unsupported PLY scalar type: " + name);
}

[[nodiscard]] unsigned int ScalarBytes(ScalarType type)
{
    switch (type)
    {
    case ScalarType::Int8:
    case ScalarType::UInt8:
        return 1;
    case ScalarType::Int16:
    case ScalarType::UInt16:
        return 2;
    case ScalarType::Int32:
    case ScalarType::UInt32:
    case ScalarType::Float32:
        return 4;
    case ScalarType::Float64:
        return 8;
    }
    throw std::runtime_error("Invalid PLY scalar type");
}

[[nodiscard]] bool IntegerType(ScalarType type)
{
    return type != ScalarType::Float32 && type != ScalarType::Float64;
}

[[nodiscard]] bool SignedType(ScalarType type)
{
    return type == ScalarType::Int8 || type == ScalarType::Int16 || type == ScalarType::Int32;
}

[[nodiscard]] double ReadScalar(std::istream& stream, PlyFormat format, ScalarType type)
{
    if (format == PlyFormat::Ascii)
    {
        std::string token;
        if (!(stream >> token))
        {
            throw std::runtime_error("Truncated ASCII PLY data");
        }
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (end == token.c_str() || *end != '\0' || !std::isfinite(value))
        {
            throw std::runtime_error("Invalid ASCII PLY scalar: " + token);
        }
        if (IntegerType(type))
        {
            const unsigned int bits = ScalarBytes(type) * 8;
            const double minimum = SignedType(type) ? -std::ldexp(1.0, bits - 1) : 0.0;
            const double maximum = std::ldexp(1.0, bits - (SignedType(type) ? 1 : 0)) - 1.0;
            if (std::floor(value) != value || value < minimum || value > maximum)
            {
                throw std::runtime_error("ASCII PLY integer is out of range");
            }
        }
        return value;
    }

    const unsigned int bytes = ScalarBytes(type);
    std::array<unsigned char, 8> data{};
    if (!stream.read(reinterpret_cast<char*>(data.data()), bytes))
    {
        throw std::runtime_error("Truncated binary PLY data");
    }
    std::uint64_t bits = 0;
    for (unsigned int offset = 0; offset < bytes; ++offset)
    {
        const unsigned int source = format == PlyFormat::LittleEndian ? bytes - offset - 1 : offset;
        bits = (bits << 8) | data[source];
    }
    if (type == ScalarType::Float32)
    {
        const std::uint32_t word = static_cast<std::uint32_t>(bits);
        float value = 0;
        std::memcpy(&value, &word, sizeof(value));
        if (!std::isfinite(value))
        {
            throw std::runtime_error("Nonfinite binary PLY float");
        }
        return value;
    }
    if (type == ScalarType::Float64)
    {
        double value = 0;
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value))
        {
            throw std::runtime_error("Nonfinite binary PLY double");
        }
        return value;
    }
    if (SignedType(type) && (bits & (std::uint64_t(1) << (bytes * 8 - 1))) != 0)
    {
        return static_cast<double>(static_cast<std::int64_t>(bits) -
                                   (std::int64_t(1) << (bytes * 8)));
    }
    return static_cast<double>(bits);
}

[[nodiscard]] std::size_t ReadCount(std::istream& stream, PlyFormat format, ScalarType type)
{
    if (!IntegerType(type))
    {
        throw std::runtime_error("PLY list counts and indices require integer types");
    }
    const double value = ReadScalar(stream, format, type);
    if (value < 0 || value > 1'000'000)
    {
        throw std::runtime_error("PLY list count exceeds the supported limit");
    }
    return static_cast<std::size_t>(value);
}

[[nodiscard]] float ToFloat(double value)
{
    if (value < -std::numeric_limits<float>::max() || value > std::numeric_limits<float>::max())
    {
        throw std::runtime_error("PLY attribute exceeds the renderer float range");
    }
    return static_cast<float>(value);
}

[[nodiscard]] float ColorChannel(double value, ScalarType type)
{
    if (IntegerType(type))
    {
        if (SignedType(type))
        {
            throw std::runtime_error("PLY vertex colors require unsigned integers or floats");
        }
        value /= std::ldexp(1.0, ScalarBytes(type) * 8) - 1.0;
    }
    if (value < 0 || value > 1)
    {
        throw std::runtime_error("PLY vertex color is outside [0,1]");
    }
    return ToFloat(value);
}

[[nodiscard]] std::vector<Element> ReadHeader(std::istream& stream, PlyFormat& format)
{
    std::string line;
    if (!std::getline(stream, line))
    {
        throw std::runtime_error("PLY file must begin with the ply signature");
    }
    if (!line.empty() && line.back() == '\r')
    {
        line.pop_back();
    }
    if (line != "ply")
    {
        throw std::runtime_error("PLY file must begin with the ply signature");
    }
    std::vector<Element> elements;
    bool foundFormat = false;
    bool foundEnd = false;
    while (std::getline(stream, line))
    {
        std::istringstream words(line);
        std::string command;
        words >> command;
        if (command == "end_header")
        {
            foundEnd = true;
            break;
        }
        if (command == "comment" || command == "obj_info" || command.empty())
        {
            continue;
        }
        if (command == "format")
        {
            std::string encoding;
            std::string version;
            words >> encoding >> version;
            if (foundFormat || version != "1.0")
            {
                throw std::runtime_error("PLY requires one format declaration with version 1.0");
            }
            foundFormat = true;
            if (encoding == "ascii")
            {
                format = PlyFormat::Ascii;
            }
            else if (encoding == "binary_little_endian")
            {
                format = PlyFormat::LittleEndian;
            }
            else if (encoding == "binary_big_endian")
            {
                format = PlyFormat::BigEndian;
            }
            else
            {
                throw std::runtime_error("Unsupported PLY encoding: " + encoding);
            }
        }
        else if (command == "element")
        {
            Element element;
            words >> element.Name >> element.Count;
            if (!words || element.Count > 20'000'000)
            {
                throw std::runtime_error("Invalid PLY element declaration");
            }
            elements.push_back(std::move(element));
        }
        else if (command == "property")
        {
            if (elements.empty())
            {
                throw std::runtime_error("PLY property has no element");
            }
            Property property;
            std::string type;
            words >> type;
            if (type == "list")
            {
                std::string countType;
                std::string itemType;
                words >> countType >> itemType >> property.Name;
                property.List = true;
                property.CountType = ParseType(countType);
                property.Type = ParseType(itemType);
            }
            else
            {
                words >> property.Name;
                property.Type = ParseType(type);
            }
            if (!words || property.Name.empty())
            {
                throw std::runtime_error("Invalid PLY property declaration");
            }
            elements.back().Properties.push_back(std::move(property));
        }
        else
        {
            throw std::runtime_error("Unknown PLY header command: " + command);
        }
    }
    if (!foundFormat || !foundEnd)
    {
        throw std::runtime_error("Incomplete PLY header");
    }
    return elements;
}

[[nodiscard]] bool HasProperty(const Element& element, const std::string& name)
{
    for (const Property& property : element.Properties)
    {
        if (property.Name == name && !property.List)
        {
            return true;
        }
    }
    return false;
}

[[nodiscard]] Float3 Cross(const Float3& a, const Float3& b)
{
    return {a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X};
}

[[nodiscard]] Float3 Subtract(const Float3& a, const Float3& b)
{
    return {a.X - b.X, a.Y - b.Y, a.Z - b.Z};
}

} // namespace

LoadedModel FileResourceLoader::LoadPly(const std::filesystem::path& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
    {
        throw std::runtime_error("Failed to open PLY mesh: " + path.string());
    }
    PlyFormat format = PlyFormat::Ascii;
    const std::vector<Element> elements = ReadHeader(stream, format);
    LoadedModel model;
    MeshAsset mesh;
    mesh.Name = path.stem().string();
    bool authoredNormals = false;
    bool foundVertices = false;
    bool foundFaces = false;
    for (const Element& element : elements)
    {
        if (element.Name == "vertex")
        {
            if (foundVertices || !HasProperty(element, "x") || !HasProperty(element, "y") ||
                !HasProperty(element, "z") || element.Count > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::runtime_error("PLY requires one vertex element with x, y and z");
            }
            foundVertices = true;
            authoredNormals = HasProperty(element, "nx") && HasProperty(element, "ny") &&
                              HasProperty(element, "nz");
            const bool uvST = HasProperty(element, "s") && HasProperty(element, "t");
            const bool uvUV = HasProperty(element, "u") && HasProperty(element, "v");
            const bool uvTexture = HasProperty(element, "texture_u") && HasProperty(element, "texture_v");
            const bool colors = HasProperty(element, "red") && HasProperty(element, "green") &&
                                HasProperty(element, "blue");
            mesh.Vertices.reserve(element.Count);
            for (std::size_t row = 0; row < element.Count; ++row)
            {
                Vertex vertex;
                for (const Property& property : element.Properties)
                {
                    if (property.List)
                    {
                        const std::size_t count = ReadCount(stream, format, property.CountType);
                        for (std::size_t item = 0; item < count; ++item)
                        {
                            (void)ReadScalar(stream, format, property.Type);
                        }
                        continue;
                    }
                    const double value = ReadScalar(stream, format, property.Type);
                    const std::string& name = property.Name;
                    if (name == "x")
                    {
                        vertex.Position.X = ToFloat(value);
                    }
                    else if (name == "y")
                    {
                        vertex.Position.Y = ToFloat(value);
                    }
                    else if (name == "z")
                    {
                        vertex.Position.Z = ToFloat(value);
                    }
                    else if (authoredNormals && name == "nx")
                    {
                        vertex.Normal.X = ToFloat(value);
                    }
                    else if (authoredNormals && name == "ny")
                    {
                        vertex.Normal.Y = ToFloat(value);
                    }
                    else if (authoredNormals && name == "nz")
                    {
                        vertex.Normal.Z = ToFloat(value);
                    }
                    else if ((uvST && name == "s") || (!uvST && uvUV && name == "u") ||
                             (!uvST && !uvUV && uvTexture && name == "texture_u"))
                    {
                        vertex.TexCoord.X = ToFloat(value);
                    }
                    else if ((uvST && name == "t") || (!uvST && uvUV && name == "v") ||
                             (!uvST && !uvUV && uvTexture && name == "texture_v"))
                    {
                        vertex.TexCoord.Y = ToFloat(value);
                    }
                    else if (colors && name == "red")
                    {
                        vertex.VertexColor.R = ColorChannel(value, property.Type);
                    }
                    else if (colors && name == "green")
                    {
                        vertex.VertexColor.G = ColorChannel(value, property.Type);
                    }
                    else if (colors && name == "blue")
                    {
                        vertex.VertexColor.B = ColorChannel(value, property.Type);
                    }
                    else if (colors && name == "alpha")
                    {
                        vertex.VertexColor.A = ColorChannel(value, property.Type);
                    }
                }
                mesh.Vertices.push_back(vertex);
            }
        }
        else if (element.Name == "face")
        {
            if (foundFaces)
            {
                throw std::runtime_error("PLY contains multiple face elements");
            }
            foundFaces = true;
            bool hasIndices = false;
            for (const Property& property : element.Properties)
            {
                if (property.List && (property.Name == "vertex_indices" || property.Name == "vertex_index"))
                {
                    if (hasIndices)
                    {
                        throw std::runtime_error("PLY face has multiple vertex index properties");
                    }
                    hasIndices = true;
                    if (!IntegerType(property.Type))
                    {
                        throw std::runtime_error("PLY face indices require an integer type");
                    }
                }
            }
            if (!hasIndices)
            {
                throw std::runtime_error("PLY faces require a vertex_indices list");
            }
            for (std::size_t row = 0; row < element.Count; ++row)
            {
                std::vector<std::uint32_t> face;
                for (const Property& property : element.Properties)
                {
                    if (!property.List)
                    {
                        (void)ReadScalar(stream, format, property.Type);
                        continue;
                    }
                    const std::size_t count = ReadCount(stream, format, property.CountType);
                    const bool indices = property.Name == "vertex_indices" || property.Name == "vertex_index";
                    if (indices && (count < 3 || count > 4096))
                    {
                        throw std::runtime_error("PLY face must contain between 3 and 4096 vertices");
                    }
                    for (std::size_t item = 0; item < count; ++item)
                    {
                        const double value = ReadScalar(stream, format, property.Type);
                        if (indices)
                        {
                            if (value < 0 || value > std::numeric_limits<std::uint32_t>::max())
                            {
                                throw std::runtime_error("PLY face index is out of range");
                            }
                            face.push_back(static_cast<std::uint32_t>(value));
                        }
                    }
                }
                for (std::size_t corner = 1; corner + 1 < face.size(); ++corner)
                {
                    if (mesh.Indices.size() > std::numeric_limits<std::uint32_t>::max() - 3)
                    {
                        throw std::runtime_error("PLY mesh index count exceeds the renderer limit");
                    }
                    mesh.Indices.push_back(face[0]);
                    mesh.Indices.push_back(face[corner]);
                    mesh.Indices.push_back(face[corner + 1]);
                }
            }
        }
        else
        {
            for (std::size_t row = 0; row < element.Count; ++row)
            {
                for (const Property& property : element.Properties)
                {
                    const std::size_t count = property.List ? ReadCount(stream, format, property.CountType) : 1;
                    for (std::size_t item = 0; item < count; ++item)
                    {
                        (void)ReadScalar(stream, format, property.Type);
                    }
                }
            }
        }
    }
    if (!foundVertices || !foundFaces || mesh.Vertices.empty() || mesh.Indices.empty())
    {
        throw std::runtime_error("PLY mesh requires nonempty vertices and faces");
    }
    for (std::uint32_t index : mesh.Indices)
    {
        if (index >= mesh.Vertices.size())
        {
            throw std::runtime_error("PLY face references a missing vertex");
        }
    }
    if (!authoredNormals)
    {
        for (Vertex& vertex : mesh.Vertices)
        {
            vertex.Normal = {};
        }
        for (std::size_t index = 0; index < mesh.Indices.size(); index += 3)
        {
            Vertex& a = mesh.Vertices[mesh.Indices[index]];
            Vertex& b = mesh.Vertices[mesh.Indices[index + 1]];
            Vertex& c = mesh.Vertices[mesh.Indices[index + 2]];
            const Float3 normal = Cross(Subtract(b.Position, a.Position), Subtract(c.Position, a.Position));
            for (Vertex* vertex : {&a, &b, &c})
            {
                vertex->Normal.X += normal.X;
                vertex->Normal.Y += normal.Y;
                vertex->Normal.Z += normal.Z;
            }
        }
    }
    for (Vertex& vertex : mesh.Vertices)
    {
        const float lengthSquared = vertex.Normal.X * vertex.Normal.X +
                                    vertex.Normal.Y * vertex.Normal.Y + vertex.Normal.Z * vertex.Normal.Z;
        if (!std::isfinite(lengthSquared))
        {
            throw std::runtime_error("PLY vertex has an invalid normal");
        }
        if (lengthSquared > 1.0e-20f)
        {
            const float inverseLength = 1.0f / std::sqrt(lengthSquared);
            vertex.Normal.X *= inverseLength;
            vertex.Normal.Y *= inverseLength;
            vertex.Normal.Z *= inverseLength;
        }
        else
        {
            vertex.Normal = {0, 1, 0};
        }
    }
    Material material;
    material.Name = "PLY Default";
    material.Scattering.Model = RayTracing::MaterialModel::Diffuse;
    mesh.Sections.push_back({material.Name, 0, static_cast<std::uint32_t>(mesh.Indices.size())});
    model.Materials.push_back(std::move(material));
    model.Geometry.Meshes.push_back(std::move(mesh));
    return model;
}

} // namespace Arvo::Editor
