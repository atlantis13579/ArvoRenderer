#pragma once

#include "Distributed/Http.h"
#include "Distributed/Distributed.h"
#include "Renderer/RayTracing.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace Arvo::Distributed::Protocol
{
// Version 10 requires complete Markov-chain settings. Crop retries must replay
// the same full-image bootstrap and chains instead of resetting local seeds.
// Version 12 restores DXR offline jobs using the same HLSL as realtime preview.
// Version 11 workers excluded DXR and must not serve this capability contract.
// Version 13 requires the global photon budget, radius, seed and path classes.
// Crops must replay the same light population, including missed emission paths.
// Version 14 requires progressive per-pass budgets, seeds, initial radius, alpha
// and path classes. Tile retries replay all passes, retaining local pixel state.
// Version 15 requires the global VCM light population, seed and radius schedule.
// Crops replay every light path/pass and retain full-image light-tracing density.
// Version 16 requires Point GI area, surface budget, bake samples and seed.
// Every crop rebuilds the same global cache; pixel samples use absolute coordinates.
// Version 17 requires spatial-reconstruction controls. Workers render the halo
// in full-film coordinates and return only the requested core RGBA rectangle.
// Version 18 carries the observation seed. Every tile and retry must replay the
// same camera, light-population and blue-noise frame domains.
// Version 19 negotiates display versus lossless film/geometry tile payloads.
// Raw tiles echo the complete request identity before any assembly is accepted.
// Version 20 requires denoiser-aware pilot allocation and variance-credit controls.
// Version 21 carries the complete homogeneous medium for transport and retry identity.
// Version 22 carries radiometry in requests and raw-film identity. Spectral
// camera observations retain signed linear RGB until display reconstruction.
// Version 23 carries both rigid camera keyframes and their shutter interval.
// Version 24 carries per-instance rigid tracks, including scene/cache identity.
// Version 25 carries optional normal/plane/material guidance for spatial filters.
// Guides use the expanded full-film raster, including both adaptive pilot halos.
// Version 26 transports native reconstructed radiance and central surface albedo for EXR output.
// Version 29 carries environment image identity, intensity, rotation and native CDF sampling.
// Version 30 uses power-weighted source selection for native light populations.
// Version 31 includes mapped GGX slopes and texture-aware cached path vertices.
// Version 32 carries textured emission and material-specific emitted-radiance spectra.
// Version 33 carries wavelength-dependent dielectric indices on both sides of a boundary.
// Version 34 carries dielectric interior absorption per world unit.
// Version 37 identifies the per-patch dicing plan and transport batch bounds.
inline constexpr const char* Version = "37";

std::string EncodeInstanceMotions(std::vector<InstanceMotionOverride>);
std::vector<InstanceMotionOverride> ParseInstanceMotions(const std::string&);
void ApplyInstanceMotions(RayTracing::Scene&, const std::vector<InstanceMotionOverride>&);

inline std::string Number(double value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(17) << value;
    return text.str();
}

inline std::uint32_t UInt(const std::map<std::string, std::string>& fields,
                          const std::string& name, std::uint32_t minimum, std::uint32_t maximum)
{
    const std::string& text = fields.at(name);
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
    {
        throw std::runtime_error("Invalid numeric field: " + name);
    }
    const unsigned long long value = std::stoull(text);
    if (value < minimum || value > maximum)
    {
        throw std::runtime_error("Protocol field out of range: " + name);
    }
    return static_cast<std::uint32_t>(value);
}

inline float Float(const std::map<std::string, std::string>& fields, const std::string& name)
{
    // Parse through double under the classic "C" locale so non-English OS locales
    // never reject '.' decimals and IEEE-754 float subnormals never throw ERANGE.
    const std::string& text = fields.at(name);
    if (text.empty() ||
        std::isspace(static_cast<unsigned char>(text.front())) != 0 ||
        std::isspace(static_cast<unsigned char>(text.back())) != 0)
    {
        throw std::runtime_error("Invalid finite floating-point field: " + name);
    }
    std::istringstream stream(text);
    stream.imbue(std::locale::classic());
    double parsed = 0.0;
    stream >> parsed;
    if (!stream || stream.peek() != std::char_traits<char>::eof() || !std::isfinite(parsed) ||
        std::fabs(parsed) > static_cast<double>(std::numeric_limits<float>::max()))
    {
        throw std::runtime_error("Invalid finite floating-point field: " + name);
    }
    const float value = static_cast<float>(parsed);
    if (!std::isfinite(value))
    {
        throw std::runtime_error("Invalid finite floating-point field: " + name);
    }
    return value;
}

inline float ReadNextFloat(const std::map<std::string, std::string>& fields, std::size_t& cursor)
{
    return Float(fields, std::to_string(cursor++));
}

inline constexpr size_t MaximumMaterialOverrides = 4096;

inline std::string VectorText(RayTracing::Float3 value)
{
    return Number(value.X) + ',' + Number(value.Y) + ',' + Number(value.Z);
}

inline RayTracing::Float3 Vector(const std::string& text)
{
    const std::string::size_type first = text.find(',');
    const std::string::size_type second = first == std::string::npos ? std::string::npos : text.find(',', first + 1);
    if (second == std::string::npos || text.find(',', second + 1) != std::string::npos)
    {
        throw std::runtime_error("Expected three comma-separated medium components");
    }
    const std::map<std::string, std::string> parts{
        {"x", text.substr(0, first)},
        {"y", text.substr(first + 1, second - first - 1)},
        {"z", text.substr(second + 1)}
    };
    return {Float(parts, "x"), Float(parts, "y"), Float(parts, "z")};
}

inline std::string EncodeCameraExposure(const RayTracing::MotionData::Exposure& exposure)
{
    std::string error;
    if (!RayTracing::ValidateCameraMotion(exposure, error))
    {
        throw std::runtime_error(error);
    }
    std::string text = std::to_string(exposure.Enabled) + ',' + Number(exposure.Interval.Open) + ',' +
                       Number(exposure.Interval.Close);
    for (const Arvo::RayTracing::MotionData::Pose& pose : {exposure.Motion.Start, exposure.Motion.End})
    {
        text += ',' + Number(pose.Rotation.X) + ',' + Number(pose.Rotation.Y) + ',' +
                Number(pose.Rotation.Z) + ',' + Number(pose.Rotation.W) + ',' + VectorText(pose.Translation);
    }
    return text;
}

inline RayTracing::MotionData::Exposure ParseCameraExposure(const std::string& text)
{
    constexpr size_t FieldCount = 17;
    std::map<std::string, std::string> fields;
    size_t begin = 0;
    for (size_t i = 0; i < FieldCount; ++i)
    {
        const size_t end = text.find(',', begin);
        if ((i + 1 < FieldCount) == (end == std::string::npos))
        {
            throw std::runtime_error("Incomplete camera exposure record");
        }
        fields[std::to_string(i)] = text.substr(begin, end == std::string::npos ? end : end - begin);
        begin = end == std::string::npos ? text.size() : end + 1;
    }
    RayTracing::MotionData::Exposure result;
    result.Enabled = UInt(fields, "0", 0, 1);
    result.Interval = {Float(fields, "1"), Float(fields, "2")};
    size_t cursor = 3;
    for (Arvo::RayTracing::MotionData::Pose* pose : {&result.Motion.Start, &result.Motion.End})
    {
        pose->Rotation = {ReadNextFloat(fields, cursor), ReadNextFloat(fields, cursor),
                          ReadNextFloat(fields, cursor), ReadNextFloat(fields, cursor)};
        pose->Translation = {ReadNextFloat(fields, cursor), ReadNextFloat(fields, cursor),
                             ReadNextFloat(fields, cursor)};
    }
    std::string error;
    if (!RayTracing::ValidateCameraMotion(result, error))
    {
        throw std::runtime_error(error);
    }
    return result;
}

inline std::string EncodeMaterials(std::vector<MaterialOverride> materials)
{
    if (materials.size() > MaximumMaterialOverrides)
    {
        throw std::runtime_error("Too many material overrides");
    }
    std::sort(materials.begin(), materials.end(), [](const MaterialOverride& a, const MaterialOverride& b)
    {
        return a.Index < b.Index;
    });
    std::string result;
    uint32_t previous = 0;
    bool first = true;
    for (const Arvo::Distributed::MaterialOverride& entry : materials)
    {
        if (!first && entry.Index == previous)
        {
            throw std::runtime_error("Duplicate material override");
        }
        std::string error;
        if (!RayTracing::ValidateMaterialScattering(entry.Scattering, error))
        {
            throw std::runtime_error(error);
        }
        if (!first)
        {
            result += ';';
        }
        first = false;
        previous = entry.Index;
        const Arvo::RayTracing::MaterialScattering& value = entry.Scattering;
        result += std::to_string(entry.Index) + ',' + RayTracing::MaterialModelKey(value.Model);
        for (float scalar : {value.MicrofacetSlope, value.ExteriorIndex, value.InteriorIndex,
                             value.ConductorIndex.X, value.ConductorIndex.Y, value.ConductorIndex.Z,
                             value.ConductorExtinction.X, value.ConductorExtinction.Y, value.ConductorExtinction.Z})
        {
            result += ',' + Number(scalar);
        }
        // Optional trailing fields preserve the legacy material form. Older
        // workers reject these extra columns rather than silently dropping SSS.
        const bool absorbing = value.InteriorAbsorption.X != 0 || value.InteriorAbsorption.Y != 0 ||
                               value.InteriorAbsorption.Z != 0;
        if (value.SubsurfaceMeanFreePath != 0 || value.SubsurfaceAlbedoScale != 1 || value.SubsurfaceAnisotropy != 0 ||
            value.ExteriorAbbeNumber != 0 || value.InteriorAbbeNumber != 0 || absorbing)
        {
            for (float scalar : {value.SubsurfaceMeanFreePath, value.SubsurfaceAlbedoScale, value.SubsurfaceAnisotropy})
            {
                result += ',' + Number(scalar);
            }
        }
        if (value.ExteriorAbbeNumber != 0 || value.InteriorAbbeNumber != 0 || absorbing)
        {
            result += ',' + Number(value.ExteriorAbbeNumber) + ',' + Number(value.InteriorAbbeNumber);
        }
        if (absorbing)
        {
            result += ',' + Number(value.InteriorAbsorption.X) + ',' + Number(value.InteriorAbsorption.Y) +
                      ',' + Number(value.InteriorAbsorption.Z);
        }
    }
    return result;
}

inline std::vector<MaterialOverride> ParseMaterials(const std::string& text)
{
    // Rows are semicolon-separated. Decimal floats round-trip exactly; no scene
    // assets, resource names or native struct bytes travel in this field.
    constexpr const char* columns[] = {"index", "model", "slope", "exterior", "interior",
                                       "eta_r", "eta_g", "eta_b", "k_r", "k_g", "k_b"};
    std::vector<MaterialOverride> result;
    if (text.empty())
    {
        return result;
    }
    if (text.back() == ';')
    {
        throw std::runtime_error("Empty material override row");
    }
    std::istringstream rows(text);
    std::string row;
    while (std::getline(rows, row, ';'))
    {
        if (result.size() == MaximumMaterialOverrides)
        {
            throw std::runtime_error("Too many material overrides");
        }
        if (row.empty() || row.back() == ',')
        {
            throw std::runtime_error("Malformed material override row");
        }
        std::istringstream values(row);
        std::map<std::string, std::string> fields;
        std::string value;
        for (const char* column : columns)
        {
            if (!std::getline(values, value, ',') || value.empty())
            {
                throw std::runtime_error("Missing material field");
            }
            fields.emplace(column, value);
        }
        const bool subsurface = static_cast<bool>(std::getline(values, value, ','));
        if (subsurface)
        {
            if (value.empty())
            {
                throw std::runtime_error("Missing subsurface mean free path");
            }
            fields.emplace("sss_distance", value);
            for (const char* column : {"sss_albedo", "sss_g"})
            {
                if (!std::getline(values, value, ',') || value.empty())
                {
                    throw std::runtime_error("Missing subsurface material field");
                }
                fields.emplace(column, value);
            }
            if (std::getline(values, value, ','))
            {
                if (value.empty())
                {
                    throw std::runtime_error("Missing exterior Abbe number");
                }
                fields.emplace("exterior_abbe", value);
                if (!std::getline(values, value, ',') || value.empty())
                {
                    throw std::runtime_error("Missing interior Abbe number");
                }
                fields.emplace("interior_abbe", value);
                if (std::getline(values, value, ','))
                {
                    if (value.empty())
                    {
                        throw std::runtime_error("Missing interior absorption red channel");
                    }
                    fields.emplace("absorption_r", value);
                    for (const char* column : {"absorption_g", "absorption_b"})
                    {
                        if (!std::getline(values, value, ',') || value.empty())
                        {
                            throw std::runtime_error("Missing interior absorption channel");
                        }
                        fields.emplace(column, value);
                    }
                    if (std::getline(values, value, ','))
                    {
                        throw std::runtime_error("Unexpected material field");
                    }
                }
            }
        }
        MaterialOverride entry;
        entry.Index = UInt(fields, "index", 0, UINT32_MAX);
        Arvo::RayTracing::MaterialScattering& scattering = entry.Scattering;
        if (!RayTracing::ParseMaterialModel(fields.at("model"), scattering.Model))
        {
            throw std::runtime_error("Unknown material model");
        }
        scattering.MicrofacetSlope = Float(fields, "slope");
        scattering.ExteriorIndex = Float(fields, "exterior");
        scattering.InteriorIndex = Float(fields, "interior");
        scattering.ConductorIndex = {Float(fields, "eta_r"), Float(fields, "eta_g"), Float(fields, "eta_b")};
        scattering.ConductorExtinction = {Float(fields, "k_r"), Float(fields, "k_g"), Float(fields, "k_b")};
        if (subsurface)
        {
            scattering.SubsurfaceMeanFreePath = Float(fields, "sss_distance");
            scattering.SubsurfaceAlbedoScale = Float(fields, "sss_albedo");
            scattering.SubsurfaceAnisotropy = Float(fields, "sss_g");
        }
        if (fields.find("exterior_abbe") != fields.end())
        {
            scattering.ExteriorAbbeNumber = Float(fields, "exterior_abbe");
            scattering.InteriorAbbeNumber = Float(fields, "interior_abbe");
        }
        if (fields.find("absorption_r") != fields.end())
        {
            scattering.InteriorAbsorption = {Float(fields, "absorption_r"),
                                             Float(fields, "absorption_g"), Float(fields, "absorption_b")};
        }
        result.push_back(entry);
    }
    (void)EncodeMaterials(result); // Validate ranges and duplicate indices before accepting any record.
    return result;
}

inline void ApplyMaterials(RayTracing::Scene& scene, const std::vector<MaterialOverride>& materials)
{
    (void)EncodeMaterials(materials);
    for (const Arvo::Distributed::MaterialOverride& entry : materials)
    {
        if (entry.Index >= scene.Materials.size())
        {
            throw std::runtime_error("Material override index exceeds scene");
        }
    }
    for (const Arvo::Distributed::MaterialOverride& entry : materials)
    {
        static_cast<RayTracing::MaterialScattering&>(scene.Materials[entry.Index]) = entry.Scattering;
    }
}

inline void Append32(Http::Bytes& bytes, std::uint32_t value)
{
    for (int shift = 0; shift != 32; shift += 8)
    {
        bytes.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

inline void Append64(Http::Bytes& bytes, std::uint64_t value)
{
    for (int shift = 0; shift != 64; shift += 8)
    {
        bytes.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

inline std::uint32_t Read32(const Http::Bytes& bytes, std::size_t at)
{
    if (at + 4 > bytes.size())
    {
        throw std::runtime_error("Truncated tile response");
    }
    std::uint32_t value = 0;
    for (int index = 0; index != 4; ++index)
    {
        value |= static_cast<std::uint32_t>(bytes[at + index]) << (index * 8);
    }
    return value;
}

inline std::uint64_t Read64(const Http::Bytes& bytes, std::size_t at)
{
    if (at + 8 > bytes.size())
    {
        throw std::runtime_error("Truncated tile response");
    }
    std::uint64_t value = 0;
    for (int index = 0; index != 8; ++index)
    {
        value |= static_cast<std::uint64_t>(bytes[at + index]) << (index * 8);
    }
    return value;
}

inline std::uint64_t SceneHash(const RayTracing::Scene& scene)
{
    // Hash the rendering contract, not native struct storage or platform padding.
    // Counts delimit every collection; integers and IEEE float bits use little endian.
    struct SceneHasher
    {
        std::uint64_t Value = 14695981039346656037ULL;

        void Bytes(const void* data, std::size_t size)
        {
            const std::uint8_t* source = static_cast<const std::uint8_t*>(data);
            for (std::size_t index = 0; index < size; ++index)
            {
                Value ^= source[index];
                Value *= 1099511628211ULL;
            }
        }

        void Integer(std::uint64_t value, unsigned count)
        {
            for (unsigned index = 0; index < count; ++index)
            {
                const std::uint8_t byte = static_cast<std::uint8_t>(value >> (index * 8));
                Bytes(&byte, 1);
            }
        }

        void Scalar(float value)
        {
            static_assert(sizeof(float) == sizeof(std::uint32_t), "Scene hashes require 32-bit floats");
            if (value == 0.0f)
            {
                value = 0.0f;
            }
            std::uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            Integer(bits, 4);
        }

        void Vector(const RayTracing::Float3& value)
        {
            Scalar(value.X);
            Scalar(value.Y);
            Scalar(value.Z);
        }

        void TexCoord(const RayTracing::Float2& value)
        {
            Scalar(value.X);
            Scalar(value.Y);
        }
    };

    SceneHasher hash;
    constexpr char Schema[] = "arvo-render-scene-v4";
    hash.Bytes(Schema, sizeof(Schema));
    hash.Integer(scene.Materials.size(), 8);
    for (const Arvo::RayTracing::Material& material : scene.Materials)
    {
        hash.Vector(material.Albedo);
        hash.Vector(material.AmbientColor);
        hash.Vector(material.SpecularColor);
        hash.Vector(material.Emission);
        hash.Scalar(material.Shininess);
        hash.Scalar(material.Reflectivity);
        hash.Integer(material.DiffuseTextureIndex, 4);
        hash.Integer(material.RoughnessTextureIndex, 4);
        hash.Integer(material.EmissionTextureIndex, 4);
        hash.Integer(material.NormalTextureIndex, 4);
        hash.Integer(material.OpacityTextureIndex, 4);
        hash.Scalar(material.Opacity);
        hash.Scalar(material.AlphaCutoff);
        hash.Scalar(material.NormalScale);
        hash.Integer(material.SampledEmitter ? 1 : 0, 1);
        hash.Integer(static_cast<uint32_t>(material.Model), 4);
        hash.Scalar(material.MicrofacetSlope);
        hash.Scalar(material.ExteriorIndex);
        hash.Scalar(material.InteriorIndex);
        hash.Scalar(material.ExteriorAbbeNumber);
        hash.Scalar(material.InteriorAbbeNumber);
        hash.Vector(material.InteriorAbsorption);
        hash.Vector(material.ConductorIndex);
        hash.Vector(material.ConductorExtinction);
    }
    hash.Integer(scene.Textures.size(), 8);
    for (const Arvo::RayTracing::RayTexture& texture : scene.Textures)
    {
        hash.Integer(texture.Width, 4);
        hash.Integer(texture.Height, 4);
        hash.Integer(texture.PixelsRGBA32F ? 1 : 0, 1);
        if (texture.PixelsRGBA32F)
        {
            hash.Integer(texture.PixelsRGBA32F->size(), 8);
            for (float component : *texture.PixelsRGBA32F)
            {
                hash.Scalar(component);
            }
        }
        hash.Integer(texture.PixelsRGBA8 ? 1 : 0, 1);
        if (texture.PixelsRGBA8)
        {
            hash.Integer(texture.PixelsRGBA8->size(), 8);
            hash.Bytes(texture.PixelsRGBA8->data(), texture.PixelsRGBA8->size());
        }
    }
    hash.Scalar(scene.Environment.Intensity);
    hash.Scalar(scene.Environment.RotationRadians);
    {
        const RayTracing::RayTexture& texture = scene.Environment.Image;
        hash.Integer(texture.Width, 4);
        hash.Integer(texture.Height, 4);
        hash.Integer(texture.PixelsRGBA32F ? 1 : 0, 1);
        if (texture.PixelsRGBA32F)
        {
            hash.Integer(texture.PixelsRGBA32F->size(), 8);
            for (float component : *texture.PixelsRGBA32F)
            {
                hash.Scalar(component);
            }
        }
        hash.Integer(texture.PixelsRGBA8 ? 1 : 0, 1);
        if (texture.PixelsRGBA8)
        {
            hash.Integer(texture.PixelsRGBA8->size(), 8);
            hash.Bytes(texture.PixelsRGBA8->data(), texture.PixelsRGBA8->size());
        }
    }
    hash.Integer(scene.Triangles.size(), 8);
    for (const Arvo::RayTracing::Triangle& triangle : scene.Triangles)
    {
        hash.Vector(triangle.Position0);
        hash.Vector(triangle.Position1);
        hash.Vector(triangle.Position2);
        hash.Vector(triangle.Normal0);
        hash.Vector(triangle.Normal1);
        hash.Vector(triangle.Normal2);
        hash.Vector(triangle.Color0);
        hash.Vector(triangle.Color1);
        hash.Vector(triangle.Color2);
        hash.TexCoord(triangle.TexCoord0);
        hash.TexCoord(triangle.TexCoord1);
        hash.TexCoord(triangle.TexCoord2);
        hash.Integer(triangle.MaterialIndex, 4);
        hash.Integer(triangle.SmoothNormals ? 1 : 0, 1);
    }
    hash.Integer(scene.Spheres.size(), 8);
    for (const Arvo::RayTracing::Sphere& sphere : scene.Spheres)
    {
        hash.Vector(sphere.Center);
        hash.Scalar(sphere.Radius);
        hash.Integer(sphere.MaterialIndex, 4);
    }
    hash.Integer(scene.DirectionalLights.size(), 8);
    for (const Arvo::RayTracing::DirectionalLight& light : scene.DirectionalLights)
    {
        hash.Vector(light.DirectionToLight);
        hash.Vector(light.Color);
        hash.Scalar(light.Intensity);
        hash.Integer(light.CastShadows ? 1 : 0, 1);
    }
    hash.Integer(scene.PointLights.size(), 8);
    for (const Arvo::RayTracing::PointLight& light : scene.PointLights)
    {
        hash.Vector(light.Position);
        hash.Vector(light.Color);
        hash.Scalar(light.Intensity);
        hash.Integer(light.CastShadows ? 1 : 0, 1);
    }
    hash.Integer(scene.RectAreaLights.size(), 8);
    for (const Arvo::RayTracing::RectAreaLight& light : scene.RectAreaLights)
    {
        hash.Vector(light.Position);
        hash.Vector(light.Direction);
        hash.Vector(light.Color);
        hash.Scalar(light.Intensity);
        hash.TexCoord(light.Size);
        hash.Integer(light.CastShadows ? 1 : 0, 1);
    }
    hash.Vector(scene.BackgroundTop);
    hash.Vector(scene.BackgroundBottom);
    hash.Scalar(scene.AmbientIntensity);
    if (!scene.Geometries.empty() || !scene.Instances.empty())
    {
        // Preserve existing flat-scene hashes; extend the contract explicitly
        // for immutable object tables and instance transforms. Pointer addresses
        // never enter a portable scene identity.
        constexpr char InstanceSchema[] = "arvo-instance-graph-v1";
        hash.Bytes(InstanceSchema, sizeof(InstanceSchema));
        hash.Integer(scene.Geometries.size(), 8);
        for (const std::shared_ptr<const RayTracing::SceneGeometry>& geometry : scene.Geometries)
        {
            hash.Integer(geometry ? 1 : 0, 1);
            if (!geometry)
            {
                continue;
            }
            hash.Integer(geometry->Triangles.size(), 8);
            for (const Arvo::RayTracing::Triangle& triangle : geometry->Triangles)
            {
                hash.Vector(triangle.Position0);
                hash.Vector(triangle.Position1);
                hash.Vector(triangle.Position2);
                hash.Vector(triangle.Normal0);
                hash.Vector(triangle.Normal1);
                hash.Vector(triangle.Normal2);
                hash.Vector(triangle.Color0);
                hash.Vector(triangle.Color1);
                hash.Vector(triangle.Color2);
                hash.TexCoord(triangle.TexCoord0);
                hash.TexCoord(triangle.TexCoord1);
                hash.TexCoord(triangle.TexCoord2);
                hash.Integer(triangle.MaterialIndex, 4);
                hash.Integer(triangle.SmoothNormals ? 1 : 0, 1);
            }
            hash.Integer(geometry->Spheres.size(), 8);
            for (const Arvo::RayTracing::Sphere& sphere : geometry->Spheres)
            {
                hash.Vector(sphere.Center);
                hash.Scalar(sphere.Radius);
                hash.Integer(sphere.MaterialIndex, 4);
            }
        }
        hash.Integer(scene.Instances.size(), 8);
        for (const Arvo::RayTracing::GeometryInstance& instance : scene.Instances)
        {
            hash.Integer(instance.GeometryIndex, 4);
            for (float value : instance.ObjectToWorld)
            {
                hash.Scalar(value);
            }
        }
    }
    if (RayTracing::HasSceneMotion(scene))
    {
        constexpr char MotionSchema[] = "arvo-rigid-instance-motion-v1";
        for (char byte : MotionSchema)
        {
            hash.Integer(static_cast<unsigned char>(byte), 1);
        }
        for (const Arvo::RayTracing::GeometryInstance& instance : scene.Instances)
        {
            hash.Integer(instance.Motion.Enabled, 4);
            if (!instance.Motion.Enabled)
            {
                continue;
            }
            for (const Arvo::RayTracing::MotionData::Pose& pose : {instance.Motion.Transform.Start, instance.Motion.Transform.End})
            {
                hash.Scalar(pose.Rotation.X);
                hash.Scalar(pose.Rotation.Y);
                hash.Scalar(pose.Rotation.Z);
                hash.Scalar(pose.Rotation.W);
                hash.Vector(pose.Translation);
            }
        }
    }
    const bool subsurface = std::any_of(scene.Materials.begin(), scene.Materials.end(),
        [](const RayTracing::Material& material)
        {
            return material.SubsurfaceMeanFreePath > 0;
        });
    if (subsurface)
    {
        constexpr char SubsurfaceSchema[] = "arvo-subsurface-materials-v1";
        for (char byte : SubsurfaceSchema)
        {
            hash.Integer(static_cast<unsigned char>(byte), 1);
        }
        for (const Arvo::RayTracing::Material& material : scene.Materials)
        {
            hash.Scalar(material.SubsurfaceMeanFreePath);
            hash.Scalar(material.SubsurfaceAlbedoScale);
            hash.Scalar(material.SubsurfaceAnisotropy);
        }
    }
    return hash.Value;
}

} // namespace Arvo::Distributed::Protocol
