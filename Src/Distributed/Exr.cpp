#include "Distributed/Distributed.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace Arvo::Distributed
{
namespace
{

using Bytes = std::vector<uint8_t>;
using Float3 = RayTracing::Float3;

// OpenEXR single-part, uncompressed scanlines. Float channels preserve signed
// spectral RGB and values above one. Integer channels preserve exact identities.
// https://openexr.com/en/latest/OpenEXRFileLayout.html
void Integer(Bytes& bytes, uint64_t value, unsigned size = 4)
{
    for (unsigned byte = 0; byte < size; ++byte)
    {
        bytes.push_back(static_cast<uint8_t>(value >> (8 * byte)));
    }
}

uint32_t FloatBits(float value)
{
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void Text(Bytes& bytes, const std::string& value)
{
    bytes.insert(bytes.end(), value.begin(), value.end());
    bytes.push_back(0);
}

Bytes Floats(std::initializer_list<float> values)
{
    Bytes result;
    for (float value : values)
    {
        Integer(result, FloatBits(value));
    }
    return result;
}

void Attribute(Bytes& header, const char* name, const char* type, const Bytes& data)
{
    Text(header, name);
    Text(header, type);
    Integer(header, data.size());
    header.insert(header.end(), data.begin(), data.end());
}

void StringAttribute(Bytes& header, const char* name, const std::string& value)
{
    Attribute(header, name, "string", Bytes(value.begin(), value.end()));
}

struct Channel
{
    std::string Name;
    uint32_t Type = 0;
    std::function<uint32_t(size_t)> Value;
};

void VectorChannels(std::vector<Channel>& channels, const std::string& prefix,
                    const char* components, const std::function<Float3(size_t)>& value)
{
    for (unsigned axis = 0; axis < 3; ++axis)
    {
        channels.push_back({prefix + components[axis], 2, [value, axis](size_t index)
        {
            const Float3 vector = value(index);
            const float component = axis == 0 ? vector.X : (axis == 1 ? vector.Y : vector.Z);
            return FloatBits(component);
        }});
    }
}

} // namespace

void WriteExr(const std::filesystem::path& path, const FrameData& frame,
              const std::vector<Float3>& beauty, const std::function<bool()>& cancelled,
              uint32_t temporalFrames)
{
    const RayTracing::LinearFilm& film = frame.Film;
    const RayTracing::GeometryGuideImage& geometry = frame.Geometry;
    const RayTracing::Camera& camera = frame.View;
    const size_t count = static_cast<size_t>(film.Width) * film.Height;
    if (!film.Width || !film.Height || film.Width > 16384 || film.Height > 16384 ||
        film.Pixels.size() != count || (!beauty.empty() && beauty.size() != count))
    {
        throw std::invalid_argument("Incomplete EXR film");
    }
    if (!std::isfinite(camera.PixelAspectRatio) || camera.PixelAspectRatio <= 0.0f)
    {
        throw std::invalid_argument("Invalid EXR pixel aspect ratio");
    }
    const bool guides = !geometry.Pixels.empty();
    if (guides && (geometry.Width != film.Width || geometry.Height != film.Height ||
                   geometry.Pixels.size() != count || geometry.SurfaceAlbedo.size() != count))
    {
        throw std::invalid_argument("Incomplete EXR geometry channels");
    }

    std::vector<Channel> channels;
    VectorChannels(channels, "", "RGB", [&](size_t index)
    {
        return beauty.empty() ? film.Pixels[index].MeanRadiance : beauty[index];
    });
    VectorChannels(channels, "raw.", "RGB", [&](size_t index)
    {
        return film.Pixels[index].MeanRadiance;
    });
    channels.push_back({"sampleCount", 0, [&](size_t index)
    {
        return film.Pixels[index].SampleCount;
    }});
    channels.push_back({"luminanceM2", 2, [&](size_t index)
    {
        return FloatBits(film.Pixels[index].LuminanceM2);
    }});
    if (guides)
    {
        VectorChannels(channels, "P.", "xyz", [&](size_t index)
        {
            return geometry.Pixels[index].Position;
        });
        VectorChannels(channels, "N.", "xyz", [&](size_t index)
        {
            return geometry.Pixels[index].GeometricNormal;
        });
        VectorChannels(channels, "albedo.", "RGB", [&](size_t index)
        {
            return geometry.SurfaceAlbedo[index];
        });
        channels.push_back({"Z", 2, [&](size_t index)
        {
            return FloatBits(geometry.Pixels[index].CameraDepth);
        }});
        channels.push_back({"rayDistance", 2, [&](size_t index)
        {
            return FloatBits(geometry.Pixels[index].RayDistance);
        }});
        channels.push_back({"materialId", 0, [&](size_t index)
        {
            return geometry.Pixels[index].MaterialIndex;
        }});
        channels.push_back({"primitiveId", 0, [&](size_t index)
        {
            return geometry.Pixels[index].PrimitiveIndex;
        }});
        channels.push_back({"surface", 0, [&](size_t index)
        {
            return static_cast<uint32_t>((geometry.Pixels[index].Flags & RayTracing::GeometryGuide::Surface) != 0);
        }});
    }
    std::sort(channels.begin(), channels.end(), [](const Channel& a, const Channel& b)
    {
        return a.Name < b.Name;
    });

    Bytes channelList;
    for (const Channel& channel : channels)
    {
        Text(channelList, channel.Name);
        Integer(channelList, channel.Type);
        Integer(channelList, 0); // pLinear and three reserved bytes.
        Integer(channelList, 1); // xSampling.
        Integer(channelList, 1); // ySampling.
    }
    channelList.push_back(0);

    Bytes header;
    Integer(header, 20000630);
    Integer(header, 2);
    Attribute(header, "channels", "chlist", channelList);
    Attribute(header, "compression", "compression", {0});
    Bytes window;
    for (uint32_t value : {0u, 0u, film.Width - 1, film.Height - 1})
    {
        Integer(window, value);
    }
    Attribute(header, "dataWindow", "box2i", window);
    Attribute(header, "displayWindow", "box2i", window);
    Attribute(header, "lineOrder", "lineOrder", {0});
    Attribute(header, "pixelAspectRatio", "float", Floats({camera.PixelAspectRatio}));
    Attribute(header, "screenWindowCenter", "v2f", Floats({0.0f, 0.0f}));
    Attribute(header, "screenWindowWidth", "float", Floats({1.0f}));
    Attribute(header, "chromaticities", "chromaticities",
              Floats({0.64f, 0.33f, 0.30f, 0.60f, 0.15f, 0.06f, 0.3127f, 0.3290f}));
    StringAttribute(header, "software", "ArvoRenderer");
    StringAttribute(header, "colorSpace", "linear sRGB / Rec.709, D65");
    StringAttribute(header, "radiometry", RayTracing::RadiometryKey(frame.Radiometry));
    const RayTracing::IntegratorInfo* integrator = RayTracing::FindIntegrator(frame.Integrator);
    if (integrator != nullptr)
    {
        StringAttribute(header, "integrator", integrator->Key);
    }
    StringAttribute(header, "sceneHash", std::to_string(frame.SceneHash));
    StringAttribute(header, "samplingSeed", std::to_string(frame.SamplingSeed));
    StringAttribute(header, "beauty", temporalFrames ? "temporal reconstruction" :
        (beauty.empty() ? "raw radiance" : "spatial reconstruction"));
    StringAttribute(header, "rawFilm", "Latest production film; raw RGB, sampleCount and luminanceM2 belong to this film.");
    StringAttribute(header, "moments", "M2 is the sum of squared luminance deviations. PPM/VCM have unavailable M2=0; MLT samples are correlated.");
    if (guides)
    {
        StringAttribute(header, "geometrySampling", "Central pinhole ray at authored pose; world P/N, axial Z, base albedo. Background surface=0, Z=0; no optical averaging.");
    }
    Attribute(header, "cameraPosition", "v3f", Floats({camera.Position.X, camera.Position.Y, camera.Position.Z}));
    Attribute(header, "cameraTarget", "v3f", Floats({camera.Target.X, camera.Target.Y, camera.Target.Z}));
    Attribute(header, "cameraUp", "v3f", Floats({camera.Up.X, camera.Up.Y, camera.Up.Z}));
    Attribute(header, "verticalFov", "float", Floats({camera.VerticalFieldOfViewDegrees}));
    Attribute(header, "lensRadius", "float", Floats({camera.Lens.Radius}));
    Attribute(header, "focusDistance", "float", Floats({camera.Lens.FocusDistance}));
    header.push_back(0);

    const uint32_t rowBytes = static_cast<uint32_t>(channels.size()) * film.Width * static_cast<uint32_t>(sizeof(float));
    const uint64_t chunkBytes = static_cast<uint64_t>(rowBytes) + 8;
    const uint64_t firstChunk = header.size() + static_cast<uint64_t>(film.Height) * 8;
    WriteStreamAtomic(path, [&](const BinarySink& sink)
    {
        sink(header.data(), header.size());
        Bytes row;
        row.reserve(std::max<size_t>(static_cast<size_t>(chunkBytes), static_cast<size_t>(film.Height) * 8));
        for (uint32_t y = 0; y < film.Height; ++y)
        {
            Integer(row, firstChunk + y * chunkBytes, 8);
        }
        sink(row.data(), row.size());
        for (uint32_t y = 0; y < film.Height; ++y)
        {
            if (cancelled && cancelled())
            {
                throw std::runtime_error("EXR output cancelled");
            }
            row.clear();
            Integer(row, y);
            Integer(row, rowBytes);
            for (const Channel& channel : channels)
            {
                for (uint32_t x = 0; x < film.Width; ++x)
                {
                    Integer(row, channel.Value(static_cast<size_t>(y) * film.Width + x));
                }
            }
            sink(row.data(), row.size());
        }
    }, cancelled);
}

} // namespace Arvo::Distributed
