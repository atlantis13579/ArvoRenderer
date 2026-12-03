#include "Renderer/EnvironmentData.h"
#include "Renderer/SpectralSceneData.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace Arvo::RayTracing::ComputeSpectralHost
{
namespace
{
namespace S = SpectralSceneData;
constexpr uint32_t ChannelsPerPixel = 4, BitsPerChannel = 8, ChannelMaximum = 255, CancellationStride = 1024;
struct Cancelled
{
};
struct Collector
{
    S::Scene Scene;
    const S::Cancellation& Cancellation;
    std::map<std::array<float, 4>, uint32_t> Palette;
    std::unordered_map<uint32_t, uint32_t> EncodedPalette;
    void Poll() const
    {
        if (Cancellation && Cancellation())
            throw Cancelled{};
    }
    uint32_t Append(Float3 rgb, S::Role kind)
    {
        const bool bounded = kind == S::Role::Reflectance;
        for (float channel : {rgb.X, rgb.Y, rgb.Z})
            if (!std::isfinite(channel) || channel < 0 || (bounded && channel > 1))
                throw std::runtime_error("Compute spectral input has an invalid color component.");
        const std::array<float, 4> key{float(kind), rgb.X, rgb.Y, rgb.Z};
        auto found = Palette.find(key);
        if (found != Palette.end())
            return found->second;
        if (Scene.Requests.size() >= S::InvalidIndex)
            throw std::runtime_error("Compute spectral palette is too large.");
        const uint32_t index = uint32_t(Scene.Requests.size());
        Scene.Requests.push_back({rgb, kind});
        Palette.emplace(key, index);
        return index;
    }
    void Geometry(const SceneGeometry& geometry)
    {
        const size_t count = geometry.Triangles.size();
        if (count > S::InvalidIndex - Scene.Triangles.size())
            throw std::runtime_error("Compute spectral triangle table is too large.");
        Scene.Geometries.push_back({uint32_t(Scene.Triangles.size()), uint32_t(count)});
        for (const Arvo::RayTracing::Triangle& triangle : geometry.Triangles)
        {
            Poll();
            S::Triangle colors;
            colors.Color[0] = Append(triangle.Color0, S::Role::Reflectance);
            colors.Color[1] = Append(triangle.Color1, S::Role::Reflectance);
            colors.Color[2] = Append(triangle.Color2, S::Role::Reflectance);
            Scene.Triangles.push_back(colors);
        }
    }
    uint32_t Texel(const uint8_t* rgba)
    {
        const uint32_t key = uint32_t(rgba[0]) + (uint32_t(rgba[1]) << BitsPerChannel) +
                             (uint32_t(rgba[2]) << (BitsPerChannel * 2));
        const auto found = EncodedPalette.find(key);
        if (found != EncodedPalette.end())
            return found->second;
        constexpr float LinearLimit = 0.04045f, InverseSlope = 12.92f, TransferOffset = 0.055f,
                        TransferScale = 1.055f, TransferPower = 2.4f;
        float values[3];
        for (unsigned channel = 0; channel < 3; ++channel)
        {
            const float encoded = float(rgba[channel]) / ChannelMaximum;
            values[channel] = encoded <= LinearLimit
                                  ? encoded / InverseSlope
                                  : std::pow((encoded + TransferOffset) / TransferScale, TransferPower);
        }
        const uint32_t index = Append({values[0], values[1], values[2]}, S::Role::Reflectance);
        EncodedPalette.emplace(key, index);
        return index;
    }
};
} // namespace
RenderStatus BuildSceneInputs(const RayTracing::Scene& scene, const S::Cancellation& cancel, S::Scene& output,
                              std::string& error)
{
    // This backend constructs its own upload palette. Texture alpha remains in
    // the original atlas; repeat/filter operations consume these spectral IDs.
    // Light intensity stays a scalar, separate from its illuminant color.
    try
    {
        Collector collector{{}, cancel, {}, {}};
        collector.Poll();
        Arvo::RayTracing::SpectralSceneData::Scene& data = collector.Scene;
        data.WhiteReflectance = collector.Append({1, 1, 1}, S::Role::Reflectance);
        for (const Arvo::RayTracing::Material& material : scene.Materials)
        {
            collector.Poll();
            S::Material fields;
            fields.Albedo = collector.Append(material.Albedo, S::Role::Reflectance);
            fields.Ambient = collector.Append(material.AmbientColor, S::Role::Reflectance);
            fields.Specular = collector.Append(material.SpecularColor, S::Role::Reflectance);
            fields.Emission = collector.Append(material.Emission, S::Role::Illuminant);
            fields.ConductorIndex = collector.Append(material.ConductorIndex, S::Role::Nonnegative);
            fields.ConductorExtinction = collector.Append(material.ConductorExtinction, S::Role::Nonnegative);
            fields.InteriorAbsorption = collector.Append(material.InteriorAbsorption, S::Role::Nonnegative);
            data.Materials.push_back(fields);
        }
        collector.Geometry(scene);
        for (const std::shared_ptr<const Arvo::RayTracing::SceneGeometry>& geometry : scene.Geometries)
        {
            if (!geometry)
                throw std::runtime_error("Compute spectral geometry is null.");
            collector.Geometry(*geometry);
        }
        for (const Arvo::RayTracing::RayTexture& texture : scene.Textures)
        {
            collector.Poll();
            S::Texture descriptor;
            if (texture.IsValid())
            {
                const size_t count = size_t(texture.Width) * texture.Height;
                if (count > S::InvalidIndex - data.Texels.size())
                    throw std::runtime_error("Compute spectral texel table is too large.");
                descriptor = {uint32_t(data.Texels.size()), texture.Width, texture.Height, 0};
                for (size_t index = 0; index < count; ++index)
                {
                    if (index % CancellationStride == 0)
                        collector.Poll();
                    if (texture.PixelsRGBA32F)
                    {
                        const float* values = texture.PixelsRGBA32F->data() + index * ChannelsPerPixel;
                        data.Texels.push_back(collector.Append(
                            {std::clamp(values[0], 0.f, 1.f), std::clamp(values[1], 0.f, 1.f),
                             std::clamp(values[2], 0.f, 1.f)}, S::Role::Reflectance));
                    }
                    else
                    {
                        data.Texels.push_back(collector.Texel(texture.PixelsRGBA8->data() + index * ChannelsPerPixel));
                    }
                }
            }
            data.Textures.push_back(descriptor);
        }
        const RayTexture& environment = scene.Environment.Image;
        if (environment.IsValid())
        {
            const size_t count = static_cast<size_t>(environment.Width) * environment.Height;
            if (count > S::InvalidIndex - data.Texels.size())
            {
                throw std::overflow_error("Spectral environment indices exceed 32-bit range.");
            }
            data.Textures.push_back({static_cast<uint32_t>(data.Texels.size()), environment.Width, environment.Height, 1});
            for (uint32_t y = 0; y < environment.Height; ++y)
            {
                for (uint32_t x = 0; x < environment.Width; ++x)
                {
                    if ((x & 1023u) == 0)
                    {
                        collector.Poll();
                    }
                    const Float3 rgb = EnvironmentImageTexel(environment, x, y);
                    data.Texels.push_back(collector.Append(rgb, S::Role::Illuminant));
                }
            }
        }
        else
        {
            data.Textures.push_back({});
        }
        // Slots N+1+m store the emitted radiance of material m. Fit the final
        // RGB product once; multiplying two illuminant spectra would square the white SPD.
        for (const Arvo::RayTracing::Material& material : scene.Materials)
        {
            collector.Poll();
            S::Texture descriptor;
            if (material.EmissionTextureIndex < scene.Textures.size() &&
                scene.Textures[material.EmissionTextureIndex].IsValid())
            {
                const RayTexture& image = scene.Textures[material.EmissionTextureIndex];
                const size_t count = static_cast<size_t>(image.Width) * image.Height;
                if (count > S::InvalidIndex - data.Texels.size())
                {
                    throw std::overflow_error("Spectral emission texture indices exceed 32-bit range.");
                }
                descriptor = {static_cast<uint32_t>(data.Texels.size()), image.Width, image.Height,
                              static_cast<uint32_t>(S::Role::Illuminant)};
                for (uint32_t y = 0; y < image.Height; ++y)
                {
                    for (uint32_t x = 0; x < image.Width; ++x)
                    {
                        if ((x & 1023u) == 0)
                        {
                            collector.Poll();
                        }
                        const Float3 texel = EnvironmentImageTexel(image, x, y);
                        const Float3 rgb{material.Emission.X * texel.X, material.Emission.Y * texel.Y,
                                         material.Emission.Z * texel.Z};
                        data.Texels.push_back(collector.Append(rgb, S::Role::Illuminant));
                    }
                }
            }
            data.Textures.push_back(descriptor);
        }
        for (const Arvo::RayTracing::DirectionalLight& light : scene.DirectionalLights)
        {
            collector.Poll();
            data.DirectionalLights.push_back(collector.Append(light.Color, S::Role::Illuminant));
        }
        for (const Arvo::RayTracing::PointLight& light : scene.PointLights)
        {
            collector.Poll();
            data.PointLights.push_back(collector.Append(light.Color, S::Role::Illuminant));
        }
        for (const Arvo::RayTracing::RectAreaLight& light : scene.RectAreaLights)
        {
            collector.Poll();
            data.RectAreaLights.push_back(collector.Append(light.Color, S::Role::Illuminant));
        }
        data.BackgroundTop = collector.Append(scene.BackgroundTop, S::Role::Illuminant);
        data.BackgroundBottom = collector.Append(scene.BackgroundBottom, S::Role::Illuminant);
        collector.Poll();
        output = std::move(data);
        error.clear();
        return RenderStatus::Completed;
    }
    catch (const Cancelled&)
    {
        error = "Compute spectral preparation cancelled.";
        return RenderStatus::Cancelled;
    }
    catch (const std::exception& failure)
    {
        error = failure.what();
        return RenderStatus::Failed;
    }
}
} // namespace Arvo::RayTracing::ComputeSpectralHost
