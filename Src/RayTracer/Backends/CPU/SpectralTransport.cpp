#include "SurfaceTextures.h"
#include "RayTracer/Backends/CPU/SpectralTransport.h"
#include "RayTracer/Backends/CPU/EnvironmentMap.h"
#include "Renderer/EmitterData.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace Arvo::RayTracing::Cpu
{
namespace
{
constexpr uint32_t WavelengthDimension = 0x57415645u; // "WAVE", independent of lens and walk dimensions.
constexpr unsigned ActiveHeroLanes = 3u;

float DispersedIndex(float index, float abbe, float wavelength)
{
    if (abbe == 0)
    {
        return index;
    }
    constexpr double d = 0.5875618, f = 0.4861327, c = 0.6562725;
    const double coefficient = (double(index) - 1.0) /
        (double(abbe) * (1.0 / (f * f) - 1.0 / (c * c)));
    const double offset = double(index) - coefficient / (d * d);
    return CauchyIndex(wavelength, Float3(static_cast<float>(offset), static_cast<float>(coefficient), 0.0f));
}

WavelengthPacket SampleThreeHeroWavelengths(float variate, bool importance)
{
    // Sample three evenly stratified hero wavelengths in Float3 (X, Y, Z).
    // Scaling Pdf[0..2] by 3 / SpectralPacketSize makes SpectrumToXYZ's
    // 1 / (Pdf[lane] * SpectralPacketSize) equal to 1 / (3 * marginalPdf).
    constexpr double ResponseCenterNm = 538.0, ResponseInverseWidth = 0.0072;
    constexpr float OpenUnitMaximum = 0.9999999403953552f;
    const double lowerResponse = std::tanh((VisibleMinimumNm - ResponseCenterNm) * ResponseInverseWidth);
    const double upperResponse = std::tanh((VisibleMaximumNm - ResponseCenterNm) * ResponseInverseWidth);
    WavelengthPacket packet{};
    const double start = std::clamp(variate, 0.0f, OpenUnitMaximum);
    const float pdfScale = static_cast<float>(ActiveHeroLanes) / static_cast<float>(SpectralPacketSize);
    for (unsigned lane = 0; lane < ActiveHeroLanes; ++lane)
    {
        double u = start + static_cast<double>(lane) / static_cast<double>(ActiveHeroLanes);
        if (u >= 1.0)
        {
            u -= 1.0;
        }
        const double wavelength =
            importance
                ? ResponseCenterNm + std::atanh(lowerResponse + u * (upperResponse - lowerResponse)) / ResponseInverseWidth
                : VisibleMinimumNm + u * (VisibleMaximumNm - VisibleMinimumNm);
        packet.Lambda[lane] = std::clamp(static_cast<float>(wavelength), VisibleMinimumNm, VisibleMaximumNm);
        packet.Pdf[lane] = WavelengthPdf(packet.Lambda[lane], importance) * pdfScale;
    }
    packet.Lambda[3] = 0.0f;
    packet.Pdf[3] = 0.0f;
    return packet;
}

bool TryResolveTriangleIndex(const PreparedSpectralScene& scene, const Triangle* triangle, uint32_t& outIndex)
{
    for (const GeometryTriangleSpan& span : scene.TriangleSpans)
    {
        if (triangle >= span.Begin && triangle < span.End)
        {
            outIndex = span.FirstTriangleIndex + static_cast<uint32_t>(triangle - span.Begin);
            return true;
        }
    }
    const auto fallback = scene.TriangleIndices.find(triangle);
    if (fallback != scene.TriangleIndices.end())
    {
        outIndex = fallback->second;
        return true;
    }
    return false;
}
} // namespace

RenderStatus PrepareSpectralFrame(const PreparedSpectralScene& scene, const MediumOptions& medium,
                                  PreparedSpectralFrame& output, std::string& error)
{
    PreparedSpectralFrame candidate;
    candidate.Scene = &scene;
    candidate.Medium = medium;
    if (medium.Enabled)
    {
        RgbFitTable response;
        for (unsigned i = 0; i < response.size(); ++i)
        {
            response[i] = MakeRgbFitResponse(i);
        }
        candidate.Absorption = FitSceneSpectrum({medium.Absorption, SpectralSceneData::Role::Nonnegative}, response);
        candidate.Scattering = FitSceneSpectrum({medium.Scattering, SpectralSceneData::Role::Nonnegative}, response);
        if (candidate.Absorption.Status != SpectrumFitConverged ||
            candidate.Scattering.Status != SpectrumFitConverged)
        {
            error = "CPU spectral medium coefficient preparation did not converge.";
            return RenderStatus::Failed;
        }
    }
    output = candidate;
    error.clear();
    return RenderStatus::Completed;
}

// Three stratified hero wavelengths travel simultaneously in Float3 (X, Y, Z)
// through BSDFs, free-flight media, and direct lighting. Secondary lanes are
// terminated only when encountering a wavelength-dispersive dielectric.
SpectralPath::SpectralPath(const SampleContext& samples, bool importance) : Frame(samples.SpectralFrame)
{
    if (Frame)
    {
        Wavelengths = SampleThreeHeroWavelengths(Sample2D(samples, WavelengthDimension).X, importance);
    }
}

bool SpectralPath::IsDispersive(const Material& material) const
{
    return Frame != nullptr && material.Model == MaterialModel::Dielectric &&
           (material.ExteriorAbbeNumber != 0.0f || material.InteriorAbbeNumber != 0.0f);
}

void SpectralPath::TerminateSecondary(Float3& throughput) const
{
    if (!Frame || SecondaryTerminated)
    {
        return;
    }
    SecondaryTerminated = true;
    throughput = Float3(throughput.X * static_cast<float>(ActiveHeroLanes), 0.0f, 0.0f);
}

Float3 SpectralPath::Values(uint32_t entry, SpectralSceneData::Role role) const
{
    const RgbSpectrum& spectrum = Frame->Scene->Spectra.at(entry);
    const float v0 = EvaluateSceneSpectrum(spectrum, role, Wavelengths.Lambda[0]);
    if (SecondaryTerminated)
    {
        return {v0, v0, v0};
    }
    return {
        v0,
        EvaluateSceneSpectrum(spectrum, role, Wavelengths.Lambda[1]),
        EvaluateSceneSpectrum(spectrum, role, Wavelengths.Lambda[2])};
}

Material SpectralPath::EvaluateMaterial(const Material& original, uint32_t index) const
{
    if (!Frame)
    {
        return original;
    }
    const Arvo::RayTracing::SpectralSceneData::Material& input = Frame->Scene->Inputs.Materials.at(index);
    using Role = SpectralSceneData::Role;
    Material material = original;
    material.Albedo = Values(input.Albedo, Role::Reflectance);
    material.AmbientColor = Values(input.Ambient, Role::Reflectance);
    material.SpecularColor = Values(input.Specular, Role::Reflectance);
    material.Emission = Values(input.Emission, Role::Illuminant);
    material.ConductorIndex = Values(input.ConductorIndex, Role::Nonnegative);
    material.ConductorExtinction = Values(input.ConductorExtinction, Role::Nonnegative);
    material.InteriorAbsorption = Values(input.InteriorAbsorption, Role::Nonnegative);
    if (material.Model == MaterialModel::Dielectric)
    {
        material.ExteriorIndex = DispersedIndex(original.ExteriorIndex, original.ExteriorAbbeNumber,
                                                Wavelengths.Lambda[0]);
        material.InteriorIndex = DispersedIndex(original.InteriorIndex, original.InteriorAbbeNumber,
                                                Wavelengths.Lambda[0]);
    }
    return material;
}

Material SpectralPath::EvaluateSurfaceMaterial(const Scene& scene, const SurfaceHit& hit) const
{
    Material material = EvaluateMaterial(scene.Materials[hit.MaterialIndex], hit.MaterialIndex);
    if (!Frame)
    {
        return ApplyEmissionTexture(scene, material, hit);
    }
    if (hit.HasTexCoord && std::isfinite(hit.TexCoord.X) && std::isfinite(hit.TexCoord.Y) &&
        material.EmissionTextureIndex < scene.Textures.size() &&
        scene.Textures[material.EmissionTextureIndex].IsValid())
    {
        const uint32_t texture = static_cast<uint32_t>(scene.Textures.size()) + 1 + hit.MaterialIndex;
        const float e0 = SampleSpectralTexture(*Frame->Scene, texture, hit.TexCoord, Wavelengths.Lambda[0]);
        if (SecondaryTerminated)
        {
            material.Emission = {e0, e0, e0};
        }
        else
        {
            material.Emission = {
                e0,
                SampleSpectralTexture(*Frame->Scene, texture, hit.TexCoord, Wavelengths.Lambda[1]),
                SampleSpectralTexture(*Frame->Scene, texture, hit.TexCoord, Wavelengths.Lambda[2])};
        }
    }
    return material;
}

Float3 SpectralPath::Surface(const Scene& original, const SurfaceHit& hit, uint32_t textureIndex) const
{
    if (!Frame)
    {
        return hit.HasTexCoord
                   ? Multiply(hit.Color, SampleDiffuseTexture(original, textureIndex, hit.TexCoord))
                   : hit.Color;
    }
    const Arvo::RayTracing::Cpu::PreparedSpectralScene& scene = *Frame->Scene;
    Float3 color(1.0f, 1.0f, 1.0f);
    if (hit.SourceTriangle)
    {
        uint32_t triangleIndex = 0;
        if (!TryResolveTriangleIndex(scene, hit.SourceTriangle, triangleIndex))
        {
            throw std::runtime_error("CPU spectral hit references a different scene snapshot.");
        }
        const Arvo::RayTracing::SpectralSceneData::Triangle& triangle = scene.Inputs.Triangles.at(triangleIndex);
        const Float3 barycentric{1.0f - hit.Barycentric.X - hit.Barycentric.Y, hit.Barycentric.X, hit.Barycentric.Y};
        const float c0 = InterpolateSpectralVertex(
            scene.Spectra[triangle.Color[0]], scene.Spectra[triangle.Color[1]],
            scene.Spectra[triangle.Color[2]], barycentric, Wavelengths.Lambda[0]);
        if (SecondaryTerminated)
        {
            color = {c0, c0, c0};
        }
        else
        {
            color = {
                c0,
                InterpolateSpectralVertex(scene.Spectra[triangle.Color[0]], scene.Spectra[triangle.Color[1]],
                                          scene.Spectra[triangle.Color[2]], barycentric, Wavelengths.Lambda[1]),
                InterpolateSpectralVertex(scene.Spectra[triangle.Color[0]], scene.Spectra[triangle.Color[1]],
                                          scene.Spectra[triangle.Color[2]], barycentric, Wavelengths.Lambda[2])};
        }
    }
    if (hit.HasTexCoord && textureIndex < original.Textures.size())
    {
        const float t0 = SampleSpectralTexture(scene, textureIndex, hit.TexCoord, Wavelengths.Lambda[0]);
        if (SecondaryTerminated)
        {
            color = color * t0;
        }
        else
        {
            color = Multiply(color, Float3(
                t0,
                SampleSpectralTexture(scene, textureIndex, hit.TexCoord, Wavelengths.Lambda[1]),
                SampleSpectralTexture(scene, textureIndex, hit.TexCoord, Wavelengths.Lambda[2])));
        }
    }
    return color;
}

Float3 SpectralPath::Environment(const Scene& scene, const Ray& ray) const
{
    if (!Frame)
    {
        return Background(scene, ray);
    }
    if (scene.Environment.Image.IsValid())
    {
        const SpectralSceneData::Scene& inputs = Frame->Scene->Inputs;
        const SpectralSceneData::Texture& texture = inputs.Textures.at(scene.Textures.size());
        const float rotation = static_cast<float>(std::remainder(double(scene.Environment.RotationRadians), 6.28318530717958647692));
        const Float2 uv = EnvironmentUv(ray.Direction, rotation);
        const float x = uv.X * texture.Width - 0.5f;
        const float y = uv.Y * texture.Height - 0.5f;
        const int firstX = int(std::floor(x));
        const int firstY = int(std::floor(y));
        const float tx = x - std::floor(x);
        const float ty = y - std::floor(y);
        Float3 result{};
        for (int row = 0; row < 2; ++row)
        {
            for (int column = 0; column < 2; ++column)
            {
                const uint32_t px = uint32_t((firstX + column + int(texture.Width)) % int(texture.Width));
                const uint32_t py = uint32_t(std::clamp(firstY + row, 0, int(texture.Height) - 1));
                const float weight = (column ? tx : 1.0f - tx) * (row ? ty : 1.0f - ty);
                result = result + Values(inputs.Texels[texture.FirstTexel + size_t(py) * texture.Width + px],
                                         SpectralSceneData::Role::Illuminant) * weight;
            }
        }
        return result * scene.Environment.Intensity;
    }
    const float blend = std::clamp(ray.Direction.Y * 0.5f + 0.5f, 0.0f, 1.0f);
    const Arvo::RayTracing::SpectralSceneData::Scene& inputs = Frame->Scene->Inputs;
    return Values(inputs.BackgroundBottom, SpectralSceneData::Role::Illuminant) * (1.0f - blend) +
           Values(inputs.BackgroundTop, SpectralSceneData::Role::Illuminant) * blend;
}

Float3 SpectralPath::DirectionalColor(const Scene& scene, const DirectionalLight& light) const
{
    return Frame ? Values(Frame->Scene->Inputs.DirectionalLights.at(
                              size_t(&light - scene.DirectionalLights.data())),
                          SpectralSceneData::Role::Illuminant)
                 : light.Color;
}
Float3 SpectralPath::PointColor(const Scene& scene, const PointLight& light) const
{
    return Frame ? Values(
                       Frame->Scene->Inputs.PointLights.at(size_t(&light - scene.PointLights.data())),
                       SpectralSceneData::Role::Illuminant)
                 : light.Color;
}
Float3 SpectralPath::RectColor(const Scene& scene, const RectAreaLight& light) const
{
    return Frame ? Values(
                       Frame->Scene->Inputs.RectAreaLights.at(size_t(&light - scene.RectAreaLights.data())),
                       SpectralSceneData::Role::Illuminant)
                 : light.Color;
}

Float3 SpectralPath::GeometricEmitterRadiance(const Scene& scene, const PackedEmitter& source, Float2 uv) const
{
    if (source.MaterialIndex >= scene.Materials.size())
    {
        return source.Strength;
    }
    const Material& original = scene.Materials[source.MaterialIndex];
    if (!Frame)
    {
        if (original.EmissionTextureIndex < scene.Textures.size() &&
            scene.Textures[original.EmissionTextureIndex].IsValid())
        {
            return Multiply(source.Strength, SurfaceEmissionTexture(scene, original.EmissionTextureIndex, uv));
        }
        return source.Strength;
    }
    if (original.EmissionTextureIndex < scene.Textures.size() &&
        scene.Textures[original.EmissionTextureIndex].IsValid() &&
        std::isfinite(uv.X) && std::isfinite(uv.Y))
    {
        const uint32_t texture = static_cast<uint32_t>(scene.Textures.size()) + 1u + source.MaterialIndex;
        const float e0 = SampleSpectralTexture(*Frame->Scene, texture, uv, Wavelengths.Lambda[0]);
        if (SecondaryTerminated)
        {
            return {e0, e0, e0};
        }
        return {
            e0,
            SampleSpectralTexture(*Frame->Scene, texture, uv, Wavelengths.Lambda[1]),
            SampleSpectralTexture(*Frame->Scene, texture, uv, Wavelengths.Lambda[2])};
    }
    const SpectralSceneData::Material& input = Frame->Scene->Inputs.Materials.at(source.MaterialIndex);
    return Values(input.Emission, SpectralSceneData::Role::Illuminant);
}

MediumOptions SpectralPath::Medium() const
{
    MediumOptions medium = Frame->Medium;
    if (medium.Enabled)
    {
        // Extinction is an optical coefficient, not emitted radiance: no white SPD.
        const float a0 = EvaluateRgbReflectance(Frame->Absorption, Wavelengths.Lambda[0]);
        const float s0 = EvaluateRgbReflectance(Frame->Scattering, Wavelengths.Lambda[0]);
        if (SecondaryTerminated)
        {
            medium.Absorption = {a0, a0, a0};
            medium.Scattering = {s0, s0, s0};
        }
        else
        {
            medium.Absorption = {
                a0,
                EvaluateRgbReflectance(Frame->Absorption, Wavelengths.Lambda[1]),
                EvaluateRgbReflectance(Frame->Absorption, Wavelengths.Lambda[2])};
            medium.Scattering = {
                s0,
                EvaluateRgbReflectance(Frame->Scattering, Wavelengths.Lambda[1]),
                EvaluateRgbReflectance(Frame->Scattering, Wavelengths.Lambda[2])};
        }
    }
    return medium;
}

Float3 SpectralPath::Film(Float3 radiance) const
{
    if (!Frame)
    {
        return radiance;
    }
    SampledSpectrum spectrum{};
    spectrum.Value[0] = radiance.X;
    spectrum.Value[1] = radiance.Y;
    spectrum.Value[2] = radiance.Z;
    spectrum.Value[3] = 0.0f;
    // Retain negative RGB components until image reconstruction/display. Clamping
    // individual wavelength samples biases saturated colors and film variance.
    return XYZToLinearSRGB(SpectrumToXYZ(Wavelengths, spectrum));
}
} // namespace Arvo::RayTracing::Cpu
