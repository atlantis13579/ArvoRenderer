#include "SurfaceTextures.h"
#include "RayTracer/Backends/CPU/SpectralTransport.h"
#include "RayTracer/Backends/CPU/EnvironmentMap.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace Arvo::RayTracing::Cpu
{
namespace
{
constexpr uint32_t WavelengthDimension = 0x57415645u; // "WAVE", independent of lens and walk dimensions.
Float3 Monochromatic(float value)
{
    return {value, value, value};
}
float DispersedIndex(float index, float abbe, float wavelength)
{
    if (abbe == 0)
    {
        return index;
    }
    constexpr double d = 0.5875618, f = 0.4861327, c = 0.6562725;
    const double micrometers = wavelength * 0.001;
    const double coefficient = (double(index) - 1) /
        (double(abbe) * (1 / (f * f) - 1 / (c * c)));
    return float(index + coefficient * (1 / (micrometers * micrometers) - 1 / (d * d)));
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
            response[i] = MakeRgbFitResponse(i);
        candidate.Absorption = FitRgbIlluminant(medium.Absorption, response);
        candidate.Scattering = FitRgbIlluminant(medium.Scattering, response);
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

// A single hero wavelength travels through the complete camera walk, including
// explicit light connections. PBRT v4, "A Better Path Tracer": wavelength PDFs
// belong in the film estimator, not in each BSDF factor. Replicated scalars let
// the existing RGB BSDF/free-flight code operate on one wavelength without
// multiplying RGB colors before their spectral reconstruction.
SpectralPath::SpectralPath(const SampleContext& samples, bool importance) : Frame(samples.SpectralFrame)
{
    if (Frame)
        Wavelengths = TerminateSecondaryWavelengths(
            SampleWavelengths(Sample2D(samples, WavelengthDimension).X, importance));
}

float SpectralPath::Value(uint32_t entry, SpectralSceneData::Role role) const
{
    return EvaluateSceneSpectrum(Frame->Scene->Spectra.at(entry), role, Wavelengths.Lambda[0]);
}

Material SpectralPath::EvaluateMaterial(const Material& original, uint32_t index) const
{
    if (!Frame)
        return original;
    const Arvo::RayTracing::SpectralSceneData::Material& input = Frame->Scene->Inputs.Materials.at(index);
    using Role = SpectralSceneData::Role;
    Material material = original;
    material.Albedo = Monochromatic(Value(input.Albedo, Role::Reflectance));
    material.AmbientColor = Monochromatic(Value(input.Ambient, Role::Reflectance));
    material.SpecularColor = Monochromatic(Value(input.Specular, Role::Reflectance));
    material.Emission = Monochromatic(Value(input.Emission, Role::Illuminant));
    material.ConductorIndex = Monochromatic(Value(input.ConductorIndex, Role::Nonnegative));
    material.ConductorExtinction = Monochromatic(Value(input.ConductorExtinction, Role::Nonnegative));
    material.InteriorAbsorption = Monochromatic(Value(input.InteriorAbsorption, Role::Nonnegative));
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
        material.Emission = Monochromatic(SampleSpectralTexture(*Frame->Scene, texture, hit.TexCoord,
                                                               Wavelengths.Lambda[0]));
    }
    return material;
}

Float3 SpectralPath::Surface(const Scene& original, const SurfaceHit& hit, uint32_t textureIndex) const
{
    if (!Frame)
        return hit.HasTexCoord
                   ? Multiply(hit.Color, SampleDiffuseTexture(original, textureIndex, hit.TexCoord))
                   : hit.Color;
    const Arvo::RayTracing::Cpu::PreparedSpectralScene& scene = *Frame->Scene;
    float color = 1;
    if (hit.SourceTriangle)
    {
        const auto source = scene.TriangleIndices.find(hit.SourceTriangle);
        if (source == scene.TriangleIndices.end())
            throw std::runtime_error("CPU spectral hit references a different scene snapshot.");
        const Arvo::RayTracing::SpectralSceneData::Triangle& triangle = scene.Inputs.Triangles.at(source->second);
        color = InterpolateSpectralVertex(
            scene.Spectra[triangle.Color[0]], scene.Spectra[triangle.Color[1]],
            scene.Spectra[triangle.Color[2]],
            {1 - hit.Barycentric.X - hit.Barycentric.Y, hit.Barycentric.X, hit.Barycentric.Y},
            Wavelengths.Lambda[0]);
    }
    if (hit.HasTexCoord && textureIndex < original.Textures.size())
        color *= SampleSpectralTexture(scene, textureIndex, hit.TexCoord, Wavelengths.Lambda[0]);
    return Monochromatic(color);
}

Float3 SpectralPath::Environment(const Scene& scene, const Ray& ray) const
{
    if (!Frame)
        return Background(scene, ray);
    if (scene.Environment.Image.IsValid())
    {
        const SpectralSceneData::Scene& inputs = Frame->Scene->Inputs;
        const SpectralSceneData::Texture& texture = inputs.Textures.at(scene.Textures.size());
        const float rotation = static_cast<float>(std::remainder(double(scene.Environment.RotationRadians), 6.28318530717958647692));
        const Float2 uv = EnvironmentUv(ray.Direction, rotation);
        const float x = uv.X * texture.Width - 0.5f, y = uv.Y * texture.Height - 0.5f;
        const int firstX = int(std::floor(x)), firstY = int(std::floor(y));
        const float tx = x - std::floor(x), ty = y - std::floor(y);
        float result = 0;
        for (int row = 0; row < 2; ++row)
        {
            for (int column = 0; column < 2; ++column)
            {
                const uint32_t px = uint32_t((firstX + column + int(texture.Width)) % int(texture.Width));
                const uint32_t py = uint32_t(std::clamp(firstY + row, 0, int(texture.Height) - 1));
                const float weight = (column ? tx : 1 - tx) * (row ? ty : 1 - ty);
                result += Value(inputs.Texels[texture.FirstTexel + size_t(py) * texture.Width + px],
                                SpectralSceneData::Role::Illuminant) * weight;
            }
        }
        return Monochromatic(result * scene.Environment.Intensity);
    }
    const float blend = std::clamp(ray.Direction.Y * 0.5f + 0.5f, 0.0f, 1.0f);
    const Arvo::RayTracing::SpectralSceneData::Scene& inputs = Frame->Scene->Inputs;
    return Monochromatic(Value(inputs.BackgroundBottom, SpectralSceneData::Role::Illuminant) * (1 - blend) +
                         Value(inputs.BackgroundTop, SpectralSceneData::Role::Illuminant) * blend);
}

Float3 SpectralPath::DirectionalColor(const Scene& scene, const DirectionalLight& light) const
{
    return Frame ? Monochromatic(Value(Frame->Scene->Inputs.DirectionalLights.at(
                                           size_t(&light - scene.DirectionalLights.data())),
                                       SpectralSceneData::Role::Illuminant))
                 : light.Color;
}
Float3 SpectralPath::PointColor(const Scene& scene, const PointLight& light) const
{
    return Frame ? Monochromatic(
                       Value(Frame->Scene->Inputs.PointLights.at(size_t(&light - scene.PointLights.data())),
                             SpectralSceneData::Role::Illuminant))
                 : light.Color;
}
Float3 SpectralPath::RectColor(const Scene& scene, const RectAreaLight& light) const
{
    return Frame ? Monochromatic(Value(
                       Frame->Scene->Inputs.RectAreaLights.at(size_t(&light - scene.RectAreaLights.data())),
                       SpectralSceneData::Role::Illuminant))
                 : light.Color;
}

MediumOptions SpectralPath::Medium() const
{
    MediumOptions medium = Frame->Medium;
    if (medium.Enabled)
    {
        // Extinction is an optical coefficient, not emitted radiance: no white SPD.
        medium.Absorption = Monochromatic(EvaluateRgbReflectance(Frame->Absorption, Wavelengths.Lambda[0]));
        medium.Scattering = Monochromatic(EvaluateRgbReflectance(Frame->Scattering, Wavelengths.Lambda[0]));
    }
    return medium;
}

Float3 SpectralPath::Film(Float3 radiance) const
{
    if (!Frame)
        return radiance;
    SampledSpectrum spectrum;
    spectrum.Value[0] = radiance.X;
    // Retain negative RGB components until image reconstruction/display. Clamping
    // individual wavelength samples biases saturated colors and film variance.
    return XYZToLinearSRGB(SpectrumToXYZ(Wavelengths, spectrum));
}
} // namespace Arvo::RayTracing::Cpu
