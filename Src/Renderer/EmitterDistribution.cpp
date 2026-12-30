#include "Renderer/SubsurfaceValidation.h"
#include "Renderer/EmitterData.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace Arvo::RayTracing
{
namespace
{
constexpr double Pi = 3.14159265358979323846;
using Vector = std::array<double, 3>;

double Luminance(Float3 value)
{
    return 0.2126 * value.X + 0.7152 * value.Y + 0.0722 * value.Z;
}
Vector AreaVector(Float3 a, Float3 b)
{
    return {double(a.Y) * b.Z - double(a.Z) * b.Y,
            double(a.Z) * b.X - double(a.X) * b.Z,
            double(a.X) * b.Y - double(a.Y) * b.X};
}
double Length(const Vector& value)
{
    return std::hypot(value[0], value[1], value[2]);
}
double EllipsoidArea(const PackedEmitter& source)
{
    const Vector x = AreaVector(source.AxisY, source.AxisZ);
    const Vector y = AreaVector(source.AxisZ, source.AxisX);
    const Vector z = AreaVector(source.AxisX, source.AxisY);
    // Integrate the affine sphere's area Jacobian over fixed spherical points.
    // This approximation affects source allocation only, never emission PDFs.
    constexpr uint32_t Points = 32;
    constexpr double GoldenAngle = Pi * (3 - 2.23606797749978969641);
    double sum = 0;
    for (uint32_t index = 0; index < Points; ++index)
    {
        const double vertical = 1 - 2 * (index + 0.5) / Points;
        const double radial = std::sqrt(std::max(0.0, 1 - vertical * vertical));
        const double nx = radial * std::cos(index * GoldenAngle);
        const double nz = radial * std::sin(index * GoldenAngle);
        sum += Length({x[0] * nx + y[0] * vertical + z[0] * nz,
                       x[1] * nx + y[1] * vertical + z[1] * nz,
                       x[2] * nx + y[2] * vertical + z[2] * nz});
    }
    return 4 * Pi * sum / Points;
}
double EnvironmentIntegral(const Scene& scene)
{
    const EnvironmentLight& environment = scene.Environment;
    const RayTexture& image = environment.Image;
    if (!image.IsValid())
    {
        return 2 * Pi * (Luminance(scene.BackgroundTop) + Luminance(scene.BackgroundBottom));
    }
    if (!(environment.Intensity > 0))
    {
        return 0;
    }
    double sum = 0;
    const double halfAngle = Pi / (2 * image.Height);
    for (uint32_t y = 0; y < image.Height; ++y)
    {
        double row = 0;
        for (uint32_t x = 0; x < image.Width; ++x)
        {
            row += Luminance(EnvironmentImageTexel(image, x, y));
        }
        const double midpoint = Pi * (double(y) + 0.5) / image.Height;
        sum += row * (2 * std::sin(midpoint) * std::sin(halfAngle));
    }
    return sum * (2 * Pi / image.Width) * environment.Intensity;
}
}

const std::vector<PackedEmitter>& PreparedEmissionScene::PhotonRows(std::vector<PackedEmitter>& storage) const
{
    if (Enclosing.empty())
    {
        return Sources;
    }
    storage.reserve(Sources.size() + Enclosing.size());
    storage = Sources;
    for (const InteriorLink& link : Enclosing)
    {
        PackedEmitter& row = storage.emplace_back();
        row.MaterialIndex = link.MaterialIndex;
        row.Instance = link.Next;
    }
    return storage;
}

void PrepareEmitterDistribution(const Scene& scene, PreparedEmissionScene& prepared)
{
    prepared.Enclosing.clear();
    prepared.EmitterEnclosingMaterial.clear();
    const size_t count = prepared.Sources.size();
    if (count == 0)
    {
        return;
    }
    prepared.EmitterEnclosingMaterial.assign(count, InvalidRayPrimitiveIndex);
    // An exact binary32 CDF grid gives every source at least one interval,
    // including sources underestimated by RGB power or by area quadrature.
    constexpr uint32_t Slots = 1u << 24;
    constexpr float InverseSlots = 1.f / Slots;
    if (count > Slots)
    {
        throw std::overflow_error("Emitter count exceeds the discrete sampling domain.");
    }
    std::vector<double> weights;
    weights.reserve(count);
    const double diskArea = Pi * double(prepared.Radius) * prepared.Radius;
    double environmentIntegral = -1;
    std::vector<Vector> textureMeans(scene.Textures.size(), Vector{-1, 0, 0});
    const bool classify = HasAttenuatingInterior(scene);
    for (size_t sourceIdx = 0; sourceIdx < count; ++sourceIdx)
    {
        PackedEmitter& source = prepared.Sources[sourceIdx];
        if (classify && (source.Kind == EmitterKind::Point || source.Kind == EmitterKind::Rectangle))
        {
            const InteriorStack layers = InitialInterior(scene, source.Origin);
            source.MaterialIndex = layers.front();
            prepared.EmitterEnclosingMaterial[sourceIdx] = layers.front();
            source.Instance = InvalidEmitterIndex;
            for (size_t layer = layers.size(); layer > 1; --layer)
            {
                if (layers[layer - 1] == InvalidRayPrimitiveIndex)
                {
                    continue;
                }
                const size_t index = count + prepared.Enclosing.size();
                if (index >= InvalidEmitterIndex)
                {
                    throw std::overflow_error("Emitter layer table exceeds the addressable range.");
                }
                prepared.Enclosing.push_back({layers[layer - 1], source.Instance});
                source.Instance = uint32_t(index);
            }
        }
        else if (classify && (source.Kind == EmitterKind::Triangle || source.Kind == EmitterKind::Sphere))
        {
            Float3 probePoint = source.Origin;
            if (source.Kind == EmitterKind::Triangle)
            {
                const Float3 centroid = source.Origin + (source.AxisX + source.AxisY) * (1.0f / 3.0f);
                const Float3 rawNormal = Cross(source.AxisX, source.AxisY);
                const float normalLenSq = Dot(rawNormal, rawNormal);
                probePoint = normalLenSq > 1.0e-20f
                    ? centroid + (rawNormal / std::sqrt(normalLenSq)) * 2.0e-4f
                    : centroid;
            }
            else
            {
                probePoint = source.Origin + source.AxisX * 1.001f;
            }
            const InteriorStack layers = InitialInterior(scene, probePoint);
            prepared.EmitterEnclosingMaterial[sourceIdx] = layers.front();
        }
        double intensity = Luminance(source.Strength);
        if ((source.Kind == EmitterKind::Triangle || source.Kind == EmitterKind::Sphere) &&
            source.MaterialIndex < scene.Materials.size())
        {
            const uint32_t textureIndex = scene.Materials[source.MaterialIndex].EmissionTextureIndex;
            if (textureIndex < scene.Textures.size() && scene.Textures[textureIndex].IsValid())
            {
                Vector& mean = textureMeans[textureIndex];
                if (mean[0] < 0)
                {
                    const RayTexture& image = scene.Textures[textureIndex];
                    mean = {};
                    for (uint32_t y = 0; y < image.Height; ++y)
                    {
                        for (uint32_t x = 0; x < image.Width; ++x)
                        {
                            const Float3 texel = EnvironmentImageTexel(image, x, y);
                            mean[0] += texel.X;
                            mean[1] += texel.Y;
                            mean[2] += texel.Z;
                        }
                    }
                    const double texelCount = double(image.Width) * image.Height;
                    for (double& channel : mean)
                    {
                        channel /= texelCount;
                    }
                }
                // Texture mean estimates allocation, not a change to the surface-area PDF.
                intensity = 0.2126 * source.Strength.X * mean[0] +
                            0.7152 * source.Strength.Y * mean[1] +
                            0.0722 * source.Strength.Z * mean[2];
            }
        }
        double power = 0;
        switch (source.Kind)
        {
        case EmitterKind::Point:
            power = 4 * Pi * intensity;
            break;
        case EmitterKind::Rectangle:
            // Analytic rectangle radiance is Strength / Area in this renderer.
            power = Pi * intensity;
            break;
        case EmitterKind::Directional:
            power = diskArea * intensity;
            break;
        case EmitterKind::Environment:
            if (environmentIntegral < 0)
            {
                environmentIntegral = EnvironmentIntegral(scene);
            }
            power = diskArea * environmentIntegral;
            break;
        case EmitterKind::Triangle:
            power = Pi * 0.5 * Length(AreaVector(source.AxisX, source.AxisY)) * intensity;
            break;
        case EmitterKind::Sphere:
            power = Pi * EllipsoidArea(source) * intensity;
            break;
        }
        if ((source.Kind == EmitterKind::Triangle || source.Kind == EmitterKind::Sphere) &&
            (source.Flags & EmitterTwoSided) != 0)
        {
            power *= 2;
        }
        if (!std::isfinite(power) || power < 0)
        {
            throw std::invalid_argument("Emitter power must be finite and nonnegative.");
        }
        weights.push_back(power);
    }
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    double cumulative = 0;
    uint32_t previous = 0;
    for (size_t index = 0; index < count; ++index)
    {
        // Keep a small uniform component for spectral and textured emission.
        cumulative += total > 0 ? 0.95 * weights[index] / total + 0.05 / count : 1.0 / count;
        const uint32_t rounded = static_cast<uint32_t>(std::floor(std::clamp(cumulative, 0.0, 1.0) * Slots + 0.5));
        const uint32_t maximum = Slots - static_cast<uint32_t>(count - index - 1);
        const uint32_t next = index + 1 == count ? Slots : std::clamp(rounded, previous + 1, maximum);
        PackedEmitter& source = prepared.Sources[index];
        source.SelectionCdf = next * InverseSlots;
        source.SelectionProbability = (next - previous) * InverseSlots;
        previous = next;
    }
}
}
