#include "RayTracer/Backends/CPU/Spectral.h"
#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
namespace
{
// Jakob and Hanika, "A Low-Dimensional Function Space for Efficient Spectral
// Upsampling" (2019): sigmoid of a quadratic, bounded by construction.
// https://rgl.epfl.ch/publications/Jakob2019Spectral
// This is a numerical preparation solver, not their precomputed lookup table.
// Cache its coefficients per material/texel; never run Newton at every bounce.
// RGB defines a metamer, not a measured spectrum. Inputs are linear sRGB.
constexpr double WavelengthCenter = (VisibleMinimumNm + VisibleMaximumNm) / 2;
constexpr double WavelengthRadius = (VisibleMaximumNm - VisibleMinimumNm) / 2;
constexpr double YIntegral = 106.94617150055822;
constexpr unsigned MaximumNewtonSteps = 48, MaximumBacktracks = 16;
constexpr double FitTolerance = 0.00001, RelativeSingularity = 0.0000001;
constexpr double MaximumCoefficient = 1000000;
constexpr float UnavailableError = -1;

double Sigmoid(double p)
{
    // The reciprocal form retains small positive reflectances near black.
    const double root = std::sqrt(1 + p * p);
    const double tail = 1 / (2 * root * (root + std::abs(p)));
    return p < 0 ? tail : 1 - tail;
}
struct Integral
{
    double Value[3]{}, Jacobian[3][3]{};
};
Integral Integrate(const double coefficients[3], const RgbFitTable& table)
{
    Integral result;
    for (const Arvo::RayTracing::Cpu::RgbFitResponse& sample : table)
    {
        const double x = sample.Coordinate, basis[3]{x * x, x, 1};
        const double p = coefficients[0] * basis[0] + coefficients[1] * x + coefficients[2];
        const double root = std::sqrt(1 + p * p), derivative = 1 / (2 * root * root * root);
        const double weights[3]{sample.Weight.X, sample.Weight.Y, sample.Weight.Z};
        for (unsigned row = 0; row < 3; ++row)
        {
            result.Value[row] += weights[row] * Sigmoid(p);
            for (unsigned column = 0; column < 3; ++column)
                result.Jacobian[row][column] += weights[row] * derivative * basis[column];
        }
    }
    return result;
}
bool SolveLinear3x3(const Integral& integral, const double target[3], double damping, double step[3])
{
    // Regularized partial-pivoting solve handles both interior colors and
    // boundary projections onto the MacAdam optimal-reflectance solid.
    double augmented[3][4]{};
    double largest = 0;
    for (unsigned row = 0; row < 3; ++row)
    {
        for (unsigned column = 0; column < 3; ++column)
        {
            augmented[row][column] = integral.Jacobian[row][column];
            largest = std::max(largest, std::abs(augmented[row][column]));
        }
        augmented[row][row] += damping * std::max(largest, 1.0e-6);
        augmented[row][3] = integral.Value[row] - target[row];
    }
    for (unsigned column = 0; column < 3; ++column)
    {
        unsigned pivot = column;
        for (unsigned row = column + 1; row < 3; ++row)
        {
            if (std::abs(augmented[row][column]) > std::abs(augmented[pivot][column]))
            {
                pivot = row;
            }
        }
        if (std::abs(augmented[pivot][column]) <= std::max(largest, 1.0e-12) * RelativeSingularity)
        {
            return false;
        }
        for (unsigned entry = column; entry < 4; ++entry)
        {
            std::swap(augmented[pivot][entry], augmented[column][entry]);
        }
        for (unsigned row = column + 1; row < 3; ++row)
        {
            const double factor = augmented[row][column] / augmented[column][column];
            for (unsigned entry = column; entry < 4; ++entry)
            {
                augmented[row][entry] -= factor * augmented[column][entry];
            }
        }
    }
    for (int row = 2; row >= 0; --row)
    {
        double value = augmented[row][3];
        for (unsigned column = unsigned(row + 1); column < 3; ++column)
        {
            value -= augmented[row][column] * step[column];
        }
        step[row] = value / augmented[row][row];
    }
    return std::isfinite(step[0]) && std::isfinite(step[1]) && std::isfinite(step[2]);
}

RgbSpectrum FitNonnegativeOpticalSpectrum(Float3 rgb)
{
    RgbSpectrum result{0, 0, 0, 0, 0, UnavailableError, SpectrumFitInvalid, 0};
    if (!std::isfinite(rgb.X) || !std::isfinite(rgb.Y) || !std::isfinite(rgb.Z) ||
        rgb.X < 0.0f || rgb.Y < 0.0f || rgb.Z < 0.0f)
    {
        return result;
    }
    if (rgb.X == rgb.Y && rgb.Y == rgb.Z)
    {
        result.Constant = rgb.X;
        result.Error = 0.0f;
        result.Status = SpectrumFitConverged;
        return result;
    }
    // Smooth nonnegative Lagrange curve through representative B/G/R wavelengths
    // (460 nm, 540 nm, 615 nm) without multiplying by a D65 illuminant SPD.
    const double peak = std::max({double(rgb.X), double(rgb.Y), double(rgb.Z)});
    const double scale = 1.25 * peak;
    const double xs[3] = {
        (460.0 - WavelengthCenter) / WavelengthRadius,
        (540.0 - WavelengthCenter) / WavelengthRadius,
        (615.0 - WavelengthCenter) / WavelengthRadius};
    const double channels[3] = {double(rgb.Z), double(rgb.Y), double(rgb.X)};
    double ps[3]{};
    for (unsigned i = 0; i < 3; ++i)
    {
        const double u = std::clamp(channels[i] / scale, 1.0e-4, 1.0 - 1.0e-4);
        ps[i] = (2.0 * u - 1.0) / (2.0 * std::sqrt(u * (1.0 - u)));
    }
    const double d0 = (xs[0] - xs[1]) * (xs[0] - xs[2]);
    const double d1 = (xs[1] - xs[0]) * (xs[1] - xs[2]);
    const double d2 = (xs[2] - xs[0]) * (xs[2] - xs[1]);
    const double l0 = ps[0] / d0;
    const double l1 = ps[1] / d1;
    const double l2 = ps[2] / d2;
    const double quadratic = std::clamp(l0 + l1 + l2, -MaximumCoefficient, MaximumCoefficient);
    const double linear = std::clamp(
        -(l0 * (xs[1] + xs[2]) + l1 * (xs[0] + xs[2]) + l2 * (xs[0] + xs[1])),
        -MaximumCoefficient, MaximumCoefficient);
    const double offset = std::clamp(
        l0 * xs[1] * xs[2] + l1 * xs[0] * xs[2] + l2 * xs[0] * xs[1],
        -MaximumCoefficient, MaximumCoefficient);
    result.Quadratic = static_cast<float>(quadratic);
    result.Linear = static_cast<float>(linear);
    result.Offset = static_cast<float>(offset);
    result.Scale = static_cast<float>(scale);
    result.Constant = 0.0f;
    result.Error = 0.0f;
    result.Status = SpectrumFitConverged;
    result.Iterations = 1;
    return result;
}
double Loss(const Integral& integral, const double target[3])
{
    double loss = 0;
    for (unsigned channel = 0; channel < 3; ++channel)
    {
        const double residual = integral.Value[channel] - target[channel];
        loss += residual * residual;
    }
    return loss;
}
} // namespace
float RgbReferenceIlluminant(float wavelength)
{
    if (!std::isfinite(wavelength) || wavelength < VisibleMinimumNm || wavelength > VisibleMaximumNm)
        return 0;
    // Positive exp-quadratic calibrated against our analytic CIE observer and
    // rounded sRGB matrix: integral maps to RGB(1,1,1). This is a synthetic white
    // with D65 chromaticity, NOT the measured D65 spectral power distribution.
    constexpr double WhiteQuadratic = -0.6592809648409116, WhiteLinear = -0.6601308563300832,
                     WhiteOffset = -0.06589824578190885;
    const double x = (wavelength - WavelengthCenter) / WavelengthRadius;
    return float(std::exp((WhiteQuadratic * x + WhiteLinear) * x + WhiteOffset));
}
RgbFitResponse MakeRgbFitResponse(unsigned index)
{
    const float step = (VisibleMaximumNm - VisibleMinimumNm) / RgbFitSampleCount;
    const float wavelength = VisibleMinimumNm + (float(index) + 0.5f) * step;
    return {XYZToLinearSRGB(CieMatching(wavelength)) *
                float(RgbReferenceIlluminant(wavelength) * step / YIntegral),
            float((wavelength - WavelengthCenter) / WavelengthRadius)};
}
RgbSpectrum FitRgbReflectance(Float3 rgb, const RgbFitTable& table)
{
    RgbSpectrum result{0, 0, 0, 0, 0, UnavailableError, SpectrumFitInvalid, 0};
    if (!std::isfinite(rgb.X) || !std::isfinite(rgb.Y) || !std::isfinite(rgb.Z) || rgb.X < 0 || rgb.Y < 0 ||
        rgb.Z < 0 || rgb.X > 1 || rgb.Y > 1 || rgb.Z > 1)
    {
        return result;
    }
    if (rgb.X == rgb.Y && rgb.Y == rgb.Z)
    {
        result.Constant = rgb.X;
        result.Error = 0;
        result.Status = SpectrumFitConverged;
        return result;
    }
    // Fit the bounded sigmoid directly on [0, 1] per Jakob & Hanika (2019).
    // Colors outside the MacAdam optimal-reflectance solid project onto the
    // nearest physically realizable reflectance instead of aborting the render.
    const double target[3]{double(rgb.X), double(rgb.Y), double(rgb.Z)};
    const double meanTarget = std::clamp((target[0] + target[1] + target[2]) / 3.0, 1.0e-4, 1.0 - 1.0e-4);
    double coefficients[3]{0.0, 0.0, (2.0 * meanTarget - 1.0) / (2.0 * std::sqrt(meanTarget * (1.0 - meanTarget)))};
    for (unsigned iteration = 0; iteration <= MaximumNewtonSteps; ++iteration)
    {
        const Arvo::RayTracing::Cpu::Integral integral = Integrate(coefficients, table);
        double error = 0;
        for (unsigned channel = 0; channel < 3; ++channel)
        {
            error = std::max(error, std::abs(integral.Value[channel] - target[channel]));
        }
        result = {float(coefficients[0]),
                  float(coefficients[1]),
                  float(coefficients[2]),
                  1.0f,
                  0.0f,
                  float(error),
                  SpectrumFitConverged,
                  iteration};
        if (error <= FitTolerance || iteration == MaximumNewtonSteps)
        {
            break;
        }
        double step[3]{};
        if (!SolveLinear3x3(integral, target, 0.0, step) &&
            !SolveLinear3x3(integral, target, 1.0e-3, step))
        {
            break;
        }
        double fraction = 1;
        bool accepted = false;
        const double currentLoss = Loss(integral, target);
        for (unsigned search = 0; search < MaximumBacktracks; ++search, fraction *= 0.5)
        {
            double trial[3]{};
            bool finite = true;
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                trial[axis] = coefficients[axis] - fraction * step[axis];
                finite = finite && std::isfinite(trial[axis]) && std::abs(trial[axis]) <= MaximumCoefficient;
            }
            if (finite && Loss(Integrate(trial, table), target) < currentLoss)
            {
                std::copy(trial, trial + 3, coefficients);
                accepted = true;
                break;
            }
        }
        if (!accepted)
        {
            break;
        }
    }
    return result;
}
RgbSpectrum FitRgbIlluminant(Float3 rgb, const RgbFitTable& table)
{
    if (!std::isfinite(rgb.X) || !std::isfinite(rgb.Y) || !std::isfinite(rgb.Z) || rgb.X < 0 || rgb.Y < 0 ||
        rgb.Z < 0)
    {
        return {0, 0, 0, 0, 0, UnavailableError, SpectrumFitInvalid, 0};
    }
    const float sum = rgb.X + rgb.Y + rgb.Z;
    const float scale = std::max({rgb.X, rgb.Y, rgb.Z}) * 2.0f;
    if (!(sum > 0.0f) || !(scale > 0.0f))
    {
        return {0, 0, 0, 0, 0, 0, SpectrumFitConverged, 0};
    }
    Arvo::RayTracing::Cpu::RgbSpectrum result = FitRgbReflectance(rgb / scale, table);
    result.Scale *= scale;
    result.Constant *= scale;
    return result;
}
float EvaluateRgbReflectance(RgbSpectrum spectrum, float wavelength)
{
    if (spectrum.Status == SpectrumFitInvalid || !std::isfinite(wavelength) ||
        wavelength < VisibleMinimumNm || wavelength > VisibleMaximumNm)
        return 0;
    const double x = (wavelength - WavelengthCenter) / WavelengthRadius;
    const double shape = Sigmoid((spectrum.Quadratic * x + spectrum.Linear) * x + spectrum.Offset);
    return float(spectrum.Constant + shape * spectrum.Scale);
}
float EvaluateRgbIlluminant(RgbSpectrum spectrum, float wavelength)
{
    return EvaluateRgbReflectance(spectrum, wavelength) * RgbReferenceIlluminant(wavelength);
}
RgbSpectrum FitSceneSpectrum(const SpectralSceneData::Request& request, const RgbFitTable& response)
{
    switch (request.Kind)
    {
    case SpectralSceneData::Role::Reflectance:
        return FitRgbReflectance(request.Color, response);
    case SpectralSceneData::Role::Illuminant:
        return FitRgbIlluminant(request.Color, response);
    case SpectralSceneData::Role::Nonnegative:
        return FitNonnegativeOpticalSpectrum(request.Color);
    }
    return {0, 0, 0, 0, 0, UnavailableError, SpectrumFitInvalid, 0};
}
} // namespace Arvo::RayTracing::Cpu
