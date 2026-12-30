#include "SpectralData.hlsli"
// Independent compute preparation of bounded sigmoid-quadratic RGB metamers.
// Jakob/Hanika (2019), "A Low-Dimensional Function Space for Efficient Spectral
// Upsampling", https://rgl.epfl.ch/publications/Jakob2019Spectral
// Fit once per material/texel. Shading evaluates the stored polynomial only.
// No fitted spectrum is claimed to be measured; inputs must be linear sRGB.
static const float RgbCenterNm = (VisibleMinimumNm + VisibleMaximumNm) / 2;
static const float RgbRadiusNm = (VisibleMaximumNm - VisibleMinimumNm) / 2;
static const uint RgbNewtonLimit = 48, RgbBacktrackLimit = 16;
static const float RgbFitTolerance = 0.00001f, RgbDeterminantTolerance = 0.0000001f;
static const float RgbCoefficientLimit = 1000000;
static const float RgbUnknownError = -1;
float ComputeRgbSigmoid(float p)
{
    float root = sqrt(1 + p * p);
    float tail = 1 / (2 * root * (root + abs(p)));
    return p < 0 ? tail : 1 - tail;
}
float RgbReferenceIlluminant(float wavelength)
{
    if (!isfinite(wavelength) || wavelength < VisibleMinimumNm || wavelength > VisibleMaximumNm)
        return 0;
    // Analytic exp-quadratic white calibrated to our CIE fit and sRGB matrix.
    // It has D65 chromaticity; it is NOT the measured D65 spectral distribution.
    const float WhiteQuadratic = -0.6592809648409116f, WhiteLinear = -0.6601308563300832f;
    const float WhiteOffset = -0.06589824578190885f;
    float x = (wavelength - RgbCenterNm) / RgbRadiusNm;
    return exp((WhiteQuadratic * x + WhiteLinear) * x + WhiteOffset);
}
float4 MakeRgbFitResponse(uint index)
{
    const float FittedYIntegral = 106.94617150055822f;
    const float step = (VisibleMaximumNm - VisibleMinimumNm) / RgbFitSampleCount;
    float wavelength = VisibleMinimumNm + (index + 0.5f) * step;
    float3 rgb = XYZToLinearSRGB(CieMatching(wavelength));
    return float4(rgb * (RgbReferenceIlluminant(wavelength) * step / FittedYIntegral),
                  (wavelength - RgbCenterNm) / RgbRadiusNm);
}
struct ComputeRgbIntegral
{
    float3 Value, Quadratic, Linear, Offset;
};
ComputeRgbIntegral ComputeRgbIntegrate(float3 polynomial, StructuredBuffer<float4> response)
{
    ComputeRgbIntegral result;
    result.Value = result.Quadratic = result.Linear = result.Offset = float3(0, 0, 0);
    for (uint sampleIndex = 0; sampleIndex < RgbFitSampleCount; ++sampleIndex)
    {
        float4 sample = response[sampleIndex];
        float x = sample.w;
        float p = (polynomial.x * x + polynomial.y) * x + polynomial.z;
        float root = sqrt(1 + p * p);
        float3 derivative = sample.xyz / (2 * root * root * root);
        result.Value += sample.xyz * ComputeRgbSigmoid(p);
        result.Quadratic += derivative * (x * x);
        result.Linear += derivative * x;
        result.Offset += derivative;
    }
    return result;
}
float ComputeRgbLargest(float3 value)
{
    return max(abs(value.x), max(abs(value.y), abs(value.z)));
}
RgbSpectrum FitNonnegativeOpticalSpectrum(float3 rgb)
{
    RgbSpectrum fit;
    fit.Quadratic = fit.Linear = fit.Offset = fit.Scale = fit.Constant = 0;
    fit.Error = RgbUnknownError;
    fit.Status = SpectrumFitInvalid;
    fit.Iterations = 0;
    if (!isfinite(rgb.x) || !isfinite(rgb.y) || !isfinite(rgb.z) || min(rgb.x, min(rgb.y, rgb.z)) < 0)
        return fit;
    if (rgb.x == rgb.y && rgb.y == rgb.z)
    {
        fit.Constant = rgb.x;
        fit.Error = 0;
        fit.Status = SpectrumFitConverged;
        return fit;
    }
    const float peak = max(rgb.x, max(rgb.y, rgb.z));
    const float scale = 1.25f * peak;
    const float x0 = (460.0f - RgbCenterNm) / RgbRadiusNm;
    const float x1 = (540.0f - RgbCenterNm) / RgbRadiusNm;
    const float x2 = (615.0f - RgbCenterNm) / RgbRadiusNm;
    const float u0 = clamp(rgb.z / scale, 1.0e-4f, 1.0f - 1.0e-4f);
    const float u1 = clamp(rgb.y / scale, 1.0e-4f, 1.0f - 1.0e-4f);
    const float u2 = clamp(rgb.x / scale, 1.0e-4f, 1.0f - 1.0e-4f);
    const float p0 = (2.0f * u0 - 1.0f) / (2.0f * sqrt(u0 * (1.0f - u0)));
    const float p1 = (2.0f * u1 - 1.0f) / (2.0f * sqrt(u1 * (1.0f - u1)));
    const float p2 = (2.0f * u2 - 1.0f) / (2.0f * sqrt(u2 * (1.0f - u2)));
    const float l0 = p0 / ((x0 - x1) * (x0 - x2));
    const float l1 = p1 / ((x1 - x0) * (x1 - x2));
    const float l2 = p2 / ((x2 - x0) * (x2 - x1));
    fit.Quadratic = clamp(l0 + l1 + l2, -RgbCoefficientLimit, RgbCoefficientLimit);
    fit.Linear = clamp(-(l0 * (x1 + x2) + l1 * (x0 + x2) + l2 * (x0 + x1)),
                       -RgbCoefficientLimit, RgbCoefficientLimit);
    fit.Offset = clamp(l0 * x1 * x2 + l1 * x0 * x2 + l2 * x0 * x1,
                       -RgbCoefficientLimit, RgbCoefficientLimit);
    fit.Scale = scale;
    fit.Constant = 0;
    fit.Error = 0;
    fit.Status = SpectrumFitConverged;
    fit.Iterations = 1;
    return fit;
}
RgbSpectrum FitRgbReflectance(float3 rgb, StructuredBuffer<float4> response)
{
    RgbSpectrum fit;
    fit.Quadratic = fit.Linear = fit.Offset = 0;
    fit.Scale = 0;
    fit.Constant = 0;
    fit.Error = RgbUnknownError;
    fit.Status = SpectrumFitInvalid;
    fit.Iterations = 0;
    if (!isfinite(rgb.x) || !isfinite(rgb.y) || !isfinite(rgb.z) || min(rgb.x, min(rgb.y, rgb.z)) < 0 ||
        max(rgb.x, max(rgb.y, rgb.z)) > 1)
        return fit;
    if (rgb.x == rgb.y && rgb.y == rgb.z)
    {
        fit.Constant = rgb.x;
        fit.Error = 0;
        fit.Status = SpectrumFitConverged;
        return fit;
    }
    fit.Constant = 0;
    fit.Scale = 1;
    float meanTarget = clamp((rgb.x + rgb.y + rgb.z) / 3.0f, 1.0e-4f, 1.0f - 1.0e-4f);
    float3 coefficients = float3(0, 0, (2.0f * meanTarget - 1.0f) / (2.0f * sqrt(meanTarget * (1.0f - meanTarget))));
    fit.Status = SpectrumFitConverged;
    for (uint iteration = 0; iteration <= RgbNewtonLimit; ++iteration)
    {
        ComputeRgbIntegral integral = ComputeRgbIntegrate(coefficients, response);
        float3 residual = integral.Value - rgb;
        fit.Quadratic = coefficients.x;
        fit.Linear = coefficients.y;
        fit.Offset = coefficients.z;
        fit.Error = ComputeRgbLargest(residual);
        fit.Iterations = iteration;
        if (fit.Error <= RgbFitTolerance || iteration == RgbNewtonLimit)
            break;
        float3 col0 = integral.Quadratic;
        float3 col1 = integral.Linear;
        float3 col2 = integral.Offset;
        float largest = max(ComputeRgbLargest(col0), max(ComputeRgbLargest(col1), ComputeRgbLargest(col2)));
        float3 yz = cross(col1, col2);
        float determinant = dot(col0, yz);
        float scale = max(largest * largest * largest, 1.0e-18f);
        if (abs(determinant) <= RgbDeterminantTolerance * scale)
        {
            float ridge = 1.0e-3f * max(largest, 1.0e-6f);
            col0.x += ridge;
            col1.y += ridge;
            col2.z += ridge;
            yz = cross(col1, col2);
            determinant = dot(col0, yz);
            if (abs(determinant) <= RgbDeterminantTolerance * scale)
                break;
        }
        float3 step = float3(dot(residual, yz), dot(col0, cross(residual, col2)),
                             dot(col0, cross(col1, residual))) /
                      determinant;
        float fraction = 1;
        bool accepted = false;
        for (uint search = 0; search < RgbBacktrackLimit; ++search)
        {
            float3 trial = coefficients - step * fraction;
            if (isfinite(trial.x) && isfinite(trial.y) && isfinite(trial.z) &&
                ComputeRgbLargest(trial) <= RgbCoefficientLimit)
            {
                float3 error = ComputeRgbIntegrate(trial, response).Value - rgb;
                if (dot(error, error) < dot(residual, residual))
                {
                    coefficients = trial;
                    accepted = true;
                    break;
                }
            }
            fraction *= 0.5f;
        }
        if (!accepted)
            break;
    }
    return fit;
}
RgbSpectrum FitRgbIlluminant(float3 rgb, StructuredBuffer<float4> response)
{
    bool valid = isfinite(rgb.x) && isfinite(rgb.y) && isfinite(rgb.z) && min(rgb.x, min(rgb.y, rgb.z)) >= 0;
    if (!valid)
    {
        RgbSpectrum invalid;
        invalid.Quadratic = invalid.Linear = invalid.Offset = invalid.Scale = invalid.Constant = 0;
        invalid.Error = RgbUnknownError;
        invalid.Status = SpectrumFitInvalid;
        invalid.Iterations = 0;
        return invalid;
    }
    float scale = max(rgb.x, max(rgb.y, rgb.z)) * 2.0f;
    if (!(scale > 0))
    {
        RgbSpectrum zeroFit;
        zeroFit.Quadratic = zeroFit.Linear = zeroFit.Offset = zeroFit.Scale = zeroFit.Constant = 0;
        zeroFit.Error = 0;
        zeroFit.Status = SpectrumFitConverged;
        zeroFit.Iterations = 0;
        return zeroFit;
    }
    RgbSpectrum fit = FitRgbReflectance(rgb / scale, response);
    fit.Scale *= scale;
    fit.Constant *= scale;
    return fit;
}
float EvaluateRgbReflectance(RgbSpectrum fit, float wavelength)
{
    if (fit.Status == SpectrumFitInvalid || !isfinite(wavelength) || wavelength < VisibleMinimumNm ||
        wavelength > VisibleMaximumNm)
        return 0;
    float x = (wavelength - RgbCenterNm) / RgbRadiusNm;
    float p = (fit.Quadratic * x + fit.Linear) * x + fit.Offset;
    return fit.Constant + fit.Scale * ComputeRgbSigmoid(p);
}
float EvaluateRgbIlluminant(RgbSpectrum fit, float wavelength)
{
    return RgbReferenceIlluminant(wavelength) * EvaluateRgbReflectance(fit, wavelength);
}
RgbSpectrum FitSceneSpectrum(SpectralSource source, StructuredBuffer<float4> response)
{
    const float3 rgb = float3(source.Red, source.Green, source.Blue);
    if (source.Kind == SpectrumRoleReflectance)
        return FitRgbReflectance(rgb, response);
    if (source.Kind == SpectrumRoleIlluminant)
        return FitRgbIlluminant(rgb, response);
    if (source.Kind == SpectrumRoleNonnegative)
        return FitNonnegativeOpticalSpectrum(rgb);
    RgbSpectrum invalid;
    invalid.Quadratic = invalid.Linear = invalid.Offset = invalid.Scale = invalid.Constant = 0;
    invalid.Error = RgbUnknownError;
    invalid.Status = SpectrumFitInvalid;
    invalid.Iterations = 0;
    return invalid;
}
