// Shared finite-thickness preview approximation, not an offline BSSRDF.
// Wrapped multiple scattering and colored diffusion transmission preserve the
// roles of mean free path, single-scattering albedo, anisotropy and Fresnel.
// The returned response already includes the incident projected solid angle.
float3 PreviewSubsurfaceResponse(float3 albedo, float meanFreePath, float thickness,
    float anisotropy, float normalLight, float viewLight, float fresnelExit)
{
    const float3 scattering = clamp(albedo, 0.0f, 0.999f);
    const float opticalDepth = max(thickness, 0.001f) / max(meanFreePath, 0.001f);
    const float3 beam = exp(-sqrt(3 * (1 - scattering)) * opticalDepth);
    const float wrap = 0.45f;
    const float front = saturate((normalLight + wrap) / (1 + wrap));
    const float back = saturate((-normalLight + wrap) / (1 + wrap));
    const float aligned = anisotropy < 0 ? viewLight : -viewLight;
    const float forward = lerp(1.0f, 2 * saturate(aligned), saturate(abs(anisotropy)));
    return (1 - fresnelExit) * scattering *
        ((1 - 0.5f * beam) * front + beam * back * forward) / 3.14159265358979323846f;
}

#ifndef ARVO_PREVIEW_SUBSURFACE_ONLY
// The raster path estimates local thickness from surface curvature. DXR uses
// an interior ray; both evaluate the same finite-thickness scattering response.
float3 RasterSubsurfaceBsdf(RasterMaterial material, float3 normal, float3 view,
    float3 light, float meanFreePath, float albedoScale, float anisotropy)
{
    const float fresnel = RasterDielectricFresnel(saturate(dot(normal, view)),
        material.IncidentIndex, material.TransmittedIndex);
    return PreviewSubsurfaceResponse(material.Reflectance * albedoScale, meanFreePath,
        material.SubsurfaceThickness, anisotropy, dot(normal, light), dot(view, light), fresnel);
}
float3 RasterSubsurfaceEnvironment(RasterMaterial material, float3 normal, float3 view,
    float3 top, float3 bottom, RasterMedium medium, float3 position,
    float meanFreePath, float albedoScale, float anisotropy)
{
    float3 result = 0;
    // Full-sphere quadrature includes backlighting as well as reflection.
    for (uint sampleIndex = 0; sampleIndex < RasterEnvironmentSamples; ++sampleIndex)
    {
        const float y = 1 - 2 * (sampleIndex + .5f) / RasterEnvironmentSamples;
        const float phi = 2 * RasterPi * frac(sampleIndex * RasterGoldenRotation);
        const float radius = sqrt(max(0, 1 - y * y));
        const float3 light = float3(radius * cos(phi), y, radius * sin(phi));
        result += RasterEnvironmentPath(medium, position, light, top, bottom) *
            RasterSubsurfaceBsdf(material, normal, view, light, meanFreePath, albedoScale, anisotropy);
    }
    return result * (4 * RasterPi / RasterEnvironmentSamples);
}

#endif
