PackedMaterial ApplyEmissionTexture(SurfaceTextureView scene, PackedMaterial material, float2 uv, uint hasTexCoord);
// MSL spectral camera transport. The hero wavelength is explicit path state,
// including direct connections and free flights. Conversion to signed RGB is a
// film operation; no color product or filter runs on reconstructed coefficients.
constant uint SpectralTransportBit = 1u << 5;
constant uint WavelengthSampleDimension = 0x57415645u;
constant uint SpectralMaterialTable = 0, SpectralLightTable = 1, SpectralTextureTable = 2;
constant uint SpectralTexelTable = 3, SpectralSky = 4, SpectralGround = 5;
constant uint SpectralAbsorption = 6, SpectralScattering = 7;
constant uint SpectralMaterialWords = 7, SpectralTextureWords = 4;
constant uint AlbedoField = 0, AmbientField = 1, SpecularField = 2;
constant uint EmissionField = 3, ConductorIndexField = 4, ConductorExtinctionField = 5;
constant uint InteriorAbsorptionField = 6;
struct SpectralPathContext
{
    device const RgbSpectrum* Coefficients;
    device const uint* References;
    float Wavelength;
};
WavelengthPacket BeginSpectralPath(SampleContext samples, uint flags)
{
    WavelengthPacket wavelengths{};
    if ((flags & SpectralTransportBit) != 0)
        wavelengths = TerminateSecondaryWavelengths(
            SampleWavelengths(Sample2D(samples, WavelengthSampleDimension).x, (flags & ImportanceBit) != 0));
    return wavelengths;
}
float SpectralCoefficient(SpectralPathContext context, uint entry, uint role)
{
    return EvaluateSceneSpectrum(context.Coefficients[entry], role, context.Wavelength);
}
float DispersedIndex(float index, float abbe, float wavelength)
{
    if (abbe == 0)
    {
        return index;
    }
    const float d = 0.5875618, f = 0.4861327, c = 0.6562725;
    const float micrometers = wavelength * 0.001;
    const float coefficient = (index - 1) / (abbe * (1 / (f * f) - 1 / (c * c)));
    return index + coefficient * (1 / (micrometers * micrometers) - 1 / (d * d));
}
PackedMaterial SpectralMaterial(SpectralPathContext context, PackedMaterial material, uint index)
{
    if (context.Wavelength == 0)
        return material;
    device const uint* fields =
        context.References + context.References[SpectralMaterialTable] + index * SpectralMaterialWords;
    material.AlbedoReflectivity.xyz =
        float3(SpectralCoefficient(context, fields[AlbedoField], SpectrumRoleReflectance));
    material.AmbientShininess.xyz =
        float3(SpectralCoefficient(context, fields[AmbientField], SpectrumRoleReflectance));
    material.Specular.xyz =
        float3(SpectralCoefficient(context, fields[SpecularField], SpectrumRoleReflectance));
    material.Emission.xyz =
        float3(SpectralCoefficient(context, fields[EmissionField], SpectrumRoleIlluminant));
    material.ConductorIndex.xyz =
        float3(SpectralCoefficient(context, fields[ConductorIndexField], SpectrumRoleNonnegative));
    material.ConductorExtinction.xyz =
        float3(SpectralCoefficient(context, fields[ConductorExtinctionField], SpectrumRoleNonnegative));
    material.InteriorAbsorption.xyz =
        float3(SpectralCoefficient(context, fields[InteriorAbsorptionField], SpectrumRoleNonnegative));
    if (material.Model == MaterialDielectric)
    {
        material.Optical.y = DispersedIndex(material.Optical.y, material.ExteriorAbbeNumber,
                                            context.Wavelength);
        material.Optical.z = DispersedIndex(material.Optical.z, material.InteriorAbbeNumber,
                                            context.Wavelength);
    }
    return material;
}
PackedMaterial SpectralSurfaceMaterial(SurfaceTextureView scene, SpectralPathContext context,
                                        PackedMaterial material, uint index, HitData hit)
{
    material = SpectralMaterial(context, material, index);
    if (context.Wavelength == 0)
    {
        return ApplyEmissionTexture(scene, material, hit.TexCoord, hit.HasTexCoord);
    }
    if (hit.HasTexCoord != 0 && all(isfinite(hit.TexCoord)) && material.EmissionTextureIndex < scene.TextureCount)
    {
        device const uint* fields = context.References + context.References[SpectralTextureTable] +
            (scene.TextureCount + 1 + index) * SpectralTextureWords;
        const SpectralTextureDescriptor texture{context.References[SpectralTexelTable] + fields[0], fields[1],
                                                fields[2], SpectrumRoleIlluminant};
        if (texture.Width != 0 && texture.Height != 0)
        {
            material.Emission.xyz = float3(SampleSpectralTexture(texture, hit.TexCoord, context.Wavelength,
                context.References, context.Coefficients));
        }
    }
    return material;
}
float3 SpectralSurface(SpectralPathContext context, HitData hit, uint textureIndex,
                       device const PackedTextureDescriptor* textures, device const uint* texels,
                       constant FrameConstants& frame)
{
    if (context.Wavelength == 0)
        return max(hit.Color, float3(0)) *
               max(SampleDiffuse(textures, texels, frame, textureIndex, hit.TexCoord, hit.HasTexCoord),
                   float3(0));
    float color = 1;
    if (hit.VertexSpectrumBase != InvalidPrimitiveIndex)
    {
        const float3 weights = float3(1 - hit.Barycentric.x - hit.Barycentric.y,
                                     hit.Barycentric.x, hit.Barycentric.y);
        color =
            InterpolateSpectralVertex(context.Coefficients[context.References[hit.VertexSpectrumBase]],
                                      context.Coefficients[context.References[hit.VertexSpectrumBase + 1]],
                                      context.Coefficients[context.References[hit.VertexSpectrumBase + 2]],
                                      weights, context.Wavelength);
    }
    if (hit.HasTexCoord != 0 && textureIndex < frame.TextureCount)
    {
        device const uint* fields = context.References + context.References[SpectralTextureTable] +
                                    textureIndex * SpectralTextureWords;
        SpectralTextureDescriptor texture{context.References[SpectralTexelTable] + fields[0], fields[1],
                                          fields[2], 0};
        color *= SampleSpectralTexture(texture, hit.TexCoord, context.Wavelength, context.References,
                                       context.Coefficients);
    }
    return float3(color);
}
float3 SpectralLight(SpectralPathContext context, float3 rgb, uint index)
{
    if (context.Wavelength == 0)
        return rgb;
    uint entry = context.References[context.References[SpectralLightTable] + index];
    return float3(SpectralCoefficient(context, entry, SpectrumRoleIlluminant));
}
float3 SpectralEnvironmentMap(EnvironmentMapData environment, SpectralPathContext context, uint textureCount, float3 direction)
{
    if (context.Wavelength == 0)
    {
        return EnvironmentMapRadiance(environment, direction);
    }
        const uint first = context.References[SpectralTexelTable] +
            context.References[context.References[SpectralTextureTable] + textureCount * SpectralTextureWords];
        const float2 position = EnvironmentMapUv(direction, environment.Rotation) *
                                float2(environment.Width, environment.Height) - 0.5f;
        const int2 corner = int2(floor(position));
        const float2 blend = fract(position);
        float value = 0;
        for (int row = 0; row < 2; ++row)
        {
            for (int column = 0; column < 2; ++column)
            {
                const uint x = uint((corner.x + column + int(environment.Width)) % int(environment.Width));
                const uint y = uint(clamp(corner.y + row, 0, int(environment.Height) - 1));
                const float weight = (column != 0 ? blend.x : 1 - blend.x) * (row != 0 ? blend.y : 1 - blend.y);
                value += SpectralCoefficient(context, context.References[first + y * environment.Width + x],
                                              SpectrumRoleIlluminant) * weight;
            }
        }
        return float3(value * environment.Intensity);
}
float3 SpectralBackground(EnvironmentMapData environment, SpectralPathContext context, constant FrameConstants& frame, float3 direction)
{
    if (context.Wavelength == 0)
        return Background(environment, frame, direction);
    if (HasEnvironmentMap(environment))
    {
        return SpectralEnvironmentMap(environment, context, frame.TextureCount, direction);
    }
    const float blend = clamp(direction.y * 0.5f + 0.5f, 0.0f, 1.0f);
    const float bottom =
        SpectralCoefficient(context, context.References[SpectralGround], SpectrumRoleIlluminant);
    const float top = SpectralCoefficient(context, context.References[SpectralSky], SpectrumRoleIlluminant);
    return float3(bottom * (1 - blend) + top * blend);
}
MediumParameters SpectralMedium(SpectralPathContext context, MediumParameters medium)
{
    if (context.Wavelength != 0 && medium.Enabled != 0)
    {
        medium.Absorption = packed_float3(float3(
            SpectralCoefficient(context, context.References[SpectralAbsorption], SpectrumRoleNonnegative)));
        medium.Scattering = packed_float3(float3(
            SpectralCoefficient(context, context.References[SpectralScattering], SpectrumRoleNonnegative)));
    }
    return medium;
}
float3 SpectralFilm(WavelengthPacket packet, float3 radiance)
{
    if (packet.Lambda[0] == 0)
        return radiance;
    SampledSpectrum value{};
    value.Value[0] = radiance.x;
    return XYZToLinearSRGB(SpectrumToXYZ(packet, value));
}
