// CUDA camera paths retain one wavelength and its original sampling density.
// BSDF and medium routines receive replicated monochromatic coefficients;
// radiance is converted once, at the film boundary (PBRT v4, spectral transport).
constexpr unsigned SpectralTransportBit = 1u << 5;
constexpr unsigned WavelengthSampleDimension = 0x57415645u;
constexpr unsigned MaterialLinks = 0, LightLinks = 1, TextureLinks = 2, TexelLinks = 3;
constexpr unsigned SkyLink = 4, GroundLink = 5, AbsorptionLink = 6, ScatteringLink = 7;
constexpr unsigned MaterialLinkStride = 7, TextureLinkStride = 4;
constexpr unsigned AlbedoSlot = 0, AmbientSlot = 1, SpecularSlot = 2;
constexpr unsigned EmissionSlot = 3, ConductorIndexSlot = 4, ConductorExtinctionSlot = 5;
constexpr unsigned InteriorAbsorptionSlot = 6;
struct PathSpectra
{
    const RgbSpectrum* Palette;
    const unsigned* Links;
    float Wavelength;
};
__device__ WavelengthPacket PathWavelength(const SampleContext& context, unsigned flags)
{
    WavelengthPacket packet{};
    if (flags & SpectralTransportBit)
        packet = TerminateSecondaryWavelengths(
            SampleWavelengths(Sample2D(context, WavelengthSampleDimension).x, (flags & ImportanceBit) != 0));
    return packet;
}
__device__ float PathSpectrum(const PathSpectra& path, unsigned entry, unsigned role)
{
    return EvaluateSceneSpectrum(path.Palette[entry], role, path.Wavelength);
}
__device__ Vec3 SpectralScalar(float value)
{
    return {value, value, value};
}
__device__ float DispersedIndex(float index, float abbe, float wavelength)
{
    if (abbe == 0)
    {
        return index;
    }
    const float d = 0.5875618f, f = 0.4861327f, c = 0.6562725f;
    const float micrometers = wavelength * 0.001f;
    const float coefficient = (index - 1) / (abbe * (1 / (f * f) - 1 / (c * c)));
    return index + coefficient * (1 / (micrometers * micrometers) - 1 / (d * d));
}
__device__ void SpectralMaterialColor(Vec4& destination, const PathSpectra& path, unsigned entry,
                                      unsigned role)
{
    const float value = PathSpectrum(path, entry, role);
    destination.X = value;
    destination.Y = value;
    destination.Z = value;
}
__device__ PackedMaterial PathMaterial(PackedMaterial material, unsigned index, const PathSpectra& path)
{
    if (path.Wavelength == 0)
        return material;
    const unsigned* fields = path.Links + path.Links[MaterialLinks] + index * MaterialLinkStride;
    SpectralMaterialColor(material.AlbedoReflectivity, path, fields[AlbedoSlot], SpectrumRoleReflectance);
    SpectralMaterialColor(material.AmbientShininess, path, fields[AmbientSlot], SpectrumRoleReflectance);
    SpectralMaterialColor(material.Specular, path, fields[SpecularSlot], SpectrumRoleReflectance);
    SpectralMaterialColor(material.Emission, path, fields[EmissionSlot], SpectrumRoleIlluminant);
    SpectralMaterialColor(material.ConductorIndex, path, fields[ConductorIndexSlot], SpectrumRoleNonnegative);
    SpectralMaterialColor(material.ConductorExtinction, path, fields[ConductorExtinctionSlot],
                          SpectrumRoleNonnegative);
    SpectralMaterialColor(material.InteriorAbsorption, path, fields[InteriorAbsorptionSlot],
                          SpectrumRoleNonnegative);
    if (material.Model == DielectricMaterial)
    {
        material.Optical.Y = DispersedIndex(material.Optical.Y, material.ExteriorAbbeNumber, path.Wavelength);
        material.Optical.Z = DispersedIndex(material.Optical.Z, material.InteriorAbbeNumber, path.Wavelength);
    }
    return material;
}
__device__ PackedMaterial PathSurfaceMaterial(const FrameConstants& scene, PackedMaterial material,
                                               unsigned index, const Hit& hit, const PathSpectra& path)
{
    material = PathMaterial(material, index, path);
    const float2 uv = make_float2(hit.TexCoordX, hit.TexCoordY);
    if (path.Wavelength == 0)
    {
        return ApplyEmissionTexture(scene, material, uv, hit.HasTexCoord);
    }
    if (hit.HasTexCoord && isfinite(uv.x) && isfinite(uv.y) && material.EmissionTextureIndex < scene.TextureCount)
    {
        const unsigned* fields = path.Links + path.Links[TextureLinks] +
            (scene.TextureCount + 1 + index) * TextureLinkStride;
        const SpectralTextureDescriptor texture{path.Links[TexelLinks] + fields[0], fields[1], fields[2],
                                                SpectrumRoleIlluminant};
        if (texture.Width && texture.Height)
        {
            const float value = SampleSpectralTexture(texture, uv, path.Wavelength, path.Links, path.Palette);
            material.Emission.X = value;
            material.Emission.Y = value;
            material.Emission.Z = value;
        }
    }
    return material;
}
__device__ Vec3 PathSurface(const Hit& hit, unsigned textureIndex, const PackedTexture* textures,
                            const unsigned* texels, const FrameConstants& frame, const PathSpectra& path)
{
    if (path.Wavelength == 0)
    {
        const Vec3 texture = hit.HasTexCoord ? SampleDiffuseTexture(textures, texels, frame, textureIndex,
                                                                    hit.TexCoordX, hit.TexCoordY)
                                             : Vec3{1, 1, 1};
        return Multiply(hit.Color, texture);
    }
    float value = 1;
    if (hit.VertexSpectrumBase != InvalidPrimitiveIndex)
        value = InterpolateSpectralVertex(
            path.Palette[path.Links[hit.VertexSpectrumBase]],
            path.Palette[path.Links[hit.VertexSpectrumBase + 1]],
            path.Palette[path.Links[hit.VertexSpectrumBase + 2]],
            make_float3(1 - hit.Barycentric.x - hit.Barycentric.y, hit.Barycentric.x, hit.Barycentric.y),
            path.Wavelength);
    if (hit.HasTexCoord && textureIndex < frame.TextureCount)
    {
        const unsigned* fields = path.Links + path.Links[TextureLinks] + textureIndex * TextureLinkStride;
        SpectralTextureDescriptor texture{path.Links[TexelLinks] + fields[0], fields[1], fields[2], 0};
        value *= SampleSpectralTexture(texture, make_float2(hit.TexCoordX, hit.TexCoordY), path.Wavelength,
                                       path.Links, path.Palette);
    }
    return SpectralScalar(value);
}
__device__ Vec3 PathLight(Vec3 rgb, unsigned index, const PathSpectra& path)
{
    if (path.Wavelength == 0)
        return rgb;
    return SpectralScalar(
        PathSpectrum(path, path.Links[path.Links[LightLinks] + index], SpectrumRoleIlluminant));
}
__device__ Vec3 PathEnvironment(const FrameConstants& frame, Vec3 direction, const PathSpectra& path)
{
    if (path.Wavelength == 0)
        return Background(frame, direction);
    const ArvoCudaEnvironment::View map = ArvoCudaEnvironment::Read(frame);
    if (ArvoCudaEnvironment::Has(map))
    {
        const unsigned first = path.Links[TexelLinks] + path.Links[path.Links[TextureLinks] + frame.TextureCount * TextureLinkStride];
        const float2 uv = ArvoCudaEnvironment::Uv(make_float3(direction.X, direction.Y, direction.Z), map.Rotation);
        const float x = uv.x * map.Width - 0.5f, y = uv.y * map.Height - 0.5f;
        const int firstX = int(floorf(x)), firstY = int(floorf(y));
        const float tx = x - floorf(x), ty = y - floorf(y);
        float result = 0;
        for (int row = 0; row < 2; ++row)
        {
            for (int column = 0; column < 2; ++column)
            {
                const unsigned px = unsigned((firstX + column + int(map.Width)) % int(map.Width));
                const unsigned py = unsigned(min(max(firstY + row, 0), int(map.Height) - 1));
                const float weight = (column ? tx : 1 - tx) * (row ? ty : 1 - ty);
                result += PathSpectrum(path, path.Links[first + py * map.Width + px], SpectrumRoleIlluminant) * weight;
            }
        }
        return SpectralScalar(result * map.Intensity);
    }
    const float blend = fminf(1, fmaxf(0, direction.Y * 0.5f + 0.5f));
    const float lower = PathSpectrum(path, path.Links[GroundLink], SpectrumRoleIlluminant);
    const float upper = PathSpectrum(path, path.Links[SkyLink], SpectrumRoleIlluminant);
    return SpectralScalar(lower * (1 - blend) + upper * blend);
}
__device__ MediumParameters PathMedium(MediumParameters source, const PathSpectra& path)
{
    if (source.Enabled && path.Wavelength != 0)
    {
        const float absorption = PathSpectrum(path, path.Links[AbsorptionLink], SpectrumRoleNonnegative);
        const float scattering = PathSpectrum(path, path.Links[ScatteringLink], SpectrumRoleNonnegative);
        source.Absorption = make_float3(absorption, absorption, absorption);
        source.Scattering = make_float3(scattering, scattering, scattering);
    }
    return source;
}
__device__ Vec3 PathFilm(Vec3 radiance, const WavelengthPacket& wavelengths)
{
    if (wavelengths.Lambda[0] == 0)
        return radiance;
    SampledSpectrum spectrum{};
    spectrum.Value[0] = radiance.X;
    const float3 color = XYZToLinearSRGB(SpectrumToXYZ(wavelengths, spectrum));
    return {color.x, color.y, color.z};
}
