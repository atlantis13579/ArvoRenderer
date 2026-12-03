constant uint EnvironmentBounceScramble = 0x9e3779b9u;
// The immutable environment distribution is part of the native texture view.
EnvironmentMapData DirectEnvironmentMap(DirectLightContext context)
{
    SurfaceTextureView textures = context.Geometry.Object.Surface;
    return ReadEnvironmentMap(textures.Textures, textures.TextureTexels, textures.TextureCount);
}
float3 DirectEnvironmentRadiance(DirectLightContext context, float3 direction)
{
    EnvironmentMapData environment = DirectEnvironmentMap(context);
#if defined(ARVO_SPECTRAL_TRANSPORT)
    return SpectralEnvironmentMap(environment, context.Spectral, context.Geometry.Object.Surface.TextureCount, direction);
#else
    return EnvironmentMapRadiance(environment, direction);
#endif
}
float3 LegacyEnvironmentLighting(DirectLightContext context, float3 position, float3 normal, float3 view,
    float3 diffuse, float3 specular, float shininess, bool lambertian, SampleContext samples, uint bounce,
    thread uint2& shadowRays, thread uint2& primitiveTests)
{
    float3 result = float3(0);
    EnvironmentMapData environment = DirectEnvironmentMap(context);
    if (!HasEnvironmentMap(environment))
    {
        return result;
    }
    bool nee = true, combine = false;
#if defined(ARVO_PARTICIPATING_MEDIA)
    const uint flags = context.TransportFlags;
    nee = !lambertian || (flags & NeeBit) != 0;
    combine = lambertian && (!nee || ((flags >> MisShift) & MisMask) != NoMis);
#endif
    const uint dimension = (bounce + 1u) * EnvironmentBounceScramble ^ 0x454e564cu;
    for (uint proposal = 0; proposal < 2; ++proposal)
    {
        if ((proposal == 0 && !nee) || (proposal == 1 && !combine))
        {
            continue;
        }
        float pdf = 0, weight = 1;
        const float2 variates = Sample2D(samples, dimension ^ (proposal * 0xd1b54a35u));
        float3 direction = float3(0);
        if (proposal == 0)
        {
            direction = SampleEnvironmentMap(environment, variates, pdf);
#if defined(ARVO_PARTICIPATING_MEDIA)
            if (lambertian)
            {
                weight = MisWeight(pdf, DiffusePdf(dot(normal, direction), flags), flags);
            }
#endif
        }
#if defined(ARVO_PARTICIPATING_MEDIA)
        else
        {
            direction = SampleDiffuseDirection(normal, variates, flags);
            pdf = DiffusePdf(dot(normal, direction), flags);
            weight = nee ? MisWeight(pdf, EnvironmentMapPdf(environment, direction), flags) : 1;
        }
#endif
        const float cosine = max(0.0f, dot(normal, direction));
        if (!(pdf > 0 && cosine > 0))
        {
            continue;
        }
        float visible = 1;
        if (context.ShadowStrength > 0)
        {
            RayData shadow;
            shadow.Origin = position + normal * RayEpsilon;
            shadow.Direction = direction;
            shadow.MinimumDistance = RayEpsilon;
            shadow.MaximumDistance = MaximumRayDistance;
            HitData blocker{};
            blocker.Distance = MaximumRayDistance;
            IncrementCounter(shadowRays);
            if (IntersectScene(context.Geometry, shadow, true, blocker, primitiveTests))
            {
                visible -= clamp(context.ShadowStrength, 0.0f, 1.0f);
            }
        }
        float3 emitted = DirectEnvironmentRadiance(context, direction);
#if defined(ARVO_PARTICIPATING_MEDIA)
        emitted *= MediumTransmission(context.Medium, position, direction, 0, MaximumRayDistance);
#endif
        float3 response = diffuse * (lambertian ? cosine / Pi : cosine);
        if (!lambertian)
        {
            const float3 halfSum = direction + view;
            const float squared = dot(halfSum, halfSum);
            if (squared > 0)
            {
                response += specular * pow(max(0.0f, dot(normal, halfSum * rsqrt(squared))), max(1.0f, shininess));
            }
        }
        result += response * emitted * (visible * weight / pdf);
    }
    return result;
}
