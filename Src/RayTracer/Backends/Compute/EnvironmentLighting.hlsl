// The direct estimator owns environment hits after diffuse/physical continuation.
float3 DirectEnvironmentRadiance(float3 direction, float wavelength = 0)
{
#if defined(ARVO_SpectralEnvironment_TRANSPORT)
    return SpectralEnvironment(direction, wavelength);
#else
    return EnvironmentMapRadiance(direction);
#endif
}
float3 LegacyEnvironmentLighting(float3 position, float3 normal, float3 view, float3 diffuse,
    float3 specular, float shininess, bool lambertian, SampleContext samples, uint bounce,
    inout uint2 shadowRays, inout uint2 primitiveTests, float wavelength = 0, float sceneTime = 0)
{
    float3 result = float3(0, 0, 0);
    if (!HasEnvironmentMap())
    {
        return result;
    }
    bool nee = true;
    bool combine = false;
#if defined(ARVO_PARTICIPATING_MEDIA)
    nee = !lambertian || (TransportFlags & NeeBit) != 0u;
    combine = lambertian && (!nee || ((TransportFlags >> MisShift) & MisMask) != NoMis);
#endif
    const uint dimension = (bounce + 1u) * BounceSeedMultiplier ^ 0x454e564cu;
    for (uint proposal = 0; proposal < 2; ++proposal)
    {
        if ((proposal == 0 && !nee) || (proposal == 1 && !combine))
        {
            continue;
        }
        float pdf = 0;
        float weight = 1;
        const float2 variates = Sample2D(samples, dimension ^ (proposal * 0xd1b54a35u));
        float3 direction = float3(0, 1, 0);
        if (proposal == 0)
        {
            direction = SampleEnvironmentMap(variates, pdf);
#if defined(ARVO_PARTICIPATING_MEDIA)
            if (lambertian)
            {
                weight = MisWeight(pdf, DiffusePdf(dot(normal, direction)));
            }
#endif
        }
#if defined(ARVO_PARTICIPATING_MEDIA)
        else
        {
            direction = SampleDiffuseDirection(normal, variates);
            pdf = DiffusePdf(dot(normal, direction));
            weight = nee ? MisWeight(pdf, EnvironmentMapPdf(direction)) : 1;
        }
#endif
        const float cosine = max(0.0f, dot(normal, direction));
        if (pdf > 0 && cosine > 0)
        {
            float visible = 1;
            if (ShadowStrength > 0)
            {
                RayData shadow;
                shadow.Origin = position + normal * RayEpsilon;
                shadow.Direction = direction;
                shadow.MinimumDistance = RayEpsilon;
                shadow.MaximumDistance = MaximumRayDistance;
                HitData blocker = (HitData)0;
                blocker.Distance = MaximumRayDistance;
                blocker.PrimitiveIndex = InvalidPrimitiveIndex;
                IncrementCounter(shadowRays);
                if (IntersectScene(shadow, true, blocker, primitiveTests, sceneTime))
                {
                    visible -= saturate(ShadowStrength);
                }
            }
            float3 emitted = DirectEnvironmentRadiance(direction, wavelength);
#if defined(ARVO_PARTICIPATING_MEDIA)
            MediumParameters medium = ParticipatingMedium;
#if defined(ARVO_SpectralEnvironment_TRANSPORT)
            medium = SpectralMedium(medium, wavelength);
#endif
            emitted *= MediumTransmission(medium, position, direction, 0, MaximumRayDistance);
#endif
            float3 response = diffuse * (lambertian ? cosine / Pi : cosine);
            if (!lambertian)
            {
                const float3 halfSum = direction + view;
                const float halfSquared = dot(halfSum, halfSum);
                if (halfSquared > 0)
                {
                    response += specular * pow(max(0.0f, dot(normal, halfSum * rsqrt(halfSquared))), max(1.0f, shininess));
                }
            }
            result += response * emitted * (visible * weight / pdf);
        }
    }
    return result;
}
