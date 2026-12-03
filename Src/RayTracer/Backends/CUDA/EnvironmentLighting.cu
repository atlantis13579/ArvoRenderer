// Native environment direct estimates share the immutable texture/CDF atlas.
__device__ Vec3 EnvironmentVector(float3 value)
{
    return {value.x, value.y, value.z};
}
__device__ float3 EnvironmentDirection(Vec3 value)
{
    return make_float3(value.X, value.Y, value.Z);
}
template<class Context>
__device__ Vec3 DirectEnvironmentRadiance(const Context& context, Vec3 direction)
{
#if defined(ARVO_SPECTRAL_TRANSPORT)
    return PathEnvironment(*context.Frame, direction, context.Spectral);
#else
    return EnvironmentVector(ArvoCudaEnvironment::Radiance(ArvoCudaEnvironment::Read(*context.Frame), EnvironmentDirection(direction)));
#endif
}
template<class Context>
__device__ Vec3 LegacyEnvironmentLighting(const Context& context, Vec3 position, Vec3 normal, Vec3 view,
    Vec3 diffuse, Vec3 specular, float shininess, bool lambertian, const SampleContext& samples,
    unsigned bounce, unsigned long long& shadowRays, unsigned long long& primitiveTests)
{
    Vec3 result{};
    const ArvoCudaEnvironment::View environment = ArvoCudaEnvironment::Read(*context.Frame);
    if (!ArvoCudaEnvironment::Has(environment))
    {
        return result;
    }
    bool nee = true, combine = false;
#if defined(ARVO_PARTICIPATING_MEDIA)
    const unsigned flags = context.Frame->TransportFlags;
    nee = !lambertian || (flags & NeeBit) != 0;
    combine = lambertian && (!nee || ((flags >> MisShift) & MisMask) != NoMis);
#endif
    const unsigned dimension = (bounce + 1u) * BounceSeedMultiplier ^ 0x454e564cu;
    for (unsigned proposal = 0; proposal < 2; ++proposal)
    {
        if ((proposal == 0 && !nee) || (proposal == 1 && !combine))
        {
            continue;
        }
        float pdf = 0, weight = 1;
        const float2 variates = Sample2D(samples, dimension ^ (proposal * 0xd1b54a35u));
        Vec3 direction{};
        if (proposal == 0)
        {
            direction = EnvironmentVector(ArvoCudaEnvironment::Sample(environment, variates, pdf));
#if defined(ARVO_PARTICIPATING_MEDIA)
            if (lambertian)
            {
                weight = MisWeight(pdf, DiffusePdf(Dot(normal, direction), flags), flags);
            }
#endif
        }
#if defined(ARVO_PARTICIPATING_MEDIA)
        else
        {
            direction = SampleDiffuseDirection(normal, variates, flags);
            pdf = DiffusePdf(Dot(normal, direction), flags);
            weight = nee ? MisWeight(pdf, ArvoCudaEnvironment::Pdf(environment, EnvironmentDirection(direction)), flags) : 1;
        }
#endif
        const float cosine = fmaxf(0, Dot(normal, direction));
        if (!(pdf > 0 && cosine > 0))
        {
            continue;
        }
        float visible = 1;
        if (context.Frame->ShadowStrength > 0)
        {
            const Ray shadow{Add(position, Multiply(normal, RayEpsilon)), direction, RayEpsilon, MaximumRayDistance};
            Hit blocker{};
            blocker.Distance = MaximumRayDistance;
            ++shadowRays;
            float sceneTime = 0;
#if defined(ARVO_PARTICIPATING_MEDIA)
            sceneTime = context.SceneTime;
#endif
            if (IntersectScene(context.Nodes, context.References, context.Triangles, context.Spheres,
                               *context.Frame, shadow, true, blocker, primitiveTests, sceneTime))
            {
                visible -= fminf(1, fmaxf(0, context.Frame->ShadowStrength));
            }
        }
        Vec3 emitted = DirectEnvironmentRadiance(context, direction);
#if defined(ARVO_PARTICIPATING_MEDIA)
        const Vec3 beam = EnvironmentVector(MediumTransmission(context.Medium, EnvironmentDirection(position),
            EnvironmentDirection(direction), 0, MaximumRayDistance));
        emitted = Multiply(emitted, beam);
#endif
        Vec3 response = Multiply(diffuse, lambertian ? cosine / Pi : cosine);
        if (!lambertian)
        {
            const Vec3 halfSum = Add(direction, view);
            const float squared = Dot(halfSum, halfSum);
            if (squared > 0)
            {
                response = Add(response, Multiply(specular,
                    powf(fmaxf(0, Dot(normal, Multiply(halfSum, rsqrtf(squared)))), fmaxf(1, shininess))));
            }
        }
        result = Add(result, Multiply(Multiply(response, emitted), visible * weight / pdf));
    }
    return result;
}
