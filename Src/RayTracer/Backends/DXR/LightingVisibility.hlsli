// Light connections use normalized world-space directions. Only the hit
// flag is consumed. Alpha cutouts still run in any-hit, and instance range
// checks run before traversal. No closest-hit shading or tie search is needed.
Payload CastShadowRay(float3 origin, float3 direction, float minimum, float maximum)
{
#ifdef ARVO_INTERACTIVE_PREVIEW
    // Preview lighting also uses the blocker material for approximate transmission.
    return CastRay(origin, direction, minimum, maximum);
#else
    Payload shadow = MissPayload(maximum);
    if (PrimitiveCount == 0 || !(maximum > minimum))
    {
        return shadow;
    }
    const bool hardware = Acceleration == 0u && BvhPolicy != SpatialSplitPolicy;
    if (!hardware || (InstanceCount != 0 && NeedsInstanceValidation(origin, direction)))
    {
        EncodedRay encoded;
        encoded.Origin = asuint(origin);
        encoded.Direction = asuint(direction);
        encoded.Minimum = asuint(minimum);
        encoded.Maximum = asuint(maximum);
        bool valid;
        const Payload result = DispatchSoftwareTraversal(encoded, hardware, valid);
        if (!hardware || !valid)
        {
            return result;
        }
    }
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = minimum;
    ray.TMax = maximum;
    // An accepted any-hit leaves this flag intact. Miss clears it.
    shadow.Flags = SurfaceHitFlag;
    TraceRay(SceneAcceleration, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
             RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, 0xff, 0, 1, 0, ray, shadow);
    return shadow;
#endif
}
