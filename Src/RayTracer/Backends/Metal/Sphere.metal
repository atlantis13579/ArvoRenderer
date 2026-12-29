// General sphere quadratic for non-unit instance rays. Scaling the direction
// bounds a=d.d; the q formulation avoids subtracting nearly equal roots.
// Both bounds are open, matching native triangle traversal on every backend.
bool IntersectSphere(
    PackedSphere sphere,
    SurfaceTextureView scene,
    RayData ray,
    thread HitData& hit)
{
    const float3 offset = ray.Origin - sphere.CenterRadius.xyz;
    const float directionScale = max(abs(ray.Direction.x), max(abs(ray.Direction.y), abs(ray.Direction.z)));
    const float3 scaledDirection = ray.Direction / directionScale;
    const float a = dot(scaledDirection, scaledDirection);
    const float halfB = dot(offset, scaledDirection);
    const float c = dot(offset, offset)
        - sphere.CenterRadius.w * sphere.CenterRadius.w;
    // Evaluate the discriminant at the closest point, retaining small radii.
    const float3 closestOffset = fma(scaledDirection, float3(-halfB / a), offset);
    const float discriminant = a * (sphere.CenterRadius.w * sphere.CenterRadius.w - dot(closestOffset, closestOffset));
    if (discriminant < 0.0f)
    {
        return false;
    }
    const float root = sqrt(discriminant);
    const float q = -halfB - copysign(root, halfB);
    float first = q == 0.0f ? -halfB / a : q / a;
    float second = q == 0.0f ? first : c / q;
    if (first > second)
    {
        const float temporary = first;
        first = second;
        second = temporary;
    }
    const float distances[2] = {first / directionScale, second / directionScale};
    for (uint rootIndex = 0; rootIndex < 2; ++rootIndex)
    {
        const float distance = distances[rootIndex];
        if (!isfinite(distance) || distance <= ray.MinimumDistance || distance >= ray.MaximumDistance || distance > hit.Distance)
        {
            continue;
        }
        const float3 geometricNormal = normalize(closestOffset + scaledDirection * ((rootIndex == 0 ? -root : root) / a));
        const float2 uv = float2(0.5f + atan2(geometricNormal.z, geometricNormal.x) / (2 * Pi),
                                 1 - acos(clamp(geometricNormal.y, -1.0f, 1.0f)) / Pi);
        if (!SurfaceCovered(scene, sphere.MaterialIndex, uv, ray.Origin, ray.Direction, distance))
        {
            continue;
        }
        const float3 tangent = float3(-geometricNormal.z, 0, geometricNormal.x);
        float3 normal = SurfaceMappedNormal(scene, sphere.MaterialIndex, uv, geometricNormal, tangent,
                                             cross(tangent, geometricNormal));
        if (dot(normal, ray.Direction) > 0)
        {
            normal = -normal;
        }
        hit.Distance = distance;
        hit.Normal = normal;
        hit.GeometricNormal = geometricNormal;
        hit.FrontFace = dot(geometricNormal, scaledDirection) < 0;
        hit.Color = float3(1);
        hit.MaterialIndex = sphere.MaterialIndex;
        hit.TexCoord = uv;
        hit.HasTexCoord = 1u;
#if defined(ARVO_SPECTRAL_TRANSPORT)
        hit.VertexSpectrumBase = InvalidPrimitiveIndex;
        hit.Barycentric = float2(0);
#endif
        return true;
    }
    return false;
}
