// Native Moller-Trumbore on (min,max). Normalize the direction's scale locally,
// then recover its original t; affine instance rays must not be renormalized.
bool IntersectTriangle(
    PackedTriangle primitive,
    SurfaceTextureView scene,
    RayData ray,
    thread HitData& hit)
{
    const float3 position0 = primitive.Position0.xyz;
    const float3 edge1 = primitive.Edge1.xyz;
    const float3 edge2 = primitive.Edge2.xyz;
    const float directionScale = max(abs(ray.Direction.x), max(abs(ray.Direction.y), abs(ray.Direction.z)));
    const float3 scaledDirection = ray.Direction / directionScale;
    const float3 determinantVector = cross(scaledDirection, edge2);
    const float determinant = dot(edge1, determinantVector);
    if (!isfinite(determinant) || fabs(determinant) < MinimumTriangleDeterminant * length(scaledDirection))
    {
        return false;
    }
    const float inverseDeterminant = 1.0f / determinant;
    const float3 originOffset = ray.Origin - position0;
    const float barycentric1 = dot(originOffset, determinantVector) * inverseDeterminant;
    if (barycentric1 < 0.0f || barycentric1 > 1.0f)
    {
        return false;
    }
    const float3 crossValue = cross(originOffset, edge1);
    const float barycentric2 = dot(scaledDirection, crossValue) * inverseDeterminant;
    if (barycentric2 < 0.0f || barycentric1 + barycentric2 > 1.0f)
    {
        return false;
    }
    const float distance = (dot(edge2, crossValue) * inverseDeterminant) / directionScale;
    if (!isfinite(distance) || distance <= ray.MinimumDistance || distance >= ray.MaximumDistance
        || distance > hit.Distance)
    {
        return false;
    }

    const float barycentric0 = 1.0f - barycentric1 - barycentric2;
    const float3 geometricNormal = normalize(cross(edge1, edge2));
    float3 normal = geometricNormal;
    if ((primitive.Flags & 1u) != 0u)
    {
        const float3 smoothNormal = primitive.Normal0.xyz * barycentric0
            + primitive.Normal1.xyz * barycentric1
            + primitive.Normal2.xyz * barycentric2;
        if (dot(smoothNormal, smoothNormal) > MinimumDirectionLengthSquared)
        {
            normal = normalize(smoothNormal);
        }
    }
    const float2 uv = primitive.TexCoord01.xy * barycentric0 + primitive.TexCoord01.zw * barycentric1 +
                      primitive.TexCoord2.xy * barycentric2;
    if (!SurfaceCovered(scene, primitive.MaterialIndex, uv, ray.Origin, ray.Direction, distance))
    {
        return false;
    }
    const float2 duv1 = primitive.TexCoord01.zw - primitive.TexCoord01.xy;
    const float2 duv2 = primitive.TexCoord2.xy - primitive.TexCoord01.xy;
    const float determinantUV = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(determinantUV) > 1.0e-20f)
    {
        normal = SurfaceMappedNormal(scene, primitive.MaterialIndex, uv, normal,
            (edge1 * duv2.y - edge2 * duv1.y) / determinantUV,
            (edge2 * duv1.x - edge1 * duv2.x) / determinantUV);
    }
    if (dot(normal, ray.Direction) > 0.0f)
    {
        normal = -normal;
    }
    hit.Distance = distance;
    hit.Normal = normal;
    hit.GeometricNormal = geometricNormal;
    hit.FrontFace = dot(geometricNormal, ray.Direction / directionScale) < 0.0f;
    hit.Color = primitive.Color0.xyz * barycentric0
        + primitive.Color1.xyz * barycentric1
        + primitive.Color2.xyz * barycentric2;
    hit.MaterialIndex = primitive.MaterialIndex;
    hit.TexCoord = uv;
    hit.HasTexCoord = 1u;
#if defined(ARVO_SPECTRAL_TRANSPORT)
    hit.VertexSpectrumBase = primitive.Padding0;
    hit.Barycentric = float2(barycentric1, barycentric2);
#endif
    return true;
}
