#include "SurfaceTextures.hlsl"
// Solve a*t^2+2*b*t+c=0, retaining a=dot(d,d) for non-unit instance/query rays.
// Component scaling protects very small/large directions; the q-form avoids
// cancellation between b and the square root for the farther quadratic root.
bool IntersectSphere(PackedSphere sphere, uint primitiveIndex, RayData ray, inout HitData hit)
{
    const float directionScale = max(abs(ray.Direction.x), max(abs(ray.Direction.y), abs(ray.Direction.z)));
    if (directionScale == 0.0f)
        return false;
    const float3 direction = ray.Direction / directionScale;
    const float3 offset = ray.Origin - sphere.CenterRadius.xyz;
    const float a = dot(direction, direction);
    const float halfB = dot(offset, direction);
    const float c = dot(offset, offset) - sphere.CenterRadius.w * sphere.CenterRadius.w;
    // Evaluate the discriminant at the closest point, retaining small radii.
    precise const float3 closestOffset = offset - direction * (halfB / a);
    precise const float discriminant = a * (sphere.CenterRadius.w * sphere.CenterRadius.w - dot(closestOffset, closestOffset));
    if (!isfinite(discriminant) || discriminant < 0.0f)
        return false;
    const float root = sqrt(discriminant);
    const float q = -halfB - (halfB >= 0.0f ? root : -root);
    float distance0 = q == 0.0f ? -halfB / a : q / a;
    float distance1 = q == 0.0f ? distance0 : c / q;
    if (distance0 > distance1)
    {
        const float temporary = distance0;
        distance0 = distance1;
        distance1 = temporary;
    }
    distance0 /= directionScale;
    distance1 /= directionScale;
    const float distances[2] = {distance0, distance1};
    for (uint rootIndex = 0; rootIndex < 2; ++rootIndex)
    {
        const float distance = distances[rootIndex];
        if (!isfinite(distance) || distance <= ray.MinimumDistance || distance >= ray.MaximumDistance ||
            distance > hit.Distance || (distance == hit.Distance && primitiveIndex >= hit.PrimitiveIndex))
        {
            continue;
        }
        const float3 geometricNormal = normalize(closestOffset + direction * ((rootIndex == 0 ? -root : root) / a));
        const float2 uv = float2(0.5f + atan2(geometricNormal.z, geometricNormal.x) / (2 * Pi),
                                 1 - acos(clamp(geometricNormal.y, -1, 1)) / Pi);
        if (!SurfaceCovered(sphere.MaterialIndex, uv, ray.Origin, ray.Direction, distance))
        {
            continue;
        }
        const float3 tangent = float3(-geometricNormal.z, 0, geometricNormal.x);
        float3 normal = SurfaceMappedNormal(sphere.MaterialIndex, uv, geometricNormal, tangent,
                                             cross(tangent, geometricNormal));
        if (dot(normal, ray.Direction) > 0)
        {
            normal = -normal;
        }
        hit.Distance = distance;
        hit.Normal = normal;
        hit.GeometricNormal = geometricNormal;
        hit.FrontFace = dot(geometricNormal, direction) < 0;
        hit.Color = 1.0f.xxx;
        hit.MaterialIndex = sphere.MaterialIndex;
        hit.TexCoord = uv;
        hit.HasTexCoord = 1u;
        hit.PrimitiveIndex = primitiveIndex;
#if defined(ARVO_SPECTRAL_TRANSPORT)
        hit.VertexSpectrumBase = InvalidPrimitiveIndex;
        hit.Barycentric = 0.0f.xx;
#endif
        return true;
    }
    return false;
}
