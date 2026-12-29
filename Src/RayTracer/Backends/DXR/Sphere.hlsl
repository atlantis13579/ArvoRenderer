#include "SurfaceTextureDeclarations.hlsli"
float2 SphereCoordinates(float3 normal)
{
    const float spherePi = 3.14159265358979323846f;
    return float2(0.5f + atan2(normal.z, normal.x) / (2 * spherePi),
                  1 - acos(clamp(normal.y, -1, 1)) / spherePi);
}
// Analytic sphere intersection inside hardware-tested procedural AABBs.
// DXR Functional Spec, "Intersection shaders" and "ReportHit":
// https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#intersection-shaders
// Condition D by its largest component before squaring, then restore the
// original ray parameter. The hardware ray itself is never normalized.
struct SphereAttributes
{
    float3 Normal;
};

bool IntersectSphere(uint sphereIndex, float3 origin, float3 originalDirection, float minimumDistance,
                     float maximumDistance, out float distance, out float3 normal)
{
    distance = maximumDistance;
    normal = 0.0;
    SphereData sphere = Spheres[sphereIndex];
    float directionScale =
        max(abs(originalDirection.x), max(abs(originalDirection.y), abs(originalDirection.z)));
    float3 direction = originalDirection / directionScale;
    float3 offset = origin - sphere.Center;
    float a = dot(direction, direction);
    float halfB = dot(offset, direction);
    float c = dot(offset, offset) - sphere.Radius * sphere.Radius;
    // Evaluate the discriminant at the closest point, retaining small radii.
    precise const float3 closestOffset = offset - direction * (halfB / a);
    precise const float discriminant = a * (sphere.Radius * sphere.Radius - dot(closestOffset, closestOffset));
    if (discriminant < 0.0)
        return false;
    float rootDiscriminant = sqrt(discriminant);
    // The q form avoids subtracting nearly equal values for the nearer root.
    float q = -halfB - (halfB >= 0.0 ? rootDiscriminant : -rootDiscriminant);
    float first = q == 0.0 ? -halfB / a : q / a;
    float second = q == 0.0 ? first : c / q;
    float nearDistance = min(first, second) / directionScale;
    float farDistance = max(first, second) / directionScale;
    // Procedural DXR permits closed endpoints; use the shared open interval
    // instead, matching fixed-function triangles and all renderer backends.
    const float roots[2] = {nearDistance, farDistance};
    for (uint rootIndex = 0; rootIndex < 2; ++rootIndex)
    {
        distance = roots[rootIndex];
        if (!isfinite(distance) || distance <= minimumDistance || distance >= maximumDistance)
        {
            continue;
        }
        normal = normalize(closestOffset + direction * ((rootIndex == 0 ? -rootDiscriminant : rootDiscriminant) / a));
        if (SurfaceCovered(sphere.MaterialIndex, SphereCoordinates(normal), origin, originalDirection, distance))
        {
            return true;
        }
    }
    return false;
}

[shader("intersection")]
void SphereIntersection()
{
    float distance;
    SphereAttributes attributes;
    uint sphere = PrimitiveIndex();
    double3 origin = double3(ObjectRayOrigin()), direction = double3(ObjectRayDirection());
    if (InstanceCount != 0)
    {
        const InstanceRecord instance = InstanceRecords[InstanceID()];
        sphere += instance.Geometry.SphereOffset;
        if (instance.Motion.Enabled != 0)
        {
            const MotionPose pose = InterpolateMotion(instance.Motion.Transform, InstanceSceneTime());
            InverseInstanceMotion(pose, origin, direction);
        }
    }
    if (IntersectSphere(sphere, float3(origin), float3(direction), RayTMin(), RayTCurrent(), distance,
                        attributes.Normal))
        ReportHit(distance, 0u, attributes);
}

Payload SphereSurface(uint sphereIndex, float distance, float3 outwardNormal, float3 direction)
{
    Payload payload;
    const float3 geometricNormal = normalize(outwardNormal);
    const float2 uv = SphereCoordinates(geometricNormal);
    const float3 tangent = float3(-geometricNormal.z, 0, geometricNormal.x);
    float3 normal = SurfaceMappedNormal(Spheres[sphereIndex].MaterialIndex, uv, geometricNormal, tangent,
                                        cross(tangent, geometricNormal));
    if (dot(normal, direction) > 0.0)
        normal = -normal;
    payload.DistanceBits = asuint(distance);
    payload.Normal = normal;
    payload.GeometricNormal = normalize(outwardNormal);
    const float directionScale = max(abs(direction.x), max(abs(direction.y), abs(direction.z)));
    const bool frontFace = dot(payload.GeometricNormal, direction / directionScale) < 0.0;
    payload.Reserved = 0u;
#if defined(ARVO_SPECTRAL_TRANSPORT)
    payload.VertexSpectrumBase = InvalidPrimitiveIndex;
    payload.Barycentric = 0.0f.xx;
#endif
    payload.Color = 1.0;
    payload.PrimitiveIndex = TriangleCount + sphereIndex;
    payload.MaterialIndex = Spheres[sphereIndex].MaterialIndex;
    payload.TexCoord = uv;
    payload.Flags = SurfaceHitFlag | SurfaceTexCoordFlag
        | (frontFace ? SurfaceFrontFaceFlag : 0u);
    return payload;
}

[shader("closesthit")] void SphereClosestHit(inout Payload payload, in SphereAttributes attributes)
{
    if (RayTCurrent() >= asfloat(payload.DistanceBits))
        return;
    uint sphere = PrimitiveIndex();
    if (InstanceCount == 0)
        payload = SphereSurface(sphere, RayTCurrent(), attributes.Normal, WorldRayDirection());
    else
    {
        InstanceRecord instance = InstanceRecords[InstanceID()];
        payload = SphereSurface(instance.Geometry.SphereOffset + sphere, RayTCurrent(), attributes.Normal,
                                InstanceRestDirection(instance, ObjectRayDirection()));
        payload = InstanceSurface(payload, instance, instance.Geometry.TriangleCount + sphere,
                                  asuint(WorldRayDirection()));
    }
}

    [shader("anyhit")] void SphereTieHit(inout Payload payload, in SphereAttributes attributes)
{
    if ((payload.Flags & TieSearchFlag) == 0u)
    {
        return;
    }
    InstanceRecord instance = InstanceRecords[InstanceID()];
    uint local = instance.Geometry.TriangleCount + PrimitiveIndex();
    uint identifier = instance.Geometry.FirstPrimitive + local;
    if (RayTCurrent() < asfloat(payload.DistanceBits) ||
        (RayTCurrent() == asfloat(payload.DistanceBits) && identifier < payload.PrimitiveIndex))
    {
        payload = SphereSurface(instance.Geometry.SphereOffset + PrimitiveIndex(), RayTCurrent(),
                                attributes.Normal, InstanceRestDirection(instance, ObjectRayDirection()));
        payload = InstanceSurface(payload, instance, local, asuint(WorldRayDirection()));
        payload.Flags |= TieSearchFlag;
    }
    IgnoreHit();
}
