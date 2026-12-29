// Analytic rectangles are one-sided endpoints. Geometry wins a distance tie.
uint IntersectRectLights(device const PackedLight* lights, uint LightCount,
    float3 origin, float3 direction, float minimum, thread float& distance)
{
    uint nearest = ~0u;
    for (uint index = 0; index < LightCount; ++index)
    {
        const PackedLight light = lights[index];
        if (light.Type != LightTypeRectArea || light.Intensity <= 0 || light.Width <= 0 || light.Height <= 0)
        {
            continue;
        }
        const float3 normal = float3(light.Direction);
        const float cosine = -dot(normal, direction);
        if (cosine <= 0)
        {
            continue;
        }
        const float t = dot(origin - float3(light.Position), normal) / cosine;
        if (t < minimum || t >= distance)
        {
            continue;
        }
        const float3 offset = origin + direction * t - float3(light.Position);
        const float3 helper = abs(normal.y) < BasisParallelThreshold ? float3(0, 1, 0) : float3(1, 0, 0);
        const float3 tangent = normalize(cross(helper, normal));
        if (abs(dot(offset, tangent)) <= light.Width * 0.5f &&
            abs(dot(offset, cross(normal, tangent))) <= light.Height * 0.5f)
        {
            distance = t;
            nearest = index;
        }
    }
    return nearest;
}
