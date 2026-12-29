// Analytic rectangles are one-sided endpoints. Geometry wins a distance tie.
__device__ unsigned IntersectRectLights(const PackedLight* lights, unsigned LightCount,
    Vec3 origin, Vec3 direction, float minimum, float& distance)
{
    unsigned nearest = ~0u;
    for (unsigned index = 0; index < LightCount; ++index)
    {
        const PackedLight light = lights[index];
        if (light.Type != RectAreaLightType || light.Intensity <= 0 || light.Width <= 0 || light.Height <= 0)
        {
            continue;
        }
        const Vec3 normal = light.Direction;
        const float cosine = -Dot(normal, direction);
        if (cosine <= 0)
        {
            continue;
        }
        const float t = Dot(Subtract(origin, light.Position), normal) / cosine;
        if (t < minimum || t >= distance)
        {
            continue;
        }
        const Vec3 offset = Subtract(Add(origin, Multiply(direction, t)), light.Position);
        const Vec3 helper = fabsf(normal.Y) < BasisParallelThreshold ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        const Vec3 tangent = Normalize(Cross(helper, normal));
        if (fabsf(Dot(offset, tangent)) <= light.Width * 0.5f &&
            fabsf(Dot(offset, Cross(normal, tangent))) <= light.Height * 0.5f)
        {
            distance = t;
            nearest = index;
        }
    }
    return nearest;
}
