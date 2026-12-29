    // Solve a*t^2 + 2*b*t + c with a non-unit direction. A local scale keeps
    // a well conditioned; roots are converted back to the original ray t.
    // The q-form avoids cancellation; both bounds of the query interval are open.
    __device__ bool IntersectSphere(const PackedSphere& sphere, const FrameConstants& scene, const Ray& ray, Hit& hit)
    {
        const Vec3 center = ToVec3(sphere.CenterRadius);
        const float radius = sphere.CenterRadius.W;
        const Vec3 offset = Subtract(ray.Origin, center);
        const float directionScale = fmaxf(fabsf(ray.Direction.X), fmaxf(fabsf(ray.Direction.Y), fabsf(ray.Direction.Z)));
        const Vec3 scaledDirection = {ray.Direction.X / directionScale, ray.Direction.Y / directionScale, ray.Direction.Z / directionScale};
        const float a = Dot(scaledDirection, scaledDirection);
        const float halfB = Dot(offset, scaledDirection);
        const float c = Dot(offset, offset) - radius * radius;
        // Evaluate the discriminant at the closest point, retaining small radii.
        const Vec3 closestOffset = Add(offset, Multiply(scaledDirection, -halfB / a));
        const float discriminant = a * (radius * radius - Dot(closestOffset, closestOffset));
        if (discriminant < 0.0f)
            return false;
        const float root = sqrtf(discriminant);
        const float q = -halfB - copysignf(root, halfB);
        float first = q == 0.0f ? -halfB / a : q / a;
        float second = q == 0.0f ? first : c / q;
        if (first > second)
        {
            const float temporary = first;
            first = second;
            second = temporary;
        }
        const float distances[2] = {first / directionScale, second / directionScale};
        for (unsigned rootIndex = 0; rootIndex < 2; ++rootIndex)
        {
            const float distance = distances[rootIndex];
            if (!isfinite(distance) || distance <= ray.MinimumDistance || distance >= ray.MaximumDistance || distance > hit.Distance)
            {
                continue;
            }
            const Vec3 geometricNormal = Normalize(Add(closestOffset,
                Multiply(scaledDirection, (rootIndex == 0 ? -root : root) / a)));
            const float2 uv = make_float2(0.5f + atan2f(geometricNormal.Z, geometricNormal.X) / (2 * Pi),
                                          1 - acosf(fminf(1, fmaxf(-1, geometricNormal.Y))) / Pi);
            if (!SurfaceCovered(scene, sphere.MaterialIndex, uv, ray, distance))
            {
                continue;
            }
            const Vec3 tangent = {-geometricNormal.Z, 0, geometricNormal.X};
            Vec3 normal = SurfaceMappedNormal(scene, sphere.MaterialIndex, uv, geometricNormal, tangent,
                                               Cross(tangent, geometricNormal));
            if (Dot(normal, ray.Direction) > 0)
            {
                normal = Multiply(normal, -1);
            }
            hit.Distance = distance;
            hit.Normal = normal;
            hit.GeometricNormal = geometricNormal;
            hit.FrontFace = Dot(geometricNormal, scaledDirection) < 0;
            hit.Color = {1, 1, 1};
            hit.MaterialIndex = sphere.MaterialIndex;
            hit.TexCoordX = uv.x;
            hit.TexCoordY = uv.y;
            hit.HasTexCoord = 1u;
#if defined(ARVO_SPECTRAL_TRANSPORT)
            hit.VertexSpectrumBase = InvalidPrimitiveIndex;
            hit.Barycentric = make_float2(0, 0);
#endif
            return true;
        }
        return false;
    }
