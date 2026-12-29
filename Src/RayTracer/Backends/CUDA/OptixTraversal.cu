// The existing instance walker handles motion and non-uniform scale. Each
// distinct object has its own reusable triangle and procedural sphere GAS.
struct SphereQuery
{
    const PackedSphere* Spheres;
    const FrameConstants* Scene;
    const Ray* Source;
    Hit* Closest;
    unsigned Tests;
};

extern "C" __global__ void __intersection__sphere()
{
    const unsigned long long address = optixGetPayload_0() |
        (static_cast<unsigned long long>(optixGetPayload_1()) << 32);
    SphereQuery& query = *reinterpret_cast<SphereQuery*>(address);
    const unsigned index = optixGetPrimitiveIndex();
    ++query.Tests;
    Hit candidate = *query.Closest;
    if (IntersectSphere(query.Spheres[index], *query.Scene, *query.Source, candidate))
    {
        const unsigned primitive = query.Scene->TriangleCount + index;
        if (candidate.Distance < query.Closest->Distance || primitive < query.Closest->PrimitiveIndex)
        {
            candidate.PrimitiveIndex = primitive;
            *query.Closest = candidate;
            optixReportIntersection(candidate.Distance, 0);
        }
    }
}

// Equal-distance intersections must agree with the software BVH regardless
// of the driver's traversal order. Accepted hits still prune farther nodes.
extern "C" __global__ void __anyhit__triangle()
{
    const unsigned index = optixGetPrimitiveIndex();
    const float t = optixGetRayTmax();
    const unsigned placement = optixGetInstanceId();
    if (t < __uint_as_float(optixGetPayload_1()) || placement < optixGetPayload_3()
        || (placement == optixGetPayload_3() && index < optixGetPayload_0()))
    {
        optixSetPayload_0(index);
        optixSetPayload_1(__float_as_uint(t));
        optixSetPayload_2(optixGetInstanceIndex());
        optixSetPayload_3(placement);
    }
}

__device__ bool CanTraceInstances(const Ray& ray)
{
    const Vec3 d = ray.Direction;
    const float largest = fmaxf(fabsf(d.X), fmaxf(fabsf(d.Y), fabsf(d.Z)));
    return largest >= 1.e-10f && largest <= 1.e10f && fabsf(ray.Origin.X) <= 1.e20f
        && fabsf(ray.Origin.Y) <= 1.e20f && fabsf(ray.Origin.Z) <= 1.e20f;
}

__device__ unsigned TraceTriangles(OptixTraversableHandle structure, const Ray& ray, float limit,
                                   unsigned& instance)
{
    unsigned index = InvalidPrimitiveIndex, distance = __float_as_uint(limit);
    unsigned placement = InvalidPrimitiveIndex;
    optixTrace(structure, make_float3(ray.Origin.X, ray.Origin.Y, ray.Origin.Z),
               make_float3(ray.Direction.X, ray.Direction.Y, ray.Direction.Z), ray.MinimumDistance, limit,
               0, 255, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, index, distance, instance, placement);
    return index;
}

__device__ bool IntersectOptix(
    const PackedAccelerationNode* nodes, const PackedPrimitiveRef* references,
    const PackedTriangle* triangles, const PackedSphere* spheres, const FrameConstants& scene,
    const Ray& ray, bool anyHit, Hit& hit, unsigned long long& tests, unsigned objectIndex)
{
    hit.PrimitiveIndex = InvalidPrimitiveIndex;
    const Arvo::RayTracing::CudaOptix::Geometry geometry = ArvoLaunch.Objects[objectIndex];
    const float3 origin = make_float3(ray.Origin.X, ray.Origin.Y, ray.Origin.Z);
    const float3 direction = make_float3(ray.Direction.X, ray.Direction.Y, ray.Direction.Z);
    if (geometry.Triangles)
    {
        unsigned instance = 0;
        const unsigned index = TraceTriangles(geometry.Triangles, ray, hit.Distance, instance);
        if (index != InvalidPrimitiveIndex)
        {
            ++tests;
            // Preserve the exact open interval, cutouts, normal maps and spectral
            // attributes. Rejected candidates need the next covered surface.
            if (!IntersectTriangle(triangles[index], scene, ray, hit, true))
            {
                return IntersectBvh(nodes, references, triangles, spheres, scene, ray, anyHit, hit, tests);
            }
            hit.PrimitiveIndex = index;
            if (anyHit)
            {
                return true;
            }
        }
    }
    if (geometry.Spheres)
    {
        SphereQuery query{ spheres, &scene, &ray, &hit, 0 };
        const unsigned long long address = reinterpret_cast<unsigned long long>(&query);
        unsigned low = unsigned(address), high = unsigned(address >> 32);
        optixTrace(geometry.Spheres, origin, direction, ray.MinimumDistance, hit.Distance,
                   0, 255, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 1, 1, 0, low, high);
        tests += query.Tests;
    }
    return hit.PrimitiveIndex != InvalidPrimitiveIndex;
}
