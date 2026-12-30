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

extern "C" __global__ void __miss__ray()
{
    optixSetPayload_0(InvalidPrimitiveIndex);
}

// Equal-distance intersections must agree with the software BVH regardless
// of the driver's traversal order. Accepted hits still prune farther nodes.
extern "C" __global__ void __anyhit__triangle()
{
    const unsigned index = optixGetPrimitiveIndex();
    const float t = optixGetRayTmax();
    const unsigned placement = optixGetInstanceId();
    const float currentT = __uint_as_float(optixGetPayload_1());
    if (t < currentT || (t == currentT && (placement < optixGetPayload_3()
        || (placement == optixGetPayload_3() && index < optixGetPayload_0()))))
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

__device__ bool CanFastOpaqueShadow(const Ray& ray, float limit)
{
    return CanTraceInstances(ray) && ray.MinimumDistance >= 1.e-20f
        && isfinite(limit) && limit <= 1.e30f
        && isfinite(ray.MaximumDistance) && ray.MaximumDistance <= 1.e30f;
}

__device__ unsigned TraceTriangles(OptixTraversableHandle structure, const Ray& ray, float limit,
                                   unsigned& instance, bool anyHit = false, bool opaqueOnly = false)
{
    if (anyHit && opaqueOnly && CanFastOpaqueShadow(ray, limit))
    {
        const float tmin = nextafterf(ray.MinimumDistance, CUDART_INF_F);
        const float tmax = fminf(limit, nextafterf(ray.MaximumDistance, -CUDART_INF_F));
        if (!(tmin <= tmax))
        {
            return InvalidPrimitiveIndex;
        }
        unsigned index = 0u;
        unsigned distance = __float_as_uint(tmax);
        unsigned placement = 0u;
        const unsigned flags = OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT
            | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT
            | OPTIX_RAY_FLAG_DISABLE_ANYHIT;
        optixTrace(structure, make_float3(ray.Origin.X, ray.Origin.Y, ray.Origin.Z),
                   make_float3(ray.Direction.X, ray.Direction.Y, ray.Direction.Z), tmin, tmax,
                   0.0f, 255u, flags, 0u, 1u, 0u, index, distance, instance, placement);
        return index;
    }
    unsigned index = InvalidPrimitiveIndex;
    unsigned distance = __float_as_uint(limit);
    unsigned placement = InvalidPrimitiveIndex;
    optixTrace(structure, make_float3(ray.Origin.X, ray.Origin.Y, ray.Origin.Z),
               make_float3(ray.Direction.X, ray.Direction.Y, ray.Direction.Z), ray.MinimumDistance, limit,
               0.0f, 255u, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0u, 1u, 0u, index, distance, instance, placement);
    return index;
}

__device__ bool IntersectOptix(
    const PackedAccelerationNode* nodes, const PackedPrimitiveRef* references,
    const PackedTriangle* triangles, const PackedSphere* spheres, const FrameConstants& scene,
    const Ray& ray, bool anyHit, Hit& hit, unsigned long long& tests, unsigned objectIndex)
{
    hit.PrimitiveIndex = InvalidPrimitiveIndex;
    const Arvo::RayTracing::CudaOptix::Geometry geometry = ArvoLaunch.Objects[objectIndex];
    const unsigned char* opaqueFlags =
        reinterpret_cast<const unsigned char*>(ArvoLaunch.Pointers[22]);
    const bool opaqueTriangles = opaqueFlags != nullptr && opaqueFlags[objectIndex] != 0u;
    const float3 origin = make_float3(ray.Origin.X, ray.Origin.Y, ray.Origin.Z);
    const float3 direction = make_float3(ray.Direction.X, ray.Direction.Y, ray.Direction.Z);
    if (geometry.Triangles)
    {
        unsigned instance = 0;
        const bool fastShadow = anyHit && opaqueTriangles && CanFastOpaqueShadow(ray, hit.Distance);
        const unsigned index = TraceTriangles(
            geometry.Triangles, ray, hit.Distance, instance, anyHit, opaqueTriangles);
        if (index != InvalidPrimitiveIndex)
        {
            ++tests;
            if (fastShadow)
            {
                hit.Distance = nextafterf(ray.MinimumDistance, CUDART_INF_F);
                hit.PrimitiveIndex = 0u;
                return true;
            }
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
