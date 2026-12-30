#include "Lightmap/Transport.h"
using namespace Arvo::Lightmap::Transport;

#if defined(ARVO_OPTIX)
#include <optix.h>
extern "C"
{
    __constant__ BakeLaunch ArvoLaunch;
}

extern "C" __global__ void __anyhit__triangle()
{
    const unsigned id = optixGetPrimitiveIndex();
    const Scene& scene = *ArvoLaunch.Job;
    const Triangle& triangle = scene.Triangles[id];
    const unsigned shadow = optixGetPayload_2();
    if (shadow != 0u && triangle.CastShadow == 0u)
    {
        optixIgnoreIntersection();
        return;
    }
    const float2 barycentrics = optixGetTriangleBarycentrics();
    const V weights(1.0f - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);
    if (!IsTriangleAccepted(scene, triangle, weights))
    {
        optixIgnoreIntersection();
        return;
    }
    const float t = optixGetRayTmax();
    const float currentT = __uint_as_float(optixGetPayload_1());
    if (t < currentT || (t == currentT && id < optixGetPayload_0()))
    {
        optixSetPayload_0(id);
        optixSetPayload_1(__float_as_uint(t));
        if (shadow != 0u)
        {
            optixTerminateRay();
        }
        return;
    }
    optixIgnoreIntersection();
}

__device__ uint32_t Arvo::Lightmap::Transport::ClosestTriangle(V o, V d, float near, float far, bool shadow)
{
    unsigned id = Missing;
    unsigned distance = __float_as_uint(far);
    unsigned shadowFlag = shadow ? 1u : 0u;
    optixTrace(
        ArvoLaunch.Geometry,
        make_float3(o.X, o.Y, o.Z),
        make_float3(d.X, d.Y, d.Z),
        near,
        far,
        0.0f,
        255,
        OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
        0,
        1,
        0,
        id,
        distance,
        shadowFlag);
    return id;
}

extern "C" __global__ void __raygen__BakeFootprints()
{
    const unsigned index=optixGetLaunchIndex().x;
    Estimate value=ArvoLaunch.Estimates[index];
    SampleRange(*ArvoLaunch.Job,ArvoLaunch.Tasks[index],ArvoLaunch.First,ArvoLaunch.End,value);
    ArvoLaunch.Estimates[index]=value;
}
#else
extern "C" __global__ void BakeFootprints(Scene scene,const Footprint* tasks,Estimate* estimates,
    unsigned count,unsigned first,unsigned end)
{
    const unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=count)
        return;
    Estimate value=estimates[index];
    SampleRange(scene,tasks[index],first,end,value);
    estimates[index]=value;
}
#endif
