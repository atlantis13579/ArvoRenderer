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
    const unsigned id=optixGetPrimitiveIndex();
    const float distance=optixGetRayTmax();
    if(distance<__uint_as_float(optixGetPayload_1()) || id<optixGetPayload_0())
    {
        optixSetPayload_0(id);
        optixSetPayload_1(__float_as_uint(distance));
    }
}

__device__ uint32_t Arvo::Lightmap::Transport::ClosestTriangle(V o,V d,float near,float far)
{
    unsigned id=Missing,distance=__float_as_uint(far);
    optixTrace(ArvoLaunch.Geometry,make_float3(o.X,o.Y,o.Z),make_float3(d.X,d.Y,d.Z),
               near,far,0,255,OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,0,1,0,id,distance);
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
