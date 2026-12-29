#pragma once

#if defined(ARVO_OPTIX)
#include <optix.h>
#include <type_traits>
#include <utility>
#include "OptixLaunch.h"

extern "C"
{
    __constant__ Arvo::RayTracing::CudaOptix::Launch ArvoLaunch;
}

template<class T, size_t Index>
__device__ __forceinline__ T TransportArgument()
{
    if constexpr (std::is_pointer_v<T>)
    {
        static_assert(Index < 24);
        return reinterpret_cast<T>(ArvoLaunch.Pointers[Index]);
    }
    else if constexpr (sizeof(T) == sizeof(ArvoLaunch.Medium))
    {
        static_assert(Index == 13);
        return *reinterpret_cast<const T*>(ArvoLaunch.Medium);
    }
    else
    {
        static_assert((Index == 13 || Index == 16) && sizeof(T) == sizeof(ArvoLaunch.Exposure));
        return *reinterpret_cast<const T*>(ArvoLaunch.Exposure);
    }
}

template<class... T, size_t... Index>
__device__ __forceinline__ void TransportInvoke(void (*kernel)(T...), std::index_sequence<Index...>)
{
    kernel(TransportArgument<T, Index>()...);
}

template<class... T>
__device__ __forceinline__ void TransportInvoke(void (*kernel)(T...))
{
    TransportInvoke(kernel, std::index_sequence_for<T...>{});
}

#define ARVO_KERNEL __device__ __forceinline__
#define ARVO_RAYGEN(name) \
    extern "C" __global__ void __raygen__##name() { TransportInvoke(name); }
__device__ __forceinline__ unsigned TransportLane()
{
    return optixGetLaunchIndex().x;
}
#else
#define ARVO_KERNEL extern "C" __global__
#define ARVO_RAYGEN(name)
__device__ __forceinline__ unsigned TransportLane()
{
    return blockIdx.x * blockDim.x + threadIdx.x;
}
#endif
