#if defined(ARVO_OPTIX)
    // OptiX launch indices are independent of CUDA thread-block boundaries.
    GroupStatistics& totals = groupStatistics[localIndex / ThreadsPerBlock];
    atomicAdd(&totals.PrimaryRays, primaryRays);
    atomicAdd(&totals.ShadowRays, shadowRays);
    atomicAdd(&totals.ReflectionRays, reflectionRays);
    atomicAdd(&totals.PrimitiveTests, primitiveTests);
#else
    __shared__ unsigned long long primaryShared[ThreadsPerBlock];
    __shared__ unsigned long long shadowShared[ThreadsPerBlock];
    __shared__ unsigned long long reflectionShared[ThreadsPerBlock];
    __shared__ unsigned long long primitiveShared[ThreadsPerBlock];
    primaryShared[threadIdx.x] = primaryRays;
    shadowShared[threadIdx.x] = shadowRays;
    reflectionShared[threadIdx.x] = reflectionRays;
    primitiveShared[threadIdx.x] = primitiveTests;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride != 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            primaryShared[threadIdx.x] += primaryShared[threadIdx.x + stride];
            shadowShared[threadIdx.x] += shadowShared[threadIdx.x + stride];
            reflectionShared[threadIdx.x] += reflectionShared[threadIdx.x + stride];
            primitiveShared[threadIdx.x] += primitiveShared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        GroupStatistics statistics;
        statistics.PrimaryRays = primaryShared[0];
        statistics.ShadowRays = shadowShared[0];
        statistics.ReflectionRays = reflectionShared[0];
        statistics.PrimitiveTests = primitiveShared[0];
        groupStatistics[blockIdx.x] = statistics;
    }
#endif
