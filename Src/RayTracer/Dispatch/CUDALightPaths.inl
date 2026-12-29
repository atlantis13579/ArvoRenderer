// Native CUDA dispatch. Included after CudaRayTracingRHI::Impl in CudaRayTracingRHI.cpp.

bool CudaRayTracingRHI::Impl::RenderBidirectional(const Scene& scene, FrameConstants constants, const RenderSettings& settings,
                         const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    if (settings.Adaptive.Enabled || settings.Transport.RussianRoulette ||
        !settings.Transport.NextEventEstimation || !settings.ShadowsEnabled ||
        settings.ShadowStrength != 1)
    {
        result.Error = "CUDA BDPT requires fixed samples/depth, NEE and full physical visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene emitters = CudaEmissionHost::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& emitter : emitters.Sources)
        if (!(emitter.Flags & EmitterCastsShadows))
        {
            result.Error = "CUDA BDPT requires shadow casting on every emitter.";
            return false;
        }
    // Compile/load this independent program only when BDPT is selected.
    // A module failure does not invalidate the other CUDA integrators.
    if (!EnsureKernels(BidirectionalModule, Detail::CudaBidirectionalPtx,
                       {{BidirectionalPairs, "BidirectionalPairsKernel", ARVO_OPTIX_PTX(Bidirectional)},
                        {BidirectionalCommit, "BidirectionalCommitKernel"}}, result.Error))
    {
        return false;
    }
    struct Buffers
    {
        const Impl& Owner;
        DeviceBuffer Emitters, Controls, Scratch, Pass, Statistics, Error;
        ~Buffers()
        {
            // Also retire partially queued work on a launch/readback failure.
            Owner.Api.StreamSynchronize(Owner.Stream);
            Owner.FreeBuffer(Emitters);
            Owner.FreeBuffer(Controls);
            Owner.FreeBuffer(Scratch);
            Owner.FreeBuffer(Pass);
            Owner.FreeBuffer(Statistics);
            Owner.FreeBuffer(Error);
        }
    } buffers{*this};
    const uint32_t fullPixels = constants.FullWidth * constants.FullHeight;
    const uint32_t pixels = constants.Width * constants.Height;
    const uint32_t capacity = std::min(CudaBdpt::BatchCapacity, fullPixels);
    if (!UploadBuffer(buffers.Emitters, emitters.Sources.data(),
                      emitters.Sources.size() * sizeof(PackedEmitter), cancellation, result.Error) ||
        !AllocateBuffer(buffers.Controls, sizeof(CudaBdpt::Controls), result.Error) ||
        !AllocateBuffer(buffers.Scratch, size_t(capacity) * sizeof(CudaBdpt::Pair), result.Error) ||
        !AllocateBuffer(buffers.Pass, size_t(pixels) * CudaBdpt::PassPixelBytes, result.Error) ||
        !AllocateBuffer(buffers.Statistics, size_t(capacity) * sizeof(GroupStatistics),
                        result.Error) ||
        !AllocateBuffer(buffers.Error, sizeof(uint32_t), result.Error))
        return false;
    CudaBdpt::Controls controls{{emitters.Center.X, emitters.Center.Y, emitters.Center.Z},
                                emitters.Radius,
                                uint32_t(emitters.Sources.size()),
                                0,
                                0,
                                0};
    std::vector<GroupStatistics> statistics(capacity);
    std::vector<uint32_t> targets(pixels, constants.TotalSamples);
    struct HostTransferLifetime
    {
        const Impl& Owner;
        ~HostTransferLifetime() { Owner.Api.StreamSynchronize(Owner.Stream); }
    } retireTransfers{*this};
    if (!Check(Api.MemcpyHtoDAsync(SampleTargets.Pointer, targets.data(),
                                   size_t(pixels) * sizeof(uint32_t), Stream),
               "cuMemcpyHtoDAsync(BDPT targets)", result.Error))
        return false;
    void* pairArguments[] = {&Nodes.Pointer,
                             &PrimitiveRefs.Pointer,
                             &Triangles.Pointer,
                             &Spheres.Pointer,
                             &Materials.Pointer,
                             &TextureDescriptors.Pointer,
                             &TextureTexels.Pointer,
                             &buffers.Emitters.Pointer,
                             &Constants.Pointer,
                             &buffers.Controls.Pointer,
                             &buffers.Scratch.Pointer,
                             &buffers.Pass.Pointer,
                             &buffers.Statistics.Pointer,
                             &buffers.Error.Pointer};
    void* commitArguments[] = {&Constants.Pointer, &buffers.Pass.Pointer, &Accumulation.Pointer,
                               &SampleCounts.Pointer, &buffers.Error.Pointer};
    for (uint32_t sample = 0; sample < constants.TotalSamples; ++sample)
    {
        if (cancellation())
            return false;
        constants.SampleBegin = sample;
        if (!UploadConstants(constants, result.Error) ||
            !Check(Api.MemsetD8Async(buffers.Pass.Pointer, 0, buffers.Pass.Size, Stream),
                   "cuMemsetD8Async(BDPT pass)", result.Error) ||
            !Check(Api.MemsetD8Async(buffers.Error.Pointer, 0, buffers.Error.Size, Stream),
                   "cuMemsetD8Async(BDPT error)", result.Error))
            return false;
        for (uint32_t begin = 0; begin < fullPixels; begin += capacity)
        {
            if (cancellation())
                return false;
            controls.PathBegin = begin;
            controls.PathCount = std::min(capacity, fullPixels - begin);
            const uint32_t groups =
                (controls.PathCount + CudaBdpt::ThreadsPerBlock - 1) / CudaBdpt::ThreadsPerBlock;
            uint32_t flags = 0;
            if (!Check(Api.MemcpyHtoDAsync(buffers.Controls.Pointer, &controls, sizeof(controls),
                                           Stream),
                       "cuMemcpyHtoDAsync(BDPT controls)", result.Error) ||
                !LaunchTransport(BidirectionalPairs, groups, CudaBdpt::ThreadsPerBlock, pairArguments,
                       "cuLaunchKernel(BDPT pairs)", result.Error) ||
                !Check(Api.MemcpyDtoHAsync(statistics.data(), buffers.Statistics.Pointer,
                                           size_t(controls.PathCount) * sizeof(GroupStatistics),
                                           Stream),
                       "cuMemcpyDtoHAsync(BDPT statistics)", result.Error) ||
                !Check(Api.MemcpyDtoHAsync(&flags, buffers.Error.Pointer, sizeof(flags), Stream),
                       "cuMemcpyDtoHAsync(BDPT error)", result.Error) ||
                !Check(Api.StreamSynchronize(Stream), "cuStreamSynchronize(BDPT pairs)",
                       result.Error) ||
                !CheckInstanceError(result.Error))
                return false;
            if (flags)
            {
                result.Error = "CUDA BDPT encountered nonfinite path arithmetic.";
                return false;
            }
            for (uint32_t i = 0; i < controls.PathCount; ++i)
            {
                result.Statistics.PrimaryRays += statistics[i].PrimaryRays;
                result.Statistics.ShadowRays += statistics[i].ShadowRays;
                result.Statistics.ReflectionRays += statistics[i].ReflectionRays;
                result.Statistics.PrimitiveTests += statistics[i].PrimitiveTests;
            }
        }
        if (cancellation())
            return false;
        uint32_t flags = 0;
        const uint32_t groups = (pixels + CudaBdpt::ThreadsPerBlock - 1) / CudaBdpt::ThreadsPerBlock;
        if (!Check(Api.LaunchKernel(BidirectionalCommit, groups, 1, 1, CudaBdpt::ThreadsPerBlock, 1,
                                    1, 0, Stream, commitArguments, nullptr),
                   "cuLaunchKernel(BDPT commit)", result.Error) ||
            !Check(Api.MemcpyDtoHAsync(&flags, buffers.Error.Pointer, sizeof(flags), Stream),
                   "cuMemcpyDtoHAsync(BDPT film error)", result.Error) ||
            !Check(Api.StreamSynchronize(Stream), "cuStreamSynchronize(BDPT commit)", result.Error))
            return false;
        if (flags)
        {
            result.Error = "CUDA BDPT sample pass overflowed the film.";
            return false;
        }
    }
    return true;
}

bool CudaRayTracingRHI::Impl::RenderMetropolis(const Scene& scene, const FrameConstants& constants,
                      const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                      RenderResult& result) const
{
    if (settings.MaxReflectionBounces > CudaMlt::MaximumReflections || settings.Adaptive.Enabled ||
        !settings.ShadowsEnabled || settings.ShadowStrength != 1)
    {
        result.Error =
            "CUDA MLT requires bounded depth, fixed mutation budgets and full physical visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene emitters = CudaEmissionHost::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& source : emitters.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "CUDA MLT requires shadow casting on every emitter.";
            return false;
        }
    TransportKernel bootstrapKernel{}, distributionKernel{}, initializeKernel{}, mutateKernel{},
        commitKernel{};
    if (!EnsureKernels(MetropolisModule, Detail::CudaMetropolisPtx,
                       {{bootstrapKernel, "MetropolisBootstrapKernel", ARVO_OPTIX_PTX(Metropolis)},
                        {distributionKernel, "MetropolisDistributionKernel"},
                        {initializeKernel, "MetropolisInitializeKernel"},
                        {mutateKernel, "MetropolisMutateKernel", ARVO_OPTIX_PTX(Metropolis)},
                        {commitKernel, "MetropolisCommitKernel"}}, result.Error))
    {
        return false;
    }
    struct Buffers
    {
        const Impl& Owner;
        DeviceBuffer Emitters, Controls, Bootstrap, Cdf, Distribution, Chains, Pass, Statistics,
            Error;
        ~Buffers()
        {
            Owner.Api.StreamSynchronize(Owner.Stream);
            for (Arvo::RayTracing::DeviceBuffer* buffer : {&Emitters, &Controls, &Bootstrap, &Cdf, &Distribution, &Chains,
                                 &Pass, &Statistics, &Error})
                Owner.FreeBuffer(*buffer);
        }
    } buffers{*this};
    const Arvo::RayTracing::MetropolisOptions& options = settings.Metropolis;
    const uint32_t pixels = constants.Width * constants.Height;
    const uint32_t fullPixels = constants.FullWidth * constants.FullHeight;
    const uint32_t chains = std::min(options.ChainCount, fullPixels);
    const uint32_t statisticsCapacity = std::max(chains, CudaMlt::BootstrapBatch);
    if (!UploadBuffer(buffers.Emitters, emitters.Sources.data(),
                      emitters.Sources.size() * sizeof(PackedEmitter), cancellation, result.Error) ||
        !AllocateBuffer(buffers.Controls, sizeof(CudaMlt::Controls), result.Error) ||
        !AllocateBuffer(buffers.Bootstrap,
                        size_t(options.BootstrapSamples) * sizeof(CudaMlt::PathValue),
                        result.Error) ||
        !AllocateBuffer(buffers.Cdf, size_t(options.BootstrapSamples) * sizeof(double),
                        result.Error) ||
        !AllocateBuffer(buffers.Distribution, sizeof(CudaMlt::Distribution), result.Error) ||
        !AllocateBuffer(buffers.Chains, size_t(chains) * sizeof(CudaMlt::Chain), result.Error) ||
        !AllocateBuffer(buffers.Pass, size_t(pixels) * sizeof(CudaMlt::PassPixel), result.Error) ||
        !AllocateBuffer(buffers.Statistics, size_t(statisticsCapacity) * sizeof(GroupStatistics),
                        result.Error) ||
        !AllocateBuffer(buffers.Error, sizeof(uint32_t), result.Error))
        return false;
    CudaMlt::Controls controls{{emitters.Center.X, emitters.Center.Y, emitters.Center.Z},
                               emitters.Radius,
                               uint32_t(emitters.Sources.size()),
                               options.Seed ^ settings.SamplingSeed,
                               options.BootstrapSamples,
                               chains,
                               0,
                               0,
                               options.LargeStepProbability,
                               options.MutationScale};
    std::vector<GroupStatistics> statistics(statisticsCapacity);
    std::vector<uint32_t> targets(pixels, constants.TotalSamples);
    uint32_t flags = 0;
    // Keep every asynchronous host operand alive even when a later API fails.
    struct TransferLifetime
    {
        const Impl& Owner;
        ~TransferLifetime() { Owner.Api.StreamSynchronize(Owner.Stream); }
    } retire{*this};
    if (!UploadConstants(constants, result.Error) ||
        !Check(Api.MemcpyHtoDAsync(SampleTargets.Pointer, targets.data(),
                                   targets.size() * sizeof(uint32_t), Stream),
               "cuMemcpyHtoDAsync(MLT targets)", result.Error) ||
        !Check(Api.MemsetD8Async(buffers.Error.Pointer, 0, buffers.Error.Size, Stream),
               "cuMemsetD8Async(MLT errors)", result.Error))
        return false;
    void* bootstrapArguments[] = {&Nodes.Pointer,
                                  &PrimitiveRefs.Pointer,
                                  &Triangles.Pointer,
                                  &Spheres.Pointer,
                                  &Materials.Pointer,
                                  &TextureDescriptors.Pointer,
                                  &TextureTexels.Pointer,
                                  &buffers.Emitters.Pointer,
                                  &Constants.Pointer,
                                  &buffers.Controls.Pointer,
                                  &buffers.Bootstrap.Pointer,
                                  &buffers.Statistics.Pointer,
                                  &buffers.Error.Pointer};
    void* distributionArguments[] = {&buffers.Controls.Pointer, &buffers.Bootstrap.Pointer,
                                     &buffers.Cdf.Pointer, &buffers.Distribution.Pointer,
                                     &buffers.Error.Pointer};
    void* initializeArguments[] = {&buffers.Controls.Pointer, &buffers.Bootstrap.Pointer,
                                   &buffers.Cdf.Pointer, &buffers.Distribution.Pointer,
                                   &buffers.Chains.Pointer};
    void* mutationArguments[] = {&Nodes.Pointer,
                                 &PrimitiveRefs.Pointer,
                                 &Triangles.Pointer,
                                 &Spheres.Pointer,
                                 &Materials.Pointer,
                                 &TextureDescriptors.Pointer,
                                 &TextureTexels.Pointer,
                                 &buffers.Emitters.Pointer,
                                 &Constants.Pointer,
                                 &buffers.Controls.Pointer,
                                 &buffers.Distribution.Pointer,
                                 &buffers.Chains.Pointer,
                                 &buffers.Pass.Pointer,
                                 &buffers.Statistics.Pointer,
                                 &buffers.Error.Pointer};
    void* commitArguments[] = {&Constants.Pointer, &buffers.Pass.Pointer, &Accumulation.Pointer,
                               &SampleCounts.Pointer, &buffers.Error.Pointer};
    struct DispatchCallable
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        struct Buffers& buffers;
        CudaMlt::Controls& controls;
        RenderResult& result;
        uint32_t& flags;
        std::vector<GroupStatistics>& statistics;

        bool operator()(TransportKernel kernel, uint32_t lanes, KernelArguments arguments,
                                  uint32_t statisticsCount) const
        {
            if (cancellation())
                return false;
            uint32_t groups = (lanes + CudaMlt::ThreadsPerBlock - 1) / CudaMlt::ThreadsPerBlock;
            if (!capturedOwner->Check(capturedOwner->Api.MemcpyHtoDAsync(buffers.Controls.Pointer, &controls, sizeof(controls), capturedOwner->Stream),
                       "cuMemcpyHtoDAsync(MLT controls)", result.Error) ||
                !capturedOwner->LaunchTransport(kernel, groups, CudaMlt::ThreadsPerBlock, arguments,
                       "cuLaunchKernel(MLT)", result.Error) ||
                !capturedOwner->DownloadBuffer(&flags, buffers.Error.Pointer, sizeof(flags), cancellation,
                                result.Error) ||
                !capturedOwner->CheckInstanceError(result.Error))
                return false;
            if (flags)
            {
                result.Error = "CUDA MLT encountered invalid or nonfinite path/film arithmetic.";
                return false;
            }
            if (statisticsCount && !capturedOwner->DownloadBuffer(statistics.data(), buffers.Statistics.Pointer,
                                                   size_t(statisticsCount) * sizeof(GroupStatistics),
                                                   cancellation, result.Error))
                return false;
            for (uint32_t index = 0; index < statisticsCount; ++index)
            {
                result.Statistics.PrimaryRays += statistics[index].PrimaryRays;
                result.Statistics.ShadowRays += statistics[index].ShadowRays;
                result.Statistics.ReflectionRays += statistics[index].ReflectionRays;
                result.Statistics.PrimitiveTests += statistics[index].PrimitiveTests;
            }
            return true;
        }
    };
    const DispatchCallable dispatch{this, cancellation, buffers, controls, result, flags, statistics};
    for (uint32_t begin = 0; begin < options.BootstrapSamples; begin += CudaMlt::BootstrapBatch)
    {
        controls.Begin = begin;
        controls.Count = std::min(CudaMlt::BootstrapBatch, options.BootstrapSamples - begin);
        if (!dispatch(bootstrapKernel, controls.Count, bootstrapArguments, controls.Count))
            return false;
    }
    if (!dispatch(distributionKernel, 1, distributionArguments, 0) ||
        !dispatch(initializeKernel, chains, initializeArguments, 0))
        return false;
    const uint32_t longestChain = (fullPixels + chains - 1) / chains;
    for (uint32_t pass = 0; pass < constants.TotalSamples; ++pass)
    {
        if (cancellation())
            return false;
        if (!Check(Api.MemsetD8Async(buffers.Pass.Pointer, 0, buffers.Pass.Size, Stream),
                   "cuMemsetD8Async(MLT pass)", result.Error))
            return false;
        for (uint32_t begin = 0; begin < longestChain; begin += CudaMlt::MutationsPerBatch)
        {
            controls.Begin = begin;
            controls.Count = std::min(CudaMlt::MutationsPerBatch, longestChain - begin);
            if (!dispatch(mutateKernel, chains, mutationArguments, chains))
                return false;
        }
        if (!dispatch(commitKernel, pixels, commitArguments, 0))
            return false;
    }
    return true;
}

bool CudaRayTracingRHI::Impl::RenderVcm(const Scene& scene, const FrameConstants& constants, const RenderSettings& settings,
               const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    namespace Vcm = CudaVcm;
    const Arvo::RayTracing::VertexConnectionMergingOptions& options = settings.Vcm;
    if (settings.MaxReflectionBounces > Vcm::MaximumReflections || settings.Adaptive.Enabled ||
        settings.Transport.RussianRoulette || !settings.ShadowsEnabled ||
        settings.ShadowStrength != 1 ||
        !ValidateVertexConnectionMergingOptions(options, result.Error))
    {
        if (result.Error.empty())
            result.Error =
                "CUDA VCM requires fixed passes/depth, at most 32 reflections, no adaptive "
                "stopping or roulette, and full visibility.";
        return false;
    }
    if (uint64_t(options.LightPathsPerPass) * sizeof(Vcm::Path) > Vcm::MaximumPathCacheBytes)
    {
        result.Error =
            "CUDA VCM light paths exceed the 512 MiB path-cache budget; reduce paths per pass.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene sources = CudaEmissionHost::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& source : sources.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "CUDA VCM requires shadow casting on every emitter.";
            return false;
        }
    TransportKernel initialize{}, traceLight{}, traceCamera{}, buildIndex{}, sortIndex{}, buildRanges{},
        cameraEstimate{}, splatEstimate{}, commit{};
    if (!EnsureKernels(VcmModule, Detail::CudaVcmPtx,
                       {{initialize, "VcmInitializeFrameKernel"},
                        {traceLight, "VcmTraceLightPathsKernel", ARVO_OPTIX_PTX(Vcm)},
                        {traceCamera, "VcmTraceCameraPathsKernel", ARVO_OPTIX_PTX(Vcm)},
                        {buildIndex, "VcmBuildIndexKernel"},
                        {sortIndex, "VcmSortIndexKernel"},
                        {buildRanges, "VcmBuildRangesKernel"},
                        {cameraEstimate, "VcmCameraEstimateKernel", ARVO_OPTIX_PTX(Vcm)},
                        {splatEstimate, "VcmSplatEstimateKernel", ARVO_OPTIX_PTX(Vcm)},
                        {commit, "VcmCommitPassKernel"}}, result.Error))
    {
        return false;
    }
    struct Buffers
    {
        const Impl& Owner;
        DeviceBuffer Emitters, Walks, Controls, Lights, Cameras, LensRoot, Index, Ranges, Splats,
            Pixels, Statistics, Error;
        ~Buffers()
        {
            Owner.Api.StreamSynchronize(Owner.Stream);
            for (Arvo::RayTracing::DeviceBuffer* buffer : {&Emitters, &Walks, &Controls, &Lights, &Cameras, &LensRoot, &Index,
                                 &Ranges, &Splats, &Pixels, &Statistics, &Error})
                Owner.FreeBuffer(*buffer);
        }
    } buffers{*this};
    Vcm::WalkControls walk{{sources.Center.X, sources.Center.Y, sources.Center.Z},
                           sources.Radius,
                           uint32_t(sources.Sources.size()),
                           0,
                           0,
                           options.Seed ^ settings.SamplingSeed,
                           0,
                           settings.MaxReflectionBounces + 3,
                           {}};
    const uint32_t vertices = options.LightPathsPerPass * (walk.VertexLimit - 2);
    uint32_t capacity = 1;
    while (capacity < vertices)
        capacity *= 2;
    const Vcm::FrameControls control{double(sources.Radius) * options.InitialRadiusScale,
                                     options.Alpha,
                                     options.LightPathsPerPass,
                                     capacity,
                                     capacity,
                                     uint32_t(settings.Transport.Mis),
                                     settings.Transport.NextEventEstimation ? 1u : 0u,
                                     {}};
    const uint32_t pixels = constants.Width * constants.Height;
    if (!UploadBuffer(buffers.Emitters, sources.Sources.data(),
                      sources.Sources.size() * sizeof(PackedEmitter), cancellation, result.Error) ||
        !UploadBuffer(buffers.Controls, &control, sizeof(control), cancellation, result.Error) ||
        !AllocateBuffer(buffers.Walks, sizeof(walk), result.Error) ||
        !AllocateBuffer(buffers.Lights, size_t(options.LightPathsPerPass) * sizeof(Vcm::Path),
                        result.Error) ||
        !AllocateBuffer(buffers.Cameras, size_t(Vcm::TransportBatch) * sizeof(Vcm::Path),
                        result.Error) ||
        !AllocateBuffer(buffers.LensRoot, sizeof(Vcm::Path), result.Error) ||
        !AllocateBuffer(buffers.Index, size_t(capacity) * sizeof(Vcm::IndexEntry), result.Error) ||
        !AllocateBuffer(buffers.Ranges, size_t(control.Buckets) * sizeof(Vcm::BucketRange),
                        result.Error) ||
        !AllocateBuffer(buffers.Splats, size_t(vertices) * sizeof(Vcm::Contribution), result.Error) ||
        !AllocateBuffer(buffers.Pixels, size_t(pixels) * sizeof(Vcm::PixelState), result.Error) ||
        !AllocateBuffer(buffers.Statistics, size_t(Vcm::TransportBatch) * sizeof(GroupStatistics),
                        result.Error) ||
        !AllocateBuffer(buffers.Error, sizeof(uint32_t), result.Error))
        return false;
    uint32_t flags = 0, span = 0, stride = 0;
    CUdeviceptr lightDestination = buffers.Lights.Pointer;
    std::vector<GroupStatistics> statistics(Vcm::TransportBatch);
    // Host transfer storage outlives asynchronous commands, even when a
    // cancellation interrupts the next readback. All pass storage is per job.
    struct TransferLifetime
    {
        const Impl& Owner;
        ~TransferLifetime() { Owner.Api.StreamSynchronize(Owner.Stream); }
    } retire{*this};
    if (!UploadConstants(constants, result.Error) ||
        !Check(Api.MemsetD8Async(buffers.Error.Pointer, 0, buffers.Error.Size, Stream),
               "cuMemsetD8Async(VCM errors)", result.Error))
        return false;
    void* initializeArgs[] = {
        &Constants.Pointer,      &buffers.Walks.Pointer,    &buffers.Controls.Pointer,
        &buffers.Pixels.Pointer, &buffers.LensRoot.Pointer, &Accumulation.Pointer,
        &SampleCounts.Pointer,   &SampleTargets.Pointer,    &buffers.Error.Pointer};
    void* lightArgs[] = {
        &Nodes.Pointer,         &PrimitiveRefs.Pointer,    &Triangles.Pointer,
        &Spheres.Pointer,       &Materials.Pointer,        &TextureDescriptors.Pointer,
        &TextureTexels.Pointer, &buffers.Emitters.Pointer, &Constants.Pointer,
        &buffers.Walks.Pointer, &lightDestination,         &buffers.Statistics.Pointer,
        &buffers.Error.Pointer};
    void* cameraWalkArgs[] = {
        &Nodes.Pointer,         &PrimitiveRefs.Pointer,    &Triangles.Pointer,
        &Spheres.Pointer,       &Materials.Pointer,        &TextureDescriptors.Pointer,
        &TextureTexels.Pointer, &buffers.Emitters.Pointer, &Constants.Pointer,
        &buffers.Walks.Pointer, &buffers.Cameras.Pointer,  &buffers.Statistics.Pointer,
        &buffers.Error.Pointer};
    void* indexArgs[] = {&buffers.Walks.Pointer, &buffers.Controls.Pointer, &buffers.Lights.Pointer,
                         &buffers.Index.Pointer, &buffers.Ranges.Pointer,   &buffers.Error.Pointer};
    void* sortArgs[] = {&buffers.Walks.Pointer, &buffers.Controls.Pointer, &buffers.Index.Pointer,
                        &span, &stride};
    void* rangeArgs[] = {&buffers.Walks.Pointer, &buffers.Controls.Pointer, &buffers.Index.Pointer,
                         &buffers.Ranges.Pointer, &buffers.Error.Pointer};
    void* cameraArgs[] = {
        &Nodes.Pointer,           &PrimitiveRefs.Pointer,      &Triangles.Pointer,
        &Spheres.Pointer,         &Materials.Pointer,          &TextureDescriptors.Pointer,
        &TextureTexels.Pointer,   &buffers.Emitters.Pointer,   &Constants.Pointer,
        &buffers.Walks.Pointer,   &buffers.Controls.Pointer,   &buffers.Lights.Pointer,
        &buffers.Cameras.Pointer, &buffers.Index.Pointer,      &buffers.Ranges.Pointer,
        &buffers.Pixels.Pointer,  &buffers.Statistics.Pointer, &buffers.Error.Pointer};
    void* splatArgs[] = {&Nodes.Pointer,
                         &PrimitiveRefs.Pointer,
                         &Triangles.Pointer,
                         &Spheres.Pointer,
                         &Materials.Pointer,
                         &TextureDescriptors.Pointer,
                         &TextureTexels.Pointer,
                         &buffers.Emitters.Pointer,
                         &Constants.Pointer,
                         &buffers.Walks.Pointer,
                         &buffers.Controls.Pointer,
                         &buffers.Lights.Pointer,
                         &buffers.LensRoot.Pointer,
                         &buffers.Index.Pointer,
                         &buffers.Splats.Pointer,
                         &buffers.Statistics.Pointer,
                         &buffers.Error.Pointer};
    void* commitArgs[] = {&Constants.Pointer,     &buffers.Walks.Pointer,  &buffers.Controls.Pointer,
                          &buffers.Index.Pointer, &buffers.Splats.Pointer, &buffers.Pixels.Pointer,
                          &Accumulation.Pointer,  &SampleCounts.Pointer,   &buffers.Error.Pointer};
    struct LaunchCallable
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        Vcm::WalkControls& walk;
        struct Buffers& buffers;
        RenderResult& result;
        uint32_t& flags;
        std::vector<GroupStatistics>& statistics;

        bool operator()(TransportKernel kernel, KernelArguments args, bool transport) const
        {
            if (cancellation())
                return false;
            const unsigned groups =
                (walk.Count + Vcm::WalkThreadsPerBlock - 1) / Vcm::WalkThreadsPerBlock;
            if (!capturedOwner->Check(capturedOwner->Api.MemcpyHtoDAsync(buffers.Walks.Pointer, &walk, sizeof(walk), capturedOwner->Stream),
                       "cuMemcpyHtoDAsync(VCM controls)", result.Error) ||
                !capturedOwner->LaunchTransport(kernel, groups, Vcm::WalkThreadsPerBlock, args,
                       "cuLaunchKernel(VCM)", result.Error) ||
                !capturedOwner->DownloadBuffer(&flags, buffers.Error.Pointer, sizeof(flags), cancellation,
                                result.Error) ||
                !capturedOwner->CheckInstanceError(result.Error))
                return false;
            if (flags)
            {
                result.Error =
                    "CUDA VCM encountered invalid configuration, indexing or nonfinite transport.";
                return false;
            }
            if (transport)
            {
                if (!capturedOwner->DownloadBuffer(statistics.data(), buffers.Statistics.Pointer,
                                    size_t(walk.Count) * sizeof(GroupStatistics), cancellation,
                                    result.Error))
                    return false;
                for (unsigned i = 0; i < walk.Count; ++i)
                {
                    result.Statistics.PrimaryRays += statistics[i].PrimaryRays;
                    result.Statistics.ReflectionRays += statistics[i].ReflectionRays;
                    result.Statistics.ShadowRays += statistics[i].ShadowRays;
                    result.Statistics.PrimitiveTests += statistics[i].PrimitiveTests;
                }
            }
            return true;
        }
    };
    const LaunchCallable launch{this, cancellation, walk, buffers, result, flags, statistics};
    struct StageCallable3
    {
        Vcm::WalkControls& walk;
        CUdeviceptr& lightDestination;
        struct Buffers& buffers;
        const LaunchCallable& launch;

        bool operator()(TransportKernel kernel, KernelArguments args, uint32_t total, bool transport) const
        {
            const uint32_t batch = transport ? Vcm::TransportBatch : Vcm::LinearBatch;
            for (uint32_t begin = 0; begin < total; begin += batch)
            {
                walk.Begin = begin;
                walk.Count = std::min(batch, total - begin);
                lightDestination = buffers.Lights.Pointer + size_t(begin) * sizeof(Vcm::Path);
                if (!launch(kernel, args, transport))
                    return false;
            }
            return true;
        }
    };
    const StageCallable3 stage{walk, lightDestination, buffers, launch};
    struct SortCallable
    {
        uint32_t& span;
        uint32_t& capacity;
        uint32_t& stride;
        const StageCallable3& stage;
        TransportKernel& sortIndex;
        void * (&sortArgs)[5];

        bool operator()() const
        {
            for (span = 2; span <= capacity; span *= 2)
                for (stride = span / 2; stride; stride /= 2)
                    if (!stage(sortIndex, sortArgs, capacity, false))
                        return false;
            return true;
        }
    };
    const SortCallable sort{span, capacity, stride, stage, sortIndex, sortArgs};
    if (!stage(initialize, initializeArgs, pixels, false))
        return false;
    for (walk.Pass = 0; walk.Pass < constants.TotalSamples; ++walk.Pass)
    {
        if (!stage(traceLight, lightArgs, options.LightPathsPerPass, true) ||
            !stage(buildIndex, indexArgs, std::max(capacity, control.Buckets), false) || !sort() ||
            !stage(buildRanges, rangeArgs, capacity, false))
            return false;
        for (uint32_t begin = 0; begin < pixels; begin += Vcm::TransportBatch)
        {
            walk.Begin = begin;
            walk.Count = std::min(Vcm::TransportBatch, pixels - begin);
            if (!launch(traceCamera, cameraWalkArgs, true) ||
                !launch(cameraEstimate, cameraArgs, true))
                return false;
        }
        if (!stage(splatEstimate, splatArgs, capacity, true) || !sort() ||
            !stage(commit, commitArgs, pixels, false))
            return false;
    }
    return true;
}
