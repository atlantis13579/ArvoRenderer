// Native CUDA dispatch. Included after CudaRayTracingRHI::Impl in CudaRayTracingRHI.cpp.

bool CudaRayTracingRHI::Impl::RenderPhotons(const Scene& scene, const FrameConstants& constants,
                   const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                   RenderResult& result) const
{
    namespace Photon = CudaPhoton;
    if (settings.MaxReflectionBounces > Photon::MaximumReflections || settings.Adaptive.Enabled ||
        settings.Transport.Mis != MisHeuristic::None || !settings.ShadowsEnabled ||
        settings.ShadowStrength != 1)
    {
        result.Error = "CUDA photon mapping requires fixed budgets, bounded depth, no connection MIS "
                       "and full visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene sources = CudaEmissionHost::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& source : sources.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "CUDA photon mapping requires shadows on every emitter.";
            return false;
        }
    TransportKernel emit{}, index{}, camera{};
    if (!EnsureKernels(PhotonModule, Detail::CudaPhotonPtx,
                       {{emit, "PhotonEmitKernel", ARVO_OPTIX_PTX(Photon)},
                        {index, "PhotonIndexKernel"},
                        {camera, "PhotonCameraKernel", ARVO_OPTIX_PTX(Photon)}}, result.Error))
    {
        return false;
    }
    struct Buffers
    {
        const Impl& Owner;
        DeviceBuffer Emitters, Controls, Photons, Heads, Statistics, Error;
        ~Buffers()
        {
            Owner.Api.StreamSynchronize(Owner.Stream);
            for (Arvo::RayTracing::DeviceBuffer* buffer : {&Emitters, &Controls, &Photons, &Heads, &Statistics, &Error})
                Owner.FreeBuffer(*buffer);
        }
    } buffers{*this};
    const Arvo::RayTracing::PhotonMappingOptions& options = settings.Photons;
    uint32_t buckets = 1;
    while (buckets < options.PhotonPaths)
        buckets *= 2;
    const uint32_t slotsPerPath = settings.MaxReflectionBounces + 1;
    const uint32_t records = options.PhotonPaths * slotsPerPath;
    const uint32_t pixels = constants.Width * constants.Height;
    constexpr uint32_t StatisticsCapacity = std::max(Photon::EmissionBatch, Photon::CameraBatch);
    std::vector<PackedEmitter> layerStorage;
    const std::vector<PackedEmitter>& photonRows = sources.PhotonRows(layerStorage);
    if (!UploadBuffer(buffers.Emitters, photonRows.data(),
                      photonRows.size() * sizeof(PackedEmitter), cancellation, result.Error) ||
        !AllocateBuffer(buffers.Controls, sizeof(Photon::Controls), result.Error) ||
        !AllocateBuffer(buffers.Photons, size_t(records) * sizeof(Photon::Photon), result.Error) ||
        !AllocateBuffer(buffers.Heads, size_t(buckets) * sizeof(uint32_t), result.Error) ||
        !AllocateBuffer(buffers.Statistics, size_t(StatisticsCapacity) * sizeof(GroupStatistics),
                        result.Error) ||
        !AllocateBuffer(buffers.Error, sizeof(uint32_t), result.Error))
        return false;
    Photon::Controls control{{sources.Center.X, sources.Center.Y, sources.Center.Z},
                             sources.Radius,
                             double(sources.Radius) * options.RadiusScale,
                             uint32_t(sources.Sources.size()),
                             options.PhotonPaths,
                             slotsPerPath,
                             buckets,
                             options.Seed ^ settings.SamplingSeed,
                             (options.Caustics ? Photon::CausticEnabled : 0u) |
                                 (options.Indirect ? Photon::IndirectEnabled : 0u)};
    std::vector<GroupStatistics> statistics(StatisticsCapacity);
    std::vector<uint32_t> targets(pixels, constants.TotalSamples);
    uint32_t flags = 0;
    struct TransferLifetime
    {
        const Impl& Owner;
        ~TransferLifetime() { Owner.Api.StreamSynchronize(Owner.Stream); }
    } retire{*this};
    constexpr unsigned char EmptyBucketByte = 0xff;
    if (!UploadConstants(constants, result.Error) ||
        !Check(Api.MemcpyHtoDAsync(SampleTargets.Pointer, targets.data(),
                                   targets.size() * sizeof(uint32_t), Stream),
               "cuMemcpyHtoDAsync(Photon targets)", result.Error) ||
        !Check(Api.MemsetD8Async(buffers.Heads.Pointer, EmptyBucketByte, buffers.Heads.Size, Stream),
               "cuMemsetD8Async(Photon buckets)", result.Error) ||
        !Check(Api.MemsetD8Async(buffers.Error.Pointer, 0, buffers.Error.Size, Stream),
               "cuMemsetD8Async(Photon errors)", result.Error))
        return false;
    void* emitArguments[] = {&Nodes.Pointer,           &PrimitiveRefs.Pointer,
                             &Triangles.Pointer,       &Spheres.Pointer,
                             &Materials.Pointer,       &TextureDescriptors.Pointer,
                             &TextureTexels.Pointer,   &buffers.Emitters.Pointer,
                             &Constants.Pointer,       &buffers.Controls.Pointer,
                             &buffers.Photons.Pointer, &buffers.Statistics.Pointer,
                             &buffers.Error.Pointer};
    void* indexArguments[] = {&buffers.Controls.Pointer, &buffers.Photons.Pointer,
                              &buffers.Heads.Pointer, &buffers.Error.Pointer};
    void* cameraArguments[] = {&Nodes.Pointer,
                               &PrimitiveRefs.Pointer,
                               &Triangles.Pointer,
                               &Spheres.Pointer,
                               &Materials.Pointer,
                               &TextureDescriptors.Pointer,
                               &TextureTexels.Pointer,
                               &buffers.Emitters.Pointer,
                               &Constants.Pointer,
                               &buffers.Controls.Pointer,
                               &buffers.Photons.Pointer,
                               &buffers.Heads.Pointer,
                               &Accumulation.Pointer,
                               &SampleCounts.Pointer,
                               &buffers.Statistics.Pointer,
                               &buffers.Error.Pointer};
    struct DispatchCallable2
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        Photon::Controls& control;
        struct Buffers& buffers;
        RenderResult& result;
        uint32_t& flags;
        std::vector<GroupStatistics>& statistics;

        bool operator()(TransportKernel kernel, KernelArguments arguments, bool countStatistics) const
        {
            if (cancellation())
                return false;
            const uint32_t groups =
                (control.Count + Photon::ThreadsPerBlock - 1) / Photon::ThreadsPerBlock;
            if (!capturedOwner->Check(capturedOwner->Api.MemcpyHtoDAsync(buffers.Controls.Pointer, &control, sizeof(control), capturedOwner->Stream),
                       "cuMemcpyHtoDAsync(Photon controls)", result.Error) ||
                !capturedOwner->LaunchTransport(kernel, groups, Photon::ThreadsPerBlock, arguments,
                       "cuLaunchKernel(Photon mapping)", result.Error) ||
                !capturedOwner->DownloadBuffer(&flags, buffers.Error.Pointer, sizeof(flags), cancellation,
                                result.Error) ||
                !capturedOwner->CheckInstanceError(result.Error))
                return false;
            if (flags)
            {
                result.Error = "CUDA photon mapping encountered invalid indexing or nonfinite transport.";
                return false;
            }
            if (countStatistics)
            {
                if (!capturedOwner->DownloadBuffer(statistics.data(), buffers.Statistics.Pointer,
                                    size_t(control.Count) * sizeof(GroupStatistics), cancellation,
                                    result.Error))
                    return false;
                for (uint32_t lane = 0; lane < control.Count; ++lane)
                {
                    result.Statistics.PrimaryRays += statistics[lane].PrimaryRays;
                    result.Statistics.ReflectionRays += statistics[lane].ReflectionRays;
                    result.Statistics.ShadowRays += statistics[lane].ShadowRays;
                    result.Statistics.PrimitiveTests += statistics[lane].PrimitiveTests;
                }
            }
            return true;
        }
    };
    const DispatchCallable2 dispatch{this, cancellation, control, buffers, result, flags, statistics};
    // Light population, index and camera stages share one stream. Camera
    // sampling starts only after every light record and bucket link exists.
    for (uint32_t begin = 0; begin < options.PhotonPaths; begin += Photon::EmissionBatch)
    {
        control.Begin = begin;
        control.Count = std::min(Photon::EmissionBatch, options.PhotonPaths - begin);
        if (!dispatch(emit, emitArguments, true))
            return false;
    }
    for (uint32_t begin = 0; begin < records; begin += Photon::IndexBatch)
    {
        control.Begin = begin;
        control.Count = std::min(Photon::IndexBatch, records - begin);
        if (!dispatch(index, indexArguments, false))
            return false;
    }
    for (uint32_t sample = 0; sample < constants.TotalSamples; ++sample)
        for (uint32_t begin = 0; begin < pixels; begin += Photon::CameraBatch)
        {
            control.Begin = begin;
            control.Count = std::min(Photon::CameraBatch, pixels - begin);
            control.Sample = sample;
            if (!dispatch(camera, cameraArguments, true))
                return false;
        }
    return true;
}

bool CudaRayTracingRHI::Impl::RenderProgressivePhotons(const Scene& scene, const FrameConstants& constants,
                              const RenderSettings& settings,
                              const Detail::CancellationProbe& cancellation,
                              RenderResult& result) const
{
    namespace Ppm = CudaPpm;
    if (settings.MaxReflectionBounces > Ppm::MaximumReflections || settings.Adaptive.Enabled ||
        settings.Transport.Mis != MisHeuristic::None || !settings.ShadowsEnabled ||
        settings.ShadowStrength != 1)
    {
        result.Error = "CUDA PPM requires fixed pass budgets, bounded depth, no connection MIS and "
                       "full visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene sources = CudaEmissionHost::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& source : sources.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "CUDA PPM requires shadows on every emitter.";
            return false;
        }
    TransportKernel initialize{}, camera{}, index{}, photon{}, update{};
    if (!EnsureKernels(ProgressivePhotonModule, Detail::CudaProgressivePhotonPtx,
                       {{initialize, "PpmInitializeKernel"},
                        {camera, "PpmCameraKernel", ARVO_OPTIX_PTX(ProgressivePhoton)},
                        {index, "PpmIndexKernel"},
                        {photon, "PpmPhotonKernel", ARVO_OPTIX_PTX(ProgressivePhoton)},
                        {update, "PpmUpdateKernel"}}, result.Error))
    {
        return false;
    }
    struct Buffers
    {
        const Impl& Owner;
        DeviceBuffer Emitters, Controls, Points, Pixels, Heads, Statistics, Error;
        ~Buffers()
        {
            Owner.Api.StreamSynchronize(Owner.Stream);
            for (Arvo::RayTracing::DeviceBuffer* buffer : {&Emitters, &Controls, &Points, &Pixels, &Heads, &Statistics, &Error})
                Owner.FreeBuffer(*buffer);
        }
    } buffers{*this};
    const uint32_t pixels = constants.Width * constants.Height;
    uint32_t buckets = 1;
    while (buckets < pixels)
        buckets *= 2;
    std::vector<PackedEmitter> layerStorage;
    const std::vector<PackedEmitter>& photonRows = sources.PhotonRows(layerStorage);
    if (!UploadBuffer(buffers.Emitters, photonRows.data(),
                      photonRows.size() * sizeof(PackedEmitter), cancellation, result.Error) ||
        !AllocateBuffer(buffers.Controls, sizeof(Ppm::Controls), result.Error) ||
        !AllocateBuffer(buffers.Points, size_t(pixels) * sizeof(Ppm::VisiblePoint), result.Error) ||
        !AllocateBuffer(buffers.Pixels, size_t(pixels) * sizeof(Ppm::Pixel), result.Error) ||
        !AllocateBuffer(buffers.Heads, size_t(buckets) * sizeof(uint32_t), result.Error) ||
        !AllocateBuffer(buffers.Statistics, size_t(Ppm::TransportBatch) * sizeof(GroupStatistics),
                        result.Error) ||
        !AllocateBuffer(buffers.Error, sizeof(uint32_t), result.Error))
        return false;
    const Arvo::RayTracing::ProgressivePhotonOptions& options = settings.ProgressivePhotons;
    Ppm::Controls control{{sources.Center.X, sources.Center.Y, sources.Center.Z},
                          sources.Radius,
                          double(sources.Radius) * options.InitialRadiusScale,
                          options.Alpha,
                          uint32_t(sources.Sources.size()),
                          options.PathsPerPass,
                          buckets,
                          options.Seed ^ settings.SamplingSeed,
                          (options.Caustics ? Ppm::Caustics : 0u) |
                              (options.Indirect ? Ppm::Indirect : 0u)};
    std::vector<GroupStatistics> statistics(Ppm::TransportBatch);
    uint32_t flags = 0;
    // Cancellation can leave asynchronous work in flight. Retire it before
    // host upload sources and device resources leave their scopes.
    struct TransferLifetime
    {
        const Impl& Owner;
        ~TransferLifetime() { Owner.Api.StreamSynchronize(Owner.Stream); }
    } retire{*this};
    if (!UploadConstants(constants, result.Error) ||
        !Check(Api.MemsetD8Async(buffers.Error.Pointer, 0, buffers.Error.Size, Stream),
               "cuMemsetD8Async(PPM errors)", result.Error))
        return false;
    void* initializeArguments[] = {&Constants.Pointer,      &buffers.Controls.Pointer,
                                   &buffers.Pixels.Pointer, &buffers.Points.Pointer,
                                   &Accumulation.Pointer,   &SampleCounts.Pointer,
                                   &SampleTargets.Pointer,  &buffers.Error.Pointer};
    void* cameraArguments[] = {&Nodes.Pointer,
                               &PrimitiveRefs.Pointer,
                               &Triangles.Pointer,
                               &Spheres.Pointer,
                               &Materials.Pointer,
                               &TextureDescriptors.Pointer,
                               &TextureTexels.Pointer,
                               &buffers.Emitters.Pointer,
                               &Constants.Pointer,
                               &buffers.Controls.Pointer,
                               &buffers.Points.Pointer,
                               &buffers.Pixels.Pointer,
                               &buffers.Statistics.Pointer,
                               &buffers.Error.Pointer};
    void* indexArguments[] = {&Constants.Pointer,      &buffers.Controls.Pointer,
                              &buffers.Points.Pointer, &buffers.Pixels.Pointer,
                              &buffers.Heads.Pointer,  &buffers.Error.Pointer};
    void* photonArguments[] = {&Nodes.Pointer,          &PrimitiveRefs.Pointer,
                               &Triangles.Pointer,      &Spheres.Pointer,
                               &Materials.Pointer,      &TextureDescriptors.Pointer,
                               &TextureTexels.Pointer,  &buffers.Emitters.Pointer,
                               &Constants.Pointer,      &buffers.Controls.Pointer,
                               &buffers.Points.Pointer, &buffers.Pixels.Pointer,
                               &buffers.Heads.Pointer,  &buffers.Statistics.Pointer,
                               &buffers.Error.Pointer};
    void* updateArguments[] = {&Constants.Pointer,      &buffers.Controls.Pointer,
                               &buffers.Pixels.Pointer, &Accumulation.Pointer,
                               &SampleCounts.Pointer,   &buffers.Error.Pointer};
    struct StageCallable
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        Ppm::Controls& control;
        struct Buffers& buffers;
        RenderResult& result;
        uint32_t& flags;
        std::vector<GroupStatistics>& statistics;

        bool operator()(TransportKernel kernel, KernelArguments arguments, uint32_t total, bool transport) const
        {
            const uint32_t batch = transport ? Ppm::TransportBatch : Ppm::LinearBatch;
            for (uint32_t begin = 0; begin < total; begin += batch)
            {
                if (cancellation())
                    return false;
                control.Begin = begin;
                control.Count = std::min(batch, total - begin);
                const uint32_t groups = (control.Count + Ppm::ThreadsPerBlock - 1) / Ppm::ThreadsPerBlock;
                if (!capturedOwner->Check(
                        capturedOwner->Api.MemcpyHtoDAsync(buffers.Controls.Pointer, &control, sizeof(control), capturedOwner->Stream),
                        "cuMemcpyHtoDAsync(PPM controls)", result.Error) ||
                    !capturedOwner->LaunchTransport(kernel, groups, Ppm::ThreadsPerBlock, arguments,
                           "cuLaunchKernel(PPM)", result.Error) ||
                    !capturedOwner->DownloadBuffer(&flags, buffers.Error.Pointer, sizeof(flags), cancellation,
                                    result.Error) ||
                    !capturedOwner->CheckInstanceError(result.Error))
                    return false;
                if (flags)
                {
                    result.Error =
                        "CUDA PPM encountered invalid configuration, indexing or nonfinite transport.";
                    return false;
                }
                if (transport)
                {
                    if (!capturedOwner->DownloadBuffer(statistics.data(), buffers.Statistics.Pointer,
                                        size_t(control.Count) * sizeof(GroupStatistics), cancellation,
                                        result.Error))
                        return false;
                    for (uint32_t lane = 0; lane < control.Count; ++lane)
                    {
                        result.Statistics.PrimaryRays += statistics[lane].PrimaryRays;
                        result.Statistics.ShadowRays += statistics[lane].ShadowRays;
                        result.Statistics.ReflectionRays += statistics[lane].ReflectionRays;
                        result.Statistics.PrimitiveTests += statistics[lane].PrimitiveTests;
                    }
                }
            }
            return true;
        }
    };
    const StageCallable stage{this, cancellation, control, buffers, result, flags, statistics};
    if (!stage(initialize, initializeArguments, pixels, false))
        return false;
    constexpr unsigned char EmptyBucketByte = 0xff;
    for (uint32_t pass = 0; pass < constants.TotalSamples; ++pass)
    {
        control.Pass = pass;
        // One stream establishes camera -> index -> deposits -> update.
        // Only incoming flux and visible points reset; N, R and tau persist.
        if (!stage(camera, cameraArguments, pixels, true) ||
            !Check(
                Api.MemsetD8Async(buffers.Heads.Pointer, EmptyBucketByte, buffers.Heads.Size, Stream),
                "cuMemsetD8Async(PPM buckets)", result.Error) ||
            !stage(index, indexArguments, pixels, false) ||
            !stage(photon, photonArguments, options.PathsPerPass, true) ||
            !stage(update, updateArguments, pixels, false))
            return false;
    }
    return true;
}

bool CudaRayTracingRHI::Impl::RenderPointGi(const Scene& scene, const FrameConstants& constants,
                   const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                   RenderResult& result) const
{
    namespace G = CudaPointGi;
    if (!ValidatePointGiOptions(settings.PointGi, result.Error) ||
        !ValidateTransportOptions(settings.Integrator, settings.Transport, result.Error))
        return false;
    if (settings.MaxReflectionBounces > G::MaximumReflections || settings.Adaptive.Enabled ||
        !settings.ShadowsEnabled || settings.ShadowStrength != 1)
    {
        result.Error =
            "CUDA Point GI requires bounded diffuse orders, fixed budgets and full visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene sources = CudaEmissionHost::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& source : sources.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "CUDA Point GI requires shadows on every source.";
            return false;
        }
    if (sources.Sources.size() > MaximumUniformEmitters)
    {
        result.Error = "CUDA Point GI source catalog exceeds uniform selection precision.";
        return false;
    }
    G::GeometryCache geometry;
    if (settings.MaxReflectionBounces &&
        !G::BuildGeometry(scene, settings.PointGi, geometry, cancellation, result.Error))
        return false;
    TransportKernel bake{}, camera{};
    if (!EnsureKernels(PointGiModule, Detail::CudaPointGiPtx,
                       {{bake, "PointGiBakeKernel", ARVO_OPTIX_PTX(PointGi)},
                        {camera, "PointGiCameraKernel", ARVO_OPTIX_PTX(PointGi)}}, result.Error))
    {
        return false;
    }
    G::Controls control{};
    control.Surfels = uint32_t(geometry.Surfels.size());
    control.Nodes = uint32_t(geometry.Nodes.size());
    control.Sources = uint32_t(sources.Sources.size());
    control.Seed = settings.PointGi.Seed ^ settings.SamplingSeed;
    control.DirectSamples = settings.PointGi.DirectSamples;
    control.GatherSamples = settings.PointGi.GatherSamples;
    const uint32_t pixels = constants.Width * constants.Height;
    std::vector<uint32_t> targets(pixels, settings.SamplesPerPixel);
    std::vector<GroupStatistics> work(G::TransportBatch);
    uint32_t flags = 0;
    // Drain outstanding transfers before their host storage or device
    // buffers leave scope, including cancellation and launch failures.
    struct Buffers
    {
        const Impl& Owner;
        DeviceBuffer Sources, Points, Tree, Order, Controls, Previous, Next, Total, Statistics,
            Errors;
        ~Buffers()
        {
            Owner.Api.StreamSynchronize(Owner.Stream);
            for (Arvo::RayTracing::DeviceBuffer* buffer : {&Sources, &Points, &Tree, &Order, &Controls, &Previous, &Next,
                                 &Total, &Statistics, &Errors})
                Owner.FreeBuffer(*buffer);
        }
    } buffers{*this};
    const size_t radianceBytes = geometry.Surfels.size() * sizeof(G::Radiance);
    if (!UploadBuffer(buffers.Sources, sources.Sources.data(),
                      sources.Sources.size() * sizeof(PackedEmitter), cancellation, result.Error) ||
        !UploadBuffer(buffers.Points, geometry.Surfels.data(),
                      geometry.Surfels.size() * sizeof(G::Surfel), cancellation, result.Error) ||
        !UploadBuffer(buffers.Tree, geometry.Nodes.data(), geometry.Nodes.size() * sizeof(G::Node),
                      cancellation, result.Error) ||
        !UploadBuffer(buffers.Order, geometry.Order.data(), geometry.Order.size() * sizeof(uint32_t),
                      cancellation, result.Error) ||
        !AllocateBuffer(buffers.Controls, sizeof(control), result.Error) ||
        !AllocateBuffer(buffers.Previous, radianceBytes, result.Error) ||
        !AllocateBuffer(buffers.Next, radianceBytes, result.Error) ||
        !AllocateBuffer(buffers.Total, radianceBytes, result.Error) ||
        !AllocateBuffer(buffers.Statistics, work.size() * sizeof(GroupStatistics), result.Error) ||
        !AllocateBuffer(buffers.Errors, sizeof(flags), result.Error))
        return false;
    if (!UploadConstants(constants, result.Error) ||
        !Check(Api.MemcpyHtoDAsync(SampleTargets.Pointer, targets.data(),
                                   targets.size() * sizeof(uint32_t), Stream),
               "cuMemcpyHtoDAsync(Point GI sample targets)", result.Error) ||
        !Check(Api.MemsetD8Async(buffers.Errors.Pointer, 0, sizeof(flags), Stream),
               "cuMemsetD8Async(Point GI errors)", result.Error))
        return false;
    CUdeviceptr previous = buffers.Previous.Pointer, next = buffers.Next.Pointer;
    void* bakeArguments[] = {&Nodes.Pointer,
                             &PrimitiveRefs.Pointer,
                             &Triangles.Pointer,
                             &Spheres.Pointer,
                             &Materials.Pointer,
                             &TextureDescriptors.Pointer,
                             &TextureTexels.Pointer,
                             &buffers.Sources.Pointer,
                             &Constants.Pointer,
                             &buffers.Controls.Pointer,
                             &buffers.Points.Pointer,
                             &buffers.Tree.Pointer,
                             &buffers.Order.Pointer,
                             &previous,
                             &next,
                             &buffers.Total.Pointer,
                             &buffers.Statistics.Pointer,
                             &buffers.Errors.Pointer};
    void* cameraArguments[] = {&Nodes.Pointer,
                               &PrimitiveRefs.Pointer,
                               &Triangles.Pointer,
                               &Spheres.Pointer,
                               &Materials.Pointer,
                               &TextureDescriptors.Pointer,
                               &TextureTexels.Pointer,
                               &buffers.Sources.Pointer,
                               &Constants.Pointer,
                               &buffers.Controls.Pointer,
                               &buffers.Points.Pointer,
                               &buffers.Tree.Pointer,
                               &buffers.Order.Pointer,
                               &buffers.Total.Pointer,
                               &Accumulation.Pointer,
                               &SampleCounts.Pointer,
                               &buffers.Statistics.Pointer,
                               &buffers.Errors.Pointer};
    struct StageCallable2
    {
        const Impl* capturedOwner;
        G::Controls& control;
        const Detail::CancellationProbe& cancellation;
        struct Buffers& buffers;
        RenderResult& result;
        uint32_t& flags;
        std::vector<GroupStatistics>& work;

        bool operator()(TransportKernel kernel, KernelArguments arguments, uint32_t population,
                               uint32_t samples) const
        {
            for (control.SampleBegin = 0; control.SampleBegin < samples;
                 control.SampleBegin += G::SamplesPerDispatch)
            {
                control.SampleCount = std::min(G::SamplesPerDispatch, samples - control.SampleBegin);
                for (control.Begin = 0; control.Begin < population; control.Begin += G::TransportBatch)
                {
                    if (cancellation())
                        return false;
                    control.Count = std::min(G::TransportBatch, population - control.Begin);
                    const uint32_t groups = (control.Count + G::ThreadsPerBlock - 1) / G::ThreadsPerBlock;
                    if (!capturedOwner->Check(capturedOwner->Api.MemcpyHtoDAsync(buffers.Controls.Pointer, &control, sizeof(control),
                                                   capturedOwner->Stream),
                               "cuMemcpyHtoDAsync(Point GI controls)", result.Error) ||
                        !capturedOwner->LaunchTransport(kernel, groups, G::ThreadsPerBlock, arguments,
                               "cuLaunchKernel(Point GI)", result.Error) ||
                        !capturedOwner->DownloadBuffer(&flags, buffers.Errors.Pointer, sizeof(flags), cancellation,
                                        result.Error) ||
                        !capturedOwner->CheckInstanceError(result.Error))
                        return false;
                    if (flags)
                    {
                        result.Error =
                            "CUDA Point GI reported invalid controls, indexing or nonfinite transport.";
                        return false;
                    }
                    if (!capturedOwner->DownloadBuffer(work.data(), buffers.Statistics.Pointer,
                                        size_t(control.Count) * sizeof(GroupStatistics), cancellation,
                                        result.Error))
                        return false;
                    for (uint32_t lane = 0; lane < control.Count; ++lane)
                    {
                        result.Statistics.PrimaryRays += work[lane].PrimaryRays;
                        result.Statistics.ShadowRays += work[lane].ShadowRays;
                        result.Statistics.ReflectionRays += work[lane].ReflectionRays;
                        result.Statistics.PrimitiveTests += work[lane].PrimitiveTests;
                    }
                }
            }
            return true;
        }
    };
    const StageCallable2 stage{this, control, cancellation, buffers, result, flags, work};
    for (control.Order = 0; control.Order < settings.MaxReflectionBounces; ++control.Order)
    {
        if (!stage(bake, bakeArguments, control.Surfels,
                   control.Order ? control.GatherSamples : control.DirectSamples))
            return false;
        // Every surfel and sample window has finished before the next
        // order can read this buffer. Total receives each order once.
        std::swap(previous, next);
    }
    return stage(camera, cameraArguments, pixels, settings.SamplesPerPixel);
}
