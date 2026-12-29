// Native Compute dispatch. Included after ComputeShaderRayTracingRHI::Impl in ComputeShaderRayTracingRHI.cpp.

bool ComputeShaderRayTracingRHI::Impl::EnsurePhotonPipelines(std::string& error) const
{
    if (!PhotonRoot && !Check(Device->CreateRootSignature(0, Detail::ComputePhotonRootSignature,
                                                          sizeof(Detail::ComputePhotonRootSignature),
                                                          IID_PPV_ARGS(&PhotonRoot)),
                              "CreateRootSignature(photon)", error))
        return false;
    return CreatePipeline(Detail::ComputePhotonClearDxil, sizeof(Detail::ComputePhotonClearDxil),
                          PhotonClear, "CreateComputePipelineState(photon clear)", error,
                          PhotonRoot.Get()) &&
           CreatePipeline(Detail::ComputePhotonEmitDxil, sizeof(Detail::ComputePhotonEmitDxil),
                          PhotonEmit, "CreateComputePipelineState(photon emission)", error,
                          PhotonRoot.Get()) &&
           CreatePipeline(Detail::ComputePhotonIndexDxil, sizeof(Detail::ComputePhotonIndexDxil),
                          PhotonIndex, "CreateComputePipelineState(photon index)", error,
                          PhotonRoot.Get()) &&
           CreatePipeline(Detail::ComputePhotonCameraDxil, sizeof(Detail::ComputePhotonCameraDxil),
                          PhotonCamera, "CreateComputePipelineState(photon camera)", error,
                          PhotonRoot.Get());
}

bool ComputeShaderRayTracingRHI::Impl::RenderPhotons(const Scene& scene, const FrameConstants& constants,
                   const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                   RenderResult& result) const
{
    if (settings.MaxReflectionBounces > ComputePhoton::MaximumReflections ||
        settings.Adaptive.Enabled || settings.Transport.Mis != MisHeuristic::None ||
        !settings.ShadowsEnabled || settings.ShadowStrength != 1)
    {
        result.Error = "Compute photon mapping requires bounded depth, fixed budgets, no MIS and "
                       "full visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene emitters = ComputeEmission::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& emitter : emitters.Sources)
        if (!(emitter.Flags & EmitterCastsShadows))
        {
            result.Error = "Compute photon mapping requires every emitter to cast shadows.";
            return false;
        }
    const Arvo::RayTracing::PhotonMappingOptions& options = settings.Photons;
    const uint32_t pixels = constants.Width * constants.Height;
    const uint32_t slotsPerPath = settings.MaxReflectionBounces + 1;
    const uint32_t slots = options.PhotonPaths * slotsPerPath;
    uint32_t buckets = 1;
    while (buckets < options.PhotonPaths)
        buckets *= 2;
    const uint64_t statisticsBytes =
        uint64_t(ComputePhoton::TransportBatch) * sizeof(GroupStatistics);
    const uint64_t readbackBytes = statisticsBytes + sizeof(uint32_t);
    GpuBuffer photons, heads, statistics, error, sources, frame, readback;
    struct Allocation
    {
        GpuBuffer* Buffer;
        uint64_t Bytes;
    };
    const Allocation storage[] = {{&photons, uint64_t(slots) * sizeof(ComputePhoton::Photon)},
                                  {&heads, uint64_t(buckets) * sizeof(uint32_t)},
                                  {&statistics, statisticsBytes},
                                  {&error, sizeof(uint32_t)}};
    std::vector<PackedEmitter> layerStorage;
    const std::vector<PackedEmitter>& photonRows = emitters.PhotonRows(layerStorage);
    uint64_t memory = photonRows.size() * sizeof(PackedEmitter);
    for (const Allocation& allocation : storage)
        memory += allocation.Bytes;
    if (!CheckVideoMemory(memory, "Compute photon buffers", result.Error))
        return false;
    for (const Allocation& allocation : storage)
        if (!CreateBuffer(*allocation.Buffer, allocation.Bytes, D3D12_HEAP_TYPE_DEFAULT,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error))
            return false;
    ComPtr<ID3D12Resource> staging;
    if (!PrepareUpload(sources, photonRows.data(),
                       photonRows.size() * sizeof(PackedEmitter), staging, result.Error) ||
        !CreateBuffer(readback, readbackBytes, D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, result.Error) ||
        !CreateBuffer(frame, MediumConstantOffset, D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, result.Error))
        return false;
    const D3D12_RANGE noRead{0, 0}, written{0, sizeof(constants)};
    void* mapped = nullptr;
    if (!Check(frame.Resource->Map(0, &noRead, &mapped), "Map(photon frame)", result.Error))
        return false;
    std::memcpy(mapped, &constants, sizeof(constants));
    frame.Resource->Unmap(0, &written);
    if (sources.Resource)
    {
        if (!BeginCommands(result.Error))
            return false;
        CommandList->CopyBufferRegion(sources.Resource.Get(), 0, staging.Get(), 0, sources.Size);
        Transition(sources, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (!ExecuteCommands(result.Error))
            return false;
        staging.Reset();
    }
    D3D12_DESCRIPTOR_HEAP_DESC description{};
    description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    description.NumDescriptors = ComputePhoton::DescriptorCount;
    description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
               "CreateDescriptorHeap(photon)", result.Error))
        return false;
    CreateRawSrv(0, Nodes, heap.Get());
    CreateStructuredSrv(1, PrimitiveRefs, PrimitiveRefCount, sizeof(PackedPrimitiveRef), heap.Get());
    CreateStructuredSrv(2, Triangles, TriangleCount, sizeof(PackedTriangle), heap.Get());
    CreateStructuredSrv(3, Spheres, SphereCount, sizeof(PackedSphere), heap.Get());
    CreateStructuredSrv(4, Materials, MaterialCount, sizeof(PackedMaterial), heap.Get());
    CreateStructuredSrv(5, sources, uint32_t(photonRows.size()), sizeof(PackedEmitter),
                        heap.Get());
    CreateStructuredSrv(6, TextureDescriptors, TextureCount,
                        sizeof(Detail::PackedRayTextureDescriptor), heap.Get());
    CreateStructuredSrv(7, TextureTexels, TextureTexelCount, sizeof(uint32_t), heap.Get());
    CreateStructuredSrv(8, Instances, InstanceCount, sizeof(ComputeInstances::Instance), heap.Get());
    CreateStructuredSrv(9, InstanceNodes, InstanceNodeCount, sizeof(ComputeInstances::Node),
                        heap.Get());
    constexpr uint32_t output = ComputePhoton::SceneDescriptors;
    CreateStructuredUav(output, Accumulation, pixels, sizeof(Vec4), heap.Get());
    CreateStructuredUav(output + 1, SampleCounts, pixels, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(output + 2, heads, buckets, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(output + 3, statistics, ComputePhoton::TransportBatch,
                        sizeof(GroupStatistics), heap.Get());
    CreateStructuredUav(output + 4, SampleTargets, pixels, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(output + 5, photons, slots, sizeof(ComputePhoton::Photon), heap.Get());
    CreateRawUav(output + 6, InstanceError, 1, heap.Get());
    CreateRawUav(output + 7, error, 1, heap.Get());
    constexpr uint32_t CausticsBit = 1, IndirectBit = 2;
    ComputePhoton::Controls controls{{emitters.Center.X, emitters.Center.Y, emitters.Center.Z},
                                     emitters.Radius,
                                     double(emitters.Radius) * double(options.RadiusScale),
                                     uint32_t(emitters.Sources.size()),
                                     options.PhotonPaths,
                                     slotsPerPath,
                                     buckets,
                                     options.Seed ^ settings.SamplingSeed,
                                     (options.Caustics ? CausticsBit : 0u) |
                                         (options.Indirect ? IndirectBit : 0u),
                                     0,
                                     0,
                                     0,
                                     0};
    struct DispatchCallable
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        RenderResult& result;
        ComPtr<ID3D12DescriptorHeap>& heap;
        const uint32_t& output;
        GpuBuffer& frame;
        ComputePhoton::Controls& controls;
        const Allocation (&storage)[4];
        GpuBuffer& statistics;
        GpuBuffer& readback;
        GpuBuffer& error;
        const uint64_t& statisticsBytes;
        const uint64_t& readbackBytes;

        bool operator()(ID3D12PipelineState* pipeline, uint32_t lanes, uint32_t statisticRows) const
        {
            if (cancellation() || !capturedOwner->BeginCommands(result.Error))
                return false;
            ID3D12DescriptorHeap* heaps[] = {heap.Get()};
            capturedOwner->CommandList->SetDescriptorHeaps(1, heaps);
            capturedOwner->CommandList->SetComputeRootSignature(capturedOwner->PhotonRoot.Get());
            D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
            capturedOwner->CommandList->SetComputeRootDescriptorTable(0, handle);
            handle.ptr += uint64_t(output) * capturedOwner->DescriptorSize;
            capturedOwner->CommandList->SetComputeRootDescriptorTable(1, handle);
            capturedOwner->CommandList->SetComputeRootConstantBufferView(2, frame.Resource->GetGPUVirtualAddress());
            capturedOwner->CommandList->SetComputeRoot32BitConstants(3, sizeof(controls) / sizeof(uint32_t), &controls,
                                                      0);
            capturedOwner->CommandList->SetPipelineState(pipeline);
            capturedOwner->CommandList->Dispatch(
                (lanes + ComputePhoton::ThreadsPerGroup - 1) / ComputePhoton::ThreadsPerGroup, 1, 1);
            // Emission -> insertion -> gathering are separate dispatches.
            // Publish both atomic heads and non-atomic links before any query.
            for (const Allocation& allocation : storage)
                capturedOwner->UavBarrier(*allocation.Buffer);
            capturedOwner->UavBarrier(capturedOwner->Accumulation);
            capturedOwner->UavBarrier(capturedOwner->SampleCounts);
            capturedOwner->UavBarrier(capturedOwner->SampleTargets);
            if (statisticRows)
            {
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_COPY_SOURCE);
                capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), 0, statistics.Resource.Get(), 0,
                                              uint64_t(statisticRows) * sizeof(GroupStatistics));
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_COPY_SOURCE);
            capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), statisticsBytes, error.Resource.Get(),
                                          0, sizeof(uint32_t));
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            capturedOwner->CopyInstanceError();
            if (!capturedOwner->ExecuteCommands(result.Error) || !capturedOwner->CheckInstanceError(result.Error))
                return false;
            void* data = nullptr;
            const D3D12_RANGE range{0, size_t(readbackBytes)}, noWrite{0, 0};
            if (!capturedOwner->Check(readback.Resource->Map(0, &range, &data), "Map(photon diagnostics)", result.Error))
                return false;
            uint32_t flags;
            std::memcpy(&flags, static_cast<const uint8_t*>(data) + statisticsBytes, sizeof(flags));
            const Arvo::RayTracing::GroupStatistics* rows = static_cast<const GroupStatistics*>(data);
            for (uint32_t index = 0; index < statisticRows; ++index)
            {
                result.Statistics.PrimaryRays += rows[index].PrimaryRays.Value();
                result.Statistics.ShadowRays += rows[index].ShadowRays.Value();
                result.Statistics.ReflectionRays += rows[index].ReflectionRays.Value();
                result.Statistics.PrimitiveTests += rows[index].PrimitiveTests.Value();
            }
            readback.Resource->Unmap(0, &noWrite);
            if (flags)
                result.Error = "Compute photon mapping encountered invalid configuration or nonfinite "
                               "transport arithmetic.";
            return flags == 0;
        }
    };
    const DispatchCallable dispatch{this, cancellation, result, heap, output, frame, controls, storage, statistics, readback, error, statisticsBytes, readbackBytes};
    if (!dispatch(PhotonClear.Get(), buckets, 0))
        return false;
    for (uint32_t begin = 0; begin < options.PhotonPaths; begin += ComputePhoton::TransportBatch)
    {
        controls.Begin = begin;
        controls.Count = std::min(ComputePhoton::TransportBatch, options.PhotonPaths - begin);
        if (!dispatch(PhotonEmit.Get(), controls.Count, controls.Count))
            return false;
    }
    for (uint32_t begin = 0; begin < slots; begin += ComputePhoton::IndexBatch)
    {
        controls.Begin = begin;
        controls.Count = std::min(ComputePhoton::IndexBatch, slots - begin);
        if (!dispatch(PhotonIndex.Get(), controls.Count, 0))
            return false;
    }
    for (uint32_t sample = 0; sample < constants.TotalSamples; ++sample)
        for (uint32_t begin = 0; begin < pixels; begin += ComputePhoton::TransportBatch)
        {
            controls.Begin = begin;
            controls.Count = std::min(ComputePhoton::TransportBatch, pixels - begin);
            controls.Sample = sample;
            if (!dispatch(PhotonCamera.Get(), controls.Count, controls.Count))
                return false;
        }
    return true;
}

bool ComputeShaderRayTracingRHI::Impl::EnsureProgressivePhotonPipelines(std::string& error) const
{
    if (!ProgressivePhotonRoot &&
        !Check(Device->CreateRootSignature(0, Detail::ComputePpmRootSignature,
                                           sizeof(Detail::ComputePpmRootSignature),
                                           IID_PPV_ARGS(&ProgressivePhotonRoot)),
               "CreateRootSignature(PPM)", error))
        return false;
    struct Program
    {
        const void* Bytes;
        size_t Size;
        ComPtr<ID3D12PipelineState>* Pipeline;
    };
    const Program programs[] = {
        {Detail::ComputePpmClearDxil, sizeof(Detail::ComputePpmClearDxil), &ProgressivePhotonClear},
        {Detail::ComputePpmInitializeDxil, sizeof(Detail::ComputePpmInitializeDxil),
         &ProgressivePhotonInitialize},
        {Detail::ComputePpmCameraDxil, sizeof(Detail::ComputePpmCameraDxil),
         &ProgressivePhotonCamera},
        {Detail::ComputePpmEmitDxil, sizeof(Detail::ComputePpmEmitDxil), &ProgressivePhotonEmit},
        {Detail::ComputePpmIndexDxil, sizeof(Detail::ComputePpmIndexDxil), &ProgressivePhotonIndex},
        {Detail::ComputePpmGatherDxil, sizeof(Detail::ComputePpmGatherDxil),
         &ProgressivePhotonGather},
        {Detail::ComputePpmUpdateDxil, sizeof(Detail::ComputePpmUpdateDxil),
         &ProgressivePhotonUpdate}};
    for (const Program& program : programs)
        if (!CreatePipeline(program.Bytes, program.Size, *program.Pipeline,
                            "CreateComputePipelineState(PPM)", error, ProgressivePhotonRoot.Get()))
            return false;
    return true;
}

bool ComputeShaderRayTracingRHI::Impl::RenderProgressivePhotons(const Scene& scene, const FrameConstants& constants,
                              const RenderSettings& settings,
                              const Detail::CancellationProbe& cancellation,
                              RenderResult& result) const
{
    namespace P = ComputePpm;
    if (settings.MaxReflectionBounces > P::MaximumReflections || settings.Adaptive.Enabled ||
        settings.Transport.Mis != MisHeuristic::None || !settings.ShadowsEnabled ||
        settings.ShadowStrength != 1)
    {
        result.Error = "Compute PPM requires bounded depth, fixed pass budgets, no connection MIS "
                       "and full visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene emitters = ComputeEmission::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& source : emitters.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "Compute PPM requires shadows on every emitter.";
            return false;
        }
    const Arvo::RayTracing::ProgressivePhotonOptions& options = settings.ProgressivePhotons;
    const uint32_t pixels = constants.Width * constants.Height;
    const uint32_t lightBatch = std::min(P::LightBatch, options.PathsPerPass);
    const uint32_t slotsPerPath = settings.MaxReflectionBounces + 1;
    const uint32_t slots = lightBatch * slotsPerPath;
    uint32_t buckets = 1;
    while (buckets < slots)
        buckets *= 2;
    constexpr uint32_t StatisticRows = std::max(P::LightBatch, P::CameraBatch);
    constexpr uint64_t StatisticsBytes = uint64_t(StatisticRows) * sizeof(GroupStatistics);
    constexpr uint64_t ReadbackBytes = StatisticsBytes + sizeof(uint32_t);
    GpuBuffer points, states, photons, heads, statistics, error, sources, frame, readback;
    struct Allocation
    {
        GpuBuffer* Buffer;
        uint64_t Bytes;
    };
    const Allocation allocations[] = {{&points, uint64_t(pixels) * sizeof(P::VisiblePoint)},
                                      {&states, uint64_t(pixels) * sizeof(P::Pixel)},
                                      {&photons, uint64_t(slots) * sizeof(P::Photon)},
                                      {&heads, uint64_t(buckets) * sizeof(uint32_t)},
                                      {&statistics, StatisticsBytes},
                                      {&error, sizeof(uint32_t)}};
    std::vector<PackedEmitter> layerStorage;
    const std::vector<PackedEmitter>& photonRows = emitters.PhotonRows(layerStorage);
    uint64_t memory = photonRows.size() * sizeof(PackedEmitter);
    for (const Allocation& allocation : allocations)
        memory += allocation.Bytes;
    if (!CheckVideoMemory(memory, "Compute progressive photon buffers", result.Error))
        return false;
    for (const Allocation& allocation : allocations)
        if (!CreateBuffer(*allocation.Buffer, allocation.Bytes, D3D12_HEAP_TYPE_DEFAULT,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error))
            return false;
    ComPtr<ID3D12Resource> staging;
    if (!PrepareUpload(sources, photonRows.data(),
                       photonRows.size() * sizeof(PackedEmitter), staging, result.Error) ||
        !CreateBuffer(readback, ReadbackBytes, D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, result.Error) ||
        !CreateBuffer(frame, MediumConstantOffset, D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, result.Error))
        return false;
    void* mapped = nullptr;
    const D3D12_RANGE noRead{0, 0}, written{0, sizeof(constants)};
    if (!Check(frame.Resource->Map(0, &noRead, &mapped), "Map(PPM frame)", result.Error))
        return false;
    std::memcpy(mapped, &constants, sizeof(constants));
    frame.Resource->Unmap(0, &written);
    if (sources.Resource)
    {
        if (!BeginCommands(result.Error))
            return false;
        CommandList->CopyBufferRegion(sources.Resource.Get(), 0, staging.Get(), 0, sources.Size);
        Transition(sources, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (!ExecuteCommands(result.Error))
            return false;
        staging.Reset();
    }
    D3D12_DESCRIPTOR_HEAP_DESC description{};
    description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    description.NumDescriptors = P::DescriptorCount;
    description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
               "CreateDescriptorHeap(PPM)", result.Error))
        return false;
    CreateRawSrv(0, Nodes, heap.Get());
    CreateStructuredSrv(1, PrimitiveRefs, PrimitiveRefCount, sizeof(PackedPrimitiveRef), heap.Get());
    CreateStructuredSrv(2, Triangles, TriangleCount, sizeof(PackedTriangle), heap.Get());
    CreateStructuredSrv(3, Spheres, SphereCount, sizeof(PackedSphere), heap.Get());
    CreateStructuredSrv(4, Materials, MaterialCount, sizeof(PackedMaterial), heap.Get());
    CreateStructuredSrv(5, sources, uint32_t(photonRows.size()), sizeof(PackedEmitter),
                        heap.Get());
    CreateStructuredSrv(6, TextureDescriptors, TextureCount,
                        sizeof(Detail::PackedRayTextureDescriptor), heap.Get());
    CreateStructuredSrv(7, TextureTexels, TextureTexelCount, sizeof(uint32_t), heap.Get());
    CreateStructuredSrv(8, Instances, InstanceCount, sizeof(ComputeInstances::Instance), heap.Get());
    CreateStructuredSrv(9, InstanceNodes, InstanceNodeCount, sizeof(ComputeInstances::Node),
                        heap.Get());
    constexpr uint32_t OutputBase = P::SceneDescriptors;
    CreateStructuredUav(OutputBase, Accumulation, pixels, sizeof(Vec4), heap.Get());
    CreateStructuredUav(OutputBase + 1, SampleCounts, pixels, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(OutputBase + 2, heads, buckets, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(OutputBase + 3, statistics, StatisticRows, sizeof(GroupStatistics), heap.Get());
    CreateStructuredUav(OutputBase + 4, SampleTargets, pixels, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(OutputBase + 5, photons, slots, sizeof(P::Photon), heap.Get());
    CreateRawUav(OutputBase + 6, InstanceError, 1, heap.Get());
    CreateRawUav(OutputBase + 7, error, 1, heap.Get());
    CreateStructuredUav(OutputBase + 8, points, pixels, sizeof(P::VisiblePoint), heap.Get());
    CreateStructuredUav(OutputBase + 9, states, pixels, sizeof(P::Pixel), heap.Get());
    constexpr uint32_t CausticsBit = 1, IndirectBit = 2;
    P::Controls controls{{emitters.Center.X, emitters.Center.Y, emitters.Center.Z},
                         emitters.Radius,
                         double(emitters.Radius) * options.InitialRadiusScale,
                         options.Alpha,
                         uint32_t(emitters.Sources.size()),
                         options.PathsPerPass,
                         options.Seed ^ settings.SamplingSeed,
                         (options.Caustics ? CausticsBit : 0u) |
                             (options.Indirect ? IndirectBit : 0u),
                         slotsPerPath,
                         buckets};
    struct DispatchCallable2
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        RenderResult& result;
        ComPtr<ID3D12DescriptorHeap>& heap;
        const uint32_t& OutputBase;
        GpuBuffer& frame;
        P::Controls& controls;
        const Allocation (&allocations)[6];
        GpuBuffer& statistics;
        GpuBuffer& readback;
        GpuBuffer& error;
        const uint64_t& StatisticsBytes;
        const uint64_t& ReadbackBytes;

        bool operator()(ID3D12PipelineState* pipeline, uint32_t rows) const
        {
            if (cancellation() || !capturedOwner->BeginCommands(result.Error))
                return false;
            ID3D12DescriptorHeap* heaps[] = {heap.Get()};
            capturedOwner->CommandList->SetDescriptorHeaps(1, heaps);
            capturedOwner->CommandList->SetComputeRootSignature(capturedOwner->ProgressivePhotonRoot.Get());
            D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
            capturedOwner->CommandList->SetComputeRootDescriptorTable(0, handle);
            handle.ptr += uint64_t(OutputBase) * capturedOwner->DescriptorSize;
            capturedOwner->CommandList->SetComputeRootDescriptorTable(1, handle);
            capturedOwner->CommandList->SetComputeRootConstantBufferView(2, frame.Resource->GetGPUVirtualAddress());
            capturedOwner->CommandList->SetComputeRoot32BitConstants(3, sizeof(controls) / sizeof(uint32_t), &controls,
                                                      0);
            capturedOwner->CommandList->SetPipelineState(pipeline);
            capturedOwner->CommandList->Dispatch((controls.Count + P::ThreadsPerGroup - 1) / P::ThreadsPerGroup, 1, 1);
            for (const Allocation& allocation : allocations)
                capturedOwner->UavBarrier(*allocation.Buffer);
            capturedOwner->UavBarrier(capturedOwner->Accumulation);
            capturedOwner->UavBarrier(capturedOwner->SampleCounts);
            capturedOwner->UavBarrier(capturedOwner->SampleTargets);
            if (rows)
            {
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_COPY_SOURCE);
                capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), 0, statistics.Resource.Get(), 0,
                                              uint64_t(rows) * sizeof(GroupStatistics));
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_COPY_SOURCE);
            capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), StatisticsBytes, error.Resource.Get(),
                                          0, sizeof(uint32_t));
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            capturedOwner->CopyInstanceError();
            // ExecuteCommands waits for retirement even when cancellation is
            // requested during a dispatch, preserving resource lifetimes.
            if (!capturedOwner->ExecuteCommands(result.Error) || !capturedOwner->CheckInstanceError(result.Error))
                return false;
            void* data = nullptr;
            const D3D12_RANGE read{0, size_t(ReadbackBytes)}, noWrite{0, 0};
            if (!capturedOwner->Check(readback.Resource->Map(0, &read, &data), "Map(PPM diagnostics)", result.Error))
                return false;
            uint32_t flags;
            std::memcpy(&flags, static_cast<const uint8_t*>(data) + StatisticsBytes, sizeof(flags));
            const Arvo::RayTracing::GroupStatistics* counters = static_cast<const GroupStatistics*>(data);
            for (uint32_t row = 0; row < rows; ++row)
            {
                result.Statistics.PrimaryRays += counters[row].PrimaryRays.Value();
                result.Statistics.ShadowRays += counters[row].ShadowRays.Value();
                result.Statistics.ReflectionRays += counters[row].ReflectionRays.Value();
                result.Statistics.PrimitiveTests += counters[row].PrimitiveTests.Value();
            }
            readback.Resource->Unmap(0, &noWrite);
            if (flags)
                result.Error =
                    "Compute PPM encountered invalid configuration, indexing or nonfinite transport.";
            return flags == 0;
        }
    };
    const DispatchCallable2 dispatch{this, cancellation, result, heap, OutputBase, frame, controls, allocations, statistics, readback, error, StatisticsBytes, ReadbackBytes};
    struct StageCallable
    {
        P::Controls& controls;
        const DispatchCallable2& dispatch;

        bool operator()(ID3D12PipelineState* pipeline, uint32_t total, uint32_t batch,
                               bool statistics) const
        {
            for (uint32_t begin = 0; begin < total; begin += batch)
            {
                controls.Begin = begin;
                controls.Count = std::min(batch, total - begin);
                if (!dispatch(pipeline, statistics ? controls.Count : 0))
                    return false;
            }
            return true;
        }
    };
    const StageCallable stage{controls, dispatch};
    if (!stage(ProgressivePhotonClear.Get(), buckets, P::LinearBatch, false) ||
        !stage(ProgressivePhotonInitialize.Get(), pixels, P::LinearBatch, false))
        return false;
    for (uint32_t pass = 0; pass < constants.TotalSamples; ++pass)
    {
        controls.Pass = pass;
        if (!stage(ProgressivePhotonCamera.Get(), pixels, P::CameraBatch, true))
            return false;
        for (uint32_t begin = 0; begin < options.PathsPerPass; begin += lightBatch)
        {
            controls.LightBegin = begin;
            controls.LightCount = std::min(lightBatch, options.PathsPerPass - begin);
            if (!stage(ProgressivePhotonClear.Get(), buckets, P::LinearBatch, false) ||
                !stage(ProgressivePhotonEmit.Get(), controls.LightCount, lightBatch, true) ||
                !stage(ProgressivePhotonIndex.Get(), controls.LightCount * slotsPerPath,
                       P::LinearBatch, false) ||
                !stage(ProgressivePhotonGather.Get(), pixels, P::CameraBatch, false))
                return false;
        }
        // Incoming flux/count span ALL light batches; N/R/tau advance
        // exactly once per camera pass, with all attempted paths in Nemit.
        if (!stage(ProgressivePhotonUpdate.Get(), pixels, P::LinearBatch, false))
            return false;
    }
    return true;
}

bool ComputeShaderRayTracingRHI::Impl::EnsurePointGiPipelines(std::string& error) const
{
    if (!PointGiRoot &&
        !Check(Device->CreateRootSignature(0, Detail::ComputePointGiRootSignature,
                                           sizeof(Detail::ComputePointGiRootSignature),
                                           IID_PPV_ARGS(&PointGiRoot)),
               "CreateRootSignature(Point GI)", error))
        return false;
    return CreatePipeline(Detail::ComputePointGiInitializeDxil,
                          sizeof(Detail::ComputePointGiInitializeDxil), PointGiInitialize,
                          "CreateComputePipelineState(Point GI initialize)", error,
                          PointGiRoot.Get()) &&
           CreatePipeline(Detail::ComputePointGiBakeDxil, sizeof(Detail::ComputePointGiBakeDxil),
                          PointGiBake, "CreateComputePipelineState(Point GI bake)", error,
                          PointGiRoot.Get()) &&
           CreatePipeline(Detail::ComputePointGiCameraDxil, sizeof(Detail::ComputePointGiCameraDxil),
                          PointGiCamera, "CreateComputePipelineState(Point GI camera)", error,
                          PointGiRoot.Get());
}

bool ComputeShaderRayTracingRHI::Impl::RenderPointGi(const Scene& scene, const FrameConstants& constants,
                   const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                   RenderResult& result) const
{
    namespace G = ComputePointGi;
    if (!ValidatePointGiOptions(settings.PointGi, result.Error) ||
        !ValidateTransportOptions(settings.Integrator, settings.Transport, result.Error))
        return false;
    if (settings.MaxReflectionBounces > G::MaximumReflections || settings.Adaptive.Enabled ||
        !settings.ShadowsEnabled || settings.ShadowStrength != 1)
    {
        result.Error = "Compute Point GI requires bounded depth, fixed samples and full visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene emitters = ComputeEmission::PrepareEmitters(scene);
    constexpr uint32_t UniformSourceLimit = 1u << 24;
    if (emitters.Sources.size() > UniformSourceLimit)
    {
        result.Error = "Compute Point GI source count exceeds the uniform sampler precision.";
        return false;
    }
    for (const Arvo::RayTracing::PackedEmitter& emitter : emitters.Sources)
        if (!(emitter.Flags & EmitterCastsShadows))
        {
            result.Error = "Compute Point GI requires shadows on every source.";
            return false;
        }
    G::Geometry geometry;
    if (settings.MaxReflectionBounces > 0 &&
        !G::BuildGeometry(scene, settings.PointGi, cancellation, geometry, result.Error))
        return false;
    G::Controls controls{uint32_t(geometry.Surfaces.size()), uint32_t(geometry.Hierarchy.size()),
                         uint32_t(emitters.Sources.size()),  settings.PointGi.Seed ^ settings.SamplingSeed,
                         settings.PointGi.DirectSamples,     settings.PointGi.GatherSamples};
    const uint32_t pixels = constants.Width * constants.Height;
    constexpr uint64_t StatisticsBytes = uint64_t(G::WorkBatch) * sizeof(GroupStatistics);
    constexpr uint64_t DiagnosticBytes = StatisticsBytes + sizeof(uint32_t);
    const uint64_t radianceBytes = uint64_t(controls.SurfaceCount) * sizeof(G::Radiance);
    GpuBuffer surfaces, bounds, indices, sources, previous, next, total, statistics, error, frame,
        readback;
    struct Upload
    {
        GpuBuffer* Buffer;
        const void* Data;
        uint64_t Bytes;
    };
    const Upload uploads[] = {
        {&surfaces, geometry.Surfaces.data(),
         uint64_t(geometry.Surfaces.size()) * sizeof(G::Surface)},
        {&bounds, geometry.Hierarchy.data(), uint64_t(geometry.Hierarchy.size()) * sizeof(G::Bounds)},
        {&indices, geometry.Indices.data(), uint64_t(geometry.Indices.size()) * sizeof(uint32_t)},
        {&sources, emitters.Sources.data(),
         uint64_t(emitters.Sources.size()) * sizeof(PackedEmitter)}};
    struct Storage
    {
        GpuBuffer* Buffer;
        uint64_t Bytes;
    };
    const Storage storage[] = {{&previous, radianceBytes},
                               {&next, radianceBytes},
                               {&total, radianceBytes},
                               {&statistics, StatisticsBytes},
                               {&error, sizeof(uint32_t)}};
    uint64_t memory = 0;
    for (const Upload& upload : uploads)
        memory += upload.Bytes;
    for (const Storage& allocation : storage)
        memory += allocation.Bytes;
    if (!CheckVideoMemory(memory, "Compute Point GI buffers", result.Error))
        return false;
    for (const Storage& allocation : storage)
        if (!CreateBuffer(*allocation.Buffer, allocation.Bytes, D3D12_HEAP_TYPE_DEFAULT,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error))
            return false;
    std::array<ComPtr<ID3D12Resource>, std::size(uploads)> staging;
    for (size_t i = 0; i < std::size(uploads); ++i)
        if (!PrepareUpload(*uploads[i].Buffer, uploads[i].Data, uploads[i].Bytes, staging[i],
                           result.Error))
            return false;
    if (!CreateBuffer(frame, MediumConstantOffset, D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, result.Error) ||
        !CreateBuffer(readback, DiagnosticBytes, D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, result.Error))
        return false;
    void* mapped = nullptr;
    const D3D12_RANGE noRead{0, 0}, written{0, sizeof(constants)};
    if (!Check(frame.Resource->Map(0, &noRead, &mapped), "Map(Point GI frame)", result.Error))
        return false;
    std::memcpy(mapped, &constants, sizeof(constants));
    frame.Resource->Unmap(0, &written);
    if (cancellation() || !BeginCommands(result.Error))
        return false;
    for (size_t i = 0; i < std::size(uploads); ++i)
    {
        Arvo::RayTracing::GpuBuffer& buffer = *uploads[i].Buffer;
        if (!buffer.Resource)
            continue;
        CommandList->CopyBufferRegion(buffer.Resource.Get(), 0, staging[i].Get(), 0, buffer.Size);
        Transition(buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    if (!ExecuteCommands(result.Error))
        return false;
    for (Microsoft::WRL::ComPtr<ID3D12Resource>& resource : staging)
        resource.Reset();
    D3D12_DESCRIPTOR_HEAP_DESC description{};
    description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    description.NumDescriptors = G::DescriptorCount;
    description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
               "CreateDescriptorHeap(Point GI)", result.Error))
        return false;
    CreateRawSrv(0, Nodes, heap.Get());
    CreateStructuredSrv(1, PrimitiveRefs, PrimitiveRefCount, sizeof(PackedPrimitiveRef), heap.Get());
    CreateStructuredSrv(2, Triangles, TriangleCount, sizeof(PackedTriangle), heap.Get());
    CreateStructuredSrv(3, Spheres, SphereCount, sizeof(PackedSphere), heap.Get());
    CreateStructuredSrv(4, Materials, MaterialCount, sizeof(PackedMaterial), heap.Get());
    CreateStructuredSrv(5, sources, controls.SourceCount, sizeof(PackedEmitter), heap.Get());
    CreateStructuredSrv(6, TextureDescriptors, TextureCount,
                        sizeof(Detail::PackedRayTextureDescriptor), heap.Get());
    CreateStructuredSrv(7, TextureTexels, TextureTexelCount, sizeof(uint32_t), heap.Get());
    CreateStructuredSrv(8, Instances, InstanceCount, sizeof(ComputeInstances::Instance), heap.Get());
    CreateStructuredSrv(9, InstanceNodes, InstanceNodeCount, sizeof(ComputeInstances::Node),
                        heap.Get());
    CreateStructuredSrv(10, surfaces, controls.SurfaceCount, sizeof(G::Surface), heap.Get());
    CreateStructuredSrv(11, bounds, controls.BoundsCount, sizeof(G::Bounds), heap.Get());
    CreateStructuredSrv(12, indices, controls.SurfaceCount, sizeof(uint32_t), heap.Get());
    constexpr uint32_t FrameBase = G::SceneDescriptors;
    CreateStructuredUav(FrameBase, Accumulation, pixels, sizeof(Vec4), heap.Get());
    CreateStructuredUav(FrameBase + 1, SampleCounts, pixels, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(FrameBase + 3, statistics, G::WorkBatch, sizeof(GroupStatistics), heap.Get());
    CreateStructuredUav(FrameBase + 4, SampleTargets, pixels, sizeof(uint32_t), heap.Get());
    CreateRawUav(FrameBase + 6, InstanceError, 1, heap.Get());
    CreateRawUav(FrameBase + 7, error, 1, heap.Get());
    CreateStructuredUav(FrameBase + 8, total, controls.SurfaceCount, sizeof(G::Radiance), heap.Get());
    struct BindOrdersCallable
    {
        const Impl* capturedOwner;
        const uint32_t& FrameBase;
        GpuBuffer& previous;
        G::Controls& controls;
        ComPtr<ID3D12DescriptorHeap>& heap;
        GpuBuffer& next;

        void operator()() const
        {
            capturedOwner->CreateStructuredUav(FrameBase + 2, previous, controls.SurfaceCount, sizeof(G::Radiance),
                                heap.Get());
            capturedOwner->CreateStructuredUav(FrameBase + 5, next, controls.SurfaceCount, sizeof(G::Radiance),
                                heap.Get());
        }
    };
    const BindOrdersCallable bindOrders{this, FrameBase, previous, controls, heap, next};
    bindOrders();
    struct DispatchCallable3
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        RenderResult& result;
        ComPtr<ID3D12DescriptorHeap>& heap;
        const uint32_t& FrameBase;
        GpuBuffer& frame;
        G::Controls& controls;
        const Storage (&storage)[5];
        GpuBuffer& statistics;
        GpuBuffer& readback;
        GpuBuffer& error;
        const uint64_t& StatisticsBytes;
        const uint64_t& DiagnosticBytes;

        bool operator()(ID3D12PipelineState* pipeline, bool collectStatistics) const
        {
            if (cancellation() || !capturedOwner->BeginCommands(result.Error))
                return false;
            ID3D12DescriptorHeap* heaps[]{heap.Get()};
            capturedOwner->CommandList->SetDescriptorHeaps(1, heaps);
            capturedOwner->CommandList->SetComputeRootSignature(capturedOwner->PointGiRoot.Get());
            D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
            capturedOwner->CommandList->SetComputeRootDescriptorTable(0, handle);
            handle.ptr += uint64_t(FrameBase) * capturedOwner->DescriptorSize;
            capturedOwner->CommandList->SetComputeRootDescriptorTable(1, handle);
            capturedOwner->CommandList->SetComputeRootConstantBufferView(2, frame.Resource->GetGPUVirtualAddress());
            capturedOwner->CommandList->SetComputeRoot32BitConstants(3, sizeof(controls) / sizeof(uint32_t), &controls,
                                                      0);
            capturedOwner->CommandList->SetPipelineState(pipeline);
            capturedOwner->CommandList->Dispatch((controls.Count + G::Threads - 1) / G::Threads, 1, 1);
            for (const Storage& allocation : storage)
                if (allocation.Buffer->Resource)
                    capturedOwner->UavBarrier(*allocation.Buffer);
            capturedOwner->UavBarrier(capturedOwner->Accumulation);
            capturedOwner->UavBarrier(capturedOwner->SampleCounts);
            capturedOwner->UavBarrier(capturedOwner->SampleTargets);
            if (collectStatistics)
            {
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_COPY_SOURCE);
                capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), 0, statistics.Resource.Get(), 0,
                                              uint64_t(controls.Count) * sizeof(GroupStatistics));
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_COPY_SOURCE);
            capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), StatisticsBytes, error.Resource.Get(),
                                          0, sizeof(uint32_t));
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            capturedOwner->CopyInstanceError();
            // Retire submitted commands before destroying or rebinding their resources,
            // including when a cancellation request arrives during GPU work.
            if (!capturedOwner->ExecuteCommands(result.Error) || !capturedOwner->CheckInstanceError(result.Error))
                return false;
            void* data = nullptr;
            const D3D12_RANGE range{0, size_t(DiagnosticBytes)}, noWrite{0, 0};
            if (!capturedOwner->Check(readback.Resource->Map(0, &range, &data), "Map(Point GI diagnostics)",
                       result.Error))
                return false;
            uint32_t flags;
            std::memcpy(&flags, static_cast<const uint8_t*>(data) + StatisticsBytes, sizeof(flags));
            if (collectStatistics)
            {
                const Arvo::RayTracing::GroupStatistics* rows = static_cast<const GroupStatistics*>(data);
                for (uint32_t i = 0; i < controls.Count; ++i)
                {
                    result.Statistics.PrimaryRays += rows[i].PrimaryRays.Value();
                    result.Statistics.ShadowRays += rows[i].ShadowRays.Value();
                    result.Statistics.ReflectionRays += rows[i].ReflectionRays.Value();
                    result.Statistics.PrimitiveTests += rows[i].PrimitiveTests.Value();
                }
            }
            readback.Resource->Unmap(0, &noWrite);
            if (flags)
                result.Error = "Compute Point GI encountered invalid configuration, indexing or "
                               "nonfinite transport.";
            return flags == 0;
        }
    };
    const DispatchCallable3 dispatch{this, cancellation, result, heap, FrameBase, frame, controls, storage, statistics, readback, error, StatisticsBytes, DiagnosticBytes};
    struct PopulationCallable
    {
        G::Controls& controls;
        const DispatchCallable3& dispatch;

        bool operator()(ID3D12PipelineState* pipeline, uint32_t count, bool statistics) const
        {
            for (uint32_t begin = 0; begin < count; begin += G::WorkBatch)
            {
                controls.Begin = begin;
                controls.Count = std::min(G::WorkBatch, count - begin);
                if (!dispatch(pipeline, statistics))
                    return false;
            }
            return true;
        }
    };
    const PopulationCallable population{controls, dispatch};
    struct SampleWindowsCallable
    {
        G::Controls& controls;
        const PopulationCallable& population;

        bool operator()(ID3D12PipelineState* pipeline, uint32_t count, uint32_t samples) const
        {
            for (uint32_t first = 0; first < samples; first += G::SampleBatch)
            {
                controls.FirstSample = first;
                controls.Samples = std::min(G::SampleBatch, samples - first);
                if (!population(pipeline, count, true))
                    return false;
            }
            return true;
        }
    };
    const SampleWindowsCallable sampleWindows{controls, population};
    if (!population(PointGiInitialize.Get(), pixels, false))
        return false;
    for (uint32_t order = 0; order < settings.MaxReflectionBounces; ++order)
    {
        controls.Order = order;
        if (!sampleWindows(PointGiBake.Get(), controls.SurfaceCount,
                           order == 0 ? controls.DirectSamples : controls.GatherSamples))
            return false;
        std::swap(previous, next);
        bindOrders();
    }
    return sampleWindows(PointGiCamera.Get(), pixels, constants.TotalSamples);
}
