// Native Compute dispatch. Included after ComputeShaderRayTracingRHI::Impl in ComputeShaderRayTracingRHI.cpp.

bool ComputeShaderRayTracingRHI::Impl::EnsureBidirectionalPipelines(std::string& error) const
{
    if (!BidirectionalRoot &&
        !Check(Device->CreateRootSignature(0, Detail::ComputeBidirectionalRootSignature,
                                           sizeof(Detail::ComputeBidirectionalRootSignature),
                                           IID_PPV_ARGS(&BidirectionalRoot)),
               "CreateRootSignature(BDPT)", error))
        return false;
    return CreatePipeline(Detail::ComputeBidirectionalPairsDxil,
                          sizeof(Detail::ComputeBidirectionalPairsDxil), BidirectionalPairs,
                          "CreateComputePipelineState(BDPT pairs)", error, BidirectionalRoot.Get()) &&
           CreatePipeline(Detail::ComputeBidirectionalClearDxil,
                          sizeof(Detail::ComputeBidirectionalClearDxil), BidirectionalClear,
                          "CreateComputePipelineState(BDPT clear)", error, BidirectionalRoot.Get()) &&
           CreatePipeline(Detail::ComputeBidirectionalCommitDxil,
                          sizeof(Detail::ComputeBidirectionalCommitDxil), BidirectionalCommit,
                          "CreateComputePipelineState(BDPT commit)", error, BidirectionalRoot.Get());
}

bool ComputeShaderRayTracingRHI::Impl::RenderBidirectional(const Scene& scene, FrameConstants constants, const RenderSettings& settings,
                         const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    if (settings.Adaptive.Enabled || settings.Transport.RussianRoulette ||
        !settings.Transport.NextEventEstimation || !settings.ShadowsEnabled ||
        settings.ShadowStrength != 1)
    {
        result.Error = "Compute BDPT requires fixed samples/depth, NEE and full physical visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene emitters = ComputeEmission::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& emitter : emitters.Sources)
        if (!(emitter.Flags & EmitterCastsShadows))
        {
            result.Error = "Compute BDPT requires shadow casting on every emitter.";
            return false;
        }
    const uint32_t fullPixels = constants.FullWidth * constants.FullHeight;
    const uint32_t capacity = std::min(ComputeBdpt::BatchCapacity, fullPixels);
    const uint32_t pixels = constants.Width * constants.Height;
    const uint32_t vertexCount = capacity * ComputeBdpt::EndpointCount * ComputeBdpt::MaximumVertices;
    const uint64_t statisticsBytes = uint64_t(capacity) * sizeof(GroupStatistics);
    const uint64_t readbackBytes = statisticsBytes + sizeof(uint32_t);
    const uint64_t passBytes = uint64_t(pixels) * ComputeBdpt::PassPixelBytes;
    const uint64_t vertexBytes = uint64_t(vertexCount) * sizeof(ComputeBdpt::Vertex);
    if (!CheckVideoMemory(passBytes + vertexBytes + statisticsBytes +
                              emitters.Sources.size() * sizeof(PackedEmitter),
                          "Compute BDPT buffers", result.Error))
        return false;
    GpuBuffer sources, vertices, pass, statistics, error, readback, frame;
    ComPtr<ID3D12Resource> staging;
    if (!PrepareUpload(sources, emitters.Sources.data(),
                       emitters.Sources.size() * sizeof(PackedEmitter), staging, result.Error) ||
        !CreateBuffer(vertices, vertexBytes, D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error) ||
        !CreateBuffer(pass, passBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error) ||
        !CreateBuffer(statistics, statisticsBytes, D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error) ||
        !CreateBuffer(error, sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error) ||
        !CreateBuffer(readback, readbackBytes, D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, result.Error) ||
        !CreateBuffer(frame, MediumConstantOffset, D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, result.Error))
        return false;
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
    ComPtr<ID3D12DescriptorHeap> heap;
    D3D12_DESCRIPTOR_HEAP_DESC description{};
    description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    description.NumDescriptors = ComputeBdpt::DescriptorCount;
    description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
               "CreateDescriptorHeap(BDPT)", result.Error))
        return false;
    CreateRawSrv(0, Nodes, heap.Get());
    CreateStructuredSrv(1, PrimitiveRefs, PrimitiveRefCount, sizeof(PackedPrimitiveRef), heap.Get());
    CreateStructuredSrv(2, Triangles, TriangleCount, sizeof(PackedTriangle), heap.Get());
    CreateStructuredSrv(3, Spheres, SphereCount, sizeof(PackedSphere), heap.Get());
    CreateStructuredSrv(4, Materials, MaterialCount, sizeof(PackedMaterial), heap.Get());
    CreateStructuredSrv(5, sources, uint32_t(emitters.Sources.size()), sizeof(PackedEmitter),
                        heap.Get());
    CreateStructuredSrv(6, TextureDescriptors, TextureCount,
                        sizeof(Detail::PackedRayTextureDescriptor), heap.Get());
    CreateStructuredSrv(7, TextureTexels, TextureTexelCount, sizeof(uint32_t), heap.Get());
    CreateStructuredSrv(8, Instances, InstanceCount, sizeof(ComputeInstances::Instance), heap.Get());
    CreateStructuredSrv(9, InstanceNodes, InstanceNodeCount, sizeof(ComputeInstances::Node),
                        heap.Get());
    constexpr uint32_t outputBegin = ComputeBdpt::SceneDescriptors;
    CreateStructuredUav(outputBegin, Accumulation, pixels, sizeof(Vec4), heap.Get());
    CreateStructuredUav(outputBegin + 1, SampleCounts, pixels, sizeof(uint32_t), heap.Get());
    CreateRawUav(outputBegin + 2, pass, uint32_t(passBytes / sizeof(uint32_t)), heap.Get());
    CreateStructuredUav(outputBegin + 3, statistics, capacity, sizeof(GroupStatistics), heap.Get());
    CreateStructuredUav(outputBegin + 4, SampleTargets, pixels, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(outputBegin + 5, vertices, vertexCount, sizeof(ComputeBdpt::Vertex),
                        heap.Get());
    CreateRawUav(outputBegin + 6, InstanceError, 1, heap.Get());
    CreateRawUav(outputBegin + 7, error, 1, heap.Get());
    ComputeBdpt::Controls controls{{emitters.Center.X, emitters.Center.Y, emitters.Center.Z},
                                   emitters.Radius,
                                   uint32_t(emitters.Sources.size()),
                                   0,
                                   0,
                                   0};
    struct BindCallable
    {
        const Impl* capturedOwner;
        ComPtr<ID3D12DescriptorHeap>& heap;
        const uint32_t& outputBegin;
        GpuBuffer& frame;
        ComputeBdpt::Controls& controls;

        void operator()(ID3D12PipelineState* pipeline) const
        {
            ID3D12DescriptorHeap* heaps[] = {heap.Get()};
            capturedOwner->CommandList->SetDescriptorHeaps(1, heaps);
            capturedOwner->CommandList->SetComputeRootSignature(capturedOwner->BidirectionalRoot.Get());
            D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
            capturedOwner->CommandList->SetComputeRootDescriptorTable(0, handle);
            handle.ptr += uint64_t(outputBegin) * capturedOwner->DescriptorSize;
            capturedOwner->CommandList->SetComputeRootDescriptorTable(1, handle);
            capturedOwner->CommandList->SetComputeRootConstantBufferView(2, frame.Resource->GetGPUVirtualAddress());
            capturedOwner->CommandList->SetComputeRoot32BitConstants(3, sizeof(controls) / sizeof(uint32_t), &controls,
                                                      0);
            capturedOwner->CommandList->SetPipelineState(pipeline);
        }
    };
    BindCallable bind{this, heap, outputBegin, frame, controls};
    struct CopyErrorCallable
    {
        const Impl* capturedOwner;
        GpuBuffer& error;
        GpuBuffer& readback;
        const uint64_t& statisticsBytes;

        void operator()() const
        {
            capturedOwner->UavBarrier(error);
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_COPY_SOURCE);
            capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), statisticsBytes, error.Resource.Get(),
                                          0, sizeof(uint32_t));
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
    };
    CopyErrorCallable copyError{this, error, readback, statisticsBytes};
    struct ConsumeCallable
    {
        const Impl* capturedOwner;
        const uint64_t& readbackBytes;
        GpuBuffer& readback;
        RenderResult& result;
        const uint64_t& statisticsBytes;

        bool operator()(uint32_t count) const
        {
            void* mapped = nullptr;
            const D3D12_RANGE range{0, size_t(readbackBytes)}, noWrite{0, 0};
            if (!capturedOwner->Check(readback.Resource->Map(0, &range, &mapped), "Map(BDPT readback)", result.Error))
                return false;
            const Arvo::RayTracing::GroupStatistics* rows = static_cast<const GroupStatistics*>(mapped);
            for (uint32_t i = 0; i < count; ++i)
            {
                result.Statistics.PrimaryRays += rows[i].PrimaryRays.Value();
                result.Statistics.ShadowRays += rows[i].ShadowRays.Value();
                result.Statistics.ReflectionRays += rows[i].ReflectionRays.Value();
                result.Statistics.PrimitiveTests += rows[i].PrimitiveTests.Value();
            }
            uint32_t flags;
            std::memcpy(&flags, static_cast<const uint8_t*>(mapped) + statisticsBytes, sizeof(flags));
            readback.Resource->Unmap(0, &noWrite);
            if (flags)
                result.Error = "Compute BDPT encountered nonfinite path or film arithmetic.";
            return flags == 0;
        }
    };
    ConsumeCallable consume{this, readbackBytes, readback, result, statisticsBytes};
    const uint32_t filmGroupsX =
        (constants.Width + ComputeBdpt::FilmGroupWidth - 1) / ComputeBdpt::FilmGroupWidth;
    const uint32_t filmGroupsY =
        (constants.Height + ComputeBdpt::FilmGroupWidth - 1) / ComputeBdpt::FilmGroupWidth;
    for (uint32_t sample = 0; sample < constants.TotalSamples; ++sample)
    {
        if (cancellation())
            return false;
        constants.SampleBegin = sample;
        void* mapped = nullptr;
        const D3D12_RANGE noRead{0, 0}, written{0, sizeof(constants)};
        if (!Check(frame.Resource->Map(0, &noRead, &mapped), "Map(BDPT constants)", result.Error))
            return false;
        std::memcpy(mapped, &constants, sizeof(constants));
        frame.Resource->Unmap(0, &written);
        if (!BeginCommands(result.Error))
            return false;
        bind(BidirectionalClear.Get());
        CommandList->Dispatch(filmGroupsX, filmGroupsY, 1);
        UavBarrier(pass);
        UavBarrier(error);
        UavBarrier(InstanceError);
        if (!ExecuteCommands(result.Error))
            return false;
        for (uint32_t begin = 0; begin < fullPixels; begin += capacity)
        {
            if (cancellation())
                return false;
            controls.PathBegin = begin;
            controls.PathCount = std::min(capacity, fullPixels - begin);
            if (!BeginCommands(result.Error))
                return false;
            bind(BidirectionalPairs.Get());
            CommandList->Dispatch((controls.PathCount + ComputeBdpt::ThreadsPerGroup - 1) /
                                      ComputeBdpt::ThreadsPerGroup,
                                  1, 1);
            UavBarrier(pass);
            UavBarrier(vertices);
            UavBarrier(statistics);
            Transition(statistics, D3D12_RESOURCE_STATE_COPY_SOURCE);
            CommandList->CopyBufferRegion(readback.Resource.Get(), 0, statistics.Resource.Get(), 0,
                                          uint64_t(controls.PathCount) * sizeof(GroupStatistics));
            Transition(statistics, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            copyError();
            CopyInstanceError();
            if (!ExecuteCommands(result.Error) || !consume(controls.PathCount) ||
                !CheckInstanceError(result.Error))
                return false;
        }
        // Incomplete passes are discarded on cancellation; correlated
        // subpath connections never masquerade as independent samples.
        if (cancellation())
            return false;
        if (!BeginCommands(result.Error))
            return false;
        bind(BidirectionalCommit.Get());
        CommandList->Dispatch(filmGroupsX, filmGroupsY, 1);
        UavBarrier(Accumulation);
        UavBarrier(SampleCounts);
        UavBarrier(SampleTargets);
        copyError();
        if (!ExecuteCommands(result.Error) || !consume(0))
            return false;
    }
    return true;
}

bool ComputeShaderRayTracingRHI::Impl::EnsureVcmPipelines(std::string& error) const
{
    namespace V = ComputeVcm;
    if (!VcmRoot && !Check(Device->CreateRootSignature(0, Detail::ComputeVcmRootSignature,
                                                       sizeof(Detail::ComputeVcmRootSignature),
                                                       IID_PPV_ARGS(&VcmRoot)),
                           "CreateRootSignature(VCM)", error))
        return false;
    struct Program
    {
        V::Stage Stage;
        const void* Bytes;
        size_t Size;
    };
    const Program programs[] = {
        {V::Stage::Initialize, Detail::ComputeVcmInitializeDxil,
         sizeof(Detail::ComputeVcmInitializeDxil)},
        {V::Stage::LightWalk, Detail::ComputeVcmLightWalksDxil,
         sizeof(Detail::ComputeVcmLightWalksDxil)},
        {V::Stage::CameraWalk, Detail::ComputeVcmCameraWalksDxil,
         sizeof(Detail::ComputeVcmCameraWalksDxil)},
        {V::Stage::BuildGrid, Detail::ComputeVcmBuildGridDxil,
         sizeof(Detail::ComputeVcmBuildGridDxil)},
        {V::Stage::SortIndex, Detail::ComputeVcmSortIndexDxil,
         sizeof(Detail::ComputeVcmSortIndexDxil)},
        {V::Stage::CameraEstimate, Detail::ComputeVcmCameraEstimateDxil,
         sizeof(Detail::ComputeVcmCameraEstimateDxil)},
        {V::Stage::CameraMerge, Detail::ComputeVcmCameraMergeDxil,
         sizeof(Detail::ComputeVcmCameraMergeDxil)},
        {V::Stage::SplatEstimate, Detail::ComputeVcmSplatEstimateDxil,
         sizeof(Detail::ComputeVcmSplatEstimateDxil)},
        {V::Stage::Commit, Detail::ComputeVcmCommitDxil, sizeof(Detail::ComputeVcmCommitDxil)}};
    for (const Program& program : programs)
    {
        if (!CreatePipeline(program.Bytes, program.Size, VcmPipelines[size_t(program.Stage)],
                            "CreateComputePipelineState(VCM)", error, VcmRoot.Get()))
            return false;
    }
    return true;
}

bool ComputeShaderRayTracingRHI::Impl::RenderVcm(const Scene& scene, const FrameConstants& constants, const RenderSettings& settings,
               const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    namespace V = ComputeVcm;
    if (settings.MaxReflectionBounces > V::MaximumVertices - 3 || settings.Adaptive.Enabled ||
        settings.Transport.RussianRoulette || !settings.ShadowsEnabled ||
        settings.ShadowStrength != 1)
    {
        result.Error = "Compute VCM requires fixed passes/depth, at most 32 reflections, no adaptive "
                       "stopping or roulette, and full visibility.";
        return false;
    }
    if (!ValidateVertexConnectionMergingOptions(settings.Vcm, result.Error))
        return false;
    const Arvo::RayTracing::PreparedEmissionScene emitters = ComputeEmission::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& emitter : emitters.Sources)
        if (!(emitter.Flags & EmitterCastsShadows))
        {
            result.Error = "Compute VCM requires shadow casting on every emitter.";
            return false;
        }
    const Arvo::RayTracing::VertexConnectionMergingOptions& options = settings.Vcm;
    V::DispatchPlan plan;
    if (!V::MakeDispatchPlan(
            {constants.Width, constants.Height, constants.FullWidth, constants.FullHeight,
             constants.TileX, constants.TileY},
            constants.TotalSamples, settings.MaxReflectionBounces + 3, options.LightPathsPerPass,
            options.Seed ^ settings.SamplingSeed, {emitters.Center.X, emitters.Center.Y, emitters.Center.Z}, emitters.Radius,
            uint32_t(emitters.Sources.size()), double(emitters.Radius) * options.InitialRadiusScale,
            options.Alpha, uint32_t(settings.Transport.Mis), settings.Transport.NextEventEstimation,
            {}, plan, result.Error))
        return false;
    const uint64_t sourceBytes = uint64_t(emitters.Sources.size()) * sizeof(PackedEmitter);
    if (!CheckVideoMemory(plan.DeviceBytes + sourceBytes, "Compute VCM buffers", result.Error))
        return false;
    GpuBuffer vertices, metadata, index, splats, film, statistics, error, sources, upload, readback;
    struct Allocation
    {
        GpuBuffer* Buffer;
        uint64_t Bytes;
    };
    const Allocation allocations[] = {
        {&vertices, plan.VertexBytes}, {&metadata, plan.MetadataBytes},
        {&index, plan.IndexBytes},     {&splats, plan.SplatBytes},
        {&film, plan.FilmBytes},       {&statistics, plan.StatisticsBytes},
        {&error, sizeof(uint32_t)}};
    for (const Allocation& allocation : allocations)
        if (!CreateBuffer(*allocation.Buffer, allocation.Bytes, D3D12_HEAP_TYPE_DEFAULT,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error))
            return false;
    constexpr uint64_t ConstantAlignment = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;
    constexpr uint64_t CouplingOffset = MediumConstantOffset, EmptyQueryOffset = CouplingOffset + ConstantAlignment;
    constexpr uint64_t UploadBytes = EmptyQueryOffset + ConstantAlignment;
    const uint64_t counterReadbackBytes = uint64_t(plan.Limits.Transport) * sizeof(V::Statistics);
    const uint64_t readbackBytes = counterReadbackBytes + sizeof(uint32_t);
    static_assert(sizeof(FrameConstants) <= CouplingOffset &&
                  sizeof(V::CouplingControls) <= ConstantAlignment);
    static_assert(sizeof(GroupStatistics) == sizeof(V::Statistics));
    ComPtr<ID3D12Resource> sourceUpload;
    if (!PrepareUpload(sources, emitters.Sources.data(), size_t(sourceBytes), sourceUpload,
                       result.Error) ||
        !CreateBuffer(upload, UploadBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ,
                      D3D12_RESOURCE_FLAG_NONE, result.Error) ||
        !CreateBuffer(readback, readbackBytes, D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, result.Error))
        return false;
    void* mapped = nullptr;
    const D3D12_RANGE noRead{0, 0}, written{0, size_t(UploadBytes)};
    if (!Check(upload.Resource->Map(0, &noRead, &mapped), "Map(VCM constants)", result.Error))
        return false;
    // Keep each subsequent view aligned after the variable-size frame block.
    std::memset(mapped, 0, size_t(UploadBytes));
    std::memcpy(mapped, &constants, sizeof(constants));
    std::memcpy(static_cast<uint8_t*>(mapped) + CouplingOffset, &plan.Coupling,
                sizeof(plan.Coupling));
    upload.Resource->Unmap(0, &written);
    if (cancellation() || !BeginCommands(result.Error))
        return false;
    ClearInstanceError();
    if (sources.Resource)
    {
        CommandList->CopyBufferRegion(sources.Resource.Get(), 0, sourceUpload.Get(), 0, sourceBytes);
        Transition(sources, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    // Error initialization is a separate ordered command, so no shader
    // lane can clear a failure reported concurrently by another lane.
    Transition(error, D3D12_RESOURCE_STATE_COPY_DEST);
    CommandList->CopyBufferRegion(error.Resource.Get(), 0, upload.Resource.Get(), EmptyQueryOffset,
                                  sizeof(uint32_t));
    Transition(error, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!ExecuteCommands(result.Error))
        return false;
    sourceUpload.Reset();
    D3D12_DESCRIPTOR_HEAP_DESC heapDescription{};
    heapDescription.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDescription.NumDescriptors = V::DescriptorCount;
    heapDescription.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (!Check(Device->CreateDescriptorHeap(&heapDescription, IID_PPV_ARGS(&heap)),
               "CreateDescriptorHeap(VCM)", result.Error))
        return false;
    CreateRawSrv(0, Nodes, heap.Get());
    CreateStructuredSrv(1, PrimitiveRefs, PrimitiveRefCount, sizeof(PackedPrimitiveRef), heap.Get());
    CreateStructuredSrv(2, Triangles, TriangleCount, sizeof(PackedTriangle), heap.Get());
    CreateStructuredSrv(3, Spheres, SphereCount, sizeof(PackedSphere), heap.Get());
    CreateStructuredSrv(4, Materials, MaterialCount, sizeof(PackedMaterial), heap.Get());
    CreateStructuredSrv(5, sources, uint32_t(emitters.Sources.size()), sizeof(PackedEmitter),
                        heap.Get());
    CreateStructuredSrv(6, TextureDescriptors, TextureCount,
                        sizeof(Detail::PackedRayTextureDescriptor), heap.Get());
    CreateStructuredSrv(7, TextureTexels, TextureTexelCount, sizeof(uint32_t), heap.Get());
    CreateStructuredSrv(8, Instances, InstanceCount, sizeof(ComputeInstances::Instance), heap.Get());
    CreateStructuredSrv(9, InstanceNodes, InstanceNodeCount, sizeof(ComputeInstances::Node),
                        heap.Get());
    constexpr uint32_t OutputBase = V::SceneDescriptors;
    GpuBuffer unusedCouplingOutput;
    CreateStructuredUav(OutputBase, vertices, plan.VertexCount, sizeof(V::PathVertex), heap.Get());
    CreateStructuredUav(OutputBase + 1, metadata, plan.MetadataCount, sizeof(V::Path), heap.Get());
    // u2/t11 belong to the standalone coupling probe. Frame kernels bind
    // a null output descriptor and a readable zero query, never dispatching it.
    CreateStructuredUav(OutputBase + 2, unusedCouplingOutput, 1, sizeof(V::Contribution), heap.Get());
    CreateStructuredUav(OutputBase + 3, statistics, plan.MetadataCount, sizeof(V::Statistics),
                        heap.Get());
    CreateStructuredUav(OutputBase + 4, index, plan.Frame.IndexCapacity, sizeof(V::IndexEntry),
                        heap.Get());
    CreateStructuredUav(OutputBase + 5, film, plan.Pixels, sizeof(V::FilmPixel), heap.Get());
    CreateRawUav(OutputBase + 6, InstanceError, 1, heap.Get());
    CreateRawUav(OutputBase + 7, error, 1, heap.Get());
    CreateStructuredUav(OutputBase + 8, splats, plan.Frame.IndexCapacity, sizeof(V::Splat),
                        heap.Get());
    CreateStructuredUav(OutputBase + 9, Accumulation, plan.Pixels, sizeof(Vec4), heap.Get());
    CreateStructuredUav(OutputBase + 10, SampleCounts, plan.Pixels, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(OutputBase + 11, SampleTargets, plan.Pixels, sizeof(uint32_t), heap.Get());
    struct ExecuteCallable
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        RenderResult& result;
        ComPtr<ID3D12DescriptorHeap>& heap;
        const uint32_t& OutputBase;
        GpuBuffer& upload;
        const uint64_t& EmptyQueryOffset;
        const uint64_t& CouplingOffset;
        const Allocation (&allocations)[7];
        GpuBuffer& statistics;
        GpuBuffer& readback;
        GpuBuffer& error;
        const uint64_t& counterReadbackBytes;
        const uint64_t& readbackBytes;

        bool operator()(const V::Dispatch& command) const
        {
            if (cancellation() || !capturedOwner->BeginCommands(result.Error))
                return false;
            ID3D12DescriptorHeap* heaps[] = {heap.Get()};
            capturedOwner->CommandList->SetDescriptorHeaps(1, heaps);
            capturedOwner->CommandList->SetComputeRootSignature(capturedOwner->VcmRoot.Get());
            D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
            capturedOwner->CommandList->SetComputeRootDescriptorTable(0, handle);
            handle.ptr += uint64_t(OutputBase) * capturedOwner->DescriptorSize;
            capturedOwner->CommandList->SetComputeRootDescriptorTable(1, handle);
            const D3D12_GPU_VIRTUAL_ADDRESS address = upload.Resource->GetGPUVirtualAddress();
            capturedOwner->CommandList->SetComputeRootConstantBufferView(2, address);
            capturedOwner->CommandList->SetComputeRoot32BitConstants(3, sizeof(command.Walk) / sizeof(uint32_t),
                                                      &command.Walk, 0);
            capturedOwner->CommandList->SetComputeRootShaderResourceView(4, address + EmptyQueryOffset);
            capturedOwner->CommandList->SetComputeRootConstantBufferView(5, address + CouplingOffset);
            capturedOwner->CommandList->SetComputeRoot32BitConstants(6, sizeof(command.Frame) / sizeof(uint32_t),
                                                      &command.Frame, 0);
            capturedOwner->CommandList->SetPipelineState(capturedOwner->VcmPipelines[size_t(command.Program)].Get());
            capturedOwner->CommandList->Dispatch((command.Threads + V::WalkThreads - 1) / V::WalkThreads, 1, 1);
            for (const Allocation& allocation : allocations)
                capturedOwner->UavBarrier(*allocation.Buffer);
            capturedOwner->UavBarrier(capturedOwner->Accumulation);
            capturedOwner->UavBarrier(capturedOwner->SampleCounts);
            capturedOwner->UavBarrier(capturedOwner->SampleTargets);
            if (command.StatisticsCount)
            {
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_COPY_SOURCE);
                capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), 0, statistics.Resource.Get(),
                                              uint64_t(command.StatisticsBegin) * sizeof(V::Statistics),
                                              uint64_t(command.StatisticsCount) * sizeof(V::Statistics));
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_COPY_SOURCE);
            capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), counterReadbackBytes,
                                          error.Resource.Get(), 0, sizeof(uint32_t));
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            capturedOwner->CopyInstanceError();
            // This wait also retires resources when cancellation arrives
            // during the dispatch; the planner then stops before the next one.
            if (!capturedOwner->ExecuteCommands(result.Error) || !capturedOwner->CheckInstanceError(result.Error))
            {
                result.Error = "Compute VCM stage " + std::to_string(uint32_t(command.Program)) +
                    " pass " + std::to_string(command.Walk.Pass) + " work " +
                    std::to_string(command.Frame.WorkBegin) + "+" +
                    std::to_string(command.Frame.WorkCount) + " camera prefix " +
                    std::to_string(command.Frame.CameraPrefix) + ": " + result.Error;
                return false;
            }
            void* data = nullptr;
            const D3D12_RANGE read{0, size_t(readbackBytes)}, noWrite{0, 0};
            if (!capturedOwner->Check(readback.Resource->Map(0, &read, &data), "Map(VCM diagnostics)", result.Error))
                return false;
            uint32_t flags;
            std::memcpy(&flags, static_cast<const uint8_t*>(data) + counterReadbackBytes, sizeof(flags));
            const Arvo::RayTracing::GroupStatistics* counters = static_cast<const GroupStatistics*>(data);
            for (uint32_t row = 0; row < command.StatisticsCount; ++row)
            {
                result.Statistics.PrimaryRays += counters[row].PrimaryRays.Value();
                result.Statistics.ShadowRays += counters[row].ShadowRays.Value();
                result.Statistics.ReflectionRays += counters[row].ReflectionRays.Value();
                result.Statistics.PrimitiveTests += counters[row].PrimitiveTests.Value();
            }
            readback.Resource->Unmap(0, &noWrite);
            if (flags)
                result.Error =
                    "Compute VCM encountered invalid configuration, indexing or nonfinite transport "
                    "in pass " +
                    std::to_string(command.Walk.Pass) + ".";
            return flags == 0;
        }
    };
    const ExecuteCallable execute{this, cancellation, result, heap, OutputBase, upload, EmptyQueryOffset, CouplingOffset, allocations, statistics, readback, error, counterReadbackBytes, readbackBytes};
    return V::RunDispatchPlan(plan, cancellation, execute);
}

bool ComputeShaderRayTracingRHI::Impl::EnsureMetropolisPipelines(std::string& error) const
{
    if (!MetropolisRoot &&
        !Check(Device->CreateRootSignature(0, Detail::ComputeMetropolisRootSignature,
                                           sizeof(Detail::ComputeMetropolisRootSignature),
                                           IID_PPV_ARGS(&MetropolisRoot)),
               "CreateRootSignature(MLT)", error))
        return false;
    return CreatePipeline(Detail::ComputeMetropolisBootstrapDxil,
                          sizeof(Detail::ComputeMetropolisBootstrapDxil), MetropolisBootstrap,
                          "CreateComputePipelineState(MLT bootstrap)", error, MetropolisRoot.Get()) &&
           CreatePipeline(Detail::ComputeMetropolisDistributionDxil,
                          sizeof(Detail::ComputeMetropolisDistributionDxil), MetropolisDistribution,
                          "CreateComputePipelineState(MLT distribution)", error,
                          MetropolisRoot.Get()) &&
           CreatePipeline(Detail::ComputeMetropolisInitializeDxil,
                          sizeof(Detail::ComputeMetropolisInitializeDxil), MetropolisInitialize,
                          "CreateComputePipelineState(MLT initialization)", error,
                          MetropolisRoot.Get()) &&
           CreatePipeline(Detail::ComputeMetropolisMutateDxil,
                          sizeof(Detail::ComputeMetropolisMutateDxil), MetropolisMutate,
                          "CreateComputePipelineState(MLT mutations)", error, MetropolisRoot.Get()) &&
           CreatePipeline(Detail::ComputeMetropolisClearDxil,
                          sizeof(Detail::ComputeMetropolisClearDxil), MetropolisClear,
                          "CreateComputePipelineState(MLT clear)", error, MetropolisRoot.Get()) &&
           CreatePipeline(Detail::ComputeMetropolisCommitDxil,
                          sizeof(Detail::ComputeMetropolisCommitDxil), MetropolisCommit,
                          "CreateComputePipelineState(MLT film)", error, MetropolisRoot.Get());
}

bool ComputeShaderRayTracingRHI::Impl::RenderMetropolis(const Scene& scene, const FrameConstants& constants,
                      const RenderSettings& settings, const Detail::CancellationProbe& cancellation,
                      RenderResult& result) const
{
    if (settings.MaxReflectionBounces > ComputeMlt::MaximumReflections || settings.Adaptive.Enabled ||
        !settings.ShadowsEnabled || settings.ShadowStrength != 1)
    {
        result.Error = "Compute MLT requires bounded depth, fixed mutation budgets and full physical "
                       "visibility.";
        return false;
    }
    const Arvo::RayTracing::PreparedEmissionScene emitters = ComputeEmission::PrepareEmitters(scene);
    for (const Arvo::RayTracing::PackedEmitter& source : emitters.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "Compute MLT requires shadow casting on every emitter.";
            return false;
        }
    const Arvo::RayTracing::MetropolisOptions& options = settings.Metropolis;
    const uint32_t pixels = constants.Width * constants.Height;
    const uint32_t fullPixels = constants.FullWidth * constants.FullHeight;
    const uint32_t chainCount = std::min(options.ChainCount, fullPixels);
    const uint32_t capacity = std::max(chainCount, ComputeMlt::BootstrapBatch);
    const uint64_t statisticsBytes = uint64_t(capacity) * sizeof(GroupStatistics);
    const uint64_t readbackBytes = statisticsBytes + sizeof(uint32_t);
    GpuBuffer sources, chains, primary, bootstrap, cdf, distribution, pass, statistics, error,
        readback, frame;
    struct Allocation
    {
        GpuBuffer* Buffer;
        uint64_t Bytes;
    };
    const Allocation allocations[] = {
        {&chains, uint64_t(chainCount) * sizeof(ComputeMlt::Chain)},
        {&primary, uint64_t(chainCount) * sizeof(ComputeMlt::Primary)},
        {&bootstrap, uint64_t(options.BootstrapSamples) * sizeof(ComputeMlt::PathValue)},
        {&cdf, uint64_t(options.BootstrapSamples) * sizeof(double)},
        {&distribution, 2 * sizeof(double)},
        {&pass, uint64_t(pixels) * sizeof(Vec4)},
        {&statistics, statisticsBytes},
        {&error, sizeof(uint32_t)}};
    uint64_t memory = emitters.Sources.size() * sizeof(PackedEmitter);
    for (const Allocation& allocation : allocations)
        memory += allocation.Bytes;
    if (!CheckVideoMemory(memory, "Compute MLT buffers", result.Error))
        return false;
    for (const Allocation& allocation : allocations)
        if (!CreateBuffer(*allocation.Buffer, allocation.Bytes, D3D12_HEAP_TYPE_DEFAULT,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, result.Error))
            return false;
    ComPtr<ID3D12Resource> staging;
    if (!PrepareUpload(sources, emitters.Sources.data(),
                       emitters.Sources.size() * sizeof(PackedEmitter), staging, result.Error) ||
        !CreateBuffer(readback, readbackBytes, D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, result.Error) ||
        !CreateBuffer(frame, MediumConstantOffset, D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, result.Error))
        return false;
    void* mapped = nullptr;
    const D3D12_RANGE noRead{0, 0}, written{0, sizeof(constants)};
    if (!Check(frame.Resource->Map(0, &noRead, &mapped), "Map(MLT frame)", result.Error))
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
    description.NumDescriptors = ComputeMlt::DescriptorCount;
    description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
               "CreateDescriptorHeap(MLT)", result.Error))
        return false;
    CreateRawSrv(0, Nodes, heap.Get());
    CreateStructuredSrv(1, PrimitiveRefs, PrimitiveRefCount, sizeof(PackedPrimitiveRef), heap.Get());
    CreateStructuredSrv(2, Triangles, TriangleCount, sizeof(PackedTriangle), heap.Get());
    CreateStructuredSrv(3, Spheres, SphereCount, sizeof(PackedSphere), heap.Get());
    CreateStructuredSrv(4, Materials, MaterialCount, sizeof(PackedMaterial), heap.Get());
    CreateStructuredSrv(5, sources, uint32_t(emitters.Sources.size()), sizeof(PackedEmitter),
                        heap.Get());
    CreateStructuredSrv(6, TextureDescriptors, TextureCount,
                        sizeof(Detail::PackedRayTextureDescriptor), heap.Get());
    CreateStructuredSrv(7, TextureTexels, TextureTexelCount, sizeof(uint32_t), heap.Get());
    CreateStructuredSrv(8, Instances, InstanceCount, sizeof(ComputeInstances::Instance), heap.Get());
    CreateStructuredSrv(9, InstanceNodes, InstanceNodeCount, sizeof(ComputeInstances::Node),
                        heap.Get());
    constexpr uint32_t output = ComputeMlt::SceneDescriptors;
    CreateStructuredUav(output, Accumulation, pixels, sizeof(Vec4), heap.Get());
    CreateStructuredUav(output + 1, SampleCounts, pixels, sizeof(uint32_t), heap.Get());
    CreateRawUav(output + 2, pass, uint32_t(pass.Size / sizeof(uint32_t)), heap.Get());
    CreateStructuredUav(output + 3, statistics, capacity, sizeof(GroupStatistics), heap.Get());
    CreateStructuredUav(output + 4, SampleTargets, pixels, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(output + 5, chains, chainCount, sizeof(ComputeMlt::Chain), heap.Get());
    CreateRawUav(output + 6, InstanceError, 1, heap.Get());
    CreateRawUav(output + 7, error, 1, heap.Get());
    CreateStructuredUav(output + 8, primary, chainCount, sizeof(ComputeMlt::Primary), heap.Get());
    CreateStructuredUav(output + 9, bootstrap, options.BootstrapSamples,
                        sizeof(ComputeMlt::PathValue), heap.Get());
    CreateStructuredUav(output + 10, cdf, options.BootstrapSamples, sizeof(double), heap.Get());
    CreateStructuredUav(output + 11, distribution, 1, 2 * sizeof(double), heap.Get());
    ComputeMlt::Controls controls{{emitters.Center.X, emitters.Center.Y, emitters.Center.Z},
                                  emitters.Radius,
                                  uint32_t(emitters.Sources.size()),
                                  options.BootstrapSamples,
                                  chainCount,
                                  options.Seed ^ settings.SamplingSeed,
                                  0,
                                  0,
                                  options.LargeStepProbability,
                                  options.MutationScale};
    struct DispatchCallable4
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        RenderResult& result;
        ComPtr<ID3D12DescriptorHeap>& heap;
        const uint32_t& output;
        GpuBuffer& frame;
        ComputeMlt::Controls& controls;
        const Allocation (&allocations)[8];
        GpuBuffer& statistics;
        GpuBuffer& readback;
        GpuBuffer& error;
        const uint64_t& statisticsBytes;
        const uint64_t& readbackBytes;

        bool operator()(const char* stage, ID3D12PipelineState* pipeline, uint32_t groupsX, uint32_t groupsY,
                                  uint32_t count) const
        {
            if (cancellation() || !capturedOwner->BeginCommands(result.Error))
                return false;
            ID3D12DescriptorHeap* heaps[] = {heap.Get()};
            capturedOwner->CommandList->SetDescriptorHeaps(1, heaps);
            capturedOwner->CommandList->SetComputeRootSignature(capturedOwner->MetropolisRoot.Get());
            D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
            capturedOwner->CommandList->SetComputeRootDescriptorTable(0, handle);
            handle.ptr += uint64_t(output) * capturedOwner->DescriptorSize;
            capturedOwner->CommandList->SetComputeRootDescriptorTable(1, handle);
            capturedOwner->CommandList->SetComputeRootConstantBufferView(2, frame.Resource->GetGPUVirtualAddress());
            capturedOwner->CommandList->SetComputeRoot32BitConstants(3, sizeof(controls) / sizeof(uint32_t), &controls,
                                                      0);
            capturedOwner->CommandList->SetPipelineState(pipeline);
            capturedOwner->CommandList->Dispatch(groupsX, groupsY, 1);
            // Publish the CDF, persistent chain and film splats before a later
            // stage consumes them. No cross-wave locks or host path evaluation.
            for (const Allocation& allocation : allocations)
                capturedOwner->UavBarrier(*allocation.Buffer);
            capturedOwner->UavBarrier(capturedOwner->Accumulation);
            capturedOwner->UavBarrier(capturedOwner->SampleCounts);
            capturedOwner->UavBarrier(capturedOwner->SampleTargets);
            if (count)
            {
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_COPY_SOURCE);
                capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), 0, statistics.Resource.Get(), 0,
                                              uint64_t(count) * sizeof(GroupStatistics));
                capturedOwner->Transition(statistics, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_COPY_SOURCE);
            capturedOwner->CommandList->CopyBufferRegion(readback.Resource.Get(), statisticsBytes, error.Resource.Get(),
                                          0, sizeof(uint32_t));
            capturedOwner->Transition(error, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            capturedOwner->CopyInstanceError();
            if (!capturedOwner->ExecuteCommands(result.Error) || !capturedOwner->CheckInstanceError(result.Error))
            {
                const std::string interval =
                    pipeline == capturedOwner->MetropolisMutate.Get() || pipeline == capturedOwner->MetropolisBootstrap.Get()
                        ? " (work " + std::to_string(controls.Begin) + "+" +
                              std::to_string(controls.Count) + ")"
                        : "";
                result.Error = std::string("Compute MLT ") + stage + interval + ": " + result.Error;
                return false;
            }
            void* data = nullptr;
            const D3D12_RANGE range{0, size_t(readbackBytes)}, noWrite{0, 0};
            if (!capturedOwner->Check(readback.Resource->Map(0, &range, &data), "Map(MLT readback)", result.Error))
                return false;
            uint32_t flags;
            std::memcpy(&flags, static_cast<const uint8_t*>(data) + statisticsBytes, sizeof(flags));
            const Arvo::RayTracing::GroupStatistics* rows = static_cast<const GroupStatistics*>(data);
            for (uint32_t index = 0; index < count; ++index)
            {
                result.Statistics.PrimaryRays += rows[index].PrimaryRays.Value();
                result.Statistics.ShadowRays += rows[index].ShadowRays.Value();
                result.Statistics.ReflectionRays += rows[index].ReflectionRays.Value();
                result.Statistics.PrimitiveTests += rows[index].PrimitiveTests.Value();
            }
            readback.Resource->Unmap(0, &noWrite);
            if (flags)
                result.Error = "Compute MLT encountered invalid or nonfinite path/film arithmetic.";
            return flags == 0;
        }
    };
    const DispatchCallable4 dispatch{this, cancellation, result, heap, output, frame, controls, allocations, statistics, readback, error, statisticsBytes, readbackBytes};
    struct GroupsCallable
    {
        unsigned int operator()(uint32_t lanes) const
        {
            return (lanes + ComputeMlt::ThreadsPerGroup - 1) / ComputeMlt::ThreadsPerGroup;
        }
    };
    const GroupsCallable groups{};
    const uint32_t filmX =
        (constants.Width + ComputeMlt::FilmGroupWidth - 1) / ComputeMlt::FilmGroupWidth;
    const uint32_t filmY =
        (constants.Height + ComputeMlt::FilmGroupWidth - 1) / ComputeMlt::FilmGroupWidth;
    if (!dispatch("clear", MetropolisClear.Get(), filmX, filmY, 0))
        return false;
    for (uint32_t begin = 0; begin < options.BootstrapSamples; begin += ComputeMlt::BootstrapBatch)
    {
        controls.Begin = begin;
        controls.Count = std::min(ComputeMlt::BootstrapBatch, options.BootstrapSamples - begin);
        if (!dispatch("bootstrap", MetropolisBootstrap.Get(), groups(controls.Count), 1, controls.Count))
            return false;
    }
    if (!dispatch("distribution", MetropolisDistribution.Get(), 1, 1, 0) ||
        !dispatch("initialize", MetropolisInitialize.Get(), groups(chainCount), 1, 0))
        return false;
    const uint32_t quota = (fullPixels + chainCount - 1) / chainCount;
    for (uint32_t passIndex = 0; passIndex < constants.TotalSamples; ++passIndex)
    {
        if (passIndex && !dispatch("clear", MetropolisClear.Get(), filmX, filmY, 0))
            return false;
        for (uint32_t begin = 0; begin < quota; begin += ComputeMlt::MutationBatch)
        {
            controls.Begin = begin;
            controls.Count = std::min(ComputeMlt::MutationBatch, quota - begin);
            if (!dispatch("mutate", MetropolisMutate.Get(), groups(chainCount), 1, chainCount))
                return false;
        }
        if (!dispatch("commit", MetropolisCommit.Get(), filmX, filmY, 0))
            return false;
    }
    return true;
}
