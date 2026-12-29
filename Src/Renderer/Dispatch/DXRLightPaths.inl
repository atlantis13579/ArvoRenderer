// Native DXR dispatch. Included after DxrRayTracingRHI::Impl in DxrRayTracingRHI.cpp.

bool DxrRayTracingRHI::Impl::DispatchBidirectional(const PreparedEmissionScene& emission, const GpuConstants& constants,
                           ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList4* commands,
                           ID3D12Resource* shaderTable, const InstanceResources& instances,
                           const std::function<void()>& bindScene,
                           const Detail::CancellationProbe& cancellation, std::string& error) const
{
    const uint32_t fullPixels = constants.FullWidth * constants.FullHeight;
    const uint32_t capacity = std::min(DxrBdpt::BatchCapacity, fullPixels);
    const uint64_t vertexBytes = uint64_t(capacity) * DxrBdpt::SubpathsPerPair *
                                 DxrBdpt::MaximumVertices * sizeof(DxrBdpt::Vertex);
    constexpr uint64_t PassPixelBytes = DxrBdpt::PassPixelBytes;
    const uint64_t passBytes = uint64_t(constants.Width) * constants.Height * PassPixelBytes;
    ComPtr<ID3D12Resource> sources, vertices, pass, failures, readback;
    if (!CreateUploadBuffer(emission.Sources.data(), emission.Sources.size() * sizeof(PackedEmitter),
                            sources, error) ||
        !CreateBuffer(vertexBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, vertices, error) ||
        !CreateBuffer(passBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, pass, error) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, failures, error) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    DxrBdpt::Controls controls{{emission.Center.X, emission.Center.Y, emission.Center.Z},
                               emission.Radius,
                               uint32_t(emission.Sources.size()),
                               0,
                               0,
                               DxrBdpt::ClearPass};
    struct ResetCallable
    {
        ID3D12CommandAllocator *& allocator;
        ID3D12GraphicsCommandList4 *& commands;
        std::string& error;
        const std::function<void ()>& bindScene;

        bool operator()() const
        {
            HRESULT result = allocator->Reset();
            if (SUCCEEDED(result))
                result = commands->Reset(allocator, nullptr);
            if (FAILED(result))
            {
                error = HResultMessage("Resetting DXR BDPT commands", result);
                return false;
            }
            bindScene();
            return true;
        }
    };
    ResetCallable reset{allocator, commands, error, bindScene};
    struct DispatchCallable5
    {
        const Impl* capturedOwner;
        DxrBdpt::Controls& controls;
        ID3D12GraphicsCommandList4 *& commands;
        ComPtr<ID3D12Resource>& sources;
        ComPtr<ID3D12Resource>& vertices;
        ComPtr<ID3D12Resource>& pass;
        ComPtr<ID3D12Resource>& failures;
        ID3D12Resource *& shaderTable;
        ComPtr<ID3D12Resource>& readback;
        const InstanceResources& instances;
        std::string& error;
        ResetCallable& reset;

        bool operator()(uint32_t stage, uint32_t width, uint32_t height) const
        {
            controls.Stage = stage;
            commands->SetComputeRootShaderResourceView(DxrBdpt::EmitterRoot,
                                                       sources->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrBdpt::VerticesRoot,
                                                        vertices->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrBdpt::PassRoot, pass->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrBdpt::ErrorRoot,
                                                        failures->GetGPUVirtualAddress());
            commands->SetComputeRoot32BitConstants(DxrBdpt::ControlsRoot,
                                                   sizeof(controls) / sizeof(uint32_t), &controls, 0);
            D3D12_DISPATCH_RAYS_DESC description = capturedOwner->MakeDispatch(shaderTable, width, height);
            commands->DispatchRays(&description);
            // Publish splats, path scratch, film and counters before the next
            // stage. Each trace dispatch owns disjoint path scratch records.
            const D3D12_RESOURCE_BARRIER barriers[] = {
                UavBarrier(nullptr),
                TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE)};
            commands->ResourceBarrier(UINT(std::size(barriers)), barriers);
            commands->CopyResource(readback.Get(), failures.Get());
            const D3D12_RESOURCE_BARRIER restoreError = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restoreError);
            capturedOwner->CopyInstanceError(commands, instances);
            const D3D12_RESOURCE_BARRIER restoreInstances =
                TransitionBarrier(instances.Error.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restoreInstances);
            HRESULT result = commands->Close();
            if (FAILED(result))
            {
                error = HResultMessage("Closing DXR BDPT commands", result);
                return false;
            }
            if (!capturedOwner->ExecuteAndWait(commands, error) || !capturedOwner->CheckInstanceError(instances, error))
                return false;
            void* mapped = nullptr;
            const D3D12_RANGE read{0, sizeof(uint32_t)}, noWrite{0, 0};
            result = readback->Map(0, &read, &mapped);
            if (FAILED(result))
            {
                error = HResultMessage("Mapping DXR BDPT numerical status", result);
                return false;
            }
            uint32_t status;
            std::memcpy(&status, mapped, sizeof(status));
            readback->Unmap(0, &noWrite);
            if (status)
            {
                error = "DXR BDPT encountered nonfinite path or film arithmetic.";
                return false;
            }
            return reset();
        }
    };
    DispatchCallable5 dispatch{this, controls, commands, sources, vertices, pass, failures, shaderTable, readback, instances, error, reset};
    // Cropped jobs still launch every global light path. The sensor walk
    // is omitted outside the tile, but incoming lens splats are retained.
    // No partly accumulated pass is exposed when cancellation interrupts.
    for (uint32_t sample = 0; sample < constants.SamplesPerPixel; ++sample)
    {
        if (cancellation())
            return false;
        controls.SampleIndex = sample;
        if (!dispatch(DxrBdpt::ClearPass, constants.Width, constants.Height))
            return false;
        for (uint32_t begin = 0; begin < fullPixels; begin += capacity)
        {
            if (cancellation())
                return false;
            controls.FirstPath = begin;
            if (!dispatch(DxrBdpt::ConnectPaths, std::min(capacity, fullPixels - begin), 1))
                return false;
        }
        if (cancellation())
            return false;
        if (!dispatch(DxrBdpt::CommitPass, constants.Width, constants.Height))
            return false;
    }
    return true;
}

bool DxrRayTracingRHI::Impl::DispatchMetropolis(const PreparedEmissionScene& emission, const GpuConstants& constants,
                        const MetropolisOptions& options, ID3D12CommandAllocator* allocator,
                        ID3D12GraphicsCommandList4* commands, ID3D12Resource* shaderTable,
                        const InstanceResources& instances, const std::function<void()>& bindScene,
                        const Detail::CancellationProbe& cancellation, std::string& error) const
{
    const uint32_t fullPixels = constants.FullWidth * constants.FullHeight;
    const uint32_t chains = std::min(options.ChainCount, fullPixels);
    constexpr uint32_t PassPixelBytes = sizeof(float) * 4;
    const uint64_t passBytes = uint64_t(constants.Width) * constants.Height * PassPixelBytes;
    ComPtr<ID3D12Resource> emitters, arena, pass, failures, readback;
    if (!CreateUploadBuffer(emission.Sources.data(), emission.Sources.size() * sizeof(PackedEmitter),
                            emitters, error) ||
        !CreateBuffer(DxrMlt::ArenaBytes(chains, options.BootstrapSamples), D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, arena, error) ||
        !CreateBuffer(passBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, pass, error) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, failures, error) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    DxrMlt::Controls controls{};
    controls.Center[0] = emission.Center.X;
    controls.Center[1] = emission.Center.Y;
    controls.Center[2] = emission.Center.Z;
    controls.Radius = emission.Radius;
    controls.EmitterCount = uint32_t(emission.Sources.size());
    controls.BootstrapCount = options.BootstrapSamples;
    controls.ChainCount = chains;
    controls.Seed = options.Seed ^ constants.SamplingSeed;
    controls.LargeStepProbability = options.LargeStepProbability;
    controls.MutationScale = options.MutationScale;
    struct ResetCallable2
    {
        ID3D12CommandAllocator *& allocator;
        ID3D12GraphicsCommandList4 *& commands;
        std::string& error;
        const std::function<void ()>& bindScene;

        bool operator()() const
        {
            HRESULT result = allocator->Reset();
            if (SUCCEEDED(result))
                result = commands->Reset(allocator, nullptr);
            if (FAILED(result))
            {
                error = HResultMessage("Resetting DXR MLT commands", result);
                return false;
            }
            bindScene();
            return true;
        }
    };
    ResetCallable2 reset{allocator, commands, error, bindScene};
    struct DispatchCallable6
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        DxrMlt::Controls& controls;
        ID3D12GraphicsCommandList4 *& commands;
        ComPtr<ID3D12Resource>& emitters;
        ComPtr<ID3D12Resource>& arena;
        ComPtr<ID3D12Resource>& pass;
        ComPtr<ID3D12Resource>& failures;
        ID3D12Resource *& shaderTable;
        ComPtr<ID3D12Resource>& readback;
        const InstanceResources& instances;
        std::string& error;
        ResetCallable2& reset;

        bool operator()(uint32_t stage, uint32_t width, uint32_t height) const
        {
            if (cancellation())
                return false;
            controls.Stage = stage;
            commands->SetComputeRootShaderResourceView(DxrMlt::EmitterRoot,
                                                       emitters->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrMlt::ArenaRoot, arena->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrMlt::PassRoot, pass->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrMlt::ErrorRoot,
                                                        failures->GetGPUVirtualAddress());
            commands->SetComputeRoot32BitConstants(DxrMlt::ControlsRoot,
                                                   sizeof(controls) / sizeof(uint32_t), &controls, 0);
            D3D12_DISPATCH_RAYS_DESC description = capturedOwner->MakeDispatch(shaderTable, width, height);
            commands->DispatchRays(&description);
            // The arena contains disjoint chain records. A global UAV barrier
            // publishes both chain state and colliding film splats between stages.
            const D3D12_RESOURCE_BARRIER barriers[] = {
                UavBarrier(nullptr),
                TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE)};
            commands->ResourceBarrier(UINT(std::size(barriers)), barriers);
            commands->CopyResource(readback.Get(), failures.Get());
            const D3D12_RESOURCE_BARRIER restoreError = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restoreError);
            capturedOwner->CopyInstanceError(commands, instances);
            const D3D12_RESOURCE_BARRIER restoreInstances =
                TransitionBarrier(instances.Error.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restoreInstances);
            HRESULT result = commands->Close();
            if (FAILED(result))
            {
                error = HResultMessage("Closing DXR MLT commands", result);
                return false;
            }
            if (!capturedOwner->ExecuteAndWait(commands, error) || !capturedOwner->CheckInstanceError(instances, error))
                return false;
            void* mapped = nullptr;
            const D3D12_RANGE read{0, sizeof(uint32_t)}, noWrite{0, 0};
            result = readback->Map(0, &read, &mapped);
            if (FAILED(result))
            {
                error = HResultMessage("Mapping DXR MLT numerical status", result);
                return false;
            }
            uint32_t status;
            std::memcpy(&status, mapped, sizeof(status));
            readback->Unmap(0, &noWrite);
            if (status)
            {
                error = "DXR MLT encountered invalid path, state or film arithmetic.";
                return false;
            }
            return reset();
        }
    };
    DispatchCallable6 dispatch{this, cancellation, controls, commands, emitters, arena, pass, failures, shaderTable, readback, instances, error, reset};
    if (!dispatch(DxrMlt::Clear, constants.Width, constants.Height))
        return false;
    for (uint32_t first = 0; first < options.BootstrapSamples; first += DxrMlt::BootstrapBatch)
    {
        controls.Begin = first;
        controls.Count = std::min(DxrMlt::BootstrapBatch, options.BootstrapSamples - first);
        if (!dispatch(DxrMlt::Bootstrap, controls.Count, 1))
            return false;
    }
    if (!dispatch(DxrMlt::Distribution, 1, 1) || !dispatch(DxrMlt::Initialize, chains, 1))
        return false;
    // Every crop replays the global bootstrap and chains, then accepts
    // only splats landing in its film. A sample is one complete mutation
    // pass, not one deposit; Welford moments include zero-valued pixels.
    const uint32_t maximumChainSteps = fullPixels / chains + (fullPixels % chains != 0);
    for (uint32_t sample = 0; sample < constants.SamplesPerPixel; ++sample)
    {
        controls.PassIndex = sample;
        if (sample && !dispatch(DxrMlt::Clear, constants.Width, constants.Height))
            return false;
        for (uint32_t first = 0; first < maximumChainSteps; first += DxrMlt::MutationBatch)
        {
            controls.Begin = first;
            controls.Count = std::min(DxrMlt::MutationBatch, maximumChainSteps - first);
            if (!dispatch(DxrMlt::Mutate, chains, 1))
                return false;
        }
        if (!dispatch(DxrMlt::Commit, constants.Width, constants.Height))
            return false;
    }
    return true;
}

bool DxrRayTracingRHI::Impl::DispatchVcm(const PreparedEmissionScene& emission, const GpuConstants& constants,
                 const RenderSettings& settings, ID3D12CommandAllocator* allocator,
                 ID3D12GraphicsCommandList4* commands, ID3D12Resource* shaderTable,
                 const InstanceResources& instances, const std::function<void()>& bindScene,
                 const Detail::CancellationProbe& cancellation, RenderStatistics& totals,
                 std::string& error) const
{
    namespace V = DxrVcm;
    V::DispatchPlan plan;
    if (!V::PlanDispatch(constants.Width, constants.Height, constants.FullWidth, constants.FullHeight,
                         settings.Vcm.LightPathsPerPass, constants.MaxReflectionBounces, plan, error))
        return false;
    constexpr uint64_t ControlAlignment = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;
    constexpr uint64_t WalkOffset = 0, CouplingOffset = ControlAlignment, FrameOffset = 2 * ControlAlignment;
    constexpr uint64_t ControlBytes = 3 * ControlAlignment;
    constexpr uint64_t StatisticsBytes = V::TransportBatch * sizeof(V::WalkStatistics);
    constexpr uint64_t ReadbackStatisticsOffset = sizeof(uint32_t);
    static_assert(sizeof(V::WalkControls) <= ControlAlignment && sizeof(V::CouplingControls) <= ControlAlignment &&
                  sizeof(V::FrameControls) <= ControlAlignment, "VCM control blocks must not overlap.");
    const std::array<uint8_t, ControlBytes> initialControls{};
    const V::CouplingQuery unusedQuery{};
    ComPtr<ID3D12Resource> sources, controls, queries, contributions, vertices, paths, failures;
    ComPtr<ID3D12Resource> statistics, index, pixels, splats, readback;
    struct UavCallable
    {
        const Impl* capturedOwner;
        std::string& error;

        bool operator()(uint64_t bytes, ComPtr<ID3D12Resource>& buffer) const
        {
            return capturedOwner->CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, buffer, error);
        }
    };
    UavCallable uav{this, error};
    if (!CreateUploadBuffer(emission.Sources.data(), emission.Sources.size() * sizeof(PackedEmitter), sources, error) ||
        !CreateUploadBuffer(initialControls.data(), initialControls.size(), controls, error) ||
        !CreateUploadBuffer(&unusedQuery, sizeof(unusedQuery), queries, error) ||
        !uav(sizeof(V::Contribution), contributions) ||
        !uav(uint64_t(plan.VertexCapacity) * sizeof(V::PathVertex), vertices) ||
        !uav(uint64_t(plan.PathCapacity) * sizeof(V::Path), paths) ||
        !uav(StatisticsBytes, statistics) ||
        !uav(uint64_t(plan.IndexCapacity) * sizeof(V::IndexEntry), index) ||
        !uav(uint64_t(plan.Pixels) * sizeof(V::FramePixel), pixels) ||
        !uav(uint64_t(plan.IndexCapacity) * sizeof(V::Splat), splats) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, failures, error) ||
        !CreateBuffer(ReadbackStatisticsOffset + StatisticsBytes, D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    // This upload remains immutable until its copy completes. Controls
    // are rewritten per batch, so they cannot double as the zero source.
    commands->CopyBufferRegion(failures.Get(), 0, queries.Get(), 0, sizeof(uint32_t));
    D3D12_RESOURCE_BARRIER initialized = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    commands->ResourceBarrier(1, &initialized);
    V::WalkControls walk{};
    StoreFloat3(walk.EmissionCenter, emission.Center);
    walk.EmissionRadius = emission.Radius;
    walk.EmitterCount = walk.SourceCapacity = uint32_t(emission.Sources.size());
    walk.PopulationSeed = settings.Vcm.Seed ^ constants.SamplingSeed;
    V::CouplingControls coupling{};
    coupling.MaximumVertices = plan.VertexLimit;
    coupling.Heuristic = static_cast<uint32_t>(settings.Transport.Mis);
    coupling.NextEventEstimation = settings.Transport.NextEventEstimation ? 1u : 0u;
    coupling.QueryCapacity = coupling.ContributionCapacity = 1;
    V::FrameControls frame{};
    frame.InitialRadius = double(emission.Radius) * double(settings.Vcm.InitialRadiusScale);
    frame.Alpha = settings.Vcm.Alpha;
    struct SubmitCallable
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        ComPtr<ID3D12Resource>& controls;
        std::string& error;
        const uint64_t& WalkOffset;
        const uint64_t& CouplingOffset;
        V::CouplingControls& coupling;
        const uint64_t& FrameOffset;
        V::FrameControls& frame;
        ID3D12GraphicsCommandList4 *& commands;
        ComPtr<ID3D12Resource>& sources;
        ComPtr<ID3D12Resource>& vertices;
        ComPtr<ID3D12Resource>& paths;
        ComPtr<ID3D12Resource>& failures;
        ComPtr<ID3D12Resource>& statistics;
        ComPtr<ID3D12Resource>& queries;
        ComPtr<ID3D12Resource>& contributions;
        ComPtr<ID3D12Resource>& index;
        ComPtr<ID3D12Resource>& pixels;
        ComPtr<ID3D12Resource>& splats;
        ID3D12Resource *& shaderTable;
        ComPtr<ID3D12Resource>& readback;
        const uint64_t& ReadbackStatisticsOffset;
        const InstanceResources& instances;
        RenderStatistics& totals;
        ID3D12CommandAllocator *& allocator;
        const std::function<void ()>& bindScene;

        bool operator()(const V::DispatchStep &step, uint32_t &unfinished) const
        {
            if (cancellation())
                return false;
            void* mapped = nullptr;
            const D3D12_RANGE noRead{0, 0}, noWrite{0, 0};
            HRESULT status = controls->Map(0, &noRead, &mapped);
            if (FAILED(status))
            {
                error = HResultMessage("Mapping DXR VCM controls", status);
                return false;
            }
            uint8_t* bytes = static_cast<uint8_t*>(mapped);
            std::memcpy(bytes + WalkOffset, &step.Walk, sizeof(step.Walk));
            std::memcpy(bytes + CouplingOffset, &coupling, sizeof(coupling));
            std::memcpy(bytes + FrameOffset, &step.Frame, sizeof(step.Frame));
            const D3D12_RANGE written{0, FrameOffset + sizeof(frame)};
            controls->Unmap(0, &written);
            commands->SetComputeRootShaderResourceView(V::SourceRoot, sources->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(V::VerticesRoot, vertices->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(V::PathsRoot, paths->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(V::ErrorsRoot, failures->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(V::StatisticsRoot, statistics->GetGPUVirtualAddress());
            commands->SetComputeRootConstantBufferView(V::ControlsRoot, controls->GetGPUVirtualAddress() + WalkOffset);
            commands->SetComputeRootShaderResourceView(V::QueriesRoot, queries->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(V::ContributionsRoot, contributions->GetGPUVirtualAddress());
            commands->SetComputeRootConstantBufferView(V::CouplingControlsRoot, controls->GetGPUVirtualAddress() + CouplingOffset);
            commands->SetComputeRootUnorderedAccessView(V::IndexRoot, index->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(V::FramePixelsRoot, pixels->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(V::SplatsRoot, splats->GetGPUVirtualAddress());
            commands->SetComputeRootConstantBufferView(V::FrameControlsRoot, controls->GetGPUVirtualAddress() + FrameOffset);
            D3D12_DISPATCH_RAYS_DESC dispatch = capturedOwner->MakeDispatch(shaderTable, step.Count, 1);
            const UINT record = step.Walk.Stage == V::CameraStage ? 0 :
                VcmRayGenerationRecord + step.Walk.Stage - V::LightStage;
            dispatch.RayGenerationShaderRecord.StartAddress += uint64_t(record) * ShaderRecordSize;
            commands->DispatchRays(&dispatch);
            const D3D12_RESOURCE_BARRIER publish[] = {UavBarrier(nullptr),
                TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)};
            commands->ResourceBarrier(UINT(std::size(publish)), publish);
            commands->CopyBufferRegion(readback.Get(), 0, failures.Get(), 0, sizeof(uint32_t));
            D3D12_RESOURCE_BARRIER restore = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restore);
            if (step.ReadsStatistics)
            {
                D3D12_RESOURCE_BARRIER copy = TransitionBarrier(statistics.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                              D3D12_RESOURCE_STATE_COPY_SOURCE);
                commands->ResourceBarrier(1, &copy);
                commands->CopyBufferRegion(readback.Get(), ReadbackStatisticsOffset, statistics.Get(), 0,
                                          uint64_t(step.Count) * sizeof(V::WalkStatistics));
                restore = TransitionBarrier(statistics.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                commands->ResourceBarrier(1, &restore);
            }
            capturedOwner->CopyInstanceError(commands, instances);
            restore = TransitionBarrier(instances.Error.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restore);
            status = commands->Close();
            if (FAILED(status))
            {
                error = HResultMessage("Closing DXR VCM batch", status);
                return false;
            }
            if (!capturedOwner->ExecuteAndWait(commands, error) || !capturedOwner->CheckInstanceError(instances, error))
            {
                error = "DXR VCM stage " + std::to_string(step.Walk.Stage) + " pass " +
                        std::to_string(step.Walk.PassIndex) + " batch " +
                        std::to_string(step.Frame.WorkBegin) + " count " + std::to_string(step.Count) +
                        ": " + error;
                return false;
            }
            const SIZE_T readBytes = step.ReadsStatistics
                ? ReadbackStatisticsOffset + SIZE_T(step.Count) * sizeof(V::WalkStatistics) : sizeof(uint32_t);
            const D3D12_RANGE range{0, readBytes};
            status = readback->Map(0, &range, &mapped);
            if (FAILED(status))
            {
                error = HResultMessage("Mapping DXR VCM status", status);
                return false;
            }
            uint32_t flags;
            std::memcpy(&flags, mapped, sizeof(flags));
            bool valid = flags == 0;
            if (step.ReadsStatistics && valid)
            {
                for (uint32_t lane = 0; lane < step.Count; ++lane)
                {
                    V::WalkStatistics sample;
                    std::memcpy(&sample, static_cast<uint8_t*>(mapped) + ReadbackStatisticsOffset +
                                           lane * sizeof(sample), sizeof(sample));
                    totals.PrimaryRays += CounterValue(sample.Primary);
                    totals.ShadowRays += CounterValue(sample.Shadow);
                    totals.ReflectionRays += CounterValue(sample.Reflection);
                    valid &= sample.Completed[1] == 0 && sample.Completed[0] <= 1;
                    if (step.Walk.Stage == V::MergeStage || step.Walk.Stage == V::CommitStage)
                        unfinished += sample.Completed[0] == 0 ? 1u : 0u;
                    else if (step.Walk.Stage != V::EstimateStage)
                        valid &= sample.Completed[0] == 1;
                }
            }
            readback->Unmap(0, &noWrite);
            if (!valid)
            {
                error = "DXR VCM stage " + std::to_string(step.Walk.Stage) +
                        " reported invalid bounds, progress or nonfinite transport (flags " + std::to_string(flags) + ").";
                return false;
            }
            // Fence completion precedes every upload overwrite, allocator
            // reset and cancellation exit, preserving native buffer lifetimes.
            status = allocator->Reset();
            if (SUCCEEDED(status))
                status = commands->Reset(allocator, nullptr);
            if (FAILED(status))
            {
                error = HResultMessage("Resetting DXR VCM commands", status);
                return false;
            }
            bindScene();
            return true;
        }
    };
    const SubmitCallable submit{this, cancellation, controls, error, WalkOffset, CouplingOffset, coupling, FrameOffset, frame, commands, sources, vertices, paths, failures, statistics, queries, contributions, index, pixels, splats, shaderTable, readback, ReadbackStatisticsOffset, instances, totals, allocator, bindScene};
    if (!V::RunDispatches(plan, constants.SamplesPerPixel, walk, frame, submit, error))
        return false;
    totals.CompletedPixels = plan.Pixels;
    return true;
}
