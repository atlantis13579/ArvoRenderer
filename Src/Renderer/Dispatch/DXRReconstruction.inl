// Native DXR dispatch. Included after DxrRayTracingRHI::Impl in DxrRayTracingRHI.cpp.

bool DxrRayTracingRHI::Impl::EnsureTemporalReconstruction(std::string& error) const
{
    if (TemporalState)
        return true;
    ComPtr<ID3D12RootSignature> root;
    HRESULT status = Device->CreateRootSignature(0, Detail::DxrTemporalDenoiseRootSignature,
                                                 sizeof(Detail::DxrTemporalDenoiseRootSignature),
                                                 IID_PPV_ARGS(&root));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR temporal root", status);
        return false;
    }
    const D3D12_EXPORT_DESC entry{L"TemporalDenoiseRayGen", nullptr, D3D12_EXPORT_FLAG_NONE};
    const D3D12_DXIL_LIBRARY_DESC library{
        {Detail::DxrTemporalDenoiseDxil, sizeof(Detail::DxrTemporalDenoiseDxil)}, 1, &entry};
    const D3D12_RAYTRACING_SHADER_CONFIG shader{0, 0};
    const D3D12_GLOBAL_ROOT_SIGNATURE global{root.Get()};
    const D3D12_RAYTRACING_PIPELINE_CONFIG recursion{1};
    const D3D12_STATE_SUBOBJECT parts[] = {
        {D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &library},
        {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shader},
        {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &global},
        {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &recursion}};
    const D3D12_STATE_OBJECT_DESC description{D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
                                              UINT(std::size(parts)), parts};
    ComPtr<ID3D12StateObject> state;
    status = Device->CreateStateObject(&description, IID_PPV_ARGS(&state));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR temporal pipeline", status);
        return false;
    }
    ComPtr<ID3D12StateObjectProperties> properties;
    status = state.As(&properties);
    if (FAILED(status))
    {
        error = HResultMessage("Reading DXR temporal state", status);
        return false;
    }
    const void* identifier = properties->GetShaderIdentifier(entry.Name);
    if (!identifier)
    {
        error = "DXR temporal shader identifier is unavailable";
        return false;
    }
    std::array<uint8_t, ShaderRecordSize> record{};
    std::memcpy(record.data(), identifier, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
    ComPtr<ID3D12Resource> table;
    if (!CreateUploadBuffer(record.data(), record.size(), table, error))
        return false;
    TemporalRoot = std::move(root);
    TemporalTable = std::move(table);
    TemporalState = std::move(state);
    return true;
}

bool DxrRayTracingRHI::Impl::ReconstructTemporalNative(
    TemporalData::Controls controls, const std::vector<TemporalPixel>& current,
    const std::vector<GeometryGuide>& guides, const std::vector<TemporalPixel>& previous,
    const std::vector<GeometryGuide>& oldGuides, const Detail::CancellationProbe& cancelled,
    std::vector<TemporalPixel>& result, Image& display, std::string& error) const
{
    if (!EnsureTemporalReconstruction(error))
        return false;
    constexpr uint32_t InputCount = 4, OutputCount = 3, ColorOutput = 0, DisplayOutput = 1,
                       ErrorOutput = 2;
    constexpr UINT InputRoot = 1, OutputRoot = InputRoot + InputCount;
    const uint32_t count = controls.Width * controls.Height;
    const uint64_t colorBytes = uint64_t(count) * sizeof(TemporalPixel),
                   displayBytes = uint64_t(count) * sizeof(uint32_t);
    const uint64_t statusOffset = colorBytes + displayBytes;
    ComPtr<IDXGIAdapter3> memoryAdapter;
    if (SUCCEEDED(Adapter.As(&memoryAdapter)))
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO budget{};
        if (SUCCEEDED(
                memoryAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &budget)))
        {
            const uint64_t available =
                budget.Budget > budget.CurrentUsage ? budget.Budget - budget.CurrentUsage : 0;
            if (statusOffset + sizeof(uint32_t) > available)
            {
                error = "DXR temporal output exceeds video-memory budget";
                return false;
            }
        }
    }
    const TemporalPixel emptyColor{};
    const GeometryGuide emptyGuide{};
    const void* data[] = {current.data(), guides.data(),
                          previous.empty() ? &emptyColor : previous.data(),
                          oldGuides.empty() ? &emptyGuide : oldGuides.data()};
    const uint64_t bytes[] = {
        current.size() * sizeof(current[0]), guides.size() * sizeof(guides[0]),
        previous.empty() ? sizeof(emptyColor) : previous.size() * sizeof(previous[0]),
        oldGuides.empty() ? sizeof(emptyGuide) : oldGuides.size() * sizeof(oldGuides[0])};
    ComPtr<ID3D12Resource> inputs[InputCount], outputs[OutputCount], clear, readback;
    for (uint32_t i = 0; i < InputCount; ++i)
        if (!CreateUploadBuffer(data[i], bytes[i], inputs[i], error))
            return false;
    const uint64_t sizes[] = {colorBytes, displayBytes, sizeof(uint32_t)};
    for (uint32_t i = 0; i < OutputCount; ++i)
        if (!CreateBuffer(sizes[i], D3D12_HEAP_TYPE_DEFAULT,
                          i == ErrorOutput ? D3D12_RESOURCE_STATE_COPY_DEST
                                           : D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, outputs[i], error))
            return false;
    const uint32_t zero = 0;
    if (!CreateUploadBuffer(&zero, sizeof(zero), clear, error) ||
        !CreateBuffer(statusOffset + sizeof(zero), D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList4> commands;
    HRESULT status =
        Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator));
    if (SUCCEEDED(status))
        status = Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(),
                                           nullptr, IID_PPV_ARGS(&commands));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR temporal commands", status);
        return false;
    }
    struct FinishCallable2
    {
        const Impl* capturedOwner;
        ComPtr<ID3D12GraphicsCommandList4>& commands;
        std::string& error;

        bool operator()() const
        {
            const HRESULT closed = commands->Close();
            if (FAILED(closed))
            {
                error = HResultMessage("Closing DXR temporal commands", closed);
                return false;
            }
            return capturedOwner->ExecuteAndWait(commands.Get(), error);
        }
    };
    const FinishCallable2 finish{this, commands, error};
    struct BeginCallable2
    {
        ComPtr<ID3D12CommandAllocator>& allocator;
        ComPtr<ID3D12GraphicsCommandList4>& commands;
        std::string& error;

        bool operator()() const
        {
            HRESULT reset = allocator->Reset();
            if (SUCCEEDED(reset))
                reset = commands->Reset(allocator.Get(), nullptr);
            if (FAILED(reset))
            {
                error = HResultMessage("Resetting DXR temporal commands", reset);
                return false;
            }
            return true;
        }
    };
    const BeginCallable2 begin{allocator, commands, error};
    commands->CopyBufferRegion(outputs[ErrorOutput].Get(), 0, clear.Get(), 0, sizeof(zero));
    const D3D12_RESOURCE_BARRIER initialized =
        TransitionBarrier(outputs[ErrorOutput].Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    commands->ResourceBarrier(1, &initialized);
    if (!finish())
        return false;
    clear.Reset();
    constexpr uint32_t Batch = 16384;
    for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
    {
        if (cancelled() || !begin())
            return false;
        controls.Count = std::min(Batch, count - controls.Begin);
        commands->SetComputeRootSignature(TemporalRoot.Get());
        commands->SetComputeRoot32BitConstants(0, sizeof(controls) / sizeof(uint32_t), &controls, 0);
        for (uint32_t i = 0; i < InputCount; ++i)
            commands->SetComputeRootShaderResourceView(InputRoot + i,
                                                       inputs[i]->GetGPUVirtualAddress());
        for (uint32_t i = 0; i < OutputCount; ++i)
            commands->SetComputeRootUnorderedAccessView(OutputRoot + i,
                                                        outputs[i]->GetGPUVirtualAddress());
        commands->SetPipelineState1(TemporalState.Get());
        D3D12_DISPATCH_RAYS_DESC dispatch{};
        dispatch.RayGenerationShaderRecord = {TemporalTable->GetGPUVirtualAddress(),
                                              ShaderRecordSize};
        dispatch.Width = controls.Count;
        dispatch.Height = 1;
        dispatch.Depth = 1;
        commands->DispatchRays(&dispatch);
        const D3D12_RESOURCE_BARRIER complete[] = {
            UavBarrier(nullptr),
            TransitionBarrier(outputs[ErrorOutput].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_COPY_SOURCE)};
        commands->ResourceBarrier(UINT(std::size(complete)), complete);
        commands->CopyBufferRegion(readback.Get(), statusOffset, outputs[ErrorOutput].Get(), 0,
                                   sizeof(zero));
        const D3D12_RESOURCE_BARRIER restore =
            TransitionBarrier(outputs[ErrorOutput].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        commands->ResourceBarrier(1, &restore);
        if (!finish())
            return false;
        void* mapped = nullptr;
        const D3D12_RANGE read{SIZE_T(statusOffset), SIZE_T(statusOffset + sizeof(zero))},
            noWrite{0, 0};
        status = readback->Map(0, &read, &mapped);
        if (FAILED(status))
        {
            error = HResultMessage("Reading DXR temporal diagnostics", status);
            return false;
        }
        uint32_t failure = 0;
        std::memcpy(&failure, static_cast<const uint8_t*>(mapped) + statusOffset, sizeof(failure));
        readback->Unmap(0, &noWrite);
        if (failure)
        {
            error = "DXR temporal reconstruction reported invalid configuration or radiance";
            return false;
        }
    }
    if (cancelled() || !begin())
        return false;
    const D3D12_RESOURCE_BARRIER readable[] = {
        TransitionBarrier(outputs[ColorOutput].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE),
        TransitionBarrier(outputs[DisplayOutput].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE)};
    commands->ResourceBarrier(UINT(std::size(readable)), readable);
    commands->CopyBufferRegion(readback.Get(), 0, outputs[ColorOutput].Get(), 0, colorBytes);
    commands->CopyBufferRegion(readback.Get(), colorBytes, outputs[DisplayOutput].Get(), 0,
                               displayBytes);
    if (!finish())
        return false;
    std::vector<TemporalPixel> filtered(count);
    Image encoded(controls.Width, controls.Height);
    void* mapped = nullptr;
    const D3D12_RANGE read{0, SIZE_T(statusOffset)}, noWrite{0, 0};
    status = readback->Map(0, &read, &mapped);
    if (FAILED(status))
    {
        error = HResultMessage("Reading DXR temporal output", status);
        return false;
    }
    std::memcpy(filtered.data(), mapped, size_t(colorBytes));
    std::memcpy(encoded.GetPixelsRGBA8().data(), static_cast<const uint8_t*>(mapped) + colorBytes,
                size_t(displayBytes));
    readback->Unmap(0, &noWrite);
    if (cancelled())
        return false;
    result = std::move(filtered);
    display = std::move(encoded);
    return true;
}

bool DxrRayTracingRHI::Impl::EnsureGeometryGuides(std::string& error) const
{
    if (GeometryGuidesState)
        return true;
    ComPtr<ID3D12RootSignature> root;
    HRESULT status = Device->CreateRootSignature(0, Detail::DxrGeometryGuidesRootSignature,
                                                 sizeof(Detail::DxrGeometryGuidesRootSignature),
                                                 IID_PPV_ARGS(&root));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR geometry guide root", status);
        return false;
    }
    const D3D12_EXPORT_DESC exports[] = {
        {L"GenerateGeometryGuideRays", nullptr, D3D12_EXPORT_FLAG_NONE},
        {L"ResolveGeometryGuideHits", nullptr, D3D12_EXPORT_FLAG_NONE}};
    const D3D12_DXIL_LIBRARY_DESC library{
        {Detail::DxrGeometryGuidesDxil, sizeof(Detail::DxrGeometryGuidesDxil)},
        UINT(std::size(exports)),
        exports};
    const D3D12_RAYTRACING_SHADER_CONFIG shader{0, 0};
    const D3D12_GLOBAL_ROOT_SIGNATURE global{root.Get()};
    const D3D12_RAYTRACING_PIPELINE_CONFIG recursion{1};
    const D3D12_STATE_SUBOBJECT parts[] = {
        {D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &library},
        {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shader},
        {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &global},
        {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &recursion}};
    const D3D12_STATE_OBJECT_DESC description{D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
                                              UINT(std::size(parts)), parts};
    ComPtr<ID3D12StateObject> state;
    status = Device->CreateStateObject(&description, IID_PPV_ARGS(&state));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR geometry guide pipeline", status);
        return false;
    }
    ComPtr<ID3D12StateObjectProperties> properties;
    status = state.As(&properties);
    if (FAILED(status))
    {
        error = HResultMessage("Reading DXR geometry guide properties", status);
        return false;
    }
    std::array<uint8_t, ShaderRecordSize * std::size(exports)> records{};
    for (size_t stage = 0; stage < std::size(exports); ++stage)
    {
        const void* id = properties->GetShaderIdentifier(exports[stage].Name);
        if (!id)
        {
            error = "DXR geometry guide shader identifier is missing";
            return false;
        }
        std::memcpy(records.data() + stage * ShaderRecordSize, id,
                    D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
    }
    ComPtr<ID3D12Resource> table;
    if (!CreateUploadBuffer(records.data(), records.size(), table, error))
        return false;
    GeometryGuidesRoot = std::move(root);
    GeometryGuidesTable = std::move(table);
    GeometryGuidesState = std::move(state);
    return true;
}

template <class GuideOutput>
bool DxrRayTracingRHI::Impl::GeometryGuideStage(GeometryGuideData::Controls controls,
                        const std::vector<GeometryGuideData::EncodedRay>& rays,
                        const std::vector<RayQueryHit>& hits,
                        const Detail::CancellationProbe& cancelled, std::vector<GuideOutput>& result,
                        std::string& error) const
{
    constexpr bool Generate = std::is_same<GuideOutput, GeometryGuideData::EncodedRay>::value;
    if (!EnsureGeometryGuides(error))
        return false;
    const uint32_t count = controls.Width * controls.Height;
    const uint64_t bytes = uint64_t(count) * sizeof(GuideOutput);
    ComPtr<IDXGIAdapter3> memoryAdapter;
    if (SUCCEEDED(Adapter.As(&memoryAdapter)))
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO budget{};
        if (SUCCEEDED(
                memoryAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &budget)))
        {
            const uint64_t available =
                budget.Budget > budget.CurrentUsage ? budget.Budget - budget.CurrentUsage : 0;
            if (bytes + sizeof(uint32_t) > available)
            {
                error = "DXR geometry guides exceed video-memory budget";
                return false;
            }
        }
    }
    ComPtr<ID3D12Resource> inputRays, inputHits, output, failures, clear, readback;
    if constexpr (!Generate)
    {
        if (rays.size() != count || hits.size() != count)
        {
            error = "DXR geometry guide input extent mismatch";
            return false;
        }
        if (!CreateUploadBuffer(rays.data(), rays.size() * sizeof(rays[0]), inputRays, error) ||
            !CreateUploadBuffer(hits.data(), hits.size() * sizeof(hits[0]), inputHits, error))
            return false;
    }
    const uint32_t zero = 0;
    if (!CreateUploadBuffer(&zero, sizeof(zero), clear, error) ||
        !CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, output, error) ||
        !CreateBuffer(sizeof(zero), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, failures, error) ||
        !CreateBuffer(bytes + sizeof(zero), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList4> commands;
    HRESULT status =
        Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator));
    if (SUCCEEDED(status))
        status = Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(),
                                           nullptr, IID_PPV_ARGS(&commands));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR geometry guide commands", status);
        return false;
    }
    struct FinishGuideCommands
    {
        const Impl& Owner;
        ComPtr<ID3D12GraphicsCommandList4>& Commands;
        std::string& Error;

        bool operator()() const
        {
            const HRESULT closed = Commands->Close();
            if (FAILED(closed))
            {
                Error = HResultMessage("Closing DXR geometry guide commands", closed);
                return false;
            }
            return Owner.ExecuteAndWait(Commands.Get(), Error);
        }
    };
    const FinishGuideCommands finish{*this, commands, error};
    struct BeginGuideCommands
    {
        ComPtr<ID3D12CommandAllocator>& Allocator;
        ComPtr<ID3D12GraphicsCommandList4>& Commands;
        std::string& Error;

        bool operator()() const
        {
            HRESULT reset = Allocator->Reset();
            if (SUCCEEDED(reset))
                reset = Commands->Reset(Allocator.Get(), nullptr);
            if (FAILED(reset))
            {
                Error = HResultMessage("Resetting DXR geometry guide commands", reset);
                return false;
            }
            return true;
        }
    };
    const BeginGuideCommands begin{allocator, commands, error};
    commands->CopyBufferRegion(failures.Get(), 0, clear.Get(), 0, sizeof(zero));
    const D3D12_RESOURCE_BARRIER initialized = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    commands->ResourceBarrier(1, &initialized);
    if (!finish())
        return false;
    clear.Reset();
    // These kernels only generate/resolve guide records; they do not
    // traverse the scene. Avoid a host fence for every 16K records.
    constexpr uint32_t Batch = 262144;
    constexpr UINT ControlsRoot = 0, RayRoot = 1, HitRoot = 2, GeneratedRayRoot = 3, GuideRoot = 4,
                   ErrorRoot = 5;
    for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
    {
        if (cancelled() || !begin())
            return false;
        controls.Count = std::min(Batch, count - controls.Begin);
        commands->SetComputeRootSignature(GeometryGuidesRoot.Get());
        commands->SetComputeRoot32BitConstants(ControlsRoot, sizeof(controls) / sizeof(uint32_t),
                                               &controls, 0);
        commands->SetComputeRootShaderResourceView(RayRoot,
                                                   Generate ? 0 : inputRays->GetGPUVirtualAddress());
        commands->SetComputeRootShaderResourceView(HitRoot,
                                                   Generate ? 0 : inputHits->GetGPUVirtualAddress());
        commands->SetComputeRootUnorderedAccessView(GeneratedRayRoot,
                                                    Generate ? output->GetGPUVirtualAddress() : 0);
        commands->SetComputeRootUnorderedAccessView(GuideRoot,
                                                    Generate ? 0 : output->GetGPUVirtualAddress());
        commands->SetComputeRootUnorderedAccessView(ErrorRoot, failures->GetGPUVirtualAddress());
        commands->SetPipelineState1(GeometryGuidesState.Get());
        D3D12_DISPATCH_RAYS_DESC dispatch{};
        dispatch.RayGenerationShaderRecord = {GeometryGuidesTable->GetGPUVirtualAddress() +
                                                  (Generate ? 0 : ShaderRecordSize),
                                              ShaderRecordSize};
        dispatch.Width = controls.Count;
        dispatch.Height = 1;
        dispatch.Depth = 1;
        commands->DispatchRays(&dispatch);
        const D3D12_RESOURCE_BARRIER completed[] = {
            UavBarrier(nullptr),
            TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_COPY_SOURCE)};
        commands->ResourceBarrier(UINT(std::size(completed)), completed);
        commands->CopyBufferRegion(readback.Get(), bytes, failures.Get(), 0, sizeof(zero));
        const D3D12_RESOURCE_BARRIER restore = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        commands->ResourceBarrier(1, &restore);
        if (!finish())
            return false;
        void* mapped = nullptr;
        const D3D12_RANGE read{SIZE_T(bytes), SIZE_T(bytes + sizeof(zero))}, noWrite{0, 0};
        status = readback->Map(0, &read, &mapped);
        if (FAILED(status))
        {
            error = HResultMessage("Reading DXR geometry guide diagnostics", status);
            return false;
        }
        uint32_t failure = 0;
        std::memcpy(&failure, static_cast<const uint8_t*>(mapped) + bytes, sizeof(failure));
        readback->Unmap(0, &noWrite);
        if (failure)
        {
            error = "DXR geometry guides encountered invalid dispatch or geometry";
            return false;
        }
    }
    if (cancelled() || !begin())
        return false;
    const D3D12_RESOURCE_BARRIER readable = TransitionBarrier(output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            D3D12_RESOURCE_STATE_COPY_SOURCE);
    commands->ResourceBarrier(1, &readable);
    commands->CopyBufferRegion(readback.Get(), 0, output.Get(), 0, bytes);
    if (!finish())
        return false;
    std::vector<GuideOutput> decoded(count);
    void* mapped = nullptr;
    const D3D12_RANGE read{0, SIZE_T(bytes)}, noWrite{0, 0};
    status = readback->Map(0, &read, &mapped);
    if (FAILED(status))
    {
        error = HResultMessage("Reading DXR geometry guide output", status);
        return false;
    }
    std::memcpy(decoded.data(), mapped, size_t(bytes));
    readback->Unmap(0, &noWrite);
    if (cancelled())
        return false;
    result = std::move(decoded);
    return true;
}

bool DxrRayTracingRHI::Impl::EnsureAdaptiveDenoise(std::string& error) const
{
    if (AdaptiveDenoiseState)
        return true;
    ComPtr<ID3D12RootSignature> root;
    HRESULT status = Device->CreateRootSignature(0, Detail::DxrAdaptiveDenoiseRootSignature,
        sizeof(Detail::DxrAdaptiveDenoiseRootSignature), IID_PPV_ARGS(&root));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR allocation root", status);
        return false;
    }
    const D3D12_EXPORT_DESC entry{L"AdaptiveDenoiseRayGen", nullptr, D3D12_EXPORT_FLAG_NONE};
    const D3D12_DXIL_LIBRARY_DESC library{{Detail::DxrAdaptiveDenoiseDxil,
        sizeof(Detail::DxrAdaptiveDenoiseDxil)}, 1, &entry};
    const D3D12_RAYTRACING_SHADER_CONFIG shader{0, 0};
    const D3D12_GLOBAL_ROOT_SIGNATURE global{root.Get()};
    const D3D12_RAYTRACING_PIPELINE_CONFIG recursion{1};
    const D3D12_STATE_SUBOBJECT parts[]{
        {D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &library},
        {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shader},
        {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &global},
        {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &recursion}};
    const D3D12_STATE_OBJECT_DESC description{D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, UINT(std::size(parts)), parts};
    ComPtr<ID3D12StateObject> state;
    status = Device->CreateStateObject(&description, IID_PPV_ARGS(&state));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR allocation pipeline", status);
        return false;
    }
    ComPtr<ID3D12StateObjectProperties> properties;
    status = state.As(&properties);
    if (FAILED(status))
    {
        error = HResultMessage("Reading DXR allocation properties", status);
        return false;
    }
    const void* identifier = properties->GetShaderIdentifier(entry.Name);
    if (!identifier)
    {
        error = "DXR allocation ray-generation identifier is missing.";
        return false;
    }
    std::array<uint8_t, ShaderRecordSize> record{};
    std::memcpy(record.data(), identifier, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
    ComPtr<ID3D12Resource> table;
    if (!CreateUploadBuffer(record.data(), record.size(), table, error))
        return false;
    AdaptiveDenoiseRoot = std::move(root);
    AdaptiveDenoiseTable = std::move(table);
    AdaptiveDenoiseState = std::move(state);
    return true;
}

bool DxrRayTracingRHI::Impl::AllocateDenoisedNative(const std::vector<AdaptiveReconstructionData::Pixel>& input,
    AdaptiveReconstructionData::Controls controls, const Detail::CancellationProbe& cancellation,
    std::vector<uint32_t>& result, std::string& error) const
{
    if (!EnsureAdaptiveDenoise(error))
        return false;
    const size_t bytes = input.size() * sizeof(uint32_t);
    ComPtr<ID3D12Resource> raw, counts, readback;
    if (!CreateUploadBuffer(input.data(), input.size() * sizeof(input.front()), raw, error) ||
        !CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, counts, error) ||
        !CreateBuffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList4> commands;
    HRESULT status = Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator));
    if (SUCCEEDED(status))
        status = Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                           allocator.Get(), nullptr, IID_PPV_ARGS(&commands));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR allocation commands", status);
        return false;
    }
    constexpr uint32_t Batch = 16384;
    const uint32_t pixels = uint32_t(input.size());
    for (controls.Begin = 0; controls.Begin < pixels; controls.Begin += Batch)
    {
        if (cancellation())
            return false;
        if (controls.Begin)
        {
            status = allocator->Reset();
            if (SUCCEEDED(status))
                status = commands->Reset(allocator.Get(), nullptr);
            if (FAILED(status))
            {
                error = HResultMessage("Resetting DXR allocation commands", status);
                return false;
            }
        }
        controls.Count = std::min(Batch, pixels - controls.Begin);
        commands->SetComputeRootSignature(AdaptiveDenoiseRoot.Get());
        commands->SetComputeRoot32BitConstants(0, sizeof(controls) / sizeof(uint32_t), &controls, 0);
        commands->SetComputeRootShaderResourceView(1, raw->GetGPUVirtualAddress());
        commands->SetComputeRootUnorderedAccessView(2, counts->GetGPUVirtualAddress());
        commands->SetPipelineState1(AdaptiveDenoiseState.Get());
        D3D12_DISPATCH_RAYS_DESC dispatch{};
        dispatch.RayGenerationShaderRecord = {AdaptiveDenoiseTable->GetGPUVirtualAddress(), ShaderRecordSize};
        dispatch.Width = controls.Count; dispatch.Height = dispatch.Depth = 1;
        commands->DispatchRays(&dispatch);
        D3D12_RESOURCE_BARRIER barrier = UavBarrier(counts.Get());
        commands->ResourceBarrier(1, &barrier);
        const bool last = controls.Begin + controls.Count == pixels;
        if (last)
        {
            D3D12_RESOURCE_BARRIER toCopy = TransitionBarrier(counts.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
            commands->ResourceBarrier(1, &toCopy);
            commands->CopyResource(readback.Get(), counts.Get());
        }
        status = commands->Close();
        if (FAILED(status))
        {
            error = HResultMessage("Closing DXR allocation commands", status);
            return false;
        }
        if (!ExecuteAndWait(commands.Get(), error))
            return false;
    }
    if (cancellation())
        return false;
    std::vector<uint32_t> candidate(input.size());
    const D3D12_RANGE range{0, bytes}, noWrite{0, 0};
    void* mapped = nullptr;
    status = readback->Map(0, &range, &mapped);
    if (FAILED(status))
    {
        error = HResultMessage("Reading DXR production budgets", status);
        return false;
    }
    std::memcpy(candidate.data(), mapped, bytes);
    readback->Unmap(0, &noWrite);
    if (cancellation())
        return false;
    result = std::move(candidate);
    return true;
}

bool DxrRayTracingRHI::Impl::EnsureSpatialDenoise(std::string& error) const
{
    if (SpatialDenoiseState)
        return true;
    ComPtr<ID3D12RootSignature> root;
    HRESULT status = Device->CreateRootSignature(0, Detail::DxrSpatialDenoiseRootSignature,
                                                 sizeof(Detail::DxrSpatialDenoiseRootSignature),
                                                 IID_PPV_ARGS(&root));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR reconstruction root", status);
        return false;
    }
    const D3D12_EXPORT_DESC entry{L"SpatialDenoiseRayGen", nullptr, D3D12_EXPORT_FLAG_NONE};
    const D3D12_DXIL_LIBRARY_DESC library{
        {Detail::DxrSpatialDenoiseDxil, sizeof(Detail::DxrSpatialDenoiseDxil)}, 1, &entry};
    // This ray-generation program reads the film directly; it traces no scene rays.
    const D3D12_RAYTRACING_SHADER_CONFIG shader{0, 0};
    const D3D12_GLOBAL_ROOT_SIGNATURE global{root.Get()};
    const D3D12_RAYTRACING_PIPELINE_CONFIG recursion{1};
    const D3D12_STATE_SUBOBJECT parts[] = {
        {D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &library},
        {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shader},
        {D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &global},
        {D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &recursion}};
    const D3D12_STATE_OBJECT_DESC description{D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
                                              UINT(std::size(parts)), parts};
    ComPtr<ID3D12StateObject> state;
    status = Device->CreateStateObject(&description, IID_PPV_ARGS(&state));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR reconstruction pipeline", status);
        return false;
    }
    ComPtr<ID3D12StateObjectProperties> properties;
    status = state.As(&properties);
    if (FAILED(status))
    {
        error = HResultMessage("Reading DXR reconstruction properties", status);
        return false;
    }
    const void* identifier = properties->GetShaderIdentifier(entry.Name);
    if (!identifier)
    {
        error = "DXR reconstruction ray-generation identifier is missing.";
        return false;
    }
    std::array<uint8_t, ShaderRecordSize> record{};
    std::memcpy(record.data(), identifier, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
    ComPtr<ID3D12Resource> table;
    if (!CreateUploadBuffer(record.data(), record.size(), table, error))
        return false;
    SpatialDenoiseRoot = std::move(root);
    SpatialDenoiseTable = std::move(table);
    SpatialDenoiseState = std::move(state);
    return true;
}

GeometryGuideResult DxrRayTracingRHI::Impl::CaptureGuidesNative(const Scene &scene, const Camera &camera,
                                        const RenderSettings &settings,
                                        const Detail::CancellationProbe &stopped, bool spatialAlbedo) const
{
    if (spatialAlbedo)
    {
        // Material IDs already stop the geometry filter at boundaries.
        // Four extra albedo rays only carry information when color varies
        // within a material; constant, untextured tints need no remodulation.
        bool varying = HasVertexTint(scene) || std::any_of(scene.Materials.begin(), scene.Materials.end(),
            [](const Material& material) { return material.DiffuseTextureIndex != InvalidRayTextureIndex; });
        for (const std::shared_ptr<const SceneGeometry>& geometry : scene.Geometries)
        {
            if (geometry && HasVertexTint(*geometry))
            {
                varying = true;
            }
        }
        spatialAlbedo = varying;
    }
    return Detail::CaptureGeometryGuides(
        scene, camera, settings, spatialAlbedo, stopped,
        [&](const ::Arvo::RayTracing::GeometryGuideData::Controls& controls,
            std::vector<::Arvo::RayTracing::GeometryGuideData::EncodedRay>& rays, std::string& error)
        {
            return GeometryGuideStage(controls, {}, {}, stopped, rays, error);
        },
        [&](const std::vector<::Arvo::RayTracing::Ray>& rays)
        {
            return QueryNative(scene, rays, {settings.Acceleration, settings.BvhPolicy}, stopped);
        },
        [&](const ::Arvo::RayTracing::GeometryGuideData::Controls& controls,
            const std::vector<::Arvo::RayTracing::GeometryGuideData::EncodedRay>& rays,
            const std::vector<::Arvo::RayTracing::RayQueryHit>& hits,
            std::vector<::Arvo::RayTracing::GeometryGuide>& guides, std::string& error)
        {
            return GeometryGuideStage(controls, rays, hits, stopped, guides, error);
        });
}

bool DxrRayTracingRHI::Impl::ReconstructNative(const LinearFilm &film, const RenderSettings &settings,
                       const GeometryGuideImage *guides,
                       const Detail::CancellationProbe &cancellation, ReconstructedImage &result,
                       std::string &error) const
{
    namespace R = ReconstructionData;
    if (!ValidateReconstructionInput(film, settings.Reconstruction, error) ||
        !ValidateReconstructionGuides(film, settings.Reconstruction, guides, error) ||
        !EnsureSpatialDenoise(error))
        return false;
    const uint32_t pixels = film.Width * film.Height;
    using ColorRecord = std::array<float, 4>;
    const uint64_t colorBytes = uint64_t(pixels) * sizeof(ColorRecord);
    const uint64_t displayBytes = uint64_t(pixels) * sizeof(uint32_t);
    const uint64_t statusOffset = colorBytes + displayBytes;
    std::vector<R::Pixel> input(pixels);
    for (uint32_t i = 0; i < pixels; ++i)
    {
        if (cancellation())
            return false;
        const Arvo::RayTracing::FilmPixel& p = film.Pixels[i];
        input[i] = {p.MeanRadiance.X, p.MeanRadiance.Y, p.MeanRadiance.Z,
                    p.LuminanceM2,    p.SampleCount,    {}};
        if (guides)
            R::PackGuide(input[i], *guides, i);
    }
    ComPtr<IDXGIAdapter3> memoryAdapter;
    if (SUCCEEDED(Adapter.As(&memoryAdapter)))
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO budget{};
        if (SUCCEEDED(
                memoryAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &budget)))
        {
            const uint64_t available =
                budget.Budget > budget.CurrentUsage ? budget.Budget - budget.CurrentUsage : 0;
            if (2 * colorBytes + displayBytes + uint64_t(pixels) * sizeof(R::Pixel) + sizeof(uint32_t) > available)
            {
                error = "DXR reconstruction exceeds the video-memory budget.";
                return false;
            }
        }
    }
    ComPtr<ID3D12Resource> raw, rawUpload, previous, next, display, failures, clear, readback;
    const uint32_t zero = 0;
    const uint64_t rawBytes = uint64_t(input.size()) * sizeof(R::Pixel);
    if (!CreateUploadBuffer(input.data(), rawBytes, rawUpload, error) ||
        !CreateBuffer(rawBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_NONE, raw, error) ||
        !CreateUploadBuffer(&zero, sizeof(zero), clear, error))
        return false;
    for (Microsoft::WRL::ComPtr<ID3D12Resource>* buffer : {std::addressof(previous), std::addressof(next)})
        if (!CreateBuffer(colorBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, *buffer, error))
            return false;
    if (!CreateBuffer(displayBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, display, error) ||
        !CreateBuffer(sizeof(zero), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, failures, error) ||
        !CreateBuffer(statusOffset + sizeof(zero), D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList4> commands;
    HRESULT status =
        Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator));
    if (SUCCEEDED(status))
        status = Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(),
                                           nullptr, IID_PPV_ARGS(&commands));
    if (FAILED(status))
    {
        error = HResultMessage("Creating DXR reconstruction commands", status);
        return false;
    }
    struct FinishCallable3
    {
        const Impl* capturedOwner;
        ComPtr<ID3D12GraphicsCommandList4>& commands;
        std::string& error;

        bool operator()() const
        {
            const HRESULT closed = commands->Close();
            if (FAILED(closed))
            {
                error = HResultMessage("Closing DXR reconstruction commands", closed);
                return false;
            }
            return capturedOwner->ExecuteAndWait(commands.Get(), error);
        }
    };
    const FinishCallable3 finish{this, commands, error};
    struct BeginCallable3
    {
        ComPtr<ID3D12CommandAllocator>& allocator;
        ComPtr<ID3D12GraphicsCommandList4>& commands;
        std::string& error;

        bool operator()() const
        {
            HRESULT reset = allocator->Reset();
            if (SUCCEEDED(reset))
                reset = commands->Reset(allocator.Get(), nullptr);
            if (FAILED(reset))
            {
                error = HResultMessage("Resetting DXR reconstruction commands", reset);
                return false;
            }
            return true;
        }
    };
    const BeginCallable3 begin{allocator, commands, error};
    // Every atrous pass revisits the guide film at 25 offsets. Stage it
    // in device memory once instead of gathering across PCIe each tap.
    commands->CopyResource(raw.Get(), rawUpload.Get());
    const D3D12_RESOURCE_BARRIER rawReady = TransitionBarrier(raw.Get(),
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    commands->ResourceBarrier(1, &rawReady);
    commands->CopyBufferRegion(failures.Get(), 0, clear.Get(), 0, sizeof(zero));
    D3D12_RESOURCE_BARRIER initialized = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    commands->ResourceBarrier(1, &initialized);
    if (!finish())
        return false;
    clear.Reset();
    rawUpload.Reset();
    R::Controls controls{};
    controls.Width = film.Width;
    controls.Height = film.Height;
    controls.NoiseScale = settings.Reconstruction.NoiseScale;
    controls.RelativeColorScale = settings.Reconstruction.RelativeColorScale;
    controls.AbsoluteColorScale = settings.Reconstruction.AbsoluteColorScale;
    controls.Flags = ReconstructionUsesMoments(settings.Integrator) ? R::MomentGuidance : 0;
    controls.GammaCorrection = settings.GammaCorrection ? 1 : 0;
    controls.NormalScale = settings.Reconstruction.NormalScale;
    controls.RelativePlaneScale = settings.Reconstruction.RelativePlaneScale;
    if (guides)
        controls.Flags |= R::GeometryGuidance;
    constexpr uint32_t BatchPixels = 65536;
    constexpr UINT ControlsRoot = 0, RawRoot = 1, PreviousRoot = 2, NextRoot = 3, ErrorRoot = 4,
                   DisplayRoot = 5;
    for (uint32_t pass = 0; pass < settings.Reconstruction.Passes; ++pass)
    {
        controls.Pass = pass;
        for (uint32_t first = 0; first < pixels; first += BatchPixels)
        {
            if (cancellation() || !begin())
                return false;
            // Restore both scratch buffers to UAV after each level, so their roles can swap.
            const D3D12_RESOURCE_BARRIER readable =
                TransitionBarrier(previous.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            commands->ResourceBarrier(1, &readable);
            controls.Begin = first;
            controls.Count = std::min(BatchPixels, pixels - first);
            commands->SetComputeRootSignature(SpatialDenoiseRoot.Get());
            commands->SetComputeRoot32BitConstants(ControlsRoot, sizeof(controls) / sizeof(uint32_t),
                                                   &controls, 0);
            commands->SetComputeRootShaderResourceView(RawRoot, raw->GetGPUVirtualAddress());
            commands->SetComputeRootShaderResourceView(PreviousRoot,
                                                       previous->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(NextRoot, next->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(ErrorRoot, failures->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DisplayRoot, display->GetGPUVirtualAddress());
            commands->SetPipelineState1(SpatialDenoiseState.Get());
            D3D12_DISPATCH_RAYS_DESC dispatch{};
            dispatch.RayGenerationShaderRecord = {SpatialDenoiseTable->GetGPUVirtualAddress(),
                                                  ShaderRecordSize};
            dispatch.Width = controls.Count;
            dispatch.Height = 1;
            dispatch.Depth = 1;
            commands->DispatchRays(&dispatch);
            const D3D12_RESOURCE_BARRIER completed[] = {
                UavBarrier(nullptr),
                TransitionBarrier(previous.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE)};
            commands->ResourceBarrier(UINT(std::size(completed)), completed);
            commands->CopyBufferRegion(readback.Get(), statusOffset, failures.Get(), 0, sizeof(zero));
            const D3D12_RESOURCE_BARRIER restore = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restore);
            if (!finish())
                return false;
            void* data = nullptr;
            const D3D12_RANGE read{SIZE_T(statusOffset), SIZE_T(statusOffset + sizeof(zero))},
                noWrite{0, 0};
            status = readback->Map(0, &read, &data);
            if (FAILED(status))
            {
                error = HResultMessage("Reading DXR reconstruction diagnostics", status);
                return false;
            }
            uint32_t flags = 0;
            std::memcpy(&flags, static_cast<const uint8_t*>(data) + statusOffset, sizeof(flags));
            readback->Unmap(0, &noWrite);
            if (flags)
            {
                error = "DXR reconstruction encountered invalid controls or nonfinite radiance.";
                return false;
            }
        }
        std::swap(previous, next);
    }
    if (cancellation() || !begin())
        return false;
    const D3D12_RESOURCE_BARRIER copies[] = {
        TransitionBarrier(previous.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE),
        TransitionBarrier(display.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE)};
    commands->ResourceBarrier(UINT(std::size(copies)), copies);
    commands->CopyBufferRegion(readback.Get(), 0, previous.Get(), 0, colorBytes);
    commands->CopyBufferRegion(readback.Get(), colorBytes, display.Get(), 0, displayBytes);
    if (!finish())
        return false;
    ReconstructedImage output;
    output.Width = film.Width;
    output.Height = film.Height;
    output.Pixels.resize(pixels);
    output.Display = Image(film.Width, film.Height);
    void* data = nullptr;
    const D3D12_RANGE read{0, SIZE_T(statusOffset)}, noWrite{0, 0};
    status = readback->Map(0, &read, &data);
    if (FAILED(status))
    {
        error = HResultMessage("Reading DXR reconstructed film", status);
        return false;
    }
    const std::array<float, 4>* colors = static_cast<const ColorRecord*>(data);
    for (uint32_t row = 0; row < film.Height; ++row)
    {
        if (cancellation())
        {
            readback->Unmap(0, &noWrite);
            return false;
        }
        for (uint32_t x = 0; x < film.Width; ++x)
        {
            const uint32_t i = row * film.Width + x;
            output.Pixels[i] = {colors[i][0], colors[i][1], colors[i][2]};
        }
    }
    std::memcpy(output.Display.GetPixelsRGBA8().data(),
                static_cast<const uint8_t*>(data) + colorBytes, size_t(displayBytes));
    readback->Unmap(0, &noWrite);
    result = std::move(output);
    return true;
}
