// Native DXR dispatch. Included after DxrRayTracingRHI::Impl in DxrRayTracingRHI.cpp.

bool DxrRayTracingRHI::Impl::DispatchPointGi(const DxrPointGi::SurfaceCache& geometry, const PreparedEmissionScene& emission,
                     const GpuConstants& constants, const PointGiOptions& options,
                     ID3D12CommandAllocator* allocator, ID3D12GraphicsCommandList4* commands,
                     ID3D12Resource* shaderTable, const InstanceResources& instances,
                     const std::function<void()>& bindScene,
                     const Detail::CancellationProbe& cancellation, std::string& error) const
{
    namespace G = DxrPointGi;
    const uint32_t pixelCount = constants.Width * constants.Height;
    G::Controls controls{};
    controls.Surfaces = uint32_t(geometry.Surfaces.size());
    controls.Nodes = uint32_t(geometry.Nodes.size());
    controls.Sources = uint32_t(emission.Sources.size());
    controls.Seed = options.Seed ^ constants.SamplingSeed;
    controls.DirectSamples = options.DirectSamples;
    controls.GatherSamples = options.GatherSamples;
    const uint64_t radianceBytes = uint64_t(controls.Surfaces) * sizeof(G::Radiance);
    ComPtr<ID3D12Resource> surfaces, nodes, indices, sources, previous, next, total, failures,
        readback, batch;
    struct Upload
    {
        ComPtr<ID3D12Resource>* Buffer;
        const void* Data;
        uint64_t Bytes;
    };
    const Upload uploads[] = {
        {&surfaces, geometry.Surfaces.data(), uint64_t(controls.Surfaces) * sizeof(G::Surface)},
        {&nodes, geometry.Nodes.data(), uint64_t(controls.Nodes) * sizeof(G::Node)},
        {&indices, geometry.Indices.data(), uint64_t(geometry.Indices.size()) * sizeof(uint32_t)},
        {&sources, emission.Sources.data(),
         uint64_t(emission.Sources.size()) * sizeof(PackedEmitter)}};
    uint64_t memory = 3 * radianceBytes;
    for (const Upload& upload : uploads)
        memory += upload.Bytes;
    ComPtr<IDXGIAdapter3> memoryAdapter;
    if (SUCCEEDED(Adapter.As(&memoryAdapter)))
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO budget{};
        if (SUCCEEDED(
                memoryAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &budget)))
        {
            const uint64_t available =
                budget.Budget > budget.CurrentUsage ? budget.Budget - budget.CurrentUsage : 0;
            if (memory > available)
            {
                error = "DXR Point GI buffers exceed the video-memory budget.";
                return false;
            }
        }
    }
    for (const Upload& upload : uploads)
        if (!CreateUploadBuffer(upload.Data, upload.Bytes, *upload.Buffer, error))
            return false;
    const std::array<uint8_t, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT> initialControls{};
    if (!CreateUploadBuffer(initialControls.data(), initialControls.size(), batch, error))
        return false;
    for (Microsoft::WRL::ComPtr<ID3D12Resource>* buffer : {std::addressof(previous), std::addressof(next), std::addressof(total)})
        if (!CreateBuffer(std::max<uint64_t>(radianceBytes, sizeof(G::Radiance)),
                          D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, *buffer, error))
            return false;
    if (!CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, failures, error) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    struct DispatchCallable2
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        G::Controls& controls;
        ComPtr<ID3D12Resource>& batch;
        std::string& error;
        ID3D12GraphicsCommandList4 *& commands;
        ComPtr<ID3D12Resource>& sources;
        ComPtr<ID3D12Resource>& surfaces;
        ComPtr<ID3D12Resource>& nodes;
        ComPtr<ID3D12Resource>& indices;
        ComPtr<ID3D12Resource>& previous;
        ComPtr<ID3D12Resource>& next;
        ComPtr<ID3D12Resource>& total;
        ComPtr<ID3D12Resource>& failures;
        ID3D12Resource *& shaderTable;
        ComPtr<ID3D12Resource>& readback;
        const InstanceResources& instances;
        ID3D12CommandAllocator *& allocator;
        const std::function<void ()>& bindScene;

        bool operator()() const
        {
            if (cancellation())
                return false;
            void* data = nullptr;
            const D3D12_RANGE noRead{0, 0}, written{0, sizeof(controls)};
            HRESULT status = batch->Map(0, &noRead, &data);
            if (FAILED(status))
            {
                error = HResultMessage("Mapping DXR Point GI controls", status);
                return false;
            }
            std::memcpy(data, &controls, sizeof(controls));
            batch->Unmap(0, &written);
            commands->SetComputeRootShaderResourceView(G::SourceRoot, sources->GetGPUVirtualAddress());
            commands->SetComputeRootShaderResourceView(G::SurfaceRoot, surfaces->GetGPUVirtualAddress());
            commands->SetComputeRootShaderResourceView(G::BoundsRoot, nodes->GetGPUVirtualAddress());
            commands->SetComputeRootShaderResourceView(G::IndexRoot, indices->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(G::PreviousRoot,
                                                        previous->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(G::NextRoot, next->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(G::TotalRoot, total->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(G::ErrorRoot, failures->GetGPUVirtualAddress());
            commands->SetComputeRootConstantBufferView(G::ControlsRoot, batch->GetGPUVirtualAddress());
            const D3D12_DISPATCH_RAYS_DESC rays = capturedOwner->MakeDispatch(shaderTable, controls.Count, 1);
            commands->DispatchRays(&rays);
            const D3D12_RESOURCE_BARRIER completed[] = {
                UavBarrier(nullptr),
                TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE)};
            commands->ResourceBarrier(UINT(std::size(completed)), completed);
            commands->CopyResource(readback.Get(), failures.Get());
            const D3D12_RESOURCE_BARRIER restore = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restore);
            capturedOwner->CopyInstanceError(commands, instances);
            const D3D12_RESOURCE_BARRIER restoreInstances =
                TransitionBarrier(instances.Error.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restoreInstances);
            status = commands->Close();
            if (FAILED(status))
            {
                error = HResultMessage("Closing DXR Point GI batch", status);
                return false;
            }
            // Every submitted batch retires before cancellation can release its storage.
            if (!capturedOwner->ExecuteAndWait(commands, error) || !capturedOwner->CheckInstanceError(instances, error))
                return false;
            const D3D12_RANGE read{0, sizeof(uint32_t)}, noWrite{0, 0};
            status = readback->Map(0, &read, &data);
            if (FAILED(status))
            {
                error = HResultMessage("Mapping DXR Point GI diagnostics", status);
                return false;
            }
            uint32_t flags;
            std::memcpy(&flags, data, sizeof(flags));
            readback->Unmap(0, &noWrite);
            if (flags)
            {
                error = "DXR Point GI encountered invalid controls, disk indices or nonfinite transport.";
                return false;
            }
            status = allocator->Reset();
            if (SUCCEEDED(status))
                status = commands->Reset(allocator, nullptr);
            if (FAILED(status))
            {
                error = HResultMessage("Resetting DXR Point GI batch", status);
                return false;
            }
            bindScene();
            return true;
        }
    };
    const DispatchCallable2 dispatch{this, cancellation, controls, batch, error, commands, sources, surfaces, nodes, indices, previous, next, total, failures, shaderTable, readback, instances, allocator, bindScene};
    struct PopulationCallable
    {
        G::Controls& controls;
        const DispatchCallable2& dispatch;

        bool operator()(uint32_t count) const
        {
            for (uint32_t begin = 0; begin < count; begin += G::PopulationBatch)
            {
                controls.Begin = begin;
                controls.Count = std::min(G::PopulationBatch, count - begin);
                if (!dispatch())
                    return false;
            }
            return true;
        }
    };
    const PopulationCallable population{controls, dispatch};
    struct SampledPopulationCallable
    {
        G::Controls& controls;
        const PopulationCallable& population;

        bool operator()(uint32_t count, uint32_t samples) const
        {
            for (uint32_t begin = 0; begin < samples; begin += G::SampleBatch)
            {
                controls.SampleBegin = begin;
                controls.SampleCount = std::min(G::SampleBatch, samples - begin);
                if (!population(count))
                    return false;
            }
            return true;
        }
    };
    const SampledPopulationCallable sampledPopulation{controls, population};
    controls.Stage = G::InitializeStage;
    if (!population(pixelCount))
        return false;
    controls.Stage = G::BakeStage;
    for (uint32_t order = 0; order < constants.MaxReflectionBounces; ++order)
    {
        controls.Order = order;
        if (!sampledPopulation(controls.Surfaces,
                               order == 0 ? options.DirectSamples : options.GatherSamples))
            return false;
        previous.Swap(next);
    }
    controls.Stage = G::CameraStage;
    return sampledPopulation(pixelCount, constants.SamplesPerPixel);
}

bool DxrRayTracingRHI::Impl::DispatchProgressivePhotons(const PreparedEmissionScene& emission, const GpuConstants& constants,
                                const ProgressivePhotonOptions& options,
                                ID3D12CommandAllocator* allocator,
                                ID3D12GraphicsCommandList4* commands, ID3D12Resource* shaderTable,
                                const InstanceResources& instances,
                                const std::function<void()>& bindScene,
                                const Detail::CancellationProbe& cancellation,
                                std::string& error) const
{
    const uint32_t pixelCount = constants.Width * constants.Height;
    const uint32_t slots = constants.MaxReflectionBounces + 1;
    const uint32_t lightCapacity = std::min(options.PathsPerPass, DxrPpm::LightBatch);
    uint32_t bucketCount = 1;
    while (bucketCount < lightCapacity)
        bucketCount *= 2;
    const uint64_t photonBytes = uint64_t(lightCapacity) * slots * DxrPpm::PhotonStride;
    const uint64_t visibleBytes = uint64_t(pixelCount) * DxrPpm::VisibleStride;
    const uint64_t pixelBytes = uint64_t(pixelCount) * DxrPpm::PixelStride;
    const uint64_t headBytes = uint64_t(bucketCount) * sizeof(uint32_t);
    ComPtr<IDXGIAdapter3> memoryAdapter;
    if (SUCCEEDED(Adapter.As(&memoryAdapter)))
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if (SUCCEEDED(
                memoryAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory)))
        {
            const uint64_t remaining =
                memory.Budget > memory.CurrentUsage ? memory.Budget - memory.CurrentUsage : 0;
            if (photonBytes + visibleBytes + pixelBytes + headBytes > remaining)
            {
                error = "DXR PPM buffers exceed the available video-memory budget.";
                return false;
            }
        }
    }
    ComPtr<ID3D12Resource> sources, photons, heads, visible, pixels, failures, readback, batchBuffer;
    struct CreateUavCallable
    {
        const Impl* capturedOwner;
        std::string& error;

        bool operator()(uint64_t bytes, ComPtr<ID3D12Resource>& resource) const
        {
            return capturedOwner->CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, resource, error);
        }
    };
    const CreateUavCallable createUav{this, error};
    // A root CBV is two DWORDs regardless of the control block's size.
    // Reuse its upload allocation only after the preceding batch fence.
    const std::array<uint8_t, D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT> initialControls{};
    std::vector<PackedEmitter> layerStorage;
    const std::vector<PackedEmitter>& photonRows = emission.PhotonRows(layerStorage);
    if (!CreateUploadBuffer(photonRows.data(), photonRows.size() * sizeof(PackedEmitter),
                            sources, error) ||
        !CreateUploadBuffer(initialControls.data(), initialControls.size(), batchBuffer, error) ||
        !createUav(photonBytes, photons) || !createUav(headBytes, heads) ||
        !createUav(visibleBytes, visible) || !createUav(pixelBytes, pixels) ||
        !createUav(sizeof(uint32_t), failures) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    constexpr uint32_t CausticsEnabled = 1, IndirectEnabled = 2;
    DxrPpm::Controls controls{};
    controls.Center[0] = emission.Center.X;
    controls.Center[1] = emission.Center.Y;
    controls.Center[2] = emission.Center.Z;
    controls.WorldRadius = emission.Radius;
    controls.InitialRadius = double(emission.Radius) * double(options.InitialRadiusScale);
    controls.Alpha = options.Alpha;
    controls.EmitterCount = uint32_t(emission.Sources.size());
    controls.PathsPerPass = options.PathsPerPass;
    controls.Seed = options.Seed ^ constants.SamplingSeed;
    controls.Classes =
        (options.Caustics ? CausticsEnabled : 0u) | (options.Indirect ? IndirectEnabled : 0u);
    controls.SlotsPerPath = slots;
    controls.BucketCount = bucketCount;
    struct DispatchCallable3
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        DxrPpm::Controls& controls;
        ComPtr<ID3D12Resource>& batchBuffer;
        std::string& error;
        ID3D12GraphicsCommandList4 *& commands;
        ComPtr<ID3D12Resource>& sources;
        ComPtr<ID3D12Resource>& photons;
        ComPtr<ID3D12Resource>& heads;
        ComPtr<ID3D12Resource>& failures;
        ComPtr<ID3D12Resource>& visible;
        ComPtr<ID3D12Resource>& pixels;
        ID3D12Resource *& shaderTable;
        ComPtr<ID3D12Resource>& readback;
        const InstanceResources& instances;
        ID3D12CommandAllocator *& allocator;
        const std::function<void ()>& bindScene;

        bool operator()(uint32_t stage, uint32_t first, uint32_t count) const
        {
            if (cancellation())
                return false;
            controls.Stage = stage;
            controls.Begin = first;
            controls.Count = count;
            void* mapping = nullptr;
            const D3D12_RANGE noRead{0, 0}, written{0, sizeof(controls)};
            HRESULT status = batchBuffer->Map(0, &noRead, &mapping);
            if (FAILED(status))
            {
                error = HResultMessage("Mapping DXR PPM controls", status);
                return false;
            }
            std::memcpy(mapping, &controls, sizeof(controls));
            batchBuffer->Unmap(0, &written);
            commands->SetComputeRootShaderResourceView(DxrPpm::EmitterRoot,
                                                       sources->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrPpm::PhotonsRoot,
                                                        photons->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrPpm::HeadsRoot, heads->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrPpm::ErrorsRoot,
                                                        failures->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrPpm::VisibleRoot,
                                                        visible->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrPpm::PixelsRoot,
                                                        pixels->GetGPUVirtualAddress());
            commands->SetComputeRootConstantBufferView(DxrPpm::ControlsRoot,
                                                       batchBuffer->GetGPUVirtualAddress());
            const D3D12_DISPATCH_RAYS_DESC rays = capturedOwner->MakeDispatch(shaderTable, count, 1);
            commands->DispatchRays(&rays);
            const D3D12_RESOURCE_BARRIER barriers[] = {
                UavBarrier(nullptr),
                TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE)};
            commands->ResourceBarrier(UINT(std::size(barriers)), barriers);
            commands->CopyResource(readback.Get(), failures.Get());
            const D3D12_RESOURCE_BARRIER restore = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restore);
            capturedOwner->CopyInstanceError(commands, instances);
            const D3D12_RESOURCE_BARRIER restoreInstances =
                TransitionBarrier(instances.Error.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restoreInstances);
            status = commands->Close();
            if (FAILED(status))
            {
                error = HResultMessage("Closing DXR PPM batch", status);
                return false;
            }
            if (!capturedOwner->ExecuteAndWait(commands, error) || !capturedOwner->CheckInstanceError(instances, error))
                return false;
            const D3D12_RANGE readRange{0, sizeof(uint32_t)}, noWrite{0, 0};
            status = readback->Map(0, &readRange, &mapping);
            if (FAILED(status))
            {
                error = HResultMessage("Mapping DXR PPM status", status);
                return false;
            }
            uint32_t flags;
            std::memcpy(&flags, mapping, sizeof(flags));
            readback->Unmap(0, &noWrite);
            if (flags)
            {
                error = "DXR PPM encountered invalid controls or nonfinite transport arithmetic.";
                return false;
            }
            status = allocator->Reset();
            if (SUCCEEDED(status))
                status = commands->Reset(allocator, nullptr);
            if (FAILED(status))
            {
                error = HResultMessage("Resetting DXR PPM batch", status);
                return false;
            }
            bindScene();
            return true;
        }
    };
    const DispatchCallable3 dispatch{this, cancellation, controls, batchBuffer, error, commands, sources, photons, heads, failures, visible, pixels, shaderTable, readback, instances, allocator, bindScene};
    struct LinearCallable
    {
        const DispatchCallable3& dispatch;

        bool operator()(uint32_t stage, uint32_t total, uint32_t batch) const
        {
            for (uint32_t first = 0; first < total; first += batch)
                if (!dispatch(stage, first, std::min(batch, total - first)))
                    return false;
            return true;
        }
    };
    const LinearCallable linear{dispatch};
    if (!linear(DxrPpm::Clear, bucketCount, DxrPpm::LinearBatch) ||
        !linear(DxrPpm::Initialize, pixelCount, DxrPpm::LinearBatch))
        return false;
    for (uint32_t pass = 0; pass < constants.SamplesPerPixel; ++pass)
    {
        controls.Pass = pass;
        if (!linear(DxrPpm::Camera, pixelCount, DxrPpm::PixelBatch))
            return false;
        for (uint32_t first = 0; first < options.PathsPerPass; first += lightCapacity)
        {
            controls.LightBegin = first;
            controls.LightCount = std::min(lightCapacity, options.PathsPerPass - first);
            if (!linear(DxrPpm::Clear, bucketCount, DxrPpm::LinearBatch) ||
                !dispatch(DxrPpm::Emit, 0, controls.LightCount) ||
                !linear(DxrPpm::Index, controls.LightCount * slots, DxrPpm::LinearBatch) ||
                !linear(DxrPpm::Gather, pixelCount, DxrPpm::PixelBatch))
                return false;
        }
        // Gather all batches before shrinking R or updating N and tau.
        if (!linear(DxrPpm::Update, pixelCount, DxrPpm::LinearBatch))
            return false;
    }
    return true;
}

bool DxrRayTracingRHI::Impl::DispatchPhotons(const PreparedEmissionScene& emission, const GpuConstants& constants,
                     const PhotonMappingOptions& options, ID3D12CommandAllocator* allocator,
                     ID3D12GraphicsCommandList4* commands, ID3D12Resource* shaderTable,
                     const InstanceResources& instances, const std::function<void()>& bindScene,
                     const Detail::CancellationProbe& cancellation, std::string& error) const
{
    const uint32_t pixels = constants.Width * constants.Height;
    const uint32_t slotsPerPath = constants.MaxReflectionBounces + 1;
    const uint32_t slots = options.PhotonPaths * slotsPerPath;
    uint32_t buckets = 1;
    while (buckets < options.PhotonPaths)
        buckets *= 2;
    const uint64_t recordBytes = uint64_t(slots) * DxrPhoton::RecordStride;
    const uint64_t headBytes = uint64_t(buckets) * sizeof(uint32_t);
    ComPtr<IDXGIAdapter3> memoryAdapter;
    if (SUCCEEDED(Adapter.As(&memoryAdapter)))
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if (SUCCEEDED(
                memoryAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory)))
        {
            const uint64_t available =
                memory.Budget > memory.CurrentUsage ? memory.Budget - memory.CurrentUsage : 0;
            if (recordBytes + headBytes > available)
            {
                error = "DXR photon buffers exceed the available video-memory budget.";
                return false;
            }
        }
    }
    ComPtr<ID3D12Resource> sources, records, heads, failures, readback;
    std::vector<PackedEmitter> layerStorage;
    const std::vector<PackedEmitter>& photonRows = emission.PhotonRows(layerStorage);
    if (!CreateUploadBuffer(photonRows.data(), photonRows.size() * sizeof(PackedEmitter),
                            sources, error) ||
        !CreateBuffer(recordBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, records, error) ||
        !CreateBuffer(headBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, heads, error) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, failures, error) ||
        !CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_FLAG_NONE, readback, error))
        return false;
    constexpr uint32_t CausticsEnabled = 1, IndirectEnabled = 2;
    DxrPhoton::Controls controls{{emission.Center.X, emission.Center.Y, emission.Center.Z},
                                 emission.Radius,
                                 double(emission.Radius) * double(options.RadiusScale),
                                 uint32_t(emission.Sources.size()),
                                 options.PhotonPaths,
                                 slotsPerPath,
                                 buckets,
                                 options.Seed ^ constants.SamplingSeed,
                                 (options.Caustics ? CausticsEnabled : 0u) |
                                     (options.Indirect ? IndirectEnabled : 0u),
                                 0,
                                 0,
                                 0,
                                 0};
    struct DispatchCallable4
    {
        const Impl* capturedOwner;
        const Detail::CancellationProbe& cancellation;
        DxrPhoton::Controls& controls;
        ID3D12GraphicsCommandList4 *& commands;
        ComPtr<ID3D12Resource>& sources;
        ComPtr<ID3D12Resource>& records;
        ComPtr<ID3D12Resource>& heads;
        ComPtr<ID3D12Resource>& failures;
        ID3D12Resource *& shaderTable;
        ComPtr<ID3D12Resource>& readback;
        const InstanceResources& instances;
        std::string& error;
        ID3D12CommandAllocator *& allocator;
        const std::function<void ()>& bindScene;

        bool operator()(uint32_t stage, uint32_t begin, uint32_t count) const
        {
            if (cancellation())
                return false;
            controls.Stage = stage;
            controls.Begin = begin;
            controls.Count = count;
            commands->SetComputeRootShaderResourceView(DxrPhoton::EmitterRoot,
                                                       sources->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrPhoton::RecordsRoot,
                                                        records->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrPhoton::HeadsRoot,
                                                        heads->GetGPUVirtualAddress());
            commands->SetComputeRootUnorderedAccessView(DxrPhoton::ErrorRoot,
                                                        failures->GetGPUVirtualAddress());
            commands->SetComputeRoot32BitConstants(DxrPhoton::ControlsRoot,
                                                   sizeof(controls) / sizeof(uint32_t), &controls, 0);
            const D3D12_DISPATCH_RAYS_DESC rays = capturedOwner->MakeDispatch(shaderTable, count, 1);
            commands->DispatchRays(&rays);
            // Global UAV publication for this offline photon stage includes
            // photon links, film and statistics.
            const D3D12_RESOURCE_BARRIER publish[] = {
                UavBarrier(nullptr),
                TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE)};
            commands->ResourceBarrier(UINT(std::size(publish)), publish);
            commands->CopyResource(readback.Get(), failures.Get());
            const D3D12_RESOURCE_BARRIER restore = TransitionBarrier(failures.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restore);
            capturedOwner->CopyInstanceError(commands, instances);
            const D3D12_RESOURCE_BARRIER restoreInstances =
                TransitionBarrier(instances.Error.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            commands->ResourceBarrier(1, &restoreInstances);
            HRESULT status = commands->Close();
            if (FAILED(status))
            {
                error = HResultMessage("Closing DXR photon batch", status);
                return false;
            }
            if (!capturedOwner->ExecuteAndWait(commands, error) || !capturedOwner->CheckInstanceError(instances, error))
                return false;
            void* data = nullptr;
            const D3D12_RANGE range{0, sizeof(uint32_t)}, noWrite{0, 0};
            status = readback->Map(0, &range, &data);
            if (FAILED(status))
            {
                error = HResultMessage("Mapping DXR photon status", status);
                return false;
            }
            uint32_t flags;
            std::memcpy(&flags, data, sizeof(flags));
            readback->Unmap(0, &noWrite);
            if (flags)
            {
                error =
                    "DXR photon mapping encountered invalid controls or nonfinite transport arithmetic.";
                return false;
            }
            status = allocator->Reset();
            if (SUCCEEDED(status))
                status = commands->Reset(allocator, nullptr);
            if (FAILED(status))
            {
                error = HResultMessage("Resetting DXR photon batch", status);
                return false;
            }
            bindScene();
            return true;
        }
    };
    const DispatchCallable4 dispatch{this, cancellation, controls, commands, sources, records, heads, failures, shaderTable, readback, instances, error, allocator, bindScene};
    const uint32_t clearCount = std::max(pixels, buckets);
    for (uint32_t begin = 0; begin < clearCount; begin += DxrPhoton::IndexBatch)
        if (!dispatch(DxrPhoton::Clear, begin, std::min(DxrPhoton::IndexBatch, clearCount - begin)))
            return false;
    for (uint32_t begin = 0; begin < options.PhotonPaths; begin += DxrPhoton::TransportBatch)
        if (!dispatch(DxrPhoton::Emit, begin,
                      std::min(DxrPhoton::TransportBatch, options.PhotonPaths - begin)))
            return false;
    for (uint32_t begin = 0; begin < slots; begin += DxrPhoton::IndexBatch)
        if (!dispatch(DxrPhoton::Index, begin, std::min(DxrPhoton::IndexBatch, slots - begin)))
            return false;
    for (uint32_t sample = 0; sample < constants.SamplesPerPixel; ++sample)
    {
        controls.Sample = sample;
        for (uint32_t begin = 0; begin < pixels; begin += DxrPhoton::CameraBatch)
            if (!dispatch(DxrPhoton::Camera, begin,
                          std::min(DxrPhoton::CameraBatch, pixels - begin)))
                return false;
    }
    return true;
}
