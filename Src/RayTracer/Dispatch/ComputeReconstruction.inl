// Native Compute dispatch. Included after ComputeShaderRayTracingRHI::Impl in ComputeShaderRayTracingRHI.cpp.

bool ComputeShaderRayTracingRHI::Impl::ReconstructTemporalNative(
    TemporalData::Controls controls, const std::vector<TemporalPixel>& current,
    const std::vector<GeometryGuide>& guides, const std::vector<TemporalPixel>& previous,
    const std::vector<GeometryGuide>& oldGuides, const Detail::CancellationProbe& cancelled,
    std::vector<TemporalPixel>& result, Image& display, std::string& error) const
{
    if (!TemporalRoot &&
        !Check(Device->CreateRootSignature(0, Detail::ComputeTemporalDenoiseRootSignature,
                                           sizeof(Detail::ComputeTemporalDenoiseRootSignature),
                                           IID_PPV_ARGS(&TemporalRoot)),
               "Creating Compute temporal root", error))
        return false;
    if (!CreatePipeline(Detail::ComputeTemporalDenoiseDxil,
                        sizeof(Detail::ComputeTemporalDenoiseDxil), TemporalPipeline,
                        "Creating Compute temporal pipeline", error, TemporalRoot.Get()))
        return false;
    constexpr uint32_t InputCount = 4, OutputCount = 3, ColorOutput = 0, DisplayOutput = 1,
                       ErrorOutput = 2;
    const uint32_t count = controls.Width * controls.Height;
    const uint64_t colorBytes = uint64_t(count) * sizeof(TemporalPixel),
                   displayBytes = uint64_t(count) * sizeof(uint32_t);
    const uint64_t statusOffset = colorBytes + displayBytes;
    const TemporalPixel emptyColor{};
    const GeometryGuide emptyGuide{};
    const void* sources[] = {current.data(), guides.data(),
                             previous.empty() ? &emptyColor : previous.data(),
                             oldGuides.empty() ? &emptyGuide : oldGuides.data()};
    const uint32_t populations[] = {count, count, previous.empty() ? 1 : count,
                                    oldGuides.empty() ? 1 : count};
    const uint32_t strides[] = {sizeof(TemporalPixel), sizeof(GeometryGuide), sizeof(TemporalPixel),
                                sizeof(GeometryGuide)};
    uint64_t allocation = statusOffset + sizeof(uint32_t);
    for (uint32_t i = 0; i < InputCount; ++i)
        allocation += uint64_t(populations[i]) * strides[i];
    if (!CheckVideoMemory(allocation, "Compute temporal reconstruction", error))
        return false;
    GpuBuffer inputs[InputCount], outputs[OutputCount], readback, clear;
    ComPtr<ID3D12Resource> uploads[InputCount];
    for (uint32_t i = 0; i < InputCount; ++i)
        if (!PrepareUpload(inputs[i], sources[i], size_t(populations[i]) * strides[i], uploads[i],
                           error))
            return false;
    const uint64_t outputBytes[] = {colorBytes, displayBytes, sizeof(uint32_t)};
    for (uint32_t i = 0; i < OutputCount; ++i)
        if (!CreateBuffer(outputs[i], outputBytes[i], D3D12_HEAP_TYPE_DEFAULT,
                          i == ErrorOutput ? D3D12_RESOURCE_STATE_COPY_DEST
                                           : D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error))
            return false;
    if (!CreateBuffer(readback, statusOffset + sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, error) ||
        !CreateBuffer(clear, sizeof(uint32_t), D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
        return false;
    void* mapped = nullptr;
    const D3D12_RANGE noRead{0, 0}, noWrite{0, 0}, clearWrite{0, sizeof(uint32_t)};
    if (!Check(clear.Resource->Map(0, &noRead, &mapped), "Mapping Compute temporal clear", error))
        return false;
    std::memset(mapped, 0, sizeof(uint32_t));
    clear.Resource->Unmap(0, &clearWrite);
    D3D12_DESCRIPTOR_HEAP_DESC description{};
    description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    description.NumDescriptors = InputCount + OutputCount;
    description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
               "Creating Compute temporal descriptors", error))
        return false;
    for (uint32_t i = 0; i < InputCount; ++i)
        CreateStructuredSrv(i, inputs[i], populations[i], strides[i], heap.Get());
    CreateStructuredUav(InputCount + ColorOutput, outputs[ColorOutput], count, sizeof(TemporalPixel),
                        heap.Get());
    CreateStructuredUav(InputCount + DisplayOutput, outputs[DisplayOutput], count, sizeof(uint32_t),
                        heap.Get());
    CreateStructuredUav(InputCount + ErrorOutput, outputs[ErrorOutput], 1, sizeof(uint32_t),
                        heap.Get());
    if (cancelled() || !BeginCommands(error))
        return false;
    for (uint32_t i = 0; i < InputCount; ++i)
    {
        CommandList->CopyBufferRegion(inputs[i].Resource.Get(), 0, uploads[i].Get(), 0,
                                      uint64_t(populations[i]) * strides[i]);
        Transition(inputs[i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    CommandList->CopyBufferRegion(outputs[ErrorOutput].Resource.Get(), 0, clear.Resource.Get(), 0,
                                  sizeof(uint32_t));
    Transition(outputs[ErrorOutput], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!ExecuteCommands(error))
        return false;
    clear.Reset();
    for (Microsoft::WRL::ComPtr<ID3D12Resource>& upload : uploads)
        upload.Reset();
    constexpr uint32_t Batch = 262144, Threads = 64;
    ID3D12DescriptorHeap* heaps[] = {heap.Get()};
    for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
    {
        if (cancelled() || !BeginCommands(error))
            return false;
        controls.Count = std::min(Batch, count - controls.Begin);
        Transition(outputs[ErrorOutput], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        CommandList->SetDescriptorHeaps(1, heaps);
        CommandList->SetComputeRootSignature(TemporalRoot.Get());
        CommandList->SetComputeRoot32BitConstants(0, sizeof(controls) / sizeof(uint32_t), &controls,
                                                  0);
        D3D12_GPU_DESCRIPTOR_HANDLE descriptor = heap->GetGPUDescriptorHandleForHeapStart();
        CommandList->SetComputeRootDescriptorTable(1, descriptor);
        descriptor.ptr += uint64_t(InputCount) * DescriptorSize;
        CommandList->SetComputeRootDescriptorTable(2, descriptor);
        CommandList->SetPipelineState(TemporalPipeline.Get());
        CommandList->Dispatch((controls.Count + Threads - 1) / Threads, 1, 1);
        for (Arvo::RayTracing::GpuBuffer& output : outputs)
            UavBarrier(output);
        Transition(outputs[ErrorOutput], D3D12_RESOURCE_STATE_COPY_SOURCE);
        CommandList->CopyBufferRegion(readback.Resource.Get(), statusOffset,
                                      outputs[ErrorOutput].Resource.Get(), 0, sizeof(uint32_t));
        if (!ExecuteCommands(error))
            return false;
        const D3D12_RANGE read{size_t(statusOffset), size_t(statusOffset + sizeof(uint32_t))};
        if (!Check(readback.Resource->Map(0, &read, &mapped), "Reading Compute temporal status",
                   error))
            return false;
        uint32_t failure = 0;
        std::memcpy(&failure, static_cast<const uint8_t*>(mapped) + statusOffset, sizeof(failure));
        readback.Resource->Unmap(0, &noWrite);
        if (failure)
        {
            error = "Compute temporal reconstruction reported invalid configuration or radiance";
            return false;
        }
    }
    if (cancelled() || !BeginCommands(error))
        return false;
    Transition(outputs[ColorOutput], D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(outputs[DisplayOutput], D3D12_RESOURCE_STATE_COPY_SOURCE);
    CommandList->CopyBufferRegion(readback.Resource.Get(), 0, outputs[ColorOutput].Resource.Get(), 0,
                                  colorBytes);
    CommandList->CopyBufferRegion(readback.Resource.Get(), colorBytes,
                                  outputs[DisplayOutput].Resource.Get(), 0, displayBytes);
    if (!ExecuteCommands(error))
        return false;
    std::vector<TemporalPixel> filtered(count);
    Image encoded(controls.Width, controls.Height);
    const D3D12_RANGE read{0, size_t(statusOffset)};
    if (!Check(readback.Resource->Map(0, &read, &mapped), "Reading Compute temporal output", error))
        return false;
    std::memcpy(filtered.data(), mapped, size_t(colorBytes));
    std::memcpy(encoded.GetPixelsRGBA8().data(), static_cast<const uint8_t*>(mapped) + colorBytes,
                size_t(displayBytes));
    readback.Resource->Unmap(0, &noWrite);
    if (cancelled())
        return false;
    result = std::move(filtered);
    display = std::move(encoded);
    return true;
}

template <class GuideOutput>
bool ComputeShaderRayTracingRHI::Impl::GeometryGuideStage(GeometryGuideData::Controls controls,
                        const std::vector<GeometryGuideData::EncodedRay>& rays,
                        const std::vector<RayQueryHit>& hits,
                        const Detail::CancellationProbe& cancelled, std::vector<GuideOutput>& result,
                        std::string& error) const
{
    constexpr bool Generate = std::is_same<GuideOutput, GeometryGuideData::EncodedRay>::value;
    if (!GeometryGuidesRoot &&
        !Check(Device->CreateRootSignature(0, Detail::ComputeGeometryGuidesRootSignature,
                                           sizeof(Detail::ComputeGeometryGuidesRootSignature),
                                           IID_PPV_ARGS(&GeometryGuidesRoot)),
               "Creating Compute geometry guide root", error))
        return false;
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& pipeline = Generate ? GeometryGuideGenerate : GeometryGuideResolve;
    const void* code = Generate ? Detail::ComputeGenerateGeometryGuideRaysDxil
                                : Detail::ComputeResolveGeometryGuideHitsDxil;
    const size_t codeBytes = Generate ? sizeof(Detail::ComputeGenerateGeometryGuideRaysDxil)
                                      : sizeof(Detail::ComputeResolveGeometryGuideHitsDxil);
    if (!CreatePipeline(code, codeBytes, pipeline, "Creating Compute geometry guide pipeline", error,
                        GeometryGuidesRoot.Get()))
        return false;
    const uint32_t count = controls.Width * controls.Height;
    const uint64_t outputBytes = uint64_t(count) * sizeof(GuideOutput),
                   rayBytes = uint64_t(rays.size()) * sizeof(rays[0]),
                   hitBytes = uint64_t(hits.size()) * sizeof(hits[0]);
    if (!CheckVideoMemory(outputBytes + rayBytes + hitBytes + sizeof(uint32_t),
                          "Compute geometry guides", error))
        return false;
    GpuBuffer rayInput, hitInput, output, failures, readback, zero, nullView;
    ComPtr<ID3D12Resource> rayUpload, hitUpload;
    if constexpr (!Generate)
    {
        if (rays.size() != count || hits.size() != count)
        {
            error = "Compute geometry guide input extent mismatch";
            return false;
        }
        if (!PrepareUpload(rayInput, rays.data(), size_t(rayBytes), rayUpload, error) ||
            !PrepareUpload(hitInput, hits.data(), size_t(hitBytes), hitUpload, error))
            return false;
    }
    if (!CreateBuffer(output, outputBytes, D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error) ||
        !CreateBuffer(failures, sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                      error) ||
        !CreateBuffer(readback, outputBytes + sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, error) ||
        !CreateBuffer(zero, sizeof(uint32_t), D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
        return false;
    void* mapped = nullptr;
    const D3D12_RANGE noRead{0, 0}, noWrite{0, 0}, clearWrite{0, sizeof(uint32_t)};
    if (!Check(zero.Resource->Map(0, &noRead, &mapped), "Mapping geometry guide clear", error))
        return false;
    std::memset(mapped, 0, sizeof(uint32_t));
    zero.Resource->Unmap(0, &clearWrite);
    constexpr uint32_t SrvCount = 2, UavCount = 3, GuideDescriptors = SrvCount + UavCount;
    constexpr uint32_t RaySrv = 0, HitSrv = 1, RayUav = 2, GuideUav = 3, ErrorUav = 4;
    D3D12_DESCRIPTOR_HEAP_DESC description{};
    description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    description.NumDescriptors = GuideDescriptors;
    description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
               "Creating geometry guide descriptors", error))
        return false;
    CreateStructuredSrv(RaySrv, rayInput, Generate ? 1 : count, sizeof(GeometryGuideData::EncodedRay),
                        heap.Get());
    CreateStructuredSrv(HitSrv, hitInput, Generate ? 1 : count, sizeof(RayQueryHit), heap.Get());
    CreateStructuredUav(RayUav, Generate ? output : nullView, Generate ? count : 1,
                        sizeof(GeometryGuideData::EncodedRay), heap.Get());
    CreateStructuredUav(GuideUav, Generate ? nullView : output, Generate ? 1 : count,
                        sizeof(GeometryGuide), heap.Get());
    CreateStructuredUav(ErrorUav, failures, 1, sizeof(uint32_t), heap.Get());
    if (cancelled() || !BeginCommands(error))
        return false;
    if constexpr (!Generate)
    {
        CommandList->CopyBufferRegion(rayInput.Resource.Get(), 0, rayUpload.Get(), 0, rayBytes);
        CommandList->CopyBufferRegion(hitInput.Resource.Get(), 0, hitUpload.Get(), 0, hitBytes);
        Transition(rayInput, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        Transition(hitInput, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    CommandList->CopyBufferRegion(failures.Resource.Get(), 0, zero.Resource.Get(), 0,
                                  sizeof(uint32_t));
    Transition(failures, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!ExecuteCommands(error))
        return false;
    zero.Reset();
    rayUpload.Reset();
    hitUpload.Reset();
    constexpr uint32_t Threads = 64, Batch = 262144;
    ID3D12DescriptorHeap* heaps[]{heap.Get()};
    for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
    {
        if (cancelled() || !BeginCommands(error))
            return false;
        controls.Count = std::min(Batch, count - controls.Begin);
        Transition(failures, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        CommandList->SetDescriptorHeaps(1, heaps);
        CommandList->SetComputeRootSignature(GeometryGuidesRoot.Get());
        CommandList->SetComputeRoot32BitConstants(0, sizeof(controls) / sizeof(uint32_t), &controls,
                                                  0);
        D3D12_GPU_DESCRIPTOR_HANDLE descriptor = heap->GetGPUDescriptorHandleForHeapStart();
        CommandList->SetComputeRootDescriptorTable(1, descriptor);
        descriptor.ptr += uint64_t(SrvCount) * DescriptorSize;
        CommandList->SetComputeRootDescriptorTable(2, descriptor);
        CommandList->SetPipelineState(pipeline.Get());
        CommandList->Dispatch((controls.Count + Threads - 1) / Threads, 1, 1);
        UavBarrier(output);
        UavBarrier(failures);
        Transition(failures, D3D12_RESOURCE_STATE_COPY_SOURCE);
        CommandList->CopyBufferRegion(readback.Resource.Get(), outputBytes, failures.Resource.Get(),
                                      0, sizeof(uint32_t));
        if (!ExecuteCommands(error))
            return false;
        const D3D12_RANGE statusRead{size_t(outputBytes), size_t(outputBytes + sizeof(uint32_t))};
        if (!Check(readback.Resource->Map(0, &statusRead, &mapped),
                   "Reading geometry guide diagnostics", error))
            return false;
        uint32_t failure = 0;
        std::memcpy(&failure, static_cast<const uint8_t*>(mapped) + outputBytes, sizeof(failure));
        readback.Resource->Unmap(0, &noWrite);
        if (failure)
        {
            error = "Compute geometry guides encountered invalid dispatch or geometry";
            return false;
        }
    }
    if (cancelled() || !BeginCommands(error))
        return false;
    Transition(output, D3D12_RESOURCE_STATE_COPY_SOURCE);
    CommandList->CopyBufferRegion(readback.Resource.Get(), 0, output.Resource.Get(), 0, outputBytes);
    if (!ExecuteCommands(error))
        return false;
    std::vector<GuideOutput> decoded(count);
    const D3D12_RANGE outputRead{0, size_t(outputBytes)};
    if (!Check(readback.Resource->Map(0, &outputRead, &mapped), "Reading Compute geometry guides",
               error))
        return false;
    std::memcpy(decoded.data(), mapped, size_t(outputBytes));
    readback.Resource->Unmap(0, &noWrite);
    if (cancelled())
        return false;
    result = std::move(decoded);
    return true;
}

bool ComputeShaderRayTracingRHI::Impl::AllocateDenoisedNative(const std::vector<AdaptiveReconstructionData::Pixel>& input,
    AdaptiveReconstructionData::Controls controls, const Detail::CancellationProbe& cancellation,
    std::vector<uint32_t>& result, std::string& error) const
{
    if (!AdaptiveDenoiseRoot &&
        !Check(Device->CreateRootSignature(0, Detail::ComputeAdaptiveDenoiseRootSignature,
            sizeof(Detail::ComputeAdaptiveDenoiseRootSignature), IID_PPV_ARGS(&AdaptiveDenoiseRoot)),
            "CreateRootSignature(adaptive denoising)", error))
        return false;
    if (!CreatePipeline(Detail::ComputeAdaptiveDenoiseDxil, sizeof(Detail::ComputeAdaptiveDenoiseDxil),
        AdaptiveDenoisePipeline, "CreateComputePipelineState(adaptive denoising)", error,
        AdaptiveDenoiseRoot.Get()))
        return false;
    const size_t inputBytes = input.size() * sizeof(input.front()), outputBytes = input.size() * sizeof(uint32_t);
    if (!CheckVideoMemory(inputBytes + outputBytes, "Compute adaptive allocation buffers", error))
        return false;
    GpuBuffer raw, output, readback;
    ComPtr<ID3D12Resource> staging;
    if (!PrepareUpload(raw, input.data(), inputBytes, staging, error) ||
        !CreateBuffer(output, outputBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error) ||
        !CreateBuffer(readback, outputBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE, error))
        return false;
    if (cancellation() || !BeginCommands(error))
        return false;
    CommandList->CopyBufferRegion(raw.Resource.Get(), 0, staging.Get(), 0, inputBytes);
    Transition(raw, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (!ExecuteCommands(error))
        return false;
    staging.Reset();
    constexpr uint32_t Batch = 262144, Threads = 64;
    const uint32_t pixels = uint32_t(input.size());
    for (controls.Begin = 0; controls.Begin < pixels; controls.Begin += Batch)
    {
        if (cancellation() || !BeginCommands(error))
            return false;
        controls.Count = std::min(Batch, pixels - controls.Begin);
        CommandList->SetComputeRootSignature(AdaptiveDenoiseRoot.Get());
        CommandList->SetComputeRoot32BitConstants(0, sizeof(controls) / sizeof(uint32_t), &controls, 0);
        CommandList->SetComputeRootShaderResourceView(1, raw.Resource->GetGPUVirtualAddress());
        CommandList->SetComputeRootUnorderedAccessView(2, output.Resource->GetGPUVirtualAddress());
        CommandList->SetPipelineState(AdaptiveDenoisePipeline.Get());
        CommandList->Dispatch((controls.Count + Threads - 1) / Threads, 1, 1);
        UavBarrier(output);
        if (!ExecuteCommands(error))
            return false;
    }
    if (cancellation() || !BeginCommands(error))
        return false;
    Transition(output, D3D12_RESOURCE_STATE_COPY_SOURCE);
    CommandList->CopyBufferRegion(readback.Resource.Get(), 0, output.Resource.Get(), 0, outputBytes);
    if (!ExecuteCommands(error))
        return false;
    std::vector<uint32_t> candidate(input.size());
    void* mapped = nullptr;
    const D3D12_RANGE range{0, outputBytes}, noWrite{0, 0};
    if (!Check(readback.Resource->Map(0, &range, &mapped), "Map(adaptive allocation)", error))
        return false;
    std::memcpy(candidate.data(), mapped, outputBytes);
    readback.Resource->Unmap(0, &noWrite);
    if (cancellation())
        return false;
    result = std::move(candidate);
    return true;
}

GeometryGuideResult ComputeShaderRayTracingRHI::Impl::CaptureGuidesNative(const Scene &scene, const Camera &camera,
                                        const RenderSettings &settings,
                                        const Detail::CancellationProbe &stopped, bool spatialAlbedo) const
{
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

bool ComputeShaderRayTracingRHI::Impl::ReconstructNative(const LinearFilm &film, const RenderSettings &settings,
                       const GeometryGuideImage *guides,
                       const Detail::CancellationProbe &cancellation, ReconstructedImage &result,
                       std::string &error) const
{
    namespace Data = ReconstructionData;
    if (!ValidateReconstructionInput(film, settings.Reconstruction, error) ||
        !ValidateReconstructionGuides(film, settings.Reconstruction, guides, error))
        return false;
    if (!SpatialDenoiseRoot &&
        !Check(Device->CreateRootSignature(0, Detail::ComputeSpatialDenoiseRootSignature,
                                           sizeof(Detail::ComputeSpatialDenoiseRootSignature),
                                           IID_PPV_ARGS(&SpatialDenoiseRoot)),
               "CreateRootSignature(spatial denoising)", error))
        return false;
    if (!CreatePipeline(Detail::ComputeSpatialDenoiseDxil, sizeof(Detail::ComputeSpatialDenoiseDxil),
                        SpatialDenoisePipeline, "CreateComputePipelineState(spatial denoising)",
                        error, SpatialDenoiseRoot.Get()))
        return false;
    std::vector<Data::Pixel> input;
    input.reserve(film.Pixels.size());
    for (const Arvo::RayTracing::FilmPixel& pixel : film.Pixels)
    {
        if (cancellation())
            return false;
        input.push_back({pixel.MeanRadiance.X, pixel.MeanRadiance.Y, pixel.MeanRadiance.Z,
                         pixel.LuminanceM2, pixel.SampleCount});
        if (guides)
            Data::PackGuide(input.back(), *guides, input.size() - 1);
    }
    const uint32_t pixels = uint32_t(input.size());
    const uint64_t inputBytes = uint64_t(pixels) * sizeof(Data::Pixel);
    const uint64_t colorBytes = uint64_t(pixels) * sizeof(Vec4),
                   displayBytes = uint64_t(pixels) * sizeof(uint32_t);
    const uint64_t statusOffset = colorBytes + displayBytes;
    if (!CheckVideoMemory(inputBytes + 2 * colorBytes + displayBytes + sizeof(uint32_t),
                          "Compute reconstruction buffers", error))
        return false;
    GpuBuffer raw, previous, next, display, failures, readback, zeroUpload;
    ComPtr<ID3D12Resource> staging;
    if (!PrepareUpload(raw, input.data(), size_t(inputBytes), staging, error))
        return false;
    for (Arvo::RayTracing::GpuBuffer* buffer : {&previous, &next, &display, &failures})
    {
        const uint64_t bytes = buffer == &failures  ? sizeof(uint32_t)
                               : buffer == &display ? displayBytes
                                                    : colorBytes;
        if (!CreateBuffer(*buffer, bytes, D3D12_HEAP_TYPE_DEFAULT,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, error))
            return false;
    }
    if (!CreateBuffer(readback, statusOffset + sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK,
                      D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, error))
        return false;
    if (!CreateBuffer(zeroUpload, sizeof(uint32_t), D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, error))
        return false;
    void* zeroData = nullptr;
    const D3D12_RANGE noRead{0, 0}, zeroWritten{0, sizeof(uint32_t)};
    if (!Check(zeroUpload.Resource->Map(0, &noRead, &zeroData), "Map(reconstruction clear)", error))
        return false;
    std::memset(zeroData, 0, sizeof(uint32_t));
    zeroUpload.Resource->Unmap(0, &zeroWritten);
    constexpr uint32_t SrvCount = 2, UavCount = 3, ReconstructionDescriptors = SrvCount + UavCount;
    constexpr uint32_t RawSlot = 0, PreviousSlot = 1, NextSlot = 2, FailureSlot = 3, DisplaySlot = 4;
    D3D12_DESCRIPTOR_HEAP_DESC description{};
    description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    description.NumDescriptors = ReconstructionDescriptors;
    description.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    if (!Check(Device->CreateDescriptorHeap(&description, IID_PPV_ARGS(&heap)),
               "CreateDescriptorHeap(spatial denoising)", error))
        return false;
    CreateStructuredSrv(RawSlot, raw, pixels, sizeof(Data::Pixel), heap.Get());
    CreateStructuredUav(FailureSlot, failures, 1, sizeof(uint32_t), heap.Get());
    CreateStructuredUav(DisplaySlot, display, pixels, sizeof(uint32_t), heap.Get());
    if (cancellation() || !BeginCommands(error))
        return false;
    CommandList->CopyBufferRegion(raw.Resource.Get(), 0, staging.Get(), 0, inputBytes);
    Transition(raw, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12DescriptorHeap* heaps[]{heap.Get()};
    CommandList->SetDescriptorHeaps(1, heaps);
    Transition(failures, D3D12_RESOURCE_STATE_COPY_DEST);
    CommandList->CopyBufferRegion(failures.Resource.Get(), 0, zeroUpload.Resource.Get(), 0,
                                  sizeof(uint32_t));
    Transition(failures, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!ExecuteCommands(error))
        return false;
    staging.Reset();
    zeroUpload.Reset();
    const Arvo::RayTracing::ReconstructionOptions& options = settings.Reconstruction;
    Data::Controls controls{film.Width,
                            film.Height,
                            0,
                            0,
                            0,
                            ReconstructionUsesMoments(settings.Integrator) ? Data::MomentGuidance : 0,
                            options.NoiseScale,
                            options.RelativeColorScale,
                            options.AbsoluteColorScale,
                            settings.GammaCorrection ? 1u : 0u,
                            options.NormalScale,
                            options.RelativePlaneScale};
    if (guides)
        controls.Flags |= Data::GeometryGuidance;
    constexpr uint32_t Batch = 262144, Threads = 64;
    for (controls.Pass = 0; controls.Pass < options.Passes; ++controls.Pass)
    {
        CreateStructuredSrv(PreviousSlot, previous, pixels, sizeof(Vec4), heap.Get());
        CreateStructuredUav(NextSlot, next, pixels, sizeof(Vec4), heap.Get());
        for (controls.Begin = 0; controls.Begin < pixels; controls.Begin += Batch)
        {
            if (cancellation() || !BeginCommands(error))
                return false;
            controls.Count = std::min(Batch, pixels - controls.Begin);
            Transition(previous, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            Transition(next, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            Transition(failures, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            CommandList->SetDescriptorHeaps(1, heaps);
            CommandList->SetComputeRootSignature(SpatialDenoiseRoot.Get());
            CommandList->SetComputeRoot32BitConstants(0, sizeof(controls) / sizeof(uint32_t),
                                                      &controls, 0);
            D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
            CommandList->SetComputeRootDescriptorTable(1, handle);
            handle.ptr += uint64_t(SrvCount) * DescriptorSize;
            CommandList->SetComputeRootDescriptorTable(2, handle);
            CommandList->SetPipelineState(SpatialDenoisePipeline.Get());
            CommandList->Dispatch((controls.Count + Threads - 1) / Threads, 1, 1);
            UavBarrier(next);
            UavBarrier(display);
            UavBarrier(failures);
            Transition(failures, D3D12_RESOURCE_STATE_COPY_SOURCE);
            CommandList->CopyBufferRegion(readback.Resource.Get(), statusOffset,
                                          failures.Resource.Get(), 0, sizeof(uint32_t));
            if (!ExecuteCommands(error))
                return false;
            const D3D12_RANGE read{size_t(statusOffset), size_t(statusOffset + sizeof(uint32_t))},
                noWrite{0, 0};
            void* data = nullptr;
            if (!Check(readback.Resource->Map(0, &read, &data), "Map(reconstruction status)", error))
                return false;
            uint32_t failure = 0;
            std::memcpy(&failure, static_cast<const uint8_t*>(data) + statusOffset, sizeof(failure));
            readback.Resource->Unmap(0, &noWrite);
            if (failure)
            {
                error = "Compute spatial denoising reported invalid state";
                return false;
            }
        }
        std::swap(previous, next);
    }
    if (cancellation() || !BeginCommands(error))
        return false;
    Transition(previous, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(display, D3D12_RESOURCE_STATE_COPY_SOURCE);
    CommandList->CopyBufferRegion(readback.Resource.Get(), 0, previous.Resource.Get(), 0, colorBytes);
    CommandList->CopyBufferRegion(readback.Resource.Get(), colorBytes, display.Resource.Get(), 0,
                                  displayBytes);
    if (!ExecuteCommands(error))
        return false;
    ReconstructedImage output{film.Width, film.Height, {}, Image(film.Width, film.Height)};
    output.Pixels.resize(pixels);
    const D3D12_RANGE read{0, size_t(statusOffset)}, noWrite{0, 0};
    void* data = nullptr;
    if (!Check(readback.Resource->Map(0, &read, &data), "Map(reconstructed image)", error))
        return false;
    const Arvo::RayTracing::Vec4* colors = static_cast<const Vec4*>(data);
    bool stopped = false;
    for (uint32_t row = 0; row < film.Height && !stopped; ++row)
    {
        stopped = cancellation();
        const size_t first = size_t(row) * film.Width;
        for (uint32_t x = 0; x < film.Width; ++x)
            output.Pixels[first + x] = {colors[first + x].X, colors[first + x].Y,
                                        colors[first + x].Z};
        std::memcpy(output.Display.GetPixelsRGBA8().data() + first * sizeof(uint32_t),
                    static_cast<const uint8_t*>(data) + colorBytes + first * sizeof(uint32_t),
                    size_t(film.Width) * sizeof(uint32_t));
    }
    readback.Resource->Unmap(0, &noWrite);
    if (stopped)
        return false;
    result = std::move(output);
    return true;
}
