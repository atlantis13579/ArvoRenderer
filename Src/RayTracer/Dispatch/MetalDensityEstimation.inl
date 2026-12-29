// Native Metal dispatch. Included after MetalRayTracingRHI::Impl in MetalRayTracingRHI.mm.

bool MetalRayTracingRHI::Impl::EnsureProgressivePipelines(std::string& error) const
{
    if (ProgressivePipelines[MetalPpm::ClearStage])
        return true;
    @autoreleasepool
    {
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.fastMathEnabled = NO;
        if (@available(macOS 11.0, *))
            options.languageVersion = MTLLanguageVersion2_3;
        else
        {
            ReleaseObject(options);
            error = "Metal PPM requires macOS 11 or later for its MSL 2.3 arithmetic leaves.";
            return false;
        }
        NSError* detail = nil;
        ConfigureTraversal(options);
        id<MTLLibrary> library =
            [Device newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalPpmSource]
                                 options:options
                                   error:&detail];
        ReleaseObject(options);
        if (!library)
        {
            error = ErrorDescription(detail, "Metal PPM compilation failed.");
            return false;
        }
        NSString* names[MetalPpm::StageCount] = {@"ArvoPpmClear", @"ArvoPpmInitialize", @"ArvoPpmCamera",
                                                 @"ArvoPpmEmit",  @"ArvoPpmIndex",      @"ArvoPpmGather",
                                                 @"ArvoPpmUpdate"};
        id<MTLComputePipelineState> compiled[MetalPpm::StageCount] = {};
        bool complete = true;
        for (uint32_t stage = 0; stage < MetalPpm::StageCount && complete; ++stage)
        {
            id<MTLFunction> function = [library newFunctionWithName:names[stage]];
            if (function)
                compiled[stage] = [Device newComputePipelineStateWithFunction:function error:&detail];
            ReleaseObject(function);
            if (!compiled[stage])
            {
                error = ErrorDescription(detail, "Metal PPM pipeline creation failed.");
                complete = false;
            }
            else if (compiled[stage].maxTotalThreadsPerThreadgroup < MetalPpm::ThreadsPerGroup)
            {
                error = "Metal PPM pipeline does not support its threadgroup size.";
                complete = false;
            }
        }
        ReleaseObject(library);
        if (!complete)
        {
            for (id<MTLComputePipelineState> pipeline : compiled)
                ReleaseObject(pipeline);
            return false;
        }
        for (uint32_t stage = 0; stage < MetalPpm::StageCount; ++stage)
            ProgressivePipelines[stage] = compiled[stage];
        return true;
    }
}

bool MetalRayTracingRHI::Impl::RenderProgressivePhotons(const Scene& scene, FrameConstants constants,
                              const ProgressivePhotonOptions& options,
                              const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    if (!EnsureProgressivePipelines(result.Error))
        return false;
    const PreparedEmissionScene emission = MetalEmission::PrepareEmitters(scene);
    for (const PackedEmitter& source : emission.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "Metal PPM requires shadow casting on every emitter.";
            return false;
        }
    const uint32_t pixelCount = constants.Width * constants.Height;
    const uint32_t capacity = std::min(options.PathsPerPass, MetalPpm::LightBatch);
    const uint32_t slotsPerPath = constants.MaxReflectionBounces + 1;
    uint32_t buckets = 1;
    while (buckets < capacity)
        buckets *= 2;
    const size_t photonBytes = size_t(capacity) * slotsPerPath * MetalPpm::PhotonStride;
    const size_t visibleBytes = size_t(pixelCount) * MetalPpm::VisibleStride;
    const size_t pixelBytes = size_t(pixelCount) * MetalPpm::PixelStride;
    if (std::max({photonBytes, visibleBytes, pixelBytes}) > Device.maxBufferLength)
    {
        result.Error =
            "Metal PPM persistent or batch storage exceeds the device's maximum buffer length.";
        return false;
    }
    Buffer sources, photons, heads, visible, pixels, statistics, errors;
    constexpr uint32_t CounterRows = std::max(MetalPpm::LightBatch, MetalPpm::PixelBatch);
    std::vector<PackedEmitter> layerStorage;
    const std::vector<PackedEmitter>& photonRows = emission.PhotonRows(layerStorage);
    if (!CreateVectorBuffer(sources, photonRows, "Arvo Metal PPM emitters", result.Error) ||
        !CreateBuffer(photons, photonBytes, nullptr, "Arvo Metal PPM photons", result.Error) ||
        !CreateBuffer(heads, size_t(buckets) * sizeof(uint32_t), nullptr, "Arvo Metal PPM grid",
                      result.Error) ||
        !CreateBuffer(visible, visibleBytes, nullptr, "Arvo Metal PPM visible points", result.Error) ||
        !CreateBuffer(pixels, pixelBytes, nullptr, "Arvo Metal PPM persistent state", result.Error) ||
        !CreateBuffer(statistics, size_t(CounterRows) * sizeof(GroupStatistics), nullptr,
                      "Arvo Metal PPM statistics", result.Error) ||
        !CreateBuffer(errors, sizeof(uint32_t), nullptr, "Arvo Metal PPM error", result.Error))
        return false;
    constexpr uint32_t CausticsEnabled = 1, IndirectEnabled = 2;
    MetalPpm::Controls controls{};
    controls.Center[0] = emission.Center.X;
    controls.Center[1] = emission.Center.Y;
    controls.Center[2] = emission.Center.Z;
    controls.WorldRadius = emission.Radius;
    controls.Sources = uint32_t(emission.Sources.size());
    controls.PathsPerPass = options.PathsPerPass;
    controls.SlotsPerPath = slotsPerPath;
    controls.Buckets = buckets;
    controls.Seed = options.Seed ^ constants.SamplingSeed;
    controls.Classes =
        (options.Caustics ? CausticsEnabled : 0) | (options.Indirect ? IndirectEnabled : 0);
    controls.InitialRadiusScale = options.InitialRadiusScale;
    controls.Alpha = options.Alpha;
    const std::function<bool(uint32_t, uint32_t, uint32_t)> dispatch = [&](uint32_t stage, uint32_t first, uint32_t count) {
        if (cancellation() || !ResetTraversalError(result.Error))
            return false;
        controls.First = first;
        controls.Count = count;
        @autoreleasepool
        {
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!command || !encoder)
            {
                result.Error = "Metal PPM command allocation failed.";
                return false;
            }
            [encoder setComputePipelineState:ProgressivePipelines[stage]];
            [encoder setBuffer:Nodes.Handle offset:0 atIndex:0];
            [encoder setBuffer:PrimitiveRefs.Handle offset:0 atIndex:1];
            [encoder setBuffer:Triangles.Handle offset:0 atIndex:2];
            [encoder setBuffer:Spheres.Handle offset:0 atIndex:3];
            [encoder setBuffer:Materials.Handle offset:0 atIndex:4];
            [encoder setBuffer:sources.Handle offset:0 atIndex:5];
            [encoder setBytes:&constants length:sizeof(constants) atIndex:6];
            [encoder setBuffer:Accumulation.Handle offset:0 atIndex:7];
            [encoder setBuffer:SampleCounts.Handle offset:0 atIndex:8];
            [encoder setBuffer:statistics.Handle offset:0 atIndex:9];
            [encoder setBuffer:TextureDescriptors.Handle offset:0 atIndex:10];
            [encoder setBuffer:TextureTexels.Handle offset:0 atIndex:11];
            [encoder setBuffer:SampleTargets.Handle offset:0 atIndex:12];
            BindInstanceBuffers(encoder);
            [encoder setBuffer:photons.Handle offset:0 atIndex:MetalPpm::PhotonsBinding];
            [encoder setBuffer:heads.Handle offset:0 atIndex:MetalPpm::HeadsBinding];
            [encoder setBytes:&controls length:sizeof(controls) atIndex:MetalPpm::ControlsBinding];
            [encoder setBuffer:errors.Handle offset:0 atIndex:MetalPpm::ErrorBinding];
            [encoder setBuffer:visible.Handle offset:0 atIndex:MetalPpm::VisibleBinding];
            [encoder setBuffer:pixels.Handle offset:0 atIndex:MetalPpm::PixelsBinding];
            const uint32_t groups = (count + MetalPpm::ThreadsPerGroup - 1) / MetalPpm::ThreadsPerGroup;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(MetalPpm::ThreadsPerGroup, 1, 1)];
            [encoder endEncoding];
            // Completed commands publish the hash links and wide state before
            // buffer reuse. Cancellation also waits for outstanding GPU work.
            if (!CommitAndWait(command, "Metal PPM dispatch", cancellation, result.Error) ||
                !CheckTraversalError(result.Error))
                return false;
        }
        const uint32_t* failure = static_cast<const uint32_t*>(errors.Handle.contents);
        if (!failure || *failure)
        {
            result.Error = "Metal PPM kernel reported invalid configuration or numerical state.";
            return false;
        }
        if (stage == MetalPpm::CameraStage || stage == MetalPpm::EmitStage ||
            stage == MetalPpm::GatherStage)
        {
            const GroupStatistics* counters = static_cast<const GroupStatistics*>(statistics.Handle.contents);
            if (!counters)
            {
                result.Error = "Metal PPM statistics readback is unavailable.";
                return false;
            }
            for (uint32_t row = 0; row < count; ++row)
            {
                result.Statistics.PrimaryRays += counters[row].PrimaryRays.Value();
                result.Statistics.ShadowRays += counters[row].ShadowRays.Value();
                result.Statistics.ReflectionRays += counters[row].ReflectionRays.Value();
                result.Statistics.PrimitiveTests += counters[row].PrimitiveTests.Value();
            }
        }
        return true;
    };
    const std::function<bool(uint32_t, uint32_t, uint32_t)> batch = [&](uint32_t stage, uint32_t total, uint32_t capacity) {
        for (uint32_t first = 0; first < total; first += capacity)
            if (!dispatch(stage, first, std::min(capacity, total - first)))
                return false;
        return true;
    };
    if (!batch(MetalPpm::ClearStage, buckets, MetalPpm::LinearBatch) ||
        !batch(MetalPpm::InitializeStage, pixelCount, MetalPpm::LinearBatch))
        return false;
    for (controls.Pass = 0; controls.Pass < constants.TotalSamples; ++controls.Pass)
    {
        if (!batch(MetalPpm::CameraStage, pixelCount, MetalPpm::PixelBatch))
            return false;
        for (uint32_t first = 0; first < options.PathsPerPass; first += capacity)
        {
            controls.LightBegin = first;
            controls.LightCount = std::min(capacity, options.PathsPerPass - first);
            if (!batch(MetalPpm::ClearStage, buckets, MetalPpm::LinearBatch) ||
                !dispatch(MetalPpm::EmitStage, 0, controls.LightCount) ||
                !batch(MetalPpm::IndexStage, controls.LightCount * slotsPerPath, MetalPpm::LinearBatch) ||
                !batch(MetalPpm::GatherStage, pixelCount, MetalPpm::PixelBatch))
                return false;
        }
        if (!batch(MetalPpm::UpdateStage, pixelCount, MetalPpm::LinearBatch))
            return false;
    }
    return true;
}

bool MetalRayTracingRHI::Impl::EnsurePhotonPipelines(std::string& error) const
{
    if (PhotonPipelines[MetalPhoton::ClearStage])
        return true;
    @autoreleasepool
    {
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        // WideMath uses rounded products and explicit FMA residuals.
        options.fastMathEnabled = NO;
        if (@available(macOS 11.0, *))
            options.languageVersion = MTLLanguageVersion2_3;
        else
        {
            ReleaseObject(options);
            error = "Metal photon mapping requires macOS 11 or later for its MSL 2.3 arithmetic leaves.";
            return false;
        }
        NSError* detail = nil;
        ConfigureTraversal(options);
        id<MTLLibrary> library =
            [Device newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalPhotonSource]
                                 options:options
                                   error:&detail];
        ReleaseObject(options);
        if (!library)
        {
            error = ErrorDescription(detail, "Metal photon compilation failed.");
            return false;
        }
        NSString* entries[MetalPhoton::StageCount] = {@"ArvoPhotonClear", @"ArvoPhotonEmit",
                                                      @"ArvoPhotonIndex", @"ArvoPhotonCamera"};
        id<MTLComputePipelineState> compiled[MetalPhoton::StageCount] = {};
        bool complete = true;
        for (uint32_t stage = 0; stage < MetalPhoton::StageCount && complete; ++stage)
        {
            id<MTLFunction> entry = [library newFunctionWithName:entries[stage]];
            if (entry)
                compiled[stage] = [Device newComputePipelineStateWithFunction:entry error:&detail];
            ReleaseObject(entry);
            if (!compiled[stage])
            {
                error = ErrorDescription(detail, "Metal photon pipeline creation failed.");
                complete = false;
            }
            else if (compiled[stage].maxTotalThreadsPerThreadgroup < MetalPhoton::ThreadsPerGroup)
            {
                error = "Metal photon pipeline does not support its threadgroup size.";
                complete = false;
            }
        }
        ReleaseObject(library);
        if (!complete)
        {
            for (id<MTLComputePipelineState> pipeline : compiled)
                ReleaseObject(pipeline);
            return false;
        }
        for (uint32_t stage = 0; stage < MetalPhoton::StageCount; ++stage)
            PhotonPipelines[stage] = compiled[stage];
        return true;
    }
}

bool MetalRayTracingRHI::Impl::RenderPhotons(const Scene& scene, FrameConstants constants, const PhotonMappingOptions& options,
                   const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    if (!EnsurePhotonPipelines(result.Error))
        return false;
    const PreparedEmissionScene emission = MetalEmission::PrepareEmitters(scene);
    for (const PackedEmitter& source : emission.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "Metal photon mapping requires shadow casting on every emitter.";
            return false;
        }
    uint32_t buckets = 1;
    while (buckets < options.PhotonPaths)
        buckets *= 2;
    const uint32_t pixels = constants.Width * constants.Height,
                   slotsPerPath = constants.MaxReflectionBounces + 1;
    const uint32_t slotCount = options.PhotonPaths * slotsPerPath;
    const size_t recordBytes = size_t(slotCount) * sizeof(MetalPhoton::Photon);
    if (recordBytes > Device.maxBufferLength)
    {
        result.Error = "The requested Metal photon map exceeds this device's maximum buffer length.";
        return false;
    }
    Buffer emitters, records, heads, statistics, failure;
    std::vector<PackedEmitter> layerStorage;
    const std::vector<PackedEmitter>& photonRows = emission.PhotonRows(layerStorage);
    if (!CreateVectorBuffer(emitters, photonRows, "Arvo Metal photon emitters", result.Error) ||
        !CreateBuffer(records, recordBytes, nullptr, "Arvo Metal photons", result.Error) ||
        !CreateBuffer(heads, size_t(buckets) * sizeof(uint32_t), nullptr, "Arvo Metal photon grid",
                      result.Error) ||
        !CreateBuffer(statistics, size_t(MetalPhoton::TransportBatch) * sizeof(GroupStatistics), nullptr,
                      "Arvo Metal photon counters", result.Error) ||
        !CreateBuffer(failure, sizeof(uint32_t), nullptr, "Arvo Metal photon status", result.Error))
        return false;
    constexpr uint32_t CausticsEnabled = 1, IndirectEnabled = 2;
    MetalPhoton::Controls controls{{emission.Center.X, emission.Center.Y, emission.Center.Z},
                                   emission.Radius,
                                   uint32_t(emission.Sources.size()),
                                   options.PhotonPaths,
                                   slotsPerPath,
                                   buckets,
                                   options.Seed ^ constants.SamplingSeed,
                                   (options.Caustics ? CausticsEnabled : 0) |
                                       (options.Indirect ? IndirectEnabled : 0),
                                   0,
                                   0,
                                   options.RadiusScale,
                                   0,
                                   {}};
    std::function<bool(uint32_t, uint32_t, uint32_t)> dispatch = [&](uint32_t stage, uint32_t threads, uint32_t counterRows = 0) {
        if (cancellation() || !ResetTraversalError(result.Error))
            return false;
        @autoreleasepool
        {
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!command || !encoder)
            {
                result.Error = "Metal photon command allocation failed.";
                return false;
            }
            [encoder setComputePipelineState:PhotonPipelines[stage]];
            [encoder setBuffer:Nodes.Handle offset:0 atIndex:0];
            [encoder setBuffer:PrimitiveRefs.Handle offset:0 atIndex:1];
            [encoder setBuffer:Triangles.Handle offset:0 atIndex:2];
            [encoder setBuffer:Spheres.Handle offset:0 atIndex:3];
            [encoder setBuffer:Materials.Handle offset:0 atIndex:4];
            [encoder setBuffer:emitters.Handle offset:0 atIndex:5];
            [encoder setBytes:&constants length:sizeof(constants) atIndex:6];
            [encoder setBuffer:Accumulation.Handle offset:0 atIndex:7];
            [encoder setBuffer:SampleCounts.Handle offset:0 atIndex:8];
            [encoder setBuffer:statistics.Handle offset:0 atIndex:9];
            [encoder setBuffer:TextureDescriptors.Handle offset:0 atIndex:10];
            [encoder setBuffer:TextureTexels.Handle offset:0 atIndex:11];
            [encoder setBuffer:SampleTargets.Handle offset:0 atIndex:12];
            BindInstanceBuffers(encoder);
            [encoder setBuffer:records.Handle offset:0 atIndex:MetalPhoton::RecordsBinding];
            [encoder setBuffer:heads.Handle offset:0 atIndex:MetalPhoton::HeadsBinding];
            [encoder setBytes:&controls length:sizeof(controls) atIndex:MetalPhoton::ControlsBinding];
            [encoder setBuffer:failure.Handle offset:0 atIndex:MetalPhoton::ErrorBinding];
            uint32_t groups = (threads + MetalPhoton::ThreadsPerGroup - 1) / MetalPhoton::ThreadsPerGroup;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(MetalPhoton::ThreadsPerGroup, 1, 1)];
            [encoder endEncoding];
            // Complete each bounded pass before reading shared status, reusing
            // controls, querying the immutable map or releasing local buffers.
            if (!CommitAndWait(command, "Metal photon dispatch", cancellation, result.Error) ||
                !CheckTraversalError(result.Error))
                return false;
        }
        const uint32_t* status = static_cast<const uint32_t*>(failure.Handle.contents);
        const GroupStatistics* counters = static_cast<const GroupStatistics*>(statistics.Handle.contents);
        if (!status || (counterRows && !counters))
        {
            result.Error = "Metal photon readback is unavailable.";
            return false;
        }
        if (*status)
        {
            result.Error = "Metal photon kernel reported invalid configuration or numerical state.";
            return false;
        }
        for (uint32_t row = 0; row < counterRows; ++row)
        {
            result.Statistics.PrimaryRays += counters[row].PrimaryRays.Value();
            result.Statistics.ShadowRays += counters[row].ShadowRays.Value();
            result.Statistics.ReflectionRays += counters[row].ReflectionRays.Value();
            result.Statistics.PrimitiveTests += counters[row].PrimitiveTests.Value();
        }
        return true;
    };
    if (!dispatch(MetalPhoton::ClearStage, buckets, 0))
        return false;
    for (uint32_t first = 0; first < options.PhotonPaths; first += MetalPhoton::TransportBatch)
    {
        controls.First = first;
        controls.Count = std::min(MetalPhoton::TransportBatch, options.PhotonPaths - first);
        if (!dispatch(MetalPhoton::EmitStage, controls.Count, controls.Count))
            return false;
    }
    for (uint32_t first = 0; first < slotCount; first += MetalPhoton::IndexBatch)
    {
        controls.First = first;
        controls.Count = std::min(MetalPhoton::IndexBatch, slotCount - first);
        if (!dispatch(MetalPhoton::IndexStage, controls.Count, 0))
            return false;
    }
    // Camera tiles share the full-scene emission seed/budget and disk radius.
    for (controls.Sample = 0; controls.Sample < constants.TotalSamples; ++controls.Sample)
        for (uint32_t first = 0; first < pixels; first += MetalPhoton::TransportBatch)
        {
            controls.First = first;
            controls.Count = std::min(MetalPhoton::TransportBatch, pixels - first);
            if (!dispatch(MetalPhoton::CameraStage, controls.Count, controls.Count))
                return false;
        }
    return true;
}

bool MetalRayTracingRHI::Impl::EnsurePointGiPipelines(std::string& error) const
{
    namespace G = MetalPointGi;
    if (PointGiPipelines[G::Initialize] != nil)
        return true;
    if (@available(macOS 11.0, *))
    {
        NSError* detail = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion2_3;
        options.fastMathEnabled = NO;
        ConfigureTraversal(options);
        id<MTLLibrary> library =
            [Device newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalPointGiSource]
                                 options:options
                                   error:&detail];
        ReleaseObject(options);
        if (library == nil)
        {
            error = ErrorDescription(detail, "Metal Point GI compilation failed.");
            return false;
        }
        constexpr const char* Entries[G::StageCount] = {"ArvoPointGiInitialize", "ArvoPointGiBake",
                                                        "ArvoPointGiCamera"};
        id<MTLComputePipelineState> compiled[G::StageCount] = {};
        bool valid = true;
        for (uint32_t stage = 0; stage < G::StageCount && valid; ++stage)
        {
            id<MTLFunction> entry =
                [library newFunctionWithName:[NSString stringWithUTF8String:Entries[stage]]];
            if (entry != nil)
                compiled[stage] = [Device newComputePipelineStateWithFunction:entry error:&detail];
            ReleaseObject(entry);
            if (compiled[stage] == nil || compiled[stage].maxTotalThreadsPerThreadgroup < G::Threads)
            {
                error =
                    std::string(Entries[stage]) + ": " +
                    ErrorDescription(detail, "Metal Point GI pipeline cannot support its threadgroup.");
                valid = false;
            }
        }
        ReleaseObject(library);
        for (uint32_t stage = 0; stage < G::StageCount; ++stage)
            if (valid)
                PointGiPipelines[stage] = compiled[stage];
            else
                ReleaseObject(compiled[stage]);
        return valid;
    }
    error = "Metal Point GI requires macOS 11 or later for MSL 2.3 arithmetic.";
    return false;
}

bool MetalRayTracingRHI::Impl::RenderPointGi(const Scene& scene, const FrameConstants& constants, const PointGiOptions& options,
                   const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    namespace G = MetalPointGi;
    if (!ValidatePointGiOptions(options, result.Error))
        return false;
    const PreparedEmissionScene emission = MetalEmission::PrepareEmitters(scene);
    constexpr size_t UniformSourceLimit = size_t(1) << 24;
    if (emission.Sources.size() > UniformSourceLimit)
    {
        result.Error = "Metal Point GI emitter count exceeds the uniform sampler's exact range.";
        return false;
    }
    for (const PackedEmitter& source : emission.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "Metal Point GI requires shadow casting on every emitter.";
            return false;
        }
    G::Geometry geometry;
    if (constants.MaxReflectionBounces &&
        !G::BuildGeometry(scene, options, cancellation, geometry, result.Error))
        return false;
    if (cancellation() || !EnsurePointGiPipelines(result.Error))
        return false;
    const size_t radianceBytes = geometry.Surfaces.size() * sizeof(G::Radiance);
    const size_t maximumBytes = std::max(
        {geometry.Surfaces.size() * sizeof(G::Surface), geometry.Nodes.size() * sizeof(G::Node),
         geometry.Indices.size() * sizeof(uint32_t), emission.Sources.size() * sizeof(PackedEmitter),
         radianceBytes, size_t(G::WorkBatch) * sizeof(GroupStatistics)});
    if (maximumBytes > Device.maxBufferLength)
    {
        result.Error = "Metal Point GI cache exceeds the device's maximum buffer length.";
        return false;
    }
    Buffer sources, surfaces, nodes, indices, previous, next, total, statistics, errors;
    if (!CreateVectorBuffer(sources, emission.Sources, "Arvo Metal Point GI emitters", result.Error) ||
        !CreateVectorBuffer(surfaces, geometry.Surfaces, "Arvo Metal Point GI surfaces", result.Error) ||
        !CreateVectorBuffer(nodes, geometry.Nodes, "Arvo Metal Point GI hierarchy", result.Error) ||
        !CreateVectorBuffer(indices, geometry.Indices, "Arvo Metal Point GI indices", result.Error) ||
        !CreateBuffer(previous, radianceBytes, nullptr, "Arvo Metal Point GI previous order",
                      result.Error) ||
        !CreateBuffer(next, radianceBytes, nullptr, "Arvo Metal Point GI next order", result.Error) ||
        !CreateBuffer(total, radianceBytes, nullptr, "Arvo Metal Point GI total", result.Error) ||
        !CreateBuffer(statistics, size_t(G::WorkBatch) * sizeof(GroupStatistics), nullptr,
                      "Arvo Metal Point GI statistics", result.Error) ||
        !CreateBuffer(errors, sizeof(uint32_t), nullptr, "Arvo Metal Point GI status", result.Error))
        return false;
    G::Controls controls{uint32_t(geometry.Surfaces.size()),
                         uint32_t(geometry.Nodes.size()),
                         uint32_t(emission.Sources.size()),
                         options.Seed ^ constants.SamplingSeed,
                         options.DirectSamples,
                         options.GatherSamples};
    const std::function<bool(uint32_t, uint32_t, uint32_t)> dispatch = [&](uint32_t stage, uint32_t first, uint32_t count) {
        if (cancellation() || !ResetTraversalError(result.Error))
            return false;
        controls.Begin = first;
        controls.Count = count;
        @autoreleasepool
        {
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (command == nil || encoder == nil)
            {
                result.Error = "Metal Point GI command allocation failed.";
                return false;
            }
            [encoder setComputePipelineState:PointGiPipelines[stage]];
            [encoder setBuffer:Nodes.Handle offset:0 atIndex:0];
            [encoder setBuffer:PrimitiveRefs.Handle offset:0 atIndex:1];
            [encoder setBuffer:Triangles.Handle offset:0 atIndex:2];
            [encoder setBuffer:Spheres.Handle offset:0 atIndex:3];
            [encoder setBuffer:Materials.Handle offset:0 atIndex:4];
            [encoder setBuffer:sources.Handle offset:0 atIndex:5];
            [encoder setBytes:&constants length:sizeof(constants) atIndex:6];
            [encoder setBuffer:Accumulation.Handle offset:0 atIndex:7];
            [encoder setBuffer:SampleCounts.Handle offset:0 atIndex:8];
            [encoder setBuffer:statistics.Handle offset:0 atIndex:9];
            [encoder setBuffer:TextureDescriptors.Handle offset:0 atIndex:10];
            [encoder setBuffer:TextureTexels.Handle offset:0 atIndex:11];
            [encoder setBuffer:SampleTargets.Handle offset:0 atIndex:12];
            BindInstanceBuffers(encoder);
            [encoder setBuffer:surfaces.Handle offset:0 atIndex:G::SurfacesBinding];
            [encoder setBuffer:nodes.Handle offset:0 atIndex:G::NodesBinding];
            [encoder setBuffer:indices.Handle offset:0 atIndex:G::IndicesBinding];
            [encoder setBuffer:previous.Handle offset:0 atIndex:G::PreviousBinding];
            [encoder setBuffer:next.Handle offset:0 atIndex:G::NextBinding];
            [encoder setBuffer:total.Handle offset:0 atIndex:G::TotalBinding];
            [encoder setBytes:&controls length:sizeof(controls) atIndex:G::ControlsBinding];
            [encoder setBuffer:errors.Handle offset:0 atIndex:G::ErrorsBinding];
            const uint32_t groups = (count + G::Threads - 1) / G::Threads;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(G::Threads, 1, 1)];
            [encoder endEncoding];
            // Each order becomes immutable before swapping buffers. The command
            // retains its resources if the shared device-lost timeout fires.
            if (!CommitAndWait(command, "Metal Point GI dispatch", cancellation, result.Error) ||
                !CheckTraversalError(result.Error))
                return false;
        }
        const uint32_t* failure = static_cast<const uint32_t*>(errors.Handle.contents);
        if (!failure || *failure)
        {
            result.Error =
                "Metal Point GI kernel reported invalid configuration, cache or numerical state.";
            return false;
        }
        if (stage != G::Initialize)
        {
            const GroupStatistics* counters = static_cast<const GroupStatistics*>(statistics.Handle.contents);
            if (!counters)
            {
                result.Error = "Metal Point GI statistics are not CPU-visible.";
                return false;
            }
            for (uint32_t row = 0; row < count; ++row)
            {
                result.Statistics.PrimaryRays += counters[row].PrimaryRays.Value();
                result.Statistics.ShadowRays += counters[row].ShadowRays.Value();
                result.Statistics.ReflectionRays += counters[row].ReflectionRays.Value();
                result.Statistics.PrimitiveTests += counters[row].PrimitiveTests.Value();
            }
        }
        return true;
    };
    const std::function<bool(uint32_t, uint32_t)> population = [&](uint32_t stage, uint32_t count) {
        for (uint32_t first = 0; first < count; first += G::WorkBatch)
            if (!dispatch(stage, first, std::min(G::WorkBatch, count - first)))
                return false;
        return true;
    };
    const std::function<bool(uint32_t, uint32_t, uint32_t)> samples = [&](uint32_t stage, uint32_t count, uint32_t budget) {
        for (controls.FirstSample = 0; controls.FirstSample < budget;
             controls.FirstSample += G::SampleBatch)
        {
            controls.Samples = std::min(G::SampleBatch, budget - controls.FirstSample);
            if (!population(stage, count))
                return false;
        }
        return true;
    };
    const uint32_t pixels = constants.Width * constants.Height;
    if (!population(G::Initialize, pixels))
        return false;
    for (controls.Order = 0; controls.Order < constants.MaxReflectionBounces; ++controls.Order)
    {
        if (!samples(G::Bake, controls.Surfaces,
                     controls.Order == 0 ? controls.DirectSamples : controls.GatherSamples))
            return false;
        std::swap(previous, next);
    }
    return samples(G::Camera, pixels, constants.TotalSamples);
}
