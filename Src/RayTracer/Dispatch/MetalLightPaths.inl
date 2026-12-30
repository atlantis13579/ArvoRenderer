// Native Metal dispatch. Included after MetalRayTracingRHI::Impl in MetalRayTracingRHI.mm.

bool MetalRayTracingRHI::Impl::EnsureBidirectionalPipelines(std::string& error) const
{
    if (BidirectionalPairs && BidirectionalClear && BidirectionalCommit)
        return true;
    @autoreleasepool
    {
        NSError* detail = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.fastMathEnabled = NO;
        ConfigureTraversal(options);
        id<MTLLibrary> library =
            [Device newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalBidirectionalSource]
                                 options:options
                                   error:&detail];
        ReleaseObject(options);
        if (!library)
        {
            error = ErrorDescription(detail, "Metal BDPT compilation failed.");
            return false;
        }
        id<MTLComputePipelineState> pairs = nil, clear = nil, commit = nil;
        std::function<bool(NSString*, id<MTLComputePipelineState>&)> create = [&](NSString* name, id<MTLComputePipelineState>& pipeline) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            if (function)
                pipeline = [Device newComputePipelineStateWithFunction:function error:&detail];
            ReleaseObject(function);
            if (!pipeline)
            {
                error = ErrorDescription(detail, "Metal BDPT pipeline creation failed.");
                return false;
            }
            if (pipeline.maxTotalThreadsPerThreadgroup < MetalBdpt::ThreadsPerGroup)
            {
                error = "Metal BDPT pipeline cannot support its requested threadgroup size.";
                return false;
            }
            return true;
        };
        const bool ready = create(@"ArvoBidirectionalPairs", pairs) &&
                           create(@"ArvoBidirectionalClear", clear) &&
                           create(@"ArvoBidirectionalCommit", commit);
        ReleaseObject(library);
        if (!ready)
        {
            ReleaseObject(pairs);
            ReleaseObject(clear);
            ReleaseObject(commit);
            return false;
        }
        // The serialized Metal queue publishes all three pipelines together.
        BidirectionalPairs = pairs;
        BidirectionalClear = clear;
        BidirectionalCommit = commit;
        return true;
    }
}

bool MetalRayTracingRHI::Impl::RenderBidirectional(const Scene& scene, FrameConstants constants,
                         const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    if (!EnsureBidirectionalPipelines(result.Error))
        return false;
    const PreparedEmissionScene emission = MetalEmission::PrepareEmitters(scene);
    for (const PackedEmitter& source : emission.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "Metal BDPT requires shadow casting on every emitter.";
            return false;
        }
    const uint32_t pixels = constants.Width * constants.Height;
    const uint32_t fullPixels = constants.FullWidth * constants.FullHeight;
    const uint32_t capacity = std::min(MetalBdpt::BatchCapacity, fullPixels);
    const size_t vertexBytes = size_t(capacity) * MetalBdpt::PairSubpaths * MetalBdpt::MaximumVertices *
                               sizeof(MetalBdpt::Vertex);
    Buffer emitters, vertices, pass, statistics, failures;
    if (!CreateVectorBuffer(emitters, emission.Sources, "Arvo Metal BDPT sources", result.Error) ||
        !CreateBuffer(vertices, vertexBytes, nullptr, "Arvo Metal BDPT vertices", result.Error) ||
        !CreateBuffer(pass, size_t(pixels) * MetalBdpt::PassPixelBytes, nullptr, "Arvo Metal BDPT pass",
                      result.Error) ||
        !CreateBuffer(statistics, size_t(capacity) * sizeof(GroupStatistics), nullptr,
                      "Arvo Metal BDPT counters", result.Error) ||
        !CreateBuffer(failures, sizeof(uint32_t), nullptr, "Arvo Metal BDPT numerical status",
                      result.Error))
        return false;
    MetalBdpt::Controls controls{{emission.Center.X, emission.Center.Y, emission.Center.Z},
                                 emission.Radius,
                                 uint32_t(emission.Sources.size()),
                                 0,
                                 0,
                                 0};
    std::function<bool(id<MTLComputePipelineState>, uint32_t)> dispatch = [&](id<MTLComputePipelineState> pipeline, uint32_t threads) {
        if (cancellation() || !ResetTraversalError(result.Error))
            return false;
        @autoreleasepool
        {
            // Default command buffers retain every bound resource, including
            // these frame-local buffers, until asynchronous completion.
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!command || !encoder)
            {
                result.Error = "Metal BDPT could not create its command buffer or encoder.";
                return false;
            }
            [encoder setComputePipelineState:pipeline];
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
            [encoder setBuffer:vertices.Handle offset:0 atIndex:MetalBdpt::VertexBinding];
            [encoder setBuffer:pass.Handle offset:0 atIndex:MetalBdpt::PassBinding];
            [encoder setBytes:&controls length:sizeof(controls) atIndex:MetalBdpt::ControlsBinding];
            [encoder setBuffer:failures.Handle offset:0 atIndex:MetalBdpt::ErrorBinding];
            const uint32_t groups =
                (threads + MetalBdpt::ThreadsPerGroup - 1) / MetalBdpt::ThreadsPerGroup;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(MetalBdpt::ThreadsPerGroup, 1, 1)];
            [encoder endEncoding];
            if (!CommitAndWait(command, "Metal BDPT dispatch", cancellation, result.Error) ||
                !CheckTraversalError(result.Error))
                return false;
        }
        const void* status = failures.Handle.contents;
        if (!status)
        {
            result.Error = "Metal BDPT numerical status is not CPU-visible.";
            return false;
        }
        uint32_t flags;
        std::memcpy(&flags, status, sizeof(flags));
        if (flags)
        {
            result.Error = "Metal BDPT encountered nonfinite path or film arithmetic.";
            return false;
        }
        return true;
    };
    // Light paths cover the full image even for a cropped output. Complete
    // passes preserve incoming splats and Welford's observation count.
    for (uint32_t sample = 0; sample < constants.TotalSamples; ++sample)
    {
        constants.SampleBegin = sample;
        if (!dispatch(BidirectionalClear, pixels))
            return false;
        for (uint32_t begin = 0; begin < fullPixels; begin += capacity)
        {
            controls.FirstPath = begin;
            controls.PathCount = std::min(capacity, fullPixels - begin);
            if (!dispatch(BidirectionalPairs, controls.PathCount))
                return false;
            const GroupStatistics* rows = static_cast<const GroupStatistics*>(statistics.Handle.contents);
            if (!rows)
            {
                result.Error = "Metal BDPT statistics are not CPU-visible.";
                return false;
            }
            for (uint32_t i = 0; i < controls.PathCount; ++i)
            {
                result.Statistics.PrimaryRays += rows[i].PrimaryRays.Value();
                result.Statistics.ShadowRays += rows[i].ShadowRays.Value();
                result.Statistics.ReflectionRays += rows[i].ReflectionRays.Value();
                result.Statistics.PrimitiveTests += rows[i].PrimitiveTests.Value();
            }
        }
        if (!dispatch(BidirectionalCommit, pixels))
            return false;
    }
    return true;
}

bool MetalRayTracingRHI::Impl::EnsureMetropolisPipelines(std::string& error) const
{
    if (MetropolisPipelines[MetalMlt::BootstrapStage])
        return true;
    @autoreleasepool
    {
        NSError* detail = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        // WideMath's residuals require the exact arithmetic expression order.
        options.fastMathEnabled = NO;
        if (@available(macOS 11.0, *))
            options.languageVersion = MTLLanguageVersion2_3;
        else
        {
            ReleaseObject(options);
            error = "Metal MLT requires macOS 11 or later for MSL 2.3 persistent 64-bit random state.";
            return false;
        }
        ConfigureTraversal(options);
        id<MTLLibrary> library =
            [Device newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalMetropolisSource]
                                 options:options
                                   error:&detail];
        ReleaseObject(options);
        if (!library)
        {
            error = ErrorDescription(detail, "Metal MLT compilation failed.");
            return false;
        }
        NSString* entries[MetalMlt::StageCount] = {
            @"ArvoMetropolisBootstrap", @"ArvoMetropolisDistribution", @"ArvoMetropolisInitialize",
            @"ArvoMetropolisMutate",    @"ArvoMetropolisClear",        @"ArvoMetropolisCommit"};
        id<MTLComputePipelineState> compiled[MetalMlt::StageCount] = {};
        bool ready = true;
        for (uint32_t stage = 0; stage < MetalMlt::StageCount && ready; ++stage)
        {
            id<MTLFunction> entry = [library newFunctionWithName:entries[stage]];
            if (entry)
                compiled[stage] = [Device newComputePipelineStateWithFunction:entry error:&detail];
            ReleaseObject(entry);
            if (!compiled[stage])
            {
                error = ErrorDescription(detail, "Metal MLT pipeline creation failed.");
                ready = false;
            }
            else if (compiled[stage].maxTotalThreadsPerThreadgroup < MetalMlt::ThreadsPerGroup)
            {
                error = "Metal MLT pipeline cannot support its requested threadgroup size.";
                ready = false;
            }
        }
        ReleaseObject(library);
        if (!ready)
        {
            for (id<MTLComputePipelineState> pipeline : compiled)
                ReleaseObject(pipeline);
            return false;
        }
        // Publish only a complete set on the serialized RHI queue.
        for (uint32_t stage = 0; stage < MetalMlt::StageCount; ++stage)
            MetropolisPipelines[stage] = compiled[stage];
        return true;
    }
}

bool MetalRayTracingRHI::Impl::RenderMetropolis(const Scene& scene, FrameConstants constants, const MetropolisOptions& options,
                      const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    if (!EnsureMetropolisPipelines(result.Error))
        return false;
    const PreparedEmissionScene emission = MetalEmission::PrepareEmitters(scene);
    for (const PackedEmitter& source : emission.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "Metal MLT requires shadow casting on every emitter.";
            return false;
        }
    const uint32_t pixels = constants.Width * constants.Height,
                   fullPixels = constants.FullWidth * constants.FullHeight;
    const uint32_t chainCount = std::min(options.ChainCount, fullPixels);
    Buffer emitters, chains, bootstrap, normalization, pass, statistics, failures;
    if (!CreateVectorBuffer(emitters, emission.Sources, "Arvo Metal MLT emitters", result.Error) ||
        !CreateBuffer(chains, size_t(chainCount) * sizeof(MetalMlt::Chain), nullptr,
                      "Arvo Metal MLT chains", result.Error) ||
        !CreateBuffer(bootstrap, size_t(options.BootstrapSamples) * sizeof(MetalMlt::Bootstrap), nullptr,
                      "Arvo Metal MLT bootstrap", result.Error) ||
        !CreateBuffer(normalization, sizeof(MetalMlt::Distribution), nullptr,
                      "Arvo Metal MLT normalization", result.Error) ||
        !CreateBuffer(pass, size_t(pixels) * sizeof(Vec4), nullptr, "Arvo Metal MLT pass",
                      result.Error) ||
        !CreateBuffer(statistics,
                      size_t(std::max(MetalMlt::BootstrapBatch, chainCount)) * sizeof(GroupStatistics),
                      nullptr, "Arvo Metal MLT counters", result.Error) ||
        !CreateBuffer(failures, sizeof(uint32_t), nullptr, "Arvo Metal MLT numerical status",
                      result.Error))
        return false;
    MetalMlt::Controls controls{{emission.Center.X, emission.Center.Y, emission.Center.Z},
                                emission.Radius,
                                uint32_t(emission.Sources.size()),
                                options.BootstrapSamples,
                                chainCount,
                                options.Seed ^ constants.SamplingSeed,
                                0,
                                0,
                                options.LargeStepProbability,
                                options.MutationScale};
    std::function<bool(uint32_t, uint32_t, uint32_t)> dispatch = [&](uint32_t stage, uint32_t threads, uint32_t counterRows = 0) {
        if (cancellation() || !ResetTraversalError(result.Error))
            return false;
        @autoreleasepool
        {
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!command || !encoder)
            {
                result.Error = "Metal MLT could not create its command buffer or encoder.";
                return false;
            }
            [encoder setComputePipelineState:MetropolisPipelines[stage]];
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
            [encoder setBuffer:chains.Handle offset:0 atIndex:MetalMlt::ChainBinding];
            [encoder setBuffer:pass.Handle offset:0 atIndex:MetalMlt::PassBinding];
            [encoder setBytes:&controls length:sizeof(controls) atIndex:MetalMlt::ControlsBinding];
            [encoder setBuffer:failures.Handle offset:0 atIndex:MetalMlt::ErrorBinding];
            [encoder setBuffer:bootstrap.Handle offset:0 atIndex:MetalMlt::BootstrapBinding];
            [encoder setBuffer:normalization.Handle offset:0 atIndex:MetalMlt::DistributionBinding];
            uint32_t groups = (threads + MetalMlt::ThreadsPerGroup - 1) / MetalMlt::ThreadsPerGroup;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(MetalMlt::ThreadsPerGroup, 1, 1)];
            [encoder endEncoding];
            // Completion publishes shared chain/CDF/film storage to the next
            // command and retains frame-local resources even during timeout.
            if (!CommitAndWait(command, "Metal MLT dispatch", cancellation, result.Error) ||
                !CheckTraversalError(result.Error))
                return false;
        }
        const void* status = failures.Handle.contents;
        const GroupStatistics* counters = static_cast<const GroupStatistics*>(statistics.Handle.contents);
        if (!status || (counterRows && !counters))
        {
            result.Error = "Metal MLT numerical status or counters are not CPU-visible.";
            return false;
        }
        uint32_t flags;
        std::memcpy(&flags, status, sizeof(flags));
        if (flags)
        {
            result.Error = "Metal MLT encountered invalid path, chain or film arithmetic.";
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
    if (!dispatch(MetalMlt::ClearStage, pixels, 0))
        return false;
    for (uint32_t first = 0; first < options.BootstrapSamples; first += MetalMlt::BootstrapBatch)
    {
        controls.First = first;
        controls.Count = std::min(MetalMlt::BootstrapBatch, options.BootstrapSamples - first);
        if (!dispatch(MetalMlt::BootstrapStage, controls.Count, controls.Count))
            return false;
    }
    if (!dispatch(MetalMlt::DistributionStage, 1, 0) || !dispatch(MetalMlt::InitializeStage, chainCount, 0))
        return false;
    // Crops replay the global chain schedule and keep only local splats.
    // A complete mutation pass, including untouched pixels, is one film sample.
    uint32_t steps = fullPixels / chainCount + (fullPixels % chainCount != 0);
    for (uint32_t sample = 0; sample < constants.TotalSamples; ++sample)
    {
        constants.SampleBegin = sample;
        if (sample && !dispatch(MetalMlt::ClearStage, pixels, 0))
            return false;
        for (uint32_t first = 0; first < steps; first += MetalMlt::MutationBatch)
        {
            controls.First = first;
            controls.Count = std::min(MetalMlt::MutationBatch, steps - first);
            if (!dispatch(MetalMlt::MutateStage, chainCount, chainCount))
                return false;
        }
        if (!dispatch(MetalMlt::CommitStage, pixels, 0))
            return false;
    }
    return true;
}

bool MetalRayTracingRHI::Impl::EnsureVcmPipelines(std::string& error) const
{
    if (VcmPipelines[0] != nil)
        return true;
    if (@available(macOS 11.0, *))
    {
        NSError* detail = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion2_3;
        options.fastMathEnabled = NO;
        ConfigureTraversal(options);
        id<MTLLibrary> library =
            [Device newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalVcmSource]
                                 options:options
                                   error:&detail];
        ReleaseObject(options);
        if (library == nil)
        {
            error = ErrorDescription(detail, "Metal VCM compilation failed.");
            return false;
        }
        id<MTLComputePipelineState> compiled[MetalVcm::StageCount] = {};
        bool valid = true;
        for (uint32_t stage = 0; stage < MetalVcm::StageCount && valid; ++stage)
        {
            id<MTLFunction> function = [library
                newFunctionWithName:[NSString stringWithUTF8String:MetalVcm::EntryPoints[stage]]];
            if (function != nil)
                compiled[stage] = [Device newComputePipelineStateWithFunction:function error:&detail];
            ReleaseObject(function);
            if (compiled[stage] == nil ||
                compiled[stage].maxTotalThreadsPerThreadgroup < MetalVcm::ThreadsPerGroup)
            {
                valid = false;
                error = std::string(MetalVcm::EntryPoints[stage]) + ": " +
                        ErrorDescription(detail, "Metal VCM pipeline cannot support its threadgroup.");
            }
        }
        ReleaseObject(library);
        for (uint32_t stage = 0; stage < MetalVcm::StageCount; ++stage)
            if (valid)
                VcmPipelines[stage] = compiled[stage];
            else
                ReleaseObject(compiled[stage]);
        return valid;
    }
    error = "Metal VCM requires macOS 11 or later for MSL 2.3 arithmetic.";
    return false;
}

bool MetalRayTracingRHI::Impl::RenderVcm(const Scene& scene, const FrameConstants& camera, const RenderSettings& settings,
               const Detail::CancellationProbe& cancellation, RenderResult& result) const
{
    using namespace MetalVcm;
    if (cancellation())
        return false;
    const PreparedEmissionScene emission = MetalEmission::PrepareEmitters(scene);
    if (emission.Sources.size() > std::numeric_limits<uint32_t>::max() ||
        emission.Sources.size() > Device.maxBufferLength / sizeof(PackedEmitter))
    {
        result.Error = "Metal VCM source storage exceeds the device limit.";
        return false;
    }
    for (const PackedEmitter& source : emission.Sources)
        if (!(source.Flags & EmitterCastsShadows))
        {
            result.Error = "Metal VCM requires shadow casting on every emitter.";
            return false;
        }
    FrameRequest request;
    SceneControls& c = request.Scene;
    void (*copyVector)(float (&)[3], Vec3) = [](float(&out)[3], Vec3 value) {
        out[0] = value.X;
        out[1] = value.Y;
        out[2] = value.Z;
    };
    copyVector(c.CameraPosition, camera.CameraPosition);
    copyVector(c.CameraForward, camera.CameraForward);
    copyVector(c.CameraRight, camera.CameraRight);
    copyVector(c.CameraUp, camera.CameraUp);
    copyVector(c.EmissionCenter, ToVec3(emission.Center));
    c.FullWidth = camera.FullWidth;
    c.FullHeight = camera.FullHeight;
    c.TotalSamples = camera.TotalSamples;
    c.MaxReflections = camera.MaxReflectionBounces;
    c.HalfWidth = camera.HalfWidth;
    c.HalfHeight = camera.HalfHeight;
    c.LensRadius = camera.LensRadius;
    c.FocusDistance = camera.FocusDistance;
    c.MaterialCount = MaterialCount;
    c.NodeCount = NodeCount;
    c.TriangleCount = TriangleCount;
    c.Acceleration = camera.Acceleration;
    c.InstanceNodeCount = InstanceNodeCount;
    c.TextureCount = TextureCount;
    c.TexelCount = TextureTexelCount;
    c.TransportFlags = camera.TransportFlags;
    c.EmissionRadius = emission.Radius;
    c.SourceCount = uint32_t(emission.Sources.size());
    c.Sequence = camera.SamplingSequence;
    c.SamplingSeed = camera.SamplingSeed;
    request.TileX = camera.TileX;
    request.TileY = camera.TileY;
    request.Width = camera.Width;
    request.Height = camera.Height;
    request.Options = settings.Vcm;
    request.Mis = settings.Transport.Mis;
    request.NextEventEstimation = settings.Transport.NextEventEstimation;
    request.MaximumBufferBytes = Device.maxBufferLength;
    FramePlan plan;
    if (!PrepareFrame(request, plan, result.Error) || !EnsureVcmPipelines(result.Error) || cancellation())
        return false;
    std::array<Buffer, StorageCount> storage;
    Buffer sources;
    if (!CreateVectorBuffer(sources, emission.Sources, "Arvo Metal VCM sources", result.Error))
        return false;
    const char* labels[StorageCount] = {
        "Arvo Metal VCM vertices", "Arvo Metal VCM paths",       "Arvo Metal VCM statistics",
        "Arvo Metal VCM index",    "Arvo Metal VCM pixel state", "Arvo Metal VCM splats",
        "Arvo Metal VCM film",     "Arvo Metal VCM pending",     "Arvo Metal VCM errors"};
    for (uint32_t i = 0; i < StorageCount; ++i)
    {
        if (cancellation() || !CreateBuffer(storage[i], plan.Bytes[i], nullptr, labels[i], result.Error))
            return false;
        if (!storage[i].Handle.contents)
        {
            result.Error = "Metal VCM storage is not CPU-visible.";
            return false;
        }
    }
    struct BufferAccessor
    {
        std::array<Buffer, StorageCount>& Buffers;

        id<MTLBuffer> operator()(Storage slot) const
        {
            return Buffers[uint32_t(slot)].Handle;
        }
    };
    const BufferAccessor buffer{storage};
    uint32_t* failure = static_cast<uint32_t*>(buffer(Storage::Errors).contents);
    uint32_t* pending = static_cast<uint32_t*>(buffer(Storage::Pending).contents);
    *failure = *pending = 0;
    FrameCallbacks callbacks;
    callbacks.Cancelled = cancellation;
    callbacks.Execute = [&](const MetalVcm::Dispatch& dispatch, uint32_t& continuation,
                            std::string& error) {
        @autoreleasepool
        {
            *pending = 0;
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            // Default command buffers retain bound resources through completion,
            // including a terminal timeout. Never use unretained references here.
            // https://developer.apple.com/documentation/metal/mtlcommandbuffer/retainedreferences
            if (command == nil || !command.retainedReferences)
            {
                error = "Metal VCM requires a retaining command buffer.";
                return false;
            }
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (encoder == nil)
            {
                error = "Metal VCM command encoder allocation failed.";
                return false;
            }
            [encoder setComputePipelineState:VcmPipelines[uint32_t(dispatch.Kernel)]];
            [encoder setBuffer:Nodes.Handle offset:0 atIndex:NodesBinding];
            [encoder setBuffer:PrimitiveRefs.Handle offset:0 atIndex:ReferencesBinding];
            [encoder setBuffer:Triangles.Handle offset:0 atIndex:TrianglesBinding];
            [encoder setBuffer:Spheres.Handle offset:0 atIndex:SpheresBinding];
            [encoder setBuffer:Materials.Handle offset:0 atIndex:MaterialsBinding];
            [encoder setBuffer:sources.Handle offset:0 atIndex:SourcesBinding];
            [encoder setBytes:&plan.Scene length:sizeof(plan.Scene) atIndex:SceneBinding];
            [encoder setBuffer:TextureDescriptors.Handle offset:0 atIndex:TexturesBinding];
            [encoder setBuffer:TextureTexels.Handle offset:0 atIndex:TexelsBinding];
            BindNativeStructures(encoder);
            [encoder setBuffer:InstanceRecords.Handle offset:0 atIndex:InstancesBinding];
            [encoder setBuffer:InstanceNodes.Handle offset:0 atIndex:MetalVcm::InstanceNodesBinding];
            [encoder setBuffer:buffer(Storage::Errors) offset:0 atIndex:ErrorsBinding];
            if (dispatch.Kernel == Stage::LightWalks || dispatch.Kernel == Stage::CameraWalks)
                [encoder setBytes:&dispatch.Walks length:sizeof(dispatch.Walks) atIndex:ControlsBinding];
            else
                [encoder setBytes:&dispatch.Coupling
                           length:sizeof(dispatch.Coupling)
                          atIndex:ControlsBinding];
            [encoder setBuffer:buffer(Storage::Vertices) offset:0 atIndex:VerticesBinding];
            [encoder setBuffer:buffer(Storage::Paths) offset:0 atIndex:PathsBinding];
            [encoder setBuffer:buffer(Storage::Statistics) offset:0 atIndex:StatisticsBinding];
            [encoder setBytes:&dispatch.Frame length:sizeof(dispatch.Frame) atIndex:FrameBinding];
            [encoder setBuffer:buffer(Storage::Index) offset:0 atIndex:IndexBinding];
            [encoder setBuffer:buffer(Storage::Pixels) offset:0 atIndex:PixelsBinding];
            [encoder setBuffer:buffer(Storage::Splats) offset:0 atIndex:SplatsBinding];
            [encoder setBuffer:buffer(Storage::Film) offset:0 atIndex:FilmBinding];
            [encoder setBuffer:buffer(Storage::Pending) offset:0 atIndex:PendingBinding];
            uint32_t groups =
                (dispatch.Lanes + MetalVcm::ThreadsPerGroup - 1) / MetalVcm::ThreadsPerGroup;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(MetalVcm::ThreadsPerGroup, 1, 1)];
            [encoder endEncoding];
            if (!CommitAndWait(command, MetalVcm::EntryPoints[uint32_t(dispatch.Kernel)], cancellation,
                               error))
                return false;
            if (*failure)
            {
                error = "Metal VCM kernel error bits: " + std::to_string(*failure);
                return false;
            }
            continuation = *pending;
            const WalkStatistics* counters =
                static_cast<const WalkStatistics*>(buffer(Storage::Statistics).contents);
            uint64_t (*counter)(const uint32_t (&)[2]) = [](const uint32_t(&parts)[2]) {
                return uint64_t(parts[0]) | (uint64_t(parts[1]) << 32);
            };
            for (uint32_t lane = 0; lane < dispatch.StatisticsRows; ++lane)
            {
                result.Statistics.PrimaryRays += counter(counters[lane].Camera);
                result.Statistics.ReflectionRays += counter(counters[lane].Transport);
                result.Statistics.PrimitiveTests += counter(counters[lane].Tests);
                result.Statistics.ShadowRays += counter(counters[lane].Shadow);
            }
            return true;
        }
    };
    const MetalVcm::FilmPixel* film = static_cast<const MetalVcm::FilmPixel*>(buffer(Storage::Film).contents);
    callbacks.Publish = [&](uint32_t completed, std::string& error) {
        for (uint32_t pixel = 0; pixel < plan.Frame.PixelCapacity; ++pixel)
        {
            if (pixel % LinearBatch == 0 && cancellation())
                return false;
            if (film[pixel].Samples != completed)
            {
                error = "Metal VCM did not commit a complete pass.";
                return false;
            }
        }
        return true;
    };
    if (!ExecuteFrame(plan, callbacks, result.Error))
        return false;
    result.Film = LinearFilm(settings.Width, settings.Height);
    result.Output = Image(settings.Width, settings.Height);
    std::vector<uint8_t>& rgba = result.Output.GetPixelsRGBA8();
    constexpr size_t Channels = 4;
    constexpr uint8_t Opaque = 255;
    for (uint32_t pixel = 0; pixel < plan.Frame.PixelCapacity; ++pixel)
    {
        if (pixel % LinearBatch == 0 && cancellation())
            return false;
        Float3 mean(film[pixel].Mean[0], film[pixel].Mean[1], film[pixel].Mean[2]);
        if (!IsFinite(mean) || !IsNonNegative(mean))
        {
            result.Error = "Metal VCM final film is not finite and nonnegative.";
            return false;
        }
        result.Film.Pixels[pixel] = {mean, 0, film[pixel].Samples};
        const Float3 displayMean = mean * Maths::DisplayLinearScale(mean);
        const float displayChannels[3] = {displayMean.X, displayMean.Y, displayMean.Z};
        for (size_t channel = 0; channel < Channels - 1; ++channel)
        {
            rgba[size_t(pixel) * Channels + channel] =
                settings.GammaCorrection ? Maths::LinearToSRGB8(displayChannels[channel])
                                         : Maths::LinearToUNorm8(displayChannels[channel]);
        }
        rgba[size_t(pixel) * Channels + Channels - 1] = Opaque;
        ++result.Statistics.CompletedPixels;
    }
    return !cancellation();
}
