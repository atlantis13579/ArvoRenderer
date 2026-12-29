// Native Metal dispatch. Included after MetalRayTracingRHI::Impl in MetalRayTracingRHI.mm.

bool MetalRayTracingRHI::Impl::EnsureTemporalPipeline(std::string& error) const
{
    if (TemporalDenoisePipeline != nil)
        return true;
    if (@available(macOS 11.0, *))
    {
        NSError* detail = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion2_3;
        options.fastMathEnabled = NO;
        id<MTLLibrary> library = [Device
            newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalTemporalDenoiseSource]
                         options:options
                           error:&detail];
        ReleaseObject(options);
        if (library == nil)
        {
            error = ErrorDescription(detail, "Metal temporal compilation failed");
            return false;
        }
        id<MTLFunction> function = [library newFunctionWithName:@"ArvoTemporalDenoise"];
        id<MTLComputePipelineState> pipeline =
            function == nil ? nil : [Device newComputePipelineStateWithFunction:function error:&detail];
        ReleaseObject(function);
        ReleaseObject(library);
        constexpr uint32_t Threads = 64;
        if (pipeline == nil || pipeline.maxTotalThreadsPerThreadgroup < Threads)
        {
            ReleaseObject(pipeline);
            error = ErrorDescription(detail, "Metal temporal pipeline is unavailable");
            return false;
        }
        TemporalDenoisePipeline = pipeline;
        return true;
    }
    error = "Metal temporal reconstruction requires macOS 11 or later";
    return false;
}

bool MetalRayTracingRHI::Impl::ReconstructTemporalNative(TemporalData::Controls controls, const std::vector<TemporalPixel>& current,
                               const std::vector<GeometryGuide>& guides,
                               const std::vector<TemporalPixel>& previous,
                               const std::vector<GeometryGuide>& oldGuides,
                               const Detail::CancellationProbe& cancelled,
                               std::vector<TemporalPixel>& result, Image& display,
                               std::string& error) const
{
    if (!EnsureTemporalPipeline(error))
        return false;
    const TemporalPixel emptyColor{};
    const GeometryGuide emptyGuide{};
    constexpr uint32_t InputCount = 4, OutputCount = 3, ColorOutput = 0, DisplayOutput = 1,
                       ErrorOutput = 2;
    constexpr NSUInteger OutputBinding = InputCount, ControlsBinding = InputCount + OutputCount;
    const size_t count = size_t(controls.Width) * controls.Height,
                 colorBytes = count * sizeof(TemporalPixel), displayBytes = count * sizeof(uint32_t);
    const void* sources[] = {current.data(), guides.data(),
                             previous.empty() ? &emptyColor : previous.data(),
                             oldGuides.empty() ? &emptyGuide : oldGuides.data()};
    const size_t inputBytes[] = {
        current.size() * sizeof(current[0]), guides.size() * sizeof(guides[0]),
        previous.empty() ? sizeof(emptyColor) : previous.size() * sizeof(previous[0]),
        oldGuides.empty() ? sizeof(emptyGuide) : oldGuides.size() * sizeof(oldGuides[0])};
    const size_t outputBytes[] = {colorBytes, displayBytes, sizeof(uint32_t)};
    for (size_t bytes : inputBytes)
        if (bytes > Device.maxBufferLength)
        {
            error = "Metal temporal input exceeds buffer limit";
            return false;
        }
    for (size_t bytes : outputBytes)
        if (bytes > Device.maxBufferLength)
        {
            error = "Metal temporal output exceeds buffer limit";
            return false;
        }
    Buffer inputs[InputCount], outputs[OutputCount];
    for (uint32_t i = 0; i < InputCount; ++i)
        if (!CreateBuffer(inputs[i], inputBytes[i], sources[i], "Arvo temporal input", error))
            return false;
    for (uint32_t i = 0; i < OutputCount; ++i)
    {
        if (!CreateBuffer(outputs[i], outputBytes[i], nullptr, "Arvo temporal output", error))
            return false;
        if (!outputs[i].Handle.contents)
        {
            error = "Metal temporal output is not CPU-visible";
            return false;
        }
    }
    std::memset(outputs[ErrorOutput].Handle.contents, 0, sizeof(uint32_t));
    constexpr uint32_t Batch = 16384, Threads = 64;
    for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
    {
        if (cancelled())
            return false;
        controls.Count = std::min(Batch, uint32_t(count) - controls.Begin);
        @autoreleasepool
        {
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (command == nil || encoder == nil)
            {
                error = "Metal temporal command allocation failed";
                return false;
            }
            [encoder setComputePipelineState:TemporalDenoisePipeline];
            for (NSUInteger i = 0; i < InputCount; ++i)
                [encoder setBuffer:inputs[i].Handle offset:0 atIndex:i];
            for (NSUInteger i = 0; i < OutputCount; ++i)
                [encoder setBuffer:outputs[i].Handle offset:0 atIndex:OutputBinding + i];
            [encoder setBytes:&controls length:sizeof(controls) atIndex:ControlsBinding];
            [encoder dispatchThreadgroups:MTLSizeMake((controls.Count + Threads - 1) / Threads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(Threads, 1, 1)];
            [encoder endEncoding];
            if (!CommitAndWait(command, "Metal temporal reconstruction", cancelled, error))
                return false;
        }
        uint32_t failure = 0;
        std::memcpy(&failure, outputs[ErrorOutput].Handle.contents, sizeof(failure));
        if (failure)
        {
            error = "Metal temporal reconstruction reported invalid configuration or radiance";
            return false;
        }
    }
    std::vector<TemporalPixel> filtered(count);
    Image encoded(controls.Width, controls.Height);
    std::memcpy(filtered.data(), outputs[ColorOutput].Handle.contents, colorBytes);
    std::memcpy(encoded.GetPixelsRGBA8().data(), outputs[DisplayOutput].Handle.contents, displayBytes);
    if (cancelled())
        return false;
    result = std::move(filtered);
    display = std::move(encoded);
    return true;
}

bool MetalRayTracingRHI::Impl::EnsureGeometryGuidePipelines(std::string& error) const
{
    if (GeometryGuidePipelines[0] != nil && GeometryGuidePipelines[1] != nil)
        return true;
    if (@available(macOS 11.0, *))
    {
        NSError* detail = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion2_3;
        options.fastMathEnabled = NO;
        id<MTLLibrary> library =
            [Device newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalGeometryGuidesSource]
                                 options:options
                                   error:&detail];
        ReleaseObject(options);
        if (library == nil)
        {
            error = ErrorDescription(detail, "Metal geometry guide compilation failed");
            return false;
        }
        const std::array<NSString*, 2> names{@"ArvoGenerateGeometryGuideRays",
                                             @"ArvoResolveGeometryGuideHits"};
        id<MTLComputePipelineState> compiled[2]{};
        constexpr uint32_t Threads = 64;
        bool success = true;
        for (size_t stage = 0; stage < names.size(); ++stage)
        {
            id<MTLFunction> function = [library newFunctionWithName:names[stage]];
            if (function != nil)
                compiled[stage] = [Device newComputePipelineStateWithFunction:function error:&detail];
            ReleaseObject(function);
            if (compiled[stage] == nil || compiled[stage].maxTotalThreadsPerThreadgroup < Threads)
            {
                success = false;
                break;
            }
        }
        ReleaseObject(library);
        if (!success)
        {
            for (id<MTLComputePipelineState> pipeline : compiled)
                ReleaseObject(pipeline);
            error = ErrorDescription(detail, "Metal geometry guide pipeline creation failed");
            return false;
        }
        for (size_t stage = 0; stage < names.size(); ++stage)
            GeometryGuidePipelines[stage] = compiled[stage];
        return true;
    }
    error = "Metal geometry guides require macOS 11 or later";
    return false;
}

template <class GuideOutput>
bool MetalRayTracingRHI::Impl::GeometryGuideStage(GeometryGuideData::Controls controls,
                        const std::vector<GeometryGuideData::EncodedRay>& rays,
                        const std::vector<RayQueryHit>& hits, const Detail::CancellationProbe& cancelled,
                        std::vector<GuideOutput>& result, std::string& error) const
{
    constexpr bool Generate = std::is_same<GuideOutput, GeometryGuideData::EncodedRay>::value;
    if (!EnsureGeometryGuidePipelines(error))
        return false;
    const size_t count = size_t(controls.Width) * controls.Height, bytes = count * sizeof(GuideOutput);
    if (bytes > Device.maxBufferLength || rays.size() * sizeof(rays[0]) > Device.maxBufferLength ||
        hits.size() * sizeof(hits[0]) > Device.maxBufferLength)
    {
        error = "Metal geometry guides exceed the device buffer limit";
        return false;
    }
    Buffer rayInput, hitInput, output, errors;
    if constexpr (!Generate)
    {
        if (rays.size() != count || hits.size() != count)
        {
            error = "Metal geometry guide input extent mismatch";
            return false;
        }
        if (!CreateVectorBuffer(rayInput, rays, "Arvo geometry guide rays", error) ||
            !CreateVectorBuffer(hitInput, hits, "Arvo geometry guide hits", error))
            return false;
    }
    if (!CreateBuffer(output, bytes, nullptr, "Arvo geometry guide output", error) ||
        !CreateBuffer(errors, sizeof(uint32_t), nullptr, "Arvo geometry guide errors", error))
        return false;
    if (!errors.Handle.contents || !output.Handle.contents)
    {
        error = "Metal geometry guide buffers are not CPU-visible";
        return false;
    }
    std::memset(errors.Handle.contents, 0, sizeof(uint32_t));
    constexpr uint32_t Batch = 16384, Threads = 64;
    for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
    {
        if (cancelled())
            return false;
        controls.Count = std::min(Batch, uint32_t(count) - controls.Begin);
        @autoreleasepool
        {
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (command == nil || encoder == nil)
            {
                error = "Metal geometry guide command allocation failed";
                return false;
            }
            [encoder setComputePipelineState:GeometryGuidePipelines[Generate ? 0 : 1]];
            if constexpr (Generate)
            {
                [encoder setBuffer:output.Handle offset:0 atIndex:0];
                [encoder setBuffer:errors.Handle offset:0 atIndex:1];
                [encoder setBytes:&controls length:sizeof(controls) atIndex:2];
            }
            else
            {
                [encoder setBuffer:rayInput.Handle offset:0 atIndex:0];
                [encoder setBuffer:hitInput.Handle offset:0 atIndex:1];
                [encoder setBuffer:output.Handle offset:0 atIndex:2];
                [encoder setBuffer:errors.Handle offset:0 atIndex:3];
                [encoder setBytes:&controls length:sizeof(controls) atIndex:4];
            }
            [encoder dispatchThreadgroups:MTLSizeMake((controls.Count + Threads - 1) / Threads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(Threads, 1, 1)];
            [encoder endEncoding];
            if (!CommitAndWait(command, "Metal geometry guides", cancelled, error))
                return false;
        }
        uint32_t failure = 0;
        std::memcpy(&failure, errors.Handle.contents, sizeof(failure));
        if (failure)
        {
            error = "Metal geometry guide generation or resolve failed";
            return false;
        }
    }
    if (cancelled())
        return false;
    std::vector<GuideOutput> decoded(count);
    std::memcpy(decoded.data(), output.Handle.contents, bytes);
    result = std::move(decoded);
    return true;
}

bool MetalRayTracingRHI::Impl::EnsureSpatialDenoisePipeline(std::string& error) const
{
    if (SpatialDenoisePipeline != nil)
        return true;
    if (@available(macOS 11.0, *))
    {
        NSError* detail = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion2_3;
        options.fastMathEnabled = NO;
        id<MTLLibrary> library =
            [Device newLibraryWithSource:[NSString stringWithUTF8String:Detail::MetalSpatialDenoiseSource]
                                 options:options
                                   error:&detail];
        ReleaseObject(options);
        if (library == nil)
        {
            error = ErrorDescription(detail, "Metal spatial denoising compilation failed.");
            return false;
        }
        id<MTLFunction> function = [library newFunctionWithName:@"ArvoSpatialDenoise"];
        id<MTLComputePipelineState> pipeline =
            function == nil ? nil : [Device newComputePipelineStateWithFunction:function error:&detail];
        ReleaseObject(function);
        ReleaseObject(library);
        constexpr uint32_t Threads = 64;
        if (pipeline == nil || pipeline.maxTotalThreadsPerThreadgroup < Threads)
        {
            error = ErrorDescription(detail, "Metal spatial denoising pipeline is unavailable.");
            ReleaseObject(pipeline);
            return false;
        }
        SpatialDenoisePipeline = pipeline;
        return true;
    }
    error = "Metal spatial denoising requires macOS 11 or later.";
    return false;
}

bool MetalRayTracingRHI::Impl::AllocateDenoisedNative(const std::vector<AdaptiveReconstructionData::Pixel>& input,
    AdaptiveReconstructionData::Controls controls, const Detail::CancellationProbe& cancellation,
    std::vector<uint32_t>& result, std::string& error) const
{
    constexpr uint32_t Threads = 64, Batch = 16384;
    if (AdaptiveDenoisePipeline == nil)
    {
        if (@available(macOS 11.0, *))
        {
            NSError* detail = nil;
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            options.languageVersion = MTLLanguageVersion2_3;
            options.fastMathEnabled = NO;
            id<MTLLibrary> library = [Device newLibraryWithSource:
                [NSString stringWithUTF8String:Detail::MetalAdaptiveDenoiseSource] options:options error:&detail];
            ReleaseObject(options);
            if (library == nil)
            {
                error = ErrorDescription(detail, "Metal adaptive allocation compilation failed.");
                return false;
            }
            id<MTLFunction> function = [library newFunctionWithName:@"ArvoAdaptiveDenoise"];
            id<MTLComputePipelineState> pipeline = function == nil ? nil :
                [Device newComputePipelineStateWithFunction:function error:&detail];
            ReleaseObject(function); ReleaseObject(library);
            if (pipeline == nil || pipeline.maxTotalThreadsPerThreadgroup < Threads)
            {
                error = ErrorDescription(detail, "Metal adaptive allocation pipeline is unavailable.");
                ReleaseObject(pipeline); return false;
            }
            AdaptiveDenoisePipeline = pipeline;
        }
        else
        {
            error = "Metal adaptive allocation requires macOS 11 or later.";
            return false;
        }
    }
    const size_t inputBytes = input.size() * sizeof(input.front()), bytes = input.size() * sizeof(uint32_t);
    if (std::max(inputBytes, bytes) > Device.maxBufferLength)
    {
        error = "Metal adaptive allocation exceeds the device buffer limit.";
        return false;
    }
    Buffer raw, counts;
    if (!CreateVectorBuffer(raw, input, "Arvo Metal allocation pilots", error) ||
        !CreateBuffer(counts, bytes, nullptr, "Arvo Metal production budgets", error))
        return false;
    const uint32_t pixels = uint32_t(input.size());
    for (controls.Begin = 0; controls.Begin < pixels; controls.Begin += Batch)
    {
        if (cancellation())
            return false;
        controls.Count = std::min(Batch, pixels - controls.Begin);
        @autoreleasepool
        {
            id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (command == nil || encoder == nil)
            {
                error = "Metal allocation command creation failed.";
                return false;
            }
            [encoder setComputePipelineState:AdaptiveDenoisePipeline];
            [encoder setBuffer:raw.Handle offset:0 atIndex:0];
            [encoder setBuffer:counts.Handle offset:0 atIndex:1];
            [encoder setBytes:&controls length:sizeof(controls) atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake((controls.Count + Threads - 1) / Threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(Threads, 1, 1)];
            [encoder endEncoding];
            if (!CommitAndWait(command, "Metal adaptive allocation", cancellation, error))
                return false;
        }
    }
    if (cancellation())
        return false;
    const uint32_t* data = static_cast<const uint32_t*>(counts.Handle.contents);
    if (!data)
    {
        error = "Metal production budgets are not CPU-visible.";
        return false;
    }
    result.assign(data, data + pixels);
    return true;
}

GeometryGuideResult MetalRayTracingRHI::Impl::CaptureGuidesNative(const Scene &scene, const Camera &camera,
                                        const RenderSettings &settings,
                                        const Detail::CancellationProbe &stopped, bool spatialAlbedo) const
{
    return Detail::CaptureGeometryGuides(
        scene, camera, settings, spatialAlbedo, stopped,
        [&](const GeometryGuideData::Controls& controls, std::vector<GeometryGuideData::EncodedRay>& rays,
            std::string& error)
        { return GeometryGuideStage(controls, {}, {}, stopped, rays, error); },
        [&](const std::vector<Ray>& rays)
        { return QueryNative(scene, rays, {settings.Acceleration, settings.BvhPolicy}, stopped); },
        [&](const GeometryGuideData::Controls& controls,
            const std::vector<GeometryGuideData::EncodedRay>& rays,
            const std::vector<RayQueryHit>& hits, std::vector<GeometryGuide>& guides, std::string& error)
        { return GeometryGuideStage(controls, rays, hits, stopped, guides, error); });
}

bool MetalRayTracingRHI::Impl::ReconstructNative(const LinearFilm &film, const RenderSettings &settings,
                       const GeometryGuideImage *guides, const Detail::CancellationProbe &cancellation,
                       ReconstructedImage &result, std::string &error) const
{
    namespace Data = ReconstructionData;
    if (!ValidateReconstructionInput(film, settings.Reconstruction, error) ||
        !ValidateReconstructionGuides(film, settings.Reconstruction, guides, error) ||
        !EnsureSpatialDenoisePipeline(error))
        return false;
    const size_t inputBytes = film.Pixels.size() * sizeof(Data::Pixel);
    const size_t colorBytes = film.Pixels.size() * sizeof(Vec4);
    const size_t displayBytes = film.Pixels.size() * sizeof(uint32_t);
    if (std::max({inputBytes, colorBytes, displayBytes}) > Device.maxBufferLength)
    {
        error = "Metal reconstruction film exceeds the device's maximum buffer length.";
        return false;
    }
    std::vector<Data::Pixel> input;
    input.reserve(film.Pixels.size());
    for (const FilmPixel& pixel : film.Pixels)
    {
        if (cancellation())
            return false;
        input.push_back({pixel.MeanRadiance.X, pixel.MeanRadiance.Y, pixel.MeanRadiance.Z,
                         pixel.LuminanceM2, pixel.SampleCount});
        if (guides)
            Data::PackGuide(input.back(), *guides, input.size() - 1);
    }
    Buffer raw, previous, next, display, failures;
    if (!CreateVectorBuffer(raw, input, "Arvo Metal reconstruction raw film", error) ||
        !CreateBuffer(previous, colorBytes, nullptr, "Arvo Metal reconstruction previous", error) ||
        !CreateBuffer(next, colorBytes, nullptr, "Arvo Metal reconstruction next", error) ||
        !CreateBuffer(display, displayBytes, nullptr, "Arvo Metal reconstruction display", error) ||
        !CreateBuffer(failures, sizeof(uint32_t), nullptr, "Arvo Metal reconstruction status", error))
        return false;
    if (!failures.Handle.contents)
    {
        error = "Metal reconstruction status is not CPU-visible.";
        return false;
    }
    std::memset(failures.Handle.contents, 0, sizeof(uint32_t));
    const ReconstructionOptions& options = settings.Reconstruction;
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
    constexpr uint32_t Threads = 64, Batch = 16384;
    const uint32_t pixels = uint32_t(film.Pixels.size());
    for (controls.Pass = 0; controls.Pass < options.Passes; ++controls.Pass)
    {
        for (controls.Begin = 0; controls.Begin < pixels; controls.Begin += Batch)
        {
            if (cancellation())
                return false;
            controls.Count = std::min(Batch, pixels - controls.Begin);
            @autoreleasepool
            {
                id<MTLCommandBuffer> command = [CommandQueue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                if (command == nil || encoder == nil)
                {
                    error = "Metal reconstruction command allocation failed.";
                    return false;
                }
                [encoder setComputePipelineState:SpatialDenoisePipeline];
                [encoder setBuffer:raw.Handle offset:0 atIndex:0];
                [encoder setBuffer:previous.Handle offset:0 atIndex:1];
                [encoder setBuffer:next.Handle offset:0 atIndex:2];
                [encoder setBuffer:failures.Handle offset:0 atIndex:3];
                [encoder setBytes:&controls length:sizeof(controls) atIndex:4];
                [encoder setBuffer:display.Handle offset:0 atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake((controls.Count + Threads - 1) / Threads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(Threads, 1, 1)];
                [encoder endEncoding];
                if (!CommitAndWait(command, "Metal spatial denoising", cancellation, error))
                    return false;
            }
            uint32_t failure = 0;
            std::memcpy(&failure, failures.Handle.contents, sizeof(failure));
            if (failure)
            {
                error = "Metal spatial denoising reported invalid state.";
                return false;
            }
        }
        std::swap(previous, next);
    }
    const Vec4* colors = static_cast<const Vec4*>(previous.Handle.contents);
    const uint8_t* rgba = static_cast<const uint8_t*>(display.Handle.contents);
    if (!colors || !rgba)
    {
        error = "Metal reconstructed image is not CPU-visible.";
        return false;
    }
    ReconstructedImage output{film.Width, film.Height, {}, Image(film.Width, film.Height)};
    output.Pixels.reserve(pixels);
    for (uint32_t row = 0; row < film.Height; ++row)
    {
        if (cancellation())
            return false;
        const size_t first = size_t(row) * film.Width;
        for (uint32_t column = 0; column < film.Width; ++column)
        {
            const Vec4 pixel = colors[first + column];
            output.Pixels.push_back({pixel.X, pixel.Y, pixel.Z});
        }
        std::memcpy(output.Display.GetPixelsRGBA8().data() + first * sizeof(uint32_t),
                    rgba + first * sizeof(uint32_t), size_t(film.Width) * sizeof(uint32_t));
    }
    result = std::move(output);
    return true;
}
