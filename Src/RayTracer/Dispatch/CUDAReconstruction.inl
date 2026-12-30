// Native CUDA dispatch. Included after CudaRayTracingRHI::Impl in CudaRayTracingRHI.cpp.

bool CudaRayTracingRHI::Impl::ReconstructTemporalNative(
    TemporalData::Controls controls, const std::vector<TemporalPixel>& current,
    const std::vector<GeometryGuide>& guides, const std::vector<TemporalPixel>& previous,
    const std::vector<GeometryGuide>& oldGuides, const Detail::CancellationProbe& cancelled,
    std::vector<TemporalPixel>& result, Image& display, std::string& error) const
{
    if (!Check(Api.CtxSetCurrent(Context), "cuCtxSetCurrent(temporal reconstruction)", error))
        return false;
    CUfunction kernel{};
    if (!EnsureKernels(TemporalDenoiseModule, Detail::CudaTemporalDenoisePtx,
                       {{kernel, "ArvoTemporalDenoise"}}, error))
    {
        return false;
    }
    const uint32_t count = controls.Width * controls.Height;
    const size_t colorBytes = size_t(count) * sizeof(TemporalPixel),
                 displayBytes = size_t(count) * sizeof(uint32_t);
    std::vector<TemporalPixel> filtered(count);
    Image encoded(controls.Width, controls.Height);
    const TemporalPixel emptyColor{};
    const GeometryGuide emptyGuide{};
    uint32_t failure = 0;
    constexpr size_t Current = 0, Guides = 1, Previous = 2, OldGuides = 3, ColorOutput = 4,
                     Display = 5, Errors = 6, BufferCount = 7;
    struct Storage
    {
        const Impl& Owner;
        DeviceBuffer Buffers[BufferCount];
        ~Storage()
        {
            Owner.Api.StreamSynchronize(Owner.Stream);
            for (Arvo::RayTracing::DeviceBuffer& buffer : Buffers)
                Owner.FreeBuffer(buffer);
        }
    } storage{*this};
    DeviceBuffer (&buffers)[BufferCount] = storage.Buffers;
    if (!UploadBuffer(buffers[Current], current.data(), current.size() * sizeof(current[0]),
                      cancelled, error) ||
        !UploadBuffer(buffers[Guides], guides.data(), guides.size() * sizeof(guides[0]), cancelled,
                      error) ||
        !UploadBuffer(buffers[Previous], previous.empty() ? &emptyColor : previous.data(),
                      previous.empty() ? sizeof(emptyColor) : previous.size() * sizeof(previous[0]),
                      cancelled, error) ||
        !UploadBuffer(buffers[OldGuides], oldGuides.empty() ? &emptyGuide : oldGuides.data(),
                      oldGuides.empty() ? sizeof(emptyGuide)
                                        : oldGuides.size() * sizeof(oldGuides[0]),
                      cancelled, error) ||
        !AllocateBuffer(buffers[ColorOutput], colorBytes, error) ||
        !AllocateBuffer(buffers[Display], displayBytes, error) ||
        !AllocateBuffer(buffers[Errors], sizeof(failure), error) ||
        !Check(Api.MemsetD8Async(buffers[Errors].Pointer, 0, sizeof(failure), Stream),
               "Clearing CUDA temporal status", error))
        return false;
    constexpr uint32_t Batch = 262144, Threads = 64;
    for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
    {
        if (cancelled())
            return false;
        controls.Count = std::min(Batch, count - controls.Begin);
        void* arguments[] = {&buffers[Current].Pointer,     &buffers[Guides].Pointer,
                             &buffers[Previous].Pointer,    &buffers[OldGuides].Pointer,
                             &buffers[ColorOutput].Pointer, &buffers[Display].Pointer,
                             &buffers[Errors].Pointer,      &controls};
        if (!Check(Api.LaunchKernel(kernel, (controls.Count + Threads - 1) / Threads, 1, 1, Threads,
                                    1, 1, 0, Stream, arguments, nullptr),
                   "Launching CUDA temporal reconstruction", error) ||
            !Check(Api.MemcpyDtoHAsync(&failure, buffers[Errors].Pointer, sizeof(failure), Stream),
                   "Reading CUDA temporal status", error) ||
            !Check(Api.StreamSynchronize(Stream), "Waiting for CUDA temporal reconstruction", error))
            return false;
        if (failure)
        {
            error = "CUDA temporal reconstruction reported invalid configuration or radiance";
            return false;
        }
    }
    if (cancelled())
        return false;
    if (!Check(Api.MemcpyDtoHAsync(filtered.data(), buffers[ColorOutput].Pointer, colorBytes, Stream),
               "Reading CUDA temporal radiance", error) ||
        !Check(Api.MemcpyDtoHAsync(encoded.GetPixelsRGBA8().data(), buffers[Display].Pointer,
                                   displayBytes, Stream),
               "Reading CUDA temporal display", error) ||
        !Check(Api.StreamSynchronize(Stream), "Waiting for CUDA temporal readback", error))
        return false;
    if (cancelled())
        return false;
    result = std::move(filtered);
    display = std::move(encoded);
    return true;
}

template <class GuideOutput>
bool CudaRayTracingRHI::Impl::GeometryGuideStage(GeometryGuideData::Controls controls,
                        const std::vector<GeometryGuideData::EncodedRay>& rays,
                        const std::vector<RayQueryHit>& hits,
                        const Detail::CancellationProbe& cancelled, std::vector<GuideOutput>& result,
                        std::string& error) const
{
    constexpr bool Generate = std::is_same<GuideOutput, GeometryGuideData::EncodedRay>::value;
    const uint32_t count = controls.Width * controls.Height;
    if (!Check(Api.CtxSetCurrent(Context), "cuCtxSetCurrent(geometry guides)", error))
        return false;
    const char* entry = Generate ? "ArvoGenerateGeometryGuideRays" : "ArvoResolveGeometryGuideHits";
    CUfunction kernel{};
    if (!EnsureKernels(GeometryGuidesModule, Detail::CudaGeometryGuidesPtx,
                       {{kernel, entry}}, error))
    {
        return false;
    }
    std::vector<GuideOutput> output(count);
    uint32_t failure = 0;
    struct Storage
    {
        const Impl& Owner;
        DeviceBuffer Rays, Hits, OutputBuffer, Errors;
        ~Storage()
        {
            Owner.Api.StreamSynchronize(Owner.Stream);
            Owner.FreeBuffer(Rays);
            Owner.FreeBuffer(Hits);
            Owner.FreeBuffer(OutputBuffer);
            Owner.FreeBuffer(Errors);
        }
    } storage{*this};
    if constexpr (!Generate)
    {
        if (rays.size() != count || hits.size() != count)
        {
            error = "CUDA geometry guide input extent mismatch";
            return false;
        }
        if (!UploadBuffer(storage.Rays, rays.data(), rays.size() * sizeof(rays[0]), cancelled,
                          error) ||
            !UploadBuffer(storage.Hits, hits.data(), hits.size() * sizeof(hits[0]), cancelled, error))
            return false;
    }
    const size_t bytes = output.size() * sizeof(GuideOutput);
    if (!AllocateBuffer(storage.OutputBuffer, bytes, error) ||
        !AllocateBuffer(storage.Errors, sizeof(failure), error) ||
        !Check(Api.MemsetD8Async(storage.Errors.Pointer, 0, sizeof(failure), Stream),
               "Clearing CUDA geometry guide errors", error))
        return false;
    constexpr uint32_t Threads = 64, Batch = 262144;
    for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
    {
        if (cancelled())
            return false;
        controls.Count = std::min(Batch, count - controls.Begin);
        void* generateArgs[]{&storage.OutputBuffer.Pointer, &storage.Errors.Pointer, &controls};
        void* resolveArgs[]{&storage.Rays.Pointer, &storage.Hits.Pointer,
                            &storage.OutputBuffer.Pointer, &storage.Errors.Pointer, &controls};
        if (!Check(Api.LaunchKernel(kernel, (controls.Count + Threads - 1) / Threads, 1, 1, Threads,
                                    1, 1, 0, Stream, Generate ? generateArgs : resolveArgs, nullptr),
                   "CUDA geometry guide dispatch", error) ||
            !Check(Api.MemcpyDtoHAsync(&failure, storage.Errors.Pointer, sizeof(failure), Stream),
                   "Reading CUDA geometry guide status", error) ||
            !Check(Api.StreamSynchronize(Stream), "Waiting for CUDA geometry guides", error))
            return false;
        if (failure)
        {
            error = "CUDA geometry guides encountered invalid dispatch or geometry";
            return false;
        }
    }
    if (!Check(Api.MemcpyDtoHAsync(output.data(), storage.OutputBuffer.Pointer, bytes, Stream),
               "Reading CUDA geometry guides", error) ||
        !Check(Api.StreamSynchronize(Stream), "Waiting for CUDA geometry guide readback", error))
        return false;
    if (cancelled())
        return false;
    result = std::move(output);
    return true;
}

bool CudaRayTracingRHI::Impl::AllocateDenoisedNative(const std::vector<AdaptiveReconstructionData::Pixel>& input,
    AdaptiveReconstructionData::Controls controls, const Detail::CancellationProbe& cancellation,
    std::vector<uint32_t>& result, std::string& error) const
{
    if (!Check(Api.CtxSetCurrent(Context), "cuCtxSetCurrent(adaptive denoising)", error))
        return false;
    CUfunction allocate{};
    if (!EnsureKernels(AdaptiveDenoiseModule, Detail::CudaAdaptiveDenoisePtx,
                       {{allocate, "ArvoAdaptiveDenoise"}}, error))
    {
        return false;
    }
    struct Storage
    {
        const Impl& Owner;
        DeviceBuffer Input, Output;
        ~Storage()
        {
            Owner.Api.StreamSynchronize(Owner.Stream);
            Owner.FreeBuffer(Input); Owner.FreeBuffer(Output);
        }
    } storage{*this};
    const size_t bytes = input.size() * sizeof(uint32_t);
    if (!UploadBuffer(storage.Input, input.data(), input.size() * sizeof(input.front()), cancellation, error) ||
        !AllocateBuffer(storage.Output, bytes, error))
        return false;
    constexpr uint32_t Batch = 262144, Threads = 64;
    const uint32_t pixels = uint32_t(input.size());
    for (controls.Begin = 0; controls.Begin < pixels; controls.Begin += Batch)
    {
        if (cancellation())
            return false;
        controls.Count = std::min(Batch, pixels - controls.Begin);
        void* arguments[]{&storage.Input.Pointer, &storage.Output.Pointer, &controls};
        if (!Check(Api.LaunchKernel(allocate, (controls.Count + Threads - 1) / Threads, 1, 1,
            Threads, 1, 1, 0, Stream, arguments, nullptr), "cuLaunchKernel(adaptive denoising)", error) ||
            !Check(Api.StreamSynchronize(Stream), "cuStreamSynchronize(adaptive denoising)", error))
            return false;
    }
    std::vector<uint32_t> candidate(input.size());
    if (!Check(Api.MemcpyDtoHAsync(candidate.data(), storage.Output.Pointer, bytes, Stream),
        "cuMemcpyDtoHAsync(adaptive allocation)", error) ||
        !Check(Api.StreamSynchronize(Stream), "cuStreamSynchronize(allocation readback)", error) || cancellation())
        return false;
    result = std::move(candidate);
    return true;
}

GeometryGuideResult CudaRayTracingRHI::Impl::CaptureGuidesNative(const Scene &scene, const Camera &camera,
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

bool CudaRayTracingRHI::Impl::ReconstructNative(const LinearFilm &film, const RenderSettings &settings,
                       const GeometryGuideImage *guides,
                       const Detail::CancellationProbe &cancellation, ReconstructedImage &result,
                       std::string &error) const
{
    namespace Data = ReconstructionData;
    if (!ValidateReconstructionInput(film, settings.Reconstruction, error) ||
        !ValidateReconstructionGuides(film, settings.Reconstruction, guides, error) ||
        !Check(Api.CtxSetCurrent(Context), "cuCtxSetCurrent(reconstruction)", error))
        return false;
    CUfunction filter{};
    if (!EnsureKernels(SpatialDenoiseModule, Detail::CudaSpatialDenoisePtx,
                       {{filter, "ArvoSpatialDenoise"}}, error))
    {
        return false;
    }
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
    ReconstructedImage output{film.Width, film.Height, {}, Image(film.Width, film.Height)};
    std::vector<Vec4> colors(input.size());
    uint32_t failure = 0;
    struct Storage
    {
        const Impl& Owner;
        DeviceBuffer Raw, Previous, Next, Display, Error;
        ~Storage()
        {
            // Pending work retains all allocations until the stream retires.
            Owner.Api.StreamSynchronize(Owner.Stream);
            Owner.FreeBuffer(Raw);
            Owner.FreeBuffer(Previous);
            Owner.FreeBuffer(Next);
            Owner.FreeBuffer(Display);
            Owner.FreeBuffer(Error);
        }
    } storage{*this};
    const size_t colorBytes = input.size() * sizeof(Vec4),
                 displayBytes = input.size() * sizeof(uint32_t);
    if (!UploadBuffer(storage.Raw, input.data(), input.size() * sizeof(Data::Pixel), cancellation,
                      error) ||
        !AllocateBuffer(storage.Previous, colorBytes, error) ||
        !AllocateBuffer(storage.Next, colorBytes, error) ||
        !AllocateBuffer(storage.Display, displayBytes, error) ||
        !AllocateBuffer(storage.Error, sizeof(uint32_t), error) ||
        !Check(Api.MemsetD8Async(storage.Error.Pointer, 0, sizeof(uint32_t), Stream),
               "cuMemsetD8Async(denoise status)", error))
        return false;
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
    const uint32_t count = uint32_t(input.size());
    for (controls.Pass = 0; controls.Pass < options.Passes; ++controls.Pass)
    {
        for (controls.Begin = 0; controls.Begin < count; controls.Begin += Batch)
        {
            if (cancellation())
                return false;
            controls.Count = std::min(Batch, count - controls.Begin);
            void* arguments[]{&storage.Raw.Pointer,   &storage.Previous.Pointer,
                              &storage.Next.Pointer,  &storage.Display.Pointer,
                              &storage.Error.Pointer, &controls};
            const uint32_t groups = (controls.Count + Threads - 1) / Threads;
            failure = 0;
            if (!Check(Api.LaunchKernel(filter, groups, 1, 1, Threads, 1, 1, 0, Stream, arguments,
                                        nullptr),
                       "cuLaunchKernel(spatial denoising)", error) ||
                !Check(Api.MemcpyDtoHAsync(&failure, storage.Error.Pointer, sizeof(failure), Stream),
                       "cuMemcpyDtoHAsync(denoise status)", error) ||
                !Check(Api.StreamSynchronize(Stream), "cuStreamSynchronize(spatial denoising)",
                       error))
                return false;
            if (failure)
            {
                error = "CUDA spatial denoising reported invalid state";
                return false;
            }
        }
        std::swap(storage.Previous, storage.Next);
    }
    if (!Check(Api.MemcpyDtoHAsync(colors.data(), storage.Previous.Pointer, colorBytes, Stream),
               "cuMemcpyDtoHAsync(reconstructed HDR)", error) ||
        !Check(Api.MemcpyDtoHAsync(output.Display.GetPixelsRGBA8().data(), storage.Display.Pointer,
                                   displayBytes, Stream),
               "cuMemcpyDtoHAsync(reconstructed display)", error) ||
        !Check(Api.StreamSynchronize(Stream), "cuStreamSynchronize(reconstruction readback)", error))
        return false;
    output.Pixels.reserve(colors.size());
    for (const Arvo::RayTracing::Vec4& pixel : colors)
    {
        if (cancellation())
            return false;
        output.Pixels.push_back({pixel.X, pixel.Y, pixel.Z});
    }
    result = std::move(output);
    return true;
}
