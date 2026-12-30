// Included by CudaRayTracingRHI::Impl. OptiX shares its CUDA context, serial
// queue, device allocations, packed materials and film with ordinary kernels.
struct OptixProgram
{
    const unsigned char* Ptx = nullptr;
    const char* Name = nullptr;
    Optix::Pipeline Pipeline;
    DeviceBuffer Records;
    bool Failed = false;
};

OptixDeviceContext OptixContext = nullptr;
mutable std::deque<OptixProgram> OptixPrograms;
mutable DeviceBuffer OptixParameters, OptixObjects, OptixOpaqueObjects;
mutable std::vector<DeviceBuffer> OptixStorage;
mutable OptixTraversableHandle OptixTopLevel = 0;
mutable bool UsedOptix = false;

void ReleaseOptixScene() const
{
    OptixTopLevel = 0;
    FreeBuffer(OptixObjects);
    FreeBuffer(OptixOpaqueObjects);
    for (DeviceBuffer& buffer : OptixStorage)
    {
        FreeBuffer(buffer);
    }
    OptixStorage.clear();
}

void ReleaseOptix()
{
    for (OptixProgram& program : OptixPrograms)
    {
        FreeBuffer(program.Records);
        program.Pipeline.Release();
    }
    FreeBuffer(OptixParameters);
    if (OptixContext)
    {
        optixDeviceContextDestroy(OptixContext);
    }
}

bool BuildOptixGeometry(const SceneGeometry& object, bool spheres, OptixTraversableHandle& handle,
                        const Detail::CancellationProbe& cancelled, std::string& error) const
{
    const size_t count = spheres ? object.Spheres.size() : object.Triangles.size();
    if (!count)
    {
        return true;
    }
    if (count > UINT32_MAX / 3 || cancelled())
    {
        return false;
    }
    OptixBuildInput input{};
    DeviceBuffer data;
    const unsigned flags = OPTIX_GEOMETRY_FLAG_NONE;
    if (spheres)
    {
        std::vector<OptixAabb> bounds;
        bounds.reserve(count);
        const float finiteLimit = std::numeric_limits<float>::max();
        for (const Sphere& sphere : object.Spheres)
        {
            const Float3& c = sphere.Center;
            const double r = static_cast<double>(sphere.Radius);
            bounds.push_back({
                std::nextafter(static_cast<float>(static_cast<double>(c.X) - r), -finiteLimit),
                std::nextafter(static_cast<float>(static_cast<double>(c.Y) - r), -finiteLimit),
                std::nextafter(static_cast<float>(static_cast<double>(c.Z) - r), -finiteLimit),
                std::nextafter(static_cast<float>(static_cast<double>(c.X) + r), finiteLimit),
                std::nextafter(static_cast<float>(static_cast<double>(c.Y) + r), finiteLimit),
                std::nextafter(static_cast<float>(static_cast<double>(c.Z) + r), finiteLimit)});
        }
        input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
        input.customPrimitiveArray.aabbBuffers = &data.Pointer;
        input.customPrimitiveArray.numPrimitives = unsigned(count);
        input.customPrimitiveArray.flags = &flags;
        input.customPrimitiveArray.numSbtRecords = 1;
        if (!UploadBuffer(data, bounds.data(), bounds.size() * sizeof(OptixAabb), cancelled, error))
        {
            FreeBuffer(data);
            return false;
        }
    }
    else
    {
        std::vector<Float3> vertices;
        vertices.reserve(3 * count);
        for (const Triangle& triangle : object.Triangles)
        {
            vertices.push_back(triangle.Position0);
            vertices.push_back(triangle.Position1);
            vertices.push_back(triangle.Position2);
        }
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexBuffers = &data.Pointer;
        input.triangleArray.numVertices = unsigned(vertices.size());
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = sizeof(Float3);
        input.triangleArray.flags = &flags;
        input.triangleArray.numSbtRecords = 1;
        if (!UploadBuffer(data, vertices.data(), vertices.size() * sizeof(Float3), cancelled, error))
        {
            FreeBuffer(data);
            return false;
        }
    }
    return BuildOptixStructure(input, data, handle, error);
}

bool BuildOptixStructure(const OptixBuildInput& input, DeviceBuffer& data,
                         OptixTraversableHandle& handle, std::string& error) const
{
    DeviceBuffer scratch;
    OptixAccelBuildOptions options{};
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    options.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes{};
    DeviceBuffer& output = OptixStorage.emplace_back();
    const bool built = optixAccelComputeMemoryUsage(OptixContext, &options, &input, 1, &sizes) == OPTIX_SUCCESS
        && AllocateBuffer(scratch, sizes.tempSizeInBytes, error)
        && AllocateBuffer(output, sizes.outputSizeInBytes, error)
        && optixAccelBuild(OptixContext, Stream, &options, &input, 1, scratch.Pointer, scratch.Size,
                           output.Pointer, output.Size, &handle, nullptr, 0) == OPTIX_SUCCESS
        && Check(Api.StreamSynchronize(Stream), "OptiX GAS build", error);
    FreeBuffer(scratch);
    FreeBuffer(data);
    if (!built)
    {
        handle = 0;
        FreeBuffer(output);
        OptixStorage.pop_back();
    }
    return built;
}

void BuildOptixInstances(const Scene& scene, const std::vector<CudaInstances::Record>& records,
                         const std::vector<CudaOptix::Geometry>& handles,
                         const Detail::CancellationProbe& cancelled) const
{
    if (records.empty() || scene.Instances.size() > 0xffffffu)
    {
        return;
    }
    const GeometryInstance identity{};
    std::vector<OptixInstance> instances;
    instances.reserve(records.size());
    for (const CudaInstances::Record& record : records)
    {
        const CudaOptix::Geometry& object = handles[record.ObjectIndex];
        if (object.Spheres || record.Motion.Enabled)
        {
            return;
        }
        const GeometryInstance& placement = record.Placement ? scene.Instances[record.Placement - 1] : identity;
        OptixInstance instance{};
        for (unsigned i = 0; i < 12; ++i)
        {
            if (std::abs(placement.ObjectToWorld[i]) > 1.e6f || std::abs(record.WorldToObject[i]) > 1.e6)
            {
                return;
            }
            instance.transform[i] = placement.ObjectToWorld[i];
        }
        instance.instanceId = record.Placement;
        instance.visibilityMask = 255;
        instance.traversableHandle = object.Triangles;
        instances.push_back(instance);
    }
    DeviceBuffer data;
    std::string error;
    if (!UploadBuffer(data, instances.data(), instances.size() * sizeof(OptixInstance), cancelled, error))
    {
        FreeBuffer(data);
        return;
    }
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances = data.Pointer;
    input.instanceArray.numInstances = unsigned(instances.size());
    BuildOptixStructure(input, data, OptixTopLevel, error);
}

void BuildOptixScene(const Scene& scene, const PackedScene& packed,
                     const Detail::CancellationProbe& cancelled) const
{
    const std::vector<const SceneGeometry*>& objects = packed.Objects;
    if (!OptixContext || objects.empty())
    {
        return;
    }
    std::vector<CudaOptix::Geometry> handles(objects.size());
    std::vector<unsigned char> opaqueFlags(objects.size(), 1u);
    std::string error;
    for (size_t i = 0; i < objects.size(); ++i)
    {
        for (const Triangle& triangle : objects[i]->Triangles)
        {
            if (triangle.MaterialIndex >= scene.Materials.size())
            {
                opaqueFlags[i] = 0u;
                break;
            }
            const Material& material = scene.Materials[triangle.MaterialIndex];
            if (material.Opacity < 1.0f || material.OpacityTextureIndex != InvalidRayTextureIndex)
            {
                opaqueFlags[i] = 0u;
                break;
            }
        }
        if (!BuildOptixGeometry(*objects[i], false, handles[i].Triangles, cancelled, error)
            || !BuildOptixGeometry(*objects[i], true, handles[i].Spheres, cancelled, error))
        {
            ReleaseOptixScene();
            return;
        }
    }
    BuildOptixInstances(scene, packed.Instances, handles, cancelled);
    if (!UploadBuffer(OptixObjects, handles.data(), handles.size() * sizeof(CudaOptix::Geometry), cancelled, error)
        || !UploadBuffer(OptixOpaqueObjects, opaqueFlags.data(), opaqueFlags.size(), cancelled, error))
    {
        ReleaseOptixScene();
    }
}

OptixProgram* ResolveOptixProgram(const unsigned char* ptx, const char* name) const
{
    if (!OptixObjects.Pointer || !ptx)
    {
        return nullptr;
    }
    for (OptixProgram& program : OptixPrograms)
    {
        if (program.Ptx == ptx && std::strcmp(program.Name, name) == 0)
        {
            return program.Failed ? nullptr : &program;
        }
    }
    // A deque keeps earlier entry points valid when a pass adds more programs.
    OptixProgram& program = OptixPrograms.emplace_back();
    program.Ptx = ptx;
    program.Name = name;
    program.Failed = !PrepareOptixProgram(program);
    return program.Failed ? nullptr : &program;
}

bool PrepareOptixProgram(OptixProgram& program) const
{
    Optix::Record records[5]{};
    std::string error;
    if (!program.Pipeline.Create(OptixContext, program.Ptx, program.Name, sizeof(CudaOptix::Launch), true, records)
        || !UploadBuffer(program.Records, records, sizeof(records), [] { return false; }, error)
        || (!OptixParameters.Pointer && !AllocateBuffer(OptixParameters, sizeof(CudaOptix::Launch), error)))
    {
        program.Pipeline.Release();
        FreeBuffer(program.Records);
        return false;
    }
    program.Pipeline.BindRecords(program.Records.Pointer);
    return true;
}

bool LaunchOptix(OptixProgram& program, unsigned groups, unsigned threads, KernelArguments arguments,
                 std::string& error) const
{
    CudaOptix::Launch params{};
    params.TopLevel = OptixTopLevel;
    params.Objects = reinterpret_cast<const CudaOptix::Geometry*>(OptixObjects.Pointer);
    for (size_t i = 0; i < arguments.Count; ++i)
    {
        std::memcpy(&params.Pointers[i], arguments.Values[i], sizeof(CUdeviceptr));
    }
    if (arguments.Count <= 22)
    {
        params.Pointers[22] = OptixOpaqueObjects.Pointer;
    }
    if (program.Ptx == Detail::OptixPathTracingPtx)
    {
        static_assert(sizeof(MediumData) == sizeof(params.Medium));
        std::memcpy(params.Medium, arguments.Values[13], sizeof(params.Medium));
    }
    if (program.Ptx == Detail::OptixPathTracingPtx || program.Ptx == Detail::OptixDistributedRayPtx)
    {
        static_assert(sizeof(MotionData::FrameExposure) == sizeof(params.Exposure));
        const unsigned exposure = program.Ptx == Detail::OptixPathTracingPtx ? 16 : 13;
        std::memcpy(params.Exposure, arguments.Values[exposure], sizeof(params.Exposure));
    }
    if (std::strcmp(program.Name, "TracePixelsKernel") == 0
        && !Check(Api.MemsetD8Async(Statistics.Pointer, 0, groups * sizeof(GroupStatistics), Stream),
                  "OptiX ray counters", error))
    {
        return false;
    }
    if (!Check(Api.MemcpyHtoDAsync(OptixParameters.Pointer, &params, sizeof(params), Stream),
               "OptiX launch parameters", error))
    {
        return false;
    }
    const OptixResult result = optixLaunch(program.Pipeline.Handle, Stream, OptixParameters.Pointer,
                                           sizeof(params), &program.Pipeline.Table, groups * threads, 1, 1);
    if (result != OPTIX_SUCCESS)
    {
        error = std::string("optixLaunch failed: ") + optixGetErrorName(result);
        return false;
    }
    UsedOptix = true;
    return true;
}
