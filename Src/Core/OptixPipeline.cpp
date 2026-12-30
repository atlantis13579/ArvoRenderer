#if defined(_WIN32)
#    define NOMINMAX
#endif
#include "Core/OptixPipeline.h"
#include "Core/ShaderCompression.h"
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

namespace Arvo::Optix
{
OptixDeviceContext CreateHardwareContext(CUcontext context)
{
    OptixDeviceContext device = nullptr;
    static const OptixResult initialized = optixInit();
    if (initialized != OPTIX_SUCCESS)
    {
        return nullptr;
    }
    OptixDeviceContextOptions options{};
    if (optixDeviceContextCreate(context, &options, &device) != OPTIX_SUCCESS)
    {
        return nullptr;
    }
    unsigned version = 0;
    if (optixDeviceContextGetProperty(device, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION,
                                      &version, sizeof(version)) != OPTIX_SUCCESS || !version)
    {
        optixDeviceContextDestroy(device);
        device = nullptr;
    }
    return device;
}

void Pipeline::Release()
{
    if (Handle)
    {
        optixPipelineDestroy(Handle);
    }
    for (OptixProgramGroup group : Groups)
    {
        if (group)
        {
            optixProgramGroupDestroy(group);
        }
    }
    if (Module)
    {
        optixModuleDestroy(Module);
    }
    *this = {};
}

bool Pipeline::Create(OptixDeviceContext context, const unsigned char* source, const char* entry,
                      unsigned parameterSize, bool fullTransport, Record (&records)[5])
{
    OptixPipelineCompileOptions options{};
    options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    options.usesPrimitiveTypeFlags = unsigned(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
    if (fullTransport)
    {
        options.traversableGraphFlags |= OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
        options.usesPrimitiveTypeFlags |= unsigned(OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM);
    }
    options.numPayloadValues = 4;
    options.numAttributeValues = 2;
    options.pipelineLaunchParamsVariableName = "ArvoLaunch";
#if OPTIX_VERSION >= 90100
    options.pipelineLaunchParamsSizeInBytes = parameterSize;
#else
    static_cast<void>(parameterSize);
#endif
    OptixModuleCompileOptions moduleOptions{};
    std::string decodedPtx;
    try
    {
        decodedPtx = Arvo::Core::DecodeEmbeddedText(source);
    }
    catch (const std::exception& exception)
    {
        std::fprintf(stderr, "OptiX %s decompression failed: %s\n", entry, exception.what());
        return false;
    }
    char log[4096]{};
    size_t length = sizeof(log);
    if (optixModuleCreate(context, &moduleOptions, &options, decodedPtx.c_str(), decodedPtx.size(), log,
                          &length, &Module) != OPTIX_SUCCESS)
    {
        std::fprintf(stderr, "OptiX %s compilation failed: %.*s\n", entry, int(sizeof(log)), log);
        Release();
        return false;
    }

    const std::string raygen = std::string("__raygen__") + entry;
    OptixProgramGroupDesc desc[5]{};
    desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[0].raygen.module = Module;
    desc[0].raygen.entryFunctionName = raygen.c_str();
    desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    if (fullTransport)
    {
        desc[1].miss.module = Module;
        desc[1].miss.entryFunctionName = "__miss__ray";
    }
    desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[2].hitgroup.moduleAH = Module;
    desc[2].hitgroup.entryFunctionNameAH = "__anyhit__triangle";
    const unsigned count = fullTransport ? 5 : 3;
    if (fullTransport)
    {
        desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc[3].hitgroup.moduleIS = Module;
        desc[3].hitgroup.entryFunctionNameIS = "__intersection__sphere";
        desc[4].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
        desc[4].callables.moduleCC = Module;
        desc[4].callables.entryFunctionNameCC = "__continuation_callable__intersect";
    }
    OptixProgramGroupOptions groupOptions{};
    OptixPipelineLinkOptions link{};
    link.maxTraceDepth = 1;
#if OPTIX_VERSION >= 90100
    link.maxContinuationCallableDepth = fullTransport ? 1 : 0;
#endif
    length = sizeof(log);
    if (optixProgramGroupCreate(context, desc, count, &groupOptions, log, &length, Groups) != OPTIX_SUCCESS)
    {
        std::fprintf(stderr, "OptiX %s compilation failed: %.*s\n", entry, int(sizeof(log)), log);
        Release();
        return false;
    }
    length = sizeof(log);
    if (optixPipelineCreate(context, &options, &link, Groups, count, log, &length,
                            &Handle) != OPTIX_SUCCESS)
    {
        std::fprintf(stderr, "OptiX %s compilation failed: %.*s\n", entry, int(sizeof(log)), log);
        Release();
        return false;
    }
    OptixStackSizes stack{};
    for (unsigned i = 0; i < count; ++i)
    {
        if (optixUtilAccumulateStackSizes(Groups[i], &stack, Handle) != OPTIX_SUCCESS
            || optixSbtRecordPackHeader(Groups[i], &records[i]) != OPTIX_SUCCESS)
        {
            Release();
            return false;
        }
    }
    unsigned traversal = 0;
    unsigned state = 0;
    unsigned continuation = 0;
    if (optixUtilComputeStackSizes(&stack, 1, fullTransport ? 1 : 0, 0, &traversal, &state,
                                   &continuation) != OPTIX_SUCCESS
        || optixPipelineSetStackSize(Handle, traversal, state, continuation, fullTransport ? 2 : 1) != OPTIX_SUCCESS)
    {
        Release();
        return false;
    }
    return true;
}

void Pipeline::BindRecords(CUdeviceptr address)
{
    Table.raygenRecord = address;
    Table.missRecordBase = address + sizeof(Record);
    Table.missRecordStrideInBytes = sizeof(Record);
    Table.missRecordCount = 1;
    Table.hitgroupRecordBase = address + 2 * sizeof(Record);
    Table.hitgroupRecordStrideInBytes = sizeof(Record);
    Table.hitgroupRecordCount = Groups[3] ? 2 : 1;
    if (Groups[4])
    {
        Table.callablesRecordBase = address + 4 * sizeof(Record);
        Table.callablesRecordStrideInBytes = sizeof(Record);
        Table.callablesRecordCount = 1;
    }
}
}
