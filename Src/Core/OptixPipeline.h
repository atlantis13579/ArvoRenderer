#pragma once

#include <cuda.h>
#include <optix.h>
#include <optix_stubs.h>

namespace Arvo::Optix
{
OptixDeviceContext CreateHardwareContext(CUcontext context);

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record
{
    char Header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

// Both offline transports use triangle any-hit. The full integrators also
// have a procedural sphere group and a shared traversal callable.
struct Pipeline
{
    OptixModule Module = nullptr;
    OptixProgramGroup Groups[5]{};
    OptixPipeline Handle = nullptr;
    OptixShaderBindingTable Table{};

    bool Create(OptixDeviceContext context, const unsigned char* ptx, const char* entry,
                unsigned parameterSize, bool fullTransport, Record (&records)[5]);
    void BindRecords(CUdeviceptr address);
    void Release();
};
}
