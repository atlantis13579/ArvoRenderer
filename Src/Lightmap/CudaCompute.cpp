#include "Lightmap/Compute.h"
#include "Core/ShaderCompression.h"
#include <iostream>
#ifdef ARVO_LIGHTMAP_CUDA
#include "LightmapPtx.h"
#include <cuda.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#else
#include <dlfcn.h>
#endif
#ifdef ARVO_OPTIX
#include "Core/OptixPipeline.h"
#endif
#endif

namespace Arvo::Lightmap
{
#ifdef ARVO_LIGHTMAP_CUDA
namespace
{
using namespace Transport;
struct Driver
{
#ifdef _WIN32
    HMODULE Library=LoadLibraryW(L"nvcuda.dll");
    void* Symbol(const char* name) { return reinterpret_cast<void*>(GetProcAddress(Library,name)); }
    ~Driver()
    {
        if (Library)
            FreeLibrary(Library);
    }
#else
    void* Library=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
    void* Symbol(const char* name) { return dlsym(Library,name); }
    ~Driver()
    {
        if (Library)
            dlclose(Library);
    }
#endif
#define LM_CUDA_APIS(X) \
    X(cuInit) X(cuDeviceGetCount) X(cuDeviceGet) X(cuDeviceGetName) \
    X(cuDevicePrimaryCtxRetain) X(cuDevicePrimaryCtxRelease) X(cuCtxPushCurrent) X(cuCtxPopCurrent) \
    X(cuModuleLoadData) X(cuModuleGetFunction) X(cuModuleUnload) X(cuMemAlloc) X(cuMemFree) \
    X(cuMemcpyHtoD) X(cuMemcpyDtoH) X(cuMemsetD8) X(cuLaunchKernel) X(cuCtxSynchronize) \
    X(cuGetErrorName) X(cuGetErrorString)
#define LM_DECLARE(name) decltype(&name) name=nullptr;
    LM_CUDA_APIS(LM_DECLARE)
#undef LM_DECLARE
#define LM_STRING_IMPL(name) #name
#define LM_STRING(name) LM_STRING_IMPL(name)
    Driver()
    {
        if(!Library)
            throw std::runtime_error("CUDA driver is unavailable. Install an NVIDIA driver or explicitly select the CPU backend.");
        try
        {
#define LM_LOAD(name) \
    name = reinterpret_cast<decltype(name)>(Symbol(LM_STRING(name))); \
    if (!name) \
        throw std::runtime_error("Missing CUDA driver entry: " LM_STRING(name));
            LM_CUDA_APIS(LM_LOAD)
#undef LM_LOAD
        }
        catch(...)
        {
#ifdef _WIN32
            FreeLibrary(Library);
#else
            dlclose(Library);
#endif
            Library=nullptr; throw;
        }
    }
#undef LM_STRING
#undef LM_STRING_IMPL
#undef LM_CUDA_APIS
    void Check(CUresult result,const char* operation)
    {
        if(result==CUDA_SUCCESS)
            return;
        const char* name=nullptr; const char* detail=nullptr;
        cuGetErrorName(result,&name); cuGetErrorString(result,&detail);
        throw std::runtime_error(std::string(operation)+": "+(name?name:"CUDA error")+" ("+(detail?detail:"unknown")+")");
    }
};
class Compute final:public CudaCompute
{
    Driver Api;
    CUdevice Device=0;
    CUcontext Context=nullptr;
    CUmodule Module=nullptr;
    CUfunction Kernel=nullptr;
    bool Pushed=false;
    Scene Gpu;
    std::vector<CUdeviceptr> Allocations;
    CUdeviceptr Tasks=0,Estimates=0;
    size_t Capacity=0;
    CUdeviceptr Allocate(size_t bytes)
    {
        CUdeviceptr result = 0;
        if (!bytes)
            return result;
        Api.Check(Api.cuMemAlloc(&result,bytes),"CUDA allocate");
        Allocations.push_back(result); return result;
    }
    template<class T> Span<T> Upload(Span<T> source)
    {
        const size_t bytes=size_t(source.Count)*sizeof(T); const CUdeviceptr ptr=Allocate(bytes);
        if(bytes)
            Api.Check(Api.cuMemcpyHtoD(ptr,source.Data,bytes),"CUDA upload");
        return {reinterpret_cast<const T*>(ptr),source.Count};
    }
    void FreeSince(size_t first) noexcept
    {
        while(Allocations.size()>first)
        {
            Api.cuMemFree(Allocations.back());
            Allocations.pop_back();
        }
    }
#ifdef ARVO_OPTIX
    OptixDeviceContext NativeContext=nullptr;
    Optix::Pipeline Pipeline;
    BakeLaunch Launch{};
    CUdeviceptr Parameters=0;

    void ReleaseNative() noexcept
    {
        if(NativeContext)
        {
            Pipeline.Release();
            optixDeviceContextDestroy(NativeContext);
            NativeContext=nullptr;
        }
    }

    bool PrepareNative(const Scene& scene)
    {
        if(!scene.Triangles.Count || scene.Triangles.Count>UINT32_MAX/3)
        {
            return false;
        }
        NativeContext=Optix::CreateHardwareContext(Context);
        Optix::Record records[5]{};
        const std::string decodedOptixPtx = Arvo::Core::DecodeEmbeddedText(LightmapOptixPtx);
        if (!NativeContext || !Pipeline.Create(
                NativeContext,
                reinterpret_cast<const unsigned char*>(decodedOptixPtx.c_str()),
                "BakeFootprints",
                sizeof(BakeLaunch),
                false,
                records))
        {
            return false;
        }
        const CUdeviceptr sbt=Allocate(sizeof(records));
        Api.Check(Api.cuMemcpyHtoD(sbt,records,sizeof(records)),"Upload OptiX lightmap records");
        Pipeline.BindRecords(sbt);
        Launch.Job=Upload(Span<Scene>{&Gpu,1}).Data;
        Launch.Tasks=reinterpret_cast<const Footprint*>(Tasks);
        Launch.Estimates=reinterpret_cast<Estimate*>(Estimates);
        Parameters=Allocate(sizeof(Launch));

        std::vector<Vec3> vertices;
        vertices.reserve(3*scene.Triangles.Count);
        for(const Triangle& triangle:scene.Triangles)
        {
            for(const Vertex& vertex:triangle.Corners)
            {
                vertices.push_back(vertex.Position);
            }
        }
        CUdeviceptr positions=0;
        const unsigned flags=OPTIX_GEOMETRY_FLAG_NONE;
        OptixBuildInput input{};
        input.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexBuffers=&positions;
        input.triangleArray.numVertices=unsigned(vertices.size());
        input.triangleArray.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes=sizeof(Vec3);
        input.triangleArray.flags=&flags;
        input.triangleArray.numSbtRecords=1;
        OptixAccelBuildOptions options{};
        options.operation=OPTIX_BUILD_OPERATION_BUILD;
        options.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        OptixAccelBufferSizes sizes{};
        if(optixAccelComputeMemoryUsage(NativeContext,&options,&input,1,&sizes)!=OPTIX_SUCCESS)
        {
            return false;
        }
        const CUdeviceptr output=Allocate(sizes.outputSizeInBytes);
        const size_t temporary=Allocations.size();
        positions=Allocate(vertices.size()*sizeof(Vec3));
        Api.Check(Api.cuMemcpyHtoD(positions,vertices.data(),vertices.size()*sizeof(Vec3)),"Upload lightmap vertices");
        const CUdeviceptr scratch=Allocate(sizes.tempSizeInBytes);
        const OptixResult result=optixAccelBuild(NativeContext,nullptr,&options,&input,1,scratch,
            sizes.tempSizeInBytes,output,sizes.outputSizeInBytes,&Launch.Geometry,nullptr,0);
        Api.Check(Api.cuCtxSynchronize(),"Build lightmap acceleration structure");
        FreeSince(temporary);
        return result==OPTIX_SUCCESS;
    }
#endif
    void Release() noexcept
    {
        if(Pushed)
        {
#ifdef ARVO_OPTIX
            ReleaseNative();
#endif
            FreeSince(0);
            if(Module)
                Api.cuModuleUnload(Module);
            CUcontext previous=nullptr; Api.cuCtxPopCurrent(&previous); Pushed=false;
        }
        if (Context)
        {
            Api.cuDevicePrimaryCtxRelease(Device);
            Context = nullptr;
        }
    }
public:
    explicit Compute(const Scene& scene):Gpu(scene)
    {
        try
        {
            Api.Check(Api.cuInit(0),"CUDA initialization");
            int count=0; Api.Check(Api.cuDeviceGetCount(&count),"CUDA device enumeration");
            if (!count)
                throw std::runtime_error("No CUDA device is available; select CPU explicitly to bake without CUDA.");
            Api.Check(Api.cuDeviceGet(&Device,0),"CUDA select device");
            Api.Check(Api.cuDevicePrimaryCtxRetain(&Context,Device),"CUDA create compute context");
            Api.Check(Api.cuCtxPushCurrent(Context),"CUDA activate compute context"); Pushed=true;
            char name[256]={}; Api.Check(Api.cuDeviceGetName(name,sizeof(name),Device),"CUDA device name");
            std::cout<<"Offline CUDA compute: "<<name<<" (no graphics API)\n"<<std::flush;
            Gpu.Materials=Upload(scene.Materials); Gpu.Triangles=Upload(scene.Triangles);
            Gpu.EnvironmentFaces=Upload(scene.EnvironmentFaces); Gpu.Lights=Upload(scene.Lights);
            Gpu.Receivers=Upload(scene.Receivers); Gpu.Nodes=Upload(scene.Nodes); Gpu.Order=Upload(scene.Order);
            std::vector<Image> images;
            for(const Image& image:scene.Textures)
            {
                const uint64_t size=uint64_t(image.Width)*image.Height*4;
                const CUdeviceptr ptr=Allocate(size_t(size));
                Api.Check(Api.cuMemcpyHtoD(ptr,image.Pixels,size_t(size)),"CUDA upload texture");
                images.push_back({image.Width,image.Height,reinterpret_cast<const uint8_t*>(ptr)});
            }
            Gpu.Textures=Upload(Span<Image>{images.data(),uint32_t(images.size())});
            Capacity=8192; Tasks=Allocate(Capacity*sizeof(Footprint)); Estimates=Allocate(Capacity*sizeof(Estimate));
#ifdef ARVO_OPTIX
            const size_t shared=Allocations.size();
            try
            {
                if(PrepareNative(scene))
                {
                    std::cout<<"Lightmap traversal: OptiX\n"<<std::flush;
                    return;
                }
            }
            catch(const std::runtime_error& error)
            {
                std::cerr<<error.what()<<'\n';
            }
            ReleaseNative();
            FreeSince(shared);
#endif
            const std::string decodedPtx = Arvo::Core::DecodeEmbeddedText(LightmapPtx);
            Api.Check(Api.cuModuleLoadData(&Module, decodedPtx.c_str()), "CUDA load lightmap kernel");
            Api.Check(Api.cuModuleGetFunction(&Kernel, Module, "BakeFootprints"), "CUDA find lightmap kernel");
            std::cout<<"Lightmap traversal: software BVH\n"<<std::flush;
        }
        catch (...)
        {
            Release();
            throw;
        }
    }
    ~Compute() override { Release(); }
    void Run(const std::vector<Footprint>& tasks,std::vector<Estimate>& estimates) override
    {
        if(tasks.size()>Capacity || estimates.size()!=tasks.size())
            throw std::runtime_error("Invalid CUDA lightmap batch");
        Api.Check(Api.cuMemcpyHtoD(Tasks,tasks.data(),tasks.size()*sizeof(Footprint)),"CUDA upload footprints");
        Api.Check(Api.cuMemsetD8(Estimates,0,tasks.size()*sizeof(Estimate)),"CUDA clear estimates");
        uint32_t count=uint32_t(tasks.size());
        // Bound each dispatch to keep cancellation responsive on display GPUs.
        for(uint32_t first=0;first<Gpu.Options.Samples;first+=32)
        {
            uint32_t end=std::min(first+32,Gpu.Options.Samples);
#ifdef ARVO_OPTIX
            if(NativeContext)
            {
                Launch.First=first;
                Launch.End=end;
                Api.Check(Api.cuMemcpyHtoD(Parameters,&Launch,sizeof(Launch)),"Upload OptiX lightmap parameters");
                const OptixResult status=optixLaunch(Pipeline.Handle,nullptr,Parameters,sizeof(Launch),
                                                     &Pipeline.Table,count,1,1);
                if(status!=OPTIX_SUCCESS)
                {
                    throw std::runtime_error(std::string("OptiX lightmap launch failed: ")+optixGetErrorName(status));
                }
            }
            else
#endif
            {
                void* arguments[]={&Gpu,&Tasks,&Estimates,&count,&first,&end};
                Api.Check(Api.cuLaunchKernel(Kernel,(count+63)/64,1,1,64,1,1,0,nullptr,arguments,nullptr),
                          "CUDA trace lightmap paths");
            }
            Api.Check(Api.cuCtxSynchronize(),"CUDA finish lightmap paths");
        }
        Api.Check(Api.cuMemcpyDtoH(estimates.data(),Estimates,tasks.size()*sizeof(Estimate)),"CUDA read lightmap estimates");
    }
};
}
#endif
std::unique_ptr<CudaCompute> CreateCudaCompute(const Transport::Scene& scene)
{
#ifdef ARVO_LIGHTMAP_CUDA
    return std::make_unique<Compute>(scene);
#else
    (void)scene;
    throw std::runtime_error("ArvoLightmap was built without CUDA. Rebuild with the CUDA Toolkit or explicitly select --backend cpu.");
#endif
}
}
