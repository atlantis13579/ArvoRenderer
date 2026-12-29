#include <RayTracer/RayTracer.h>

#include "ComputeShaderRayTracingRHI.h"
#include "CpuRayTracingRHI.h"
#include "CudaRayTracingRHI.h"
#include "MetalRayTracingRHI.h"
#include "Renderer/DxrRayTracingRHI.h"

#include <memory>

namespace Arvo
{
namespace RayTracing
{
    std::shared_ptr<IRayTracingRHI> CreateRayTracingRHI(BackendType type)
    {
        switch (type)
        {
        case BackendType::CPU:
            return std::make_shared<CpuRayTracingRHI>();
        case BackendType::DXR:
            // Offline jobs and the viewport share the same implementation and HLSL.
            return Renderer::CreateDxrRHI();
        case BackendType::CUDA:
            return std::make_shared<CudaRayTracingRHI>();
        case BackendType::ComputeShader:
            return std::make_shared<ComputeShaderRayTracingRHI>();
        case BackendType::Metal:
            return std::make_shared<MetalRayTracingRHI>();
        }
        return nullptr;
    }

    std::shared_ptr<IRayTracingRHI> CreateRayTracingRHI()
    {
        std::shared_ptr<IRayTracingRHI> compute;
        // Prefer native OptiX on RTX. An unavailable SDK or driver still
        // allows DXR to win over CUDA software traversal on the same card.
        for (BackendType type : {BackendType::CUDA, BackendType::DXR, BackendType::Metal, BackendType::ComputeShader})
        {
            std::shared_ptr<IRayTracingRHI> candidate = CreateRayTracingRHI(type);
            if (!candidate)
            {
                continue;
            }
            const BackendInfo info = candidate->GetBackendInfo();
            if (!info.IsAvailable)
            {
                continue;
            }
            if (info.HardwareTraversal != TraversalBackend::Software)
            {
                return candidate;
            }
            if (!compute && info.IsHardwareAccelerated)
            {
                compute = std::move(candidate);
            }
        }
        return compute ? compute : CreateRayTracingRHI(BackendType::CPU);
    }

    const char* ToString(BackendType type)
    {
        switch (type)
        {
        case BackendType::CPU: return "CPU";
        case BackendType::DXR: return "DXR";
        case BackendType::CUDA: return "CUDA";
        case BackendType::ComputeShader: return "ComputeShader";
        case BackendType::Metal: return "Metal";
        }
        return "Unknown";
    }
}
}
