#pragma once

#include "Renderer/RayTracing.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Arvo
{
namespace RayTracing
{
namespace Detail
{
    using CancellationProbe = std::function<bool()>;

    Float3 SampleDiffuseTexture(const Scene&, uint32_t textureIndex, const Float2&) noexcept;

    // Rendering capabilities are separate from geometry-only ray queries.
    bool ValidateMaterialTransport(const Scene& scene, BackendType backend,
        Algorithm algorithm, std::string& error);

    struct alignas(16) PackedRayTextureDescriptor
    {
        uint32_t OffsetTexels = 0;
        uint32_t Width = 0;
        uint32_t Height = 0;
        // Zero: one RGBA8 word per texel. One: four IEEE-754 linear RGBA words.
        uint32_t Format = 0;
    };

    struct PackedRayTextureAtlas
    {
        uint32_t MaterialTextureCount = 0;
        std::vector<PackedRayTextureDescriptor> Descriptors;
        // Word offsets address either packed RGBA8 or four linear float words.
        std::vector<uint32_t> Texels;
    };

    static_assert(
        sizeof(PackedRayTextureDescriptor) == 16 &&
            alignof(PackedRayTextureDescriptor) == 16,
        "Ray texture descriptor ABI mismatch.");

    [[nodiscard]] bool BuildRayTextureAtlas(
        const Scene& scene,
        PackedRayTextureAtlas& atlas,
        std::string& error);

    RenderResult MakeFailedResult(std::string error);
    RenderResult MakeCancelledResult();
    uint32_t GetBoundedWorkerCount(uint32_t maximum);
    CancellationProbe CombineCancellation(
        const CancellationToken& queued,
        const CancellationToken& external);

    class PersistentRenderQueue
    {
    public:
        using Task = std::function<RenderResult(const CancellationToken&)>;

        PersistentRenderQueue();
        ~PersistentRenderQueue();

        PersistentRenderQueue(const PersistentRenderQueue&) = delete;
        PersistentRenderQueue& operator=(const PersistentRenderQueue&) = delete;

        RenderJob Submit(Task task) const;
        void WaitIdle() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> m_Impl;
    };
}
}
}
