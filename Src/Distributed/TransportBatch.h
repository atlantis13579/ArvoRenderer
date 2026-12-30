#pragma once

#include "Distributed/Distributed.h"

#include <algorithm>
#include <deque>
#include <stdexcept>
#include <vector>

namespace Arvo::Distributed
{

// A response tile is only a wire unit. A batch holds a contiguous render
// domain and a cursor so a failover never republishes completed tiles.
struct TransportBatch
{
    uint32_t X = 0;
    uint32_t Y = 0;
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint32_t Attempts = 0;
    uint32_t OriginX = 0;
    uint32_t OriginY = 0;
    uint32_t ExtentX = 0;
    uint32_t ExtentY = 0;

    bool Advance(uint32_t tileSize)
    {
        X += Width;
        if (X == OriginX + ExtentX)
        {
            X = OriginX;
            Y += Height;
        }
        if (Y == OriginY + ExtentY)
        {
            return false;
        }
        Width = std::min(tileSize, OriginX + ExtentX - X);
        Height = std::min(tileSize, OriginY + ExtentY - Y);
        Attempts = 0;
        return true;
    }
};

// Bound retained film memory independently of image size for remote HTTP workers.
// In-process rendering bypasses spatial batch splitting for global/stateful schedules
// and renders the entire frame in one pass. When remote workers are configured,
// Markov-chain light transport splats across the full image, so remote spatial
// cropping uses a 4 MiP single-worker band domain to avoid repeating full-image
// bootstrap and chain mutations across K small spatial tiles.
inline uint32_t BatchPixelLimit(RayTracing::TransportSchedule schedule)
{
    return schedule == RayTracing::TransportSchedule::MarkovChains ? (4u << 20) : (1u << 20);
}

// Materialize only failed or re-queued batches in FIFO order so retried tiles
// are served fairly instead of starving behind newly pushed retries.
class TransportBatchQueue
{
public:
    TransportBatchQueue(const RenderConfig& config, uint32_t width, uint32_t height)
        : ImageWidth(config.Width), ImageHeight(config.Height), TileSize(config.TileSize),
          BatchWidth(width), BatchHeight(height)
    {
    }

    bool Empty() const
    {
        return NextY >= ImageHeight && Retries.empty();
    }

    TransportBatch Take()
    {
        if (!Retries.empty())
        {
            const TransportBatch batch = Retries.front();
            Retries.pop_front();
            return batch;
        }
        const uint32_t width = std::min(BatchWidth, ImageWidth - NextX);
        const uint32_t height = std::min(BatchHeight, ImageHeight - NextY);
        const TransportBatch batch{
            NextX,
            NextY,
            std::min(TileSize, width),
            std::min(TileSize, height),
            0,
            NextX,
            NextY,
            width,
            height
        };
        NextX += width;
        if (NextX == ImageWidth)
        {
            NextX = 0;
            NextY += height;
        }
        return batch;
    }

    void Retry(const TransportBatch& batch)
    {
        Retries.push_back(batch);
    }

private:
    uint32_t ImageWidth = 0;
    uint32_t ImageHeight = 0;
    uint32_t TileSize = 0;
    uint32_t BatchWidth = 0;
    uint32_t BatchHeight = 0;
    uint32_t NextX = 0;
    uint32_t NextY = 0;
    std::deque<TransportBatch> Retries;
};

inline TransportBatchQueue PlanTransportBatches(const RenderConfig& config)
{
    const RayTracing::TransportSchedule schedule = RayTracing::FindIntegrator(config.Integrator)->Schedule;
    const uint32_t size = config.TileSize;
    uint32_t width = size;
    uint32_t height = size;
    if (schedule != RayTracing::TransportSchedule::CameraSamples)
    {
        const uint32_t serverCount = std::max<uint32_t>(1u, static_cast<uint32_t>(config.Servers.size()));
        const uint32_t limit = BatchPixelLimit(schedule);
        // Keep remote spatial MLT batches on a single-worker 4 MiP band fallback
        // because each spatial crop replays the shared full-image bootstrap and chains.
        const uint32_t workers = schedule == RayTracing::TransportSchedule::MarkovChains ? 1u : serverCount;
        const uint32_t rows = (config.Height + size - 1) / size;
        const uint32_t columns = (config.Width + size - 1) / size;
        const uint32_t bands = std::min(rows, workers);
        const uint32_t strips = std::min(columns, (workers + bands - 1) / bands);
        width = std::min((columns + strips - 1) / strips, std::max<uint32_t>(1u, limit / size / size)) * size;
        height = std::min((rows + bands - 1) / bands, std::max<uint32_t>(1u, limit / width / size)) * size;
    }
    return TransportBatchQueue(config, width, height);
}

template<class Pixel>
void CropRows(const std::vector<Pixel>& input, std::vector<Pixel>& output,
              const RayTracing::RenderSettings& domain, const RayTracing::RenderSettings& tile,
              uint32_t channels = 1)
{
    if (input.size() != static_cast<size_t>(domain.Width) * domain.Height * channels)
    {
        throw std::runtime_error("Backend returned an incomplete transport batch");
    }
    const size_t row = static_cast<size_t>(tile.Width) * channels;
    output.resize(row * tile.Height);
    for (uint32_t y = 0; y < tile.Height; ++y)
    {
        const size_t offset = (static_cast<size_t>(tile.TileY - domain.TileY + y) * domain.Width +
                               tile.TileX - domain.TileX) * channels;
        std::copy_n(input.data() + offset, row, output.data() + y * row);
    }
}

inline bool ContainsTile(const RayTracing::RenderSettings& domain, const RayTracing::RenderSettings& tile)
{
    return tile.TileX >= domain.TileX && tile.TileY >= domain.TileY &&
           static_cast<uint64_t>(tile.TileX) + tile.Width <= static_cast<uint64_t>(domain.TileX) + domain.Width &&
           static_cast<uint64_t>(tile.TileY) + tile.Height <= static_cast<uint64_t>(domain.TileY) + domain.Height;
}

inline RayTracing::RenderResult CropTransportBatch(const RayTracing::RenderResult& batch,
                                                   const RayTracing::RenderSettings& domain,
                                                   const RayTracing::RenderSettings& tile)
{
    if (!ContainsTile(domain, tile))
    {
        throw std::runtime_error("Tile lies outside the transport batch");
    }
    RayTracing::RenderResult result;
    result.Statistics.Traversal = batch.Statistics.Traversal;
    result.Output = RayTracing::Image(tile.Width, tile.Height);
    result.Film = RayTracing::LinearFilm(tile.Width, tile.Height);
    CropRows(batch.Output.GetPixelsRGBA8(), result.Output.GetPixelsRGBA8(), domain, tile, 4);
    CropRows(batch.Film.Pixels, result.Film.Pixels, domain, tile);
    if (!batch.ReconstructedRadiance.empty())
    {
        CropRows(batch.ReconstructedRadiance, result.ReconstructedRadiance, domain, tile);
    }
    result.Status = RayTracing::RenderStatus::Completed;
    return result;
}

} // namespace Arvo::Distributed
