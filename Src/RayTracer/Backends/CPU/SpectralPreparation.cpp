#include "RayTracer/Backends/CPU/SpectralScene.h"
#include "RayTracer/TracingCore.h"
#include <stdexcept>

namespace Arvo::RayTracing::Cpu
{
RenderStatus PrepareSpectralScene(const Scene& source, const SpectralSceneData::Cancellation& cancel,
                                  PreparedSpectralScene& output, std::string& error,
                                  Detail::PersistentExecutor* executor)
{
    // A preparation transaction fits each palette entry once, then publishes
    // the immutable scene. Failed or cancelled fits never replace a usable cache.
    PreparedSpectralScene candidate;
    const Arvo::RayTracing::RenderStatus status = BuildSpectralSceneInputs(source, cancel, candidate.Inputs, error);
    if (status != RenderStatus::Completed)
        return status;
    std::atomic<bool> cancelledOnce{false};
    struct CancellationCheck
    {
        std::atomic<bool>& Cancelled;
        const SpectralSceneData::Cancellation& Cancel;

        bool operator()() const
        {
            if (Cancelled.load(std::memory_order_relaxed))
                return true;
            if (Cancel && Cancel())
            {
                Cancelled.store(true, std::memory_order_relaxed);
                return true;
            }
            return false;
        }
    };
    const CancellationCheck stopped{cancelledOnce, cancel};
    try
    {
        RgbFitTable response;
        for (unsigned i = 0; i < response.size(); ++i)
            response[i] = MakeRgbFitResponse(i);
        candidate.Spectra.resize(candidate.Inputs.Requests.size());
        // Independent fits write disjoint elements. The persistent backend pool
        // joins every fit before either publishing the cache or propagating failure.
        struct SpectrumFitter
        {
            PreparedSpectralScene& Candidate;
            const RgbFitTable& Response;

            void operator()(uint32_t index) const
            {
                const RgbSpectrum fit = FitSceneSpectrum(Candidate.Inputs.Requests[index], Response);
                if (fit.Status != SpectrumFitConverged)
                    throw std::runtime_error("CPU spectral palette fit failed at entry " + std::to_string(index));
                Candidate.Spectra[index] = fit;
            }
        };
        const SpectrumFitter fitEntry{candidate, response};
        const uint32_t count = uint32_t(candidate.Spectra.size());
        if (executor)
            executor->Execute(count, executor->GetWorkerCount(), fitEntry, stopped);
        else
            for (uint32_t index = 0; index < count && !stopped(); ++index)
                fitEntry(index);
        if (stopped())
        {
            error = "CPU spectral coefficient preparation cancelled.";
            return RenderStatus::Cancelled;
        }
        uint32_t first = 0;
        struct IndexGeometryCallable
        {
            PreparedSpectralScene& candidate;
            uint32_t& first;

            void operator()(const SceneGeometry& geometry) const
            {
                if (geometry.Triangles.empty())
                {
                    return;
                }
                const Triangle* begin = geometry.Triangles.data();
                const Triangle* end = begin + geometry.Triangles.size();
                candidate.TriangleSpans.push_back({begin, end, first});
                first += static_cast<uint32_t>(geometry.Triangles.size());
            }
        };
        const IndexGeometryCallable indexGeometry{candidate, first};
        candidate.TriangleSpans.reserve(1 + source.Geometries.size());
        indexGeometry(source);
        for (const std::shared_ptr<const Arvo::RayTracing::SceneGeometry>& geometry : source.Geometries)
        {
            if (geometry)
            {
                indexGeometry(*geometry);
            }
        }
        if (stopped())
        {
            error = "CPU spectral cache publication cancelled.";
            return RenderStatus::Cancelled;
        }
        output = std::move(candidate);
        error.clear();
        return RenderStatus::Completed;
    }
    catch (const std::exception& failure)
    {
        error = failure.what();
        return RenderStatus::Failed;
    }
}
} // namespace Arvo::RayTracing::Cpu
