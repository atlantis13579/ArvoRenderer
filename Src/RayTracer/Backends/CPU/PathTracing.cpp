#include "RayTracer/Backends/CPU/CpuTransport.h"
#include "RayTracer/Backends/CPU/SurfaceScattering.h"
#include "RayTracer/Backends/CPU/HomogeneousMedium.h"
#include "RayTracer/Backends/CPU/VolumeLighting.h"
#include "RayTracer/Backends/CPU/SpectralTransport.h"
#include "RayTracer/Backends/CPU/SubsurfaceScattering.h"
#include "RayTracer/Backends/CPU/InteriorAbsorption.h"
#include "RayTracer/Backends/CPU/GeometricDirectLighting.h"
#include "RectLightIntersection.h"

#include <algorithm>
#include <cmath>

namespace Arvo::RayTracing::Cpu
{
namespace
{
MediumOptions InteriorMedium(const Material& material)
{
    MediumOptions medium;
    medium.Enabled = true;
    medium.Minimum = {-MaximumRayDistance, -MaximumRayDistance, -MaximumRayDistance};
    medium.Maximum = {MaximumRayDistance, MaximumRayDistance, MaximumRayDistance};
    medium.Anisotropy = material.SubsurfaceAnisotropy;
    const Float3 albedo = material.Albedo * material.SubsurfaceAlbedoScale;
    medium.Scattering = albedo / material.SubsurfaceMeanFreePath;
    medium.Absorption = (Float3(1, 1, 1) - albedo) / material.SubsurfaceMeanFreePath + material.InteriorAbsorption;
    return medium;
}
}
// Kajiya (1986), "The Rendering Equation": a camera random walk estimates
// indirect illumination. Continuation uses f*abs(cos(theta))/pdf and explicit
// event measures. The authored legacy diffuse/mirror mixture remains available.
// DirectLighting owns a separate light/BSDF MIS estimate. Its BSDF sample is
// independent of continuation, so registered emitter hits remain excluded
// after its estimated path classes. Legacy delta hits retain emission; physical
// delta direct lighting also owns a BSDF estimate and suppresses those duplicates.
Float3 PathTracing(const Scene& scene, const SceneAccelerator& accelerator, Ray ray,
    const RenderSettings& settings, AtomicStatistics& statistics,
    const CancellationProbe& cancellation, const SampleContext& samples)
{
    const SpectralPath spectral(samples, settings.Transport.ImportanceSampling);
    const MediumOptions exteriorMedium = spectral.Enabled() ? spectral.Medium() : settings.Medium;
    InteriorLayers layers;
    uint32_t parentLayer = 0;
    uint32_t interiorMaterial = samples.CameraInterior;
    Float3 radiance;
    Float3 throughput(1.0f, 1.0f, 1.0f);
    bool includeRegisteredEmission = true;
    bool previousWasDelta = true;
    float previousContinuationPdf = 0.0f;
    Float3 previousOrigin = ray.Origin;
    float etaScale = 1.0f;
    // The final BSDF sample may see the procedural sky. It cannot start another scattering event.
    const bool proceduralSky = !scene.Environment.Image.IsValid();
    for (uint32_t bounce = 0; bounce <= settings.MaxReflectionBounces + 1u; ++bounce)
    {
        if (cancellation && cancellation())
        {
            break;
        }
        SurfaceHit hit;
        uint64_t primitiveTests = 0;
        const bool found = accelerator.IntersectAtTime(ray, hit, primitiveTests, samples.SceneTime);
        float segmentEnd = found ? hit.Distance : ray.MaxDistance;
        bool rectangleFront = false;
        const RectAreaLight* rectangle = IntersectRectLights(scene, ray, segmentEnd, &rectangleFront);
        statistics.PrimitiveTests.fetch_add(primitiveTests, std::memory_order_relaxed);
        // A back face also identifies a ray starting inside an enclosing solid.
        if (interiorMaterial == ~0u && found && !hit.FrontFace && HasMaterialInterior(scene.Materials[hit.MaterialIndex]))
        {
            interiorMaterial = hit.MaterialIndex;
        }
        Material interior;
        MediumOptions medium = exteriorMedium;
        if (interiorMaterial != InvalidRayPrimitiveIndex)
        {
            if (spectral.IsDispersive(scene.Materials[interiorMaterial]))
            {
                spectral.TerminateSecondary(throughput);
                medium = spectral.Medium();
            }
            interior = spectral.EvaluateMaterial(scene.Materials[interiorMaterial], interiorMaterial);
            if (interior.SubsurfaceMeanFreePath > 0)
            {
                medium = InteriorMedium(interior);
            }
        }
        if (medium.Enabled)
        {
            constexpr uint32_t FreeFlightScramble = 0x7a4d2e91u, PhaseScramble = 0x3c6ef372u;
            const uint32_t domain = (bounce + 1) * BounceSeedMultiplier;
            Ray segment = ray;
            segment.MinDistance = 0; // Geometry self-intersection offsets do not remove medium length.
            MediumSegmentSample flight;
            const Arvo::RayTracing::Float2 flightVariates = Sample2D(samples, domain ^ FreeFlightScramble);
            if (interior.SubsurfaceMeanFreePath > 0)
            {
                const Arvo::RayTracing::Cpu::SubsurfaceFlight event = SampleSubsurfaceFlight(interior.SubsurfaceMeanFreePath,
                    interior.Albedo * interior.SubsurfaceAlbedoScale, ray.Direction,
                    segmentEnd, flightVariates.X);
                flight = {event.Weight, event.Distance, event.Scattered};
            }
            else
            {
                flight = SampleMedium(medium, segment, segmentEnd, flightVariates);
            }
            throughput = Multiply(throughput, flight.Weight);
            // The fog interval can end before the solid boundary.
            const float solidDistance = flight.Scattered ? flight.Distance :
                (found || rectangle != nullptr ? segmentEnd : 0.0f);
            throughput = Multiply(throughput, InteriorTransmittance(interior.InteriorAbsorption, solidDistance));
            if (throughput.X == 0 && throughput.Y == 0 && throughput.Z == 0)
            {
                break;
            }
            if (flight.Scattered)
            {
                if (bounce > settings.MaxReflectionBounces)
                {
                    break;
                }
                const Float3 position = ray.Origin + ray.Direction * flight.Distance;
                if (!(interior.SubsurfaceMeanFreePath > 0) ||
                    HasSubmergedEmitter(samples.Emitters, interiorMaterial))
                {
                    radiance = radiance + Multiply(throughput, VolumeDirectLighting(scene, accelerator, position,
                        ray.Direction, settings, statistics, cancellation, samples, bounce, &spectral, &medium,
                        interior.SubsurfaceMeanFreePath > 0 ? Float3{} : interior.InteriorAbsorption));
                }
                if (bounce == settings.MaxReflectionBounces && !proceduralSky)
                {
                    break;
                }
                Float3 direction;
                float phasePdf = 0.0f;
                if (interior.SubsurfaceMeanFreePath > 0)
                {
                    const Arvo::RayTracing::Cpu::SubsurfaceDirection phase = SampleSubsurfaceDirection(ray.Direction, medium.Anisotropy,
                        Sample2D(samples, domain ^ PhaseScramble), settings.Transport.ImportanceSampling);
                    direction = phase.Direction;
                    throughput = throughput * phase.Weight;
                    phasePdf = phase.Pdf;
                }
                else
                {
                    direction = SampleMediumDirection(ray.Direction, medium.Anisotropy,
                        Sample2D(samples, domain ^ PhaseScramble), settings.Transport.ImportanceSampling, phasePdf);
                    throughput = throughput * (MediumPhase(Dot(ray.Direction, direction), medium.Anisotropy) / phasePdf);
                }
                if (bounce < settings.MaxReflectionBounces && settings.Transport.RussianRoulette && bounce + 1 >= settings.Transport.RouletteStartDepth)
                {
                    const float survival = RouletteProbability(throughput * etaScale);
                    if (Sample2D(samples, domain ^ RouletteScramble).X >= survival)
                    {
                        break;
                    }
                    throughput = throughput / survival;
                }
                previousOrigin = position;
                previousContinuationPdf = phasePdf;
                previousWasDelta = false;
                ray = {position, direction, RayEpsilon, MaximumRayDistance};
                includeRegisteredEmission = false;
                statistics.ReflectionRays.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
        }
        else if (interiorMaterial != InvalidRayPrimitiveIndex && (found || rectangle != nullptr))
        {
            throughput = Multiply(throughput, InteriorTransmittance(interior.InteriorAbsorption,
                segmentEnd));
        }
        if (bounce > settings.MaxReflectionBounces && (found || rectangle != nullptr))
        {
            break;
        }
        if (rectangle)
        {
            if (rectangleFront && includeRegisteredEmission)
            {
                const Float3 color = spectral.RectColor(scene, *rectangle);
                const float scale = rectangle->Intensity / (rectangle->Size.X * rectangle->Size.Y);
                radiance = radiance + Multiply(throughput, color * scale);
            }
            break;
        }
        if (!found)
        {
            if (includeRegisteredEmission || proceduralSky)
            {
                radiance = radiance + Multiply(throughput, spectral.Environment(scene, ray));
            }
            break;
        }

        if (spectral.IsDispersive(scene.Materials[hit.MaterialIndex]))
        {
            spectral.TerminateSecondary(throughput);
        }
        const Material material = spectral.EvaluateSurfaceMaterial(scene, hit);
        const Float3 surface = spectral.Surface(scene, hit, material.DiffuseTextureIndex);
        const Float3 diffuse = Multiply(surface, material.Albedo);
        const Float3 position = ray.Origin + ray.Direction * hit.Distance;
        float unregisteredEmissionWeight = 1.0f;
        if (!material.SampledEmitter && !previousWasDelta && settings.Transport.NextEventEstimation &&
            (material.Emission.X > 0.0f || material.Emission.Y > 0.0f || material.Emission.Z > 0.0f))
        {
            const float lightPdf = EffectiveGeometricEmitterSolidAnglePdf(
                scene, samples.Emitters, hit.PrimitiveIndex, hit.GeometricNormal, previousOrigin, position);
            if (lightPdf > 0.0f)
            {
                unregisteredEmissionWeight = settings.Transport.Mis == MisHeuristic::None
                    ? 0.0f
                    : MultipleImportance(previousContinuationPdf, lightPdf, settings.Transport.Mis);
            }
        }
        if (material.Model != MaterialModel::Legacy)
        {
            const uint32_t exterior = material.Model == MaterialModel::Dielectric && !hit.FrontFace ?
                CameraParent(layers, parentLayer, samples.CameraParents) : interiorMaterial;
            const Float3 exteriorAbsorption = exterior == interiorMaterial ? interior.InteriorAbsorption :
                (exterior == ~0u ? Float3{} : spectral.EvaluateMaterial(scene.Materials[exterior], exterior).InteriorAbsorption);
            const SurfaceBsdf bsdf(scene, material, hit, -ray.Direction, surface);
            const Float3 emission = material.SampledEmitter
                ? (includeRegisteredEmission ? material.Emission : Float3())
                : (material.Emission * unregisteredEmissionWeight);
            radiance = radiance + Multiply(throughput, emission
                + PhysicalDirectLighting(scene, accelerator, position, bsdf, settings,
                    statistics, cancellation, samples, bounce, &spectral, interior.SubsurfaceMeanFreePath,
                    exteriorAbsorption));
            if (bounce == settings.MaxReflectionBounces && !proceduralSky)
            {
                break;
            }
            const uint32_t dimension = (bounce + 1u) * BounceSeedMultiplier;
            const SurfaceSample sample = bsdf.Sample(Sample2D(samples, dimension),
                Sample2D(samples, dimension ^ LobeSelectionScramble).X, settings.Transport.ImportanceSampling);
            if (sample.Event == ScatteringNone || sample.Pdf <= 0)
            {
                break;
            }
            throughput = Multiply(throughput, sample.Weight);
            if (throughput.X == 0 && throughput.Y == 0 && throughput.Z == 0)
            {
                break;
            }
            etaScale *= sample.RelativeIndex * sample.RelativeIndex;
            if (bounce < settings.MaxReflectionBounces && settings.Transport.RussianRoulette && bounce + 1u >= settings.Transport.RouletteStartDepth)
            {
                // PBRT v4, "A Better Path Tracer": remove the radiance eta^2
                // factor only for roulette decisions.
                // The actual throughput retains it, and opposite boundaries cancel.
                const float survival = RouletteProbability(throughput * etaScale);
                if (Sample2D(samples, dimension ^ RouletteScramble).X >= survival)
                {
                    break;
                }
                throughput = throughput / survival;
            }
            previousOrigin = position;
            previousContinuationPdf = sample.Pdf;
            previousWasDelta = (sample.Event & ScatteringDelta) != 0u;
            ray.Origin = bsdf.Offset(position, sample.Direction);
            ray.Direction = sample.Direction;
            ray.MinDistance = RayEpsilon;
            ray.MaxDistance = MaximumRayDistance;
            if ((sample.Event & ScatteringTransmission) != 0)
            {
                CrossCameraInterior(layers, interiorMaterial, parentLayer, bounce,
                                    hit.FrontFace, hit.MaterialIndex, samples.CameraParents);
            }
            // PhysicalDirectLighting includes discrete BSDF-to-emitter samples.
            includeRegisteredEmission = false;
            statistics.ReflectionRays.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const Float3 direct = DirectLighting(scene, accelerator, ray, hit, surface, settings,
            statistics, cancellation, samples, bounce, DirectLightingModel::Lambertian, false, &spectral);
        const float reflectivity = std::clamp(material.Reflectivity, 0.0f, 1.0f);
        const Float3 emission = material.SampledEmitter
            ? (includeRegisteredEmission ? material.Emission : Float3())
            : (material.Emission * unregisteredEmissionWeight);
        radiance = radiance + Multiply(throughput,
            emission + (direct - material.Emission) * (1.0f - reflectivity));
        if (bounce == settings.MaxReflectionBounces && !proceduralSky)
        {
            break;
        }

        const uint32_t dimension = (bounce + 1u) * BounceSeedMultiplier;
        const bool mirrorSelected = Sample2D(samples, dimension ^ LobeSelectionScramble).X < reflectivity;
        includeRegisteredEmission = mirrorSelected;
        const Float3 outwardGeometric = hit.FrontFace ? hit.GeometricNormal : -hit.GeometricNormal;
        Float3 outgoing;
        if (mirrorSelected)
        {
            outgoing = Normalize(Reflect(ray.Direction, hit.Normal));
            if (Dot(outgoing, outwardGeometric) <= 0.0f)
            {
                break;
            }
            previousWasDelta = true;
            previousContinuationPdf = reflectivity;
        }
        else
        {
            const Float2 variates = Sample2D(samples, dimension);
            outgoing = SampleDiffuseDirection(hit.Normal, variates.X, variates.Y, settings.Transport.ImportanceSampling);
            if (Dot(outgoing, outwardGeometric) <= 0.0f)
            {
                break;
            }
            throughput = Multiply(throughput, Float3(std::clamp(diffuse.X, 0.0f, 1.0f),
                std::clamp(diffuse.Y, 0.0f, 1.0f), std::clamp(diffuse.Z, 0.0f, 1.0f)));
            if (!settings.Transport.ImportanceSampling)
            {
                throughput = throughput * (2.0f * std::max(0.0f, Dot(hit.Normal, outgoing)));
            }
            previousWasDelta = false;
            previousContinuationPdf = (1.0f - reflectivity) *
                DiffusePdf(Dot(hit.Normal, outgoing), settings.Transport.ImportanceSampling);
        }
        if (bounce < settings.MaxReflectionBounces && settings.Transport.RussianRoulette && bounce + 1u >= settings.Transport.RouletteStartDepth)
        {
            const float survival = RouletteProbability(throughput * etaScale);
            if (Sample2D(samples, dimension ^ RouletteScramble).X >= survival)
            {
                break;
            }
            throughput = throughput / survival;
        }
        previousOrigin = position;
        ray.Origin = position + outwardGeometric * RayEpsilon;
        ray.Direction = outgoing;
        ray.MinDistance = RayEpsilon;
        ray.MaxDistance = MaximumRayDistance;
        statistics.ReflectionRays.fetch_add(1, std::memory_order_relaxed);
    }
    return spectral.Film(radiance);
}
}
