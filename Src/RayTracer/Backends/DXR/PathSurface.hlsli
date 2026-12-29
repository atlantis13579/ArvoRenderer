#define EvaluateSurface EvaluateSurfaceInline
#define SampleSurface SampleSurfaceInline
#include "SurfaceScattering.hlsl"
#undef EvaluateSurface
#undef SampleSurface

// BSDF evaluation/sampling remains DXR-owned. A callable boundary prevents
// each direct-light and continuation site from cloning the material program.
struct PathSurfaceRequest
{
    SurfaceBsdf Surface;
    float3 Direction;
    uint Operation;
    float2 Variates;
    float Lobe;
    SurfaceEvaluation Evaluation;
    SurfaceSample Sample;
};
static const uint PathSurfaceEvaluate = 0, PathSurfaceSample = 1;
static const uint PathSurfaceCallableIndex = 1;
[shader("callable")]
void PathSurface(inout PathSurfaceRequest request)
{
    if (request.Operation == PathSurfaceEvaluate)
        request.Evaluation = EvaluateSurfaceInline(request.Surface, request.Direction);
    else
        request.Sample = SampleSurfaceInline(request.Surface, request.Variates, request.Lobe);
}
SurfaceEvaluation EvaluateSurface(SurfaceBsdf surface, float3 direction)
{
    PathSurfaceRequest request = (PathSurfaceRequest)0;
    request.Surface = surface;
    request.Direction = direction;
    request.Operation = PathSurfaceEvaluate;
    CallShader(PathSurfaceCallableIndex, request);
    return request.Evaluation;
}
SurfaceSample SampleSurface(SurfaceBsdf surface, float2 variates, float lobe)
{
    PathSurfaceRequest request = (PathSurfaceRequest)0;
    request.Surface = surface;
    request.Variates = variates;
    request.Lobe = lobe;
    request.Operation = PathSurfaceSample;
    CallShader(PathSurfaceCallableIndex, request);
    return request.Sample;
}
