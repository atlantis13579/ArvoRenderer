// The camera integrators keep visibility in RayGen and share the same
// callable indices after software traversal. Isolate the sequence code
// from each direct-light and scattering site in the continuation graph.
#define Sample2D Sample2DInline
#include "Sequence.hlsl"
#undef Sample2D
struct PathSamplingRequest
{
    SampleContext Context;
    uint Dimension;
    float2 Value;
};
static const uint PathSamplingCallableIndex = 2;
[shader("callable")]
void PathSampling(inout PathSamplingRequest request)
{
    request.Value = Sample2DInline(request.Context, request.Dimension);
}
float2 Sample2D(SampleContext context, uint dimension)
{
    PathSamplingRequest request = (PathSamplingRequest)0;
    request.Context = context;
    request.Dimension = dimension;
    CallShader(PathSamplingCallableIndex, request);
    return request.Value;
}
