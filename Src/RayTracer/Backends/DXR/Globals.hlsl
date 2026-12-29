// Native DXR dispatch constants; host layout is GpuConstants.
cbuffer Globals : register(b0)
{
    float3 CameraPosition;
    uint Width;
    float3 CameraForward;
    uint Height;
    float3 CameraRight;
    uint SamplesPerPixel;
    float3 CameraUp;
    uint MaxReflectionBounces;
    float HalfWidth;
    float HalfHeight;
    uint MaterialCount;
    uint LightCount;
    float3 BackgroundTop;
    float AmbientIntensity;
    float3 BackgroundBottom;
    float ShadowStrength;
    uint GammaCorrection;
    uint PrimitiveCount;
    uint TextureCount;
    uint TextureTexelCount;
    uint FullWidth;
    uint FullHeight;
    uint TileX;
    uint TileY;
    uint Integrator;
    uint TransportFlags;
    uint RouletteStartDepth;
    uint SamplingSequence;
    uint AdaptiveEnabled;
    uint AdaptivePilotSamples;
    uint AdaptiveMinimumSamples;
    uint AdaptivePhase;
    float AdaptiveRelativeError;
    float AdaptiveAbsoluteError;
    uint InstanceNodeCount;
    uint InstanceCount;
    uint TriangleCount;
    uint SphereCount;
    uint Acceleration;
    uint BvhPolicy;
    float3 SoftwareBoundsMinimum;
    uint SoftwareNodeCount;
    float3 SoftwareBoundsMaximum;
    uint SoftwarePrimitiveIndexCount;
    float LensRadius;
    float FocusDistance;
    uint SamplingSeed;
#ifdef ARVO_INTERACTIVE_PREVIEW
    uint LensPadding1;
#else
    uint CameraInterior;
#endif
    uint4 CameraParents[8];
    uint BoundedTransforms;
};
