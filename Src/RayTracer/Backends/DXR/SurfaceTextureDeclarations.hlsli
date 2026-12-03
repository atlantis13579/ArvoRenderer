#ifndef ARVO_DXR_SURFACE_TEXTURE_DECLARATIONS
#define ARVO_DXR_SURFACE_TEXTURE_DECLARATIONS
float SurfaceOpacity(uint materialIndex, float2 uv);
bool SurfaceCovered(uint materialIndex, float2 uv, float3 origin, float3 direction, float distance);
float3 SurfaceMappedNormal(uint materialIndex, float2 uv, float3 normal, float3 tangent, float3 bitangent);
#endif
