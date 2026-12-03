#ifndef ARVO_DXR_MATERIAL_TYPES
#define ARVO_DXR_MATERIAL_TYPES
// DXR upload contract: 176 bytes, including RGB complex indices for conductors.
// Optical stores slope alpha, exterior index, interior index and padding.
static const uint MaterialLegacy = 0u, MaterialDiffuse = 1u;
static const uint MaterialConductor = 2u, MaterialDielectric = 3u;
struct MaterialData
{
    float4 AlbedoReflectivity;
    float4 AmbientShininess;
    float4 Specular;
    float4 Emission;
    uint DiffuseTextureIndex;
    uint SampledEmitter;
    uint Model;
    float ExteriorAbbeNumber;
    float4 Optical;
    float4 ConductorIndex;
    float4 ConductorExtinction;
    uint NormalTextureIndex, OpacityTextureIndex;
    float Opacity, AlphaCutoff, NormalScale;
    uint RoughnessTextureIndex;
    uint EmissionTextureIndex;
    float InteriorAbbeNumber;
    float4 InteriorAbsorption;
};
#include "TextureTexels.hlsl"
bool HasEnvironmentMap();
float3 EnvironmentMapRadiance(float3 direction);
float EnvironmentMapPdf(float3 direction);
float3 SampleEnvironmentMap(float2 variates, out float pdf);
float3 EnvironmentRadiance(float3 bottom, float3 top, float3 direction);
#endif
