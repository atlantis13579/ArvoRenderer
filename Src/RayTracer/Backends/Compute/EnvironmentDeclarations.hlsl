#ifndef ARVO_ENVIRONMENT_DECLARATIONS
#define ARVO_ENVIRONMENT_DECLARATIONS
bool HasEnvironmentMap();
float3 EnvironmentMapRadiance(float3 direction);
float EnvironmentMapPdf(float3 direction);
float3 SampleEnvironmentMap(float2 variates, out float pdf);
float3 EnvironmentRadiance(float3 bottom, float3 top, float3 direction);
#endif
