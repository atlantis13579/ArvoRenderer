#pragma once

namespace Arvo::RayTracing::CudaOptix
{
struct Geometry
{
    unsigned long long Triangles, Spheres;
};

// The three camera kernels also take by-value medium and/or shutter data.
struct alignas(16) Launch
{
    const Geometry* Objects;
    unsigned long long Pointers[24];
    unsigned long long TopLevel;
    alignas(16) unsigned char Medium[64];
    alignas(16) unsigned char Exposure[80];
};
}
