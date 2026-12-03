// Callable texture context for the independent CUDA emitted-ray sampler.
__device__ bool IsSurfaceEmitter(const ArvoCudaEndpoint::PackedEmitter& source)
{
    return source.Kind == ArvoCudaEndpoint::Triangle || source.Kind == ArvoCudaEndpoint::Sphere;
}
__device__ float2 EmitterTexCoord(const ArvoCudaEndpoint::PackedEmitter& source, float2 variates)
{
    float2 uv;
    if (source.Kind == ArvoCudaEndpoint::Triangle)
    {
        const float root = sqrtf(variates.x), a = 1 - root, b = root * (1 - variates.y), c = root * variates.y;
        uv = make_float2(source.TexCoord0.x * a + source.TexCoord1.x * b + source.TexCoord2.x * c,
                         source.TexCoord0.y * a + source.TexCoord1.y * b + source.TexCoord2.y * c);
    }
    else
    {
        uv = make_float2(0.5f + variates.y,
            1 - acosf(fminf(1, fmaxf(-1, 1 - 2 * variates.x))) / CUDART_PI_F);
    }
    return uv;
}
__device__ Vec3 EmitterHitValue(const FrameConstants& scene, const ArvoCudaEndpoint::PackedEmitter& source,
                               float2 uv, unsigned hasTexCoord)
{
    const Vec3 scale = hasTexCoord && source.MaterialIndex < scene.MaterialCount ?
        SurfaceEmissionTexture(scene, scene.SurfaceMaterials[source.MaterialIndex].EmissionTextureIndex, uv) : Vec3{1, 1, 1};
    return {source.Strength.x * scale.X, source.Strength.y * scale.Y, source.Strength.z * scale.Z};
}
struct EmitterTextureCoverage
{
    const FrameConstants& Scene;
    __device__ float operator()(const ArvoCudaEndpoint::PackedEmitter& source, float2 variates) const
    {
        return SurfaceOpacity(Scene, source.MaterialIndex, EmitterTexCoord(source, variates));
    }
    __device__ float3 Modulation(const ArvoCudaEndpoint::PackedEmitter& source, float2 variates) const
    {
        const Vec3 value = source.MaterialIndex < Scene.MaterialCount ?
            SurfaceEmissionTexture(Scene, Scene.SurfaceMaterials[source.MaterialIndex].EmissionTextureIndex,
                                   EmitterTexCoord(source, variates)) : Vec3{1, 1, 1};
        return make_float3(value.X, value.Y, value.Z);
    }
};
