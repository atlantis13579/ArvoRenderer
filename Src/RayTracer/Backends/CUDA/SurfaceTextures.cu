// Native CUDA data-map reconstruction and coverage. The traversal constants
// retain scene texture pointers when a world ray is mapped into a BLAS.
__device__ float4 SurfaceTextureSample(const FrameConstants& scene, unsigned index, float2 uv, bool radiance)
{
    if (index >= scene.TextureCount || !isfinite(uv.x) || !isfinite(uv.y))
    {
        return make_float4(1, 1, 1, 1);
    }
    const PackedTexture texture = scene.SurfaceTextureDescriptors[index];
    if (!texture.Width || !texture.Height)
    {
        return make_float4(1, 1, 1, 1);
    }
    const float u = uv.x - floorf(uv.x), v = 1 - uv.y - floorf(1 - uv.y);
    const float x = u * texture.Width - 0.5f, y = v * texture.Height - 0.5f;
    const int x0 = int(floorf(x)), y0 = int(floorf(y));
    const float tx = x - floorf(x), ty = y - floorf(y);
    float4 result = make_float4(0, 0, 0, 0);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            const unsigned px = unsigned((x0 + column + int(texture.Width)) % int(texture.Width));
            const unsigned py = unsigned((y0 + row + int(texture.Height)) % int(texture.Height));
            float4 texel = ArvoCudaTexture::ReadData(scene.SurfaceTextureTexels, texture.OffsetTexels +
                (py * texture.Width + px) * ArvoCudaTexture::WordStride(texture.Format), texture.Format);
            if (radiance)
            {
                const float3 rgb = ArvoCudaTexture::ReadRadiance(scene.SurfaceTextureTexels, texture.OffsetTexels +
                    (py * texture.Width + px) * ArvoCudaTexture::WordStride(texture.Format), texture.Format);
                texel = make_float4(rgb.x, rgb.y, rgb.z, 1);
            }
            const float weight = (column ? tx : 1 - tx) * (row ? ty : 1 - ty);
            result.x += texel.x * weight;
            result.y += texel.y * weight;
            result.z += texel.z * weight;
            result.w += texel.w * weight;
        }
    }
    return result;
}

__device__ float4 SurfaceDataTexture(const FrameConstants& scene, unsigned index, float2 uv)
{
    return SurfaceTextureSample(scene, index, uv, false);
}
__device__ Vec3 SurfaceEmissionTexture(const FrameConstants& scene, unsigned index, float2 uv)
{
    const float4 value = SurfaceTextureSample(scene, index, uv, true);
    return {value.x, value.y, value.z};
}
__device__ Vec3 SurfaceEmissionValue(const FrameConstants& scene, const PackedMaterial& material,
                                    float2 uv, unsigned hasTexCoord)
{
    const Vec3 scale = hasTexCoord ? SurfaceEmissionTexture(scene, material.EmissionTextureIndex, uv) : Vec3{1, 1, 1};
    return {material.Emission.X * scale.X, material.Emission.Y * scale.Y, material.Emission.Z * scale.Z};
}

__device__ PackedMaterial ApplyEmissionTexture(const FrameConstants& scene, PackedMaterial material,
                                                float2 uv, unsigned hasTexCoord)
{
    const Vec3 value = SurfaceEmissionValue(scene, material, uv, hasTexCoord);
    material.Emission.X = value.X;
    material.Emission.Y = value.Y;
    material.Emission.Z = value.Z;
    return material;
}

__device__ float SurfaceOpacity(const FrameConstants& scene, unsigned index, float2 uv)
{
    if (index >= scene.MaterialCount)
    {
        return 1;
    }
    const PackedMaterial material = scene.SurfaceMaterials[index];
    const float alpha = fminf(1, fmaxf(0, material.Opacity *
        SurfaceDataTexture(scene, material.DiffuseTextureIndex, uv).w *
        SurfaceDataTexture(scene, material.OpacityTextureIndex, uv).x));
    return material.AlphaCutoff > 0 ? float(alpha >= material.AlphaCutoff) : alpha;
}

__device__ bool SurfaceCovered(const FrameConstants& scene, unsigned index, float2 uv,
                               const Ray& ray, float distance)
{
    const float alpha = SurfaceOpacity(scene, index, uv);
    if (alpha >= 1)
    {
        return true;
    }
    if (!(alpha > 0))
    {
        return false;
    }
    const float values[5] = {
        floorf((ray.Origin.X + ray.Direction.X * distance) * 65536.0f + 0.5f),
        floorf((ray.Origin.Y + ray.Direction.Y * distance) * 65536.0f + 0.5f),
        floorf((ray.Origin.Z + ray.Direction.Z * distance) * 65536.0f + 0.5f),
        floorf(uv.x * 1048576.0f + 0.5f),
        floorf(uv.y * 1048576.0f + 0.5f)};
    unsigned hash = 2166136261u;
    for (unsigned component = 0; component < 5; ++component)
    {
        const unsigned bits = values[component] == 0 ? 0u : __float_as_uint(values[component]);
        hash = (hash ^ bits) * 16777619u;
    }
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16;
    return float(hash & 0xffffffu) * (1.0f / 16777216) < alpha;
}

__device__ Vec3 SurfaceMappedNormal(const FrameConstants& scene, unsigned index, float2 uv,
                                    Vec3 normal, Vec3 tangent, Vec3 bitangent)
{
    if (index >= scene.MaterialCount)
    {
        return normal;
    }
    const PackedMaterial material = scene.SurfaceMaterials[index];
    if (material.NormalTextureIndex >= scene.TextureCount)
    {
        return normal;
    }
    const PackedTexture texture = scene.SurfaceTextureDescriptors[material.NormalTextureIndex];
    if (!texture.Width || !texture.Height)
    {
        return normal;
    }
    tangent = Subtract(tangent, Multiply(normal, Dot(normal, tangent)));
    if (Dot(tangent, tangent) <= 1.0e-20f)
    {
        return normal;
    }
    tangent = Normalize(tangent);
    const float orientation = Dot(Cross(normal, tangent), bitangent) < 0 ? -1.f : 1.f;
    bitangent = Multiply(Cross(normal, tangent), orientation);
    const float4 texel = SurfaceDataTexture(scene, material.NormalTextureIndex, uv);
    const Vec3 mapped = Add(Add(Multiply(tangent, (2 * texel.x - 1) * material.NormalScale),
                               Multiply(bitangent, (2 * texel.y - 1) * material.NormalScale)),
                           Multiply(normal, 2 * texel.z - 1));
    return Dot(mapped, mapped) > 1.0e-20f ? Normalize(mapped) : normal;
}
