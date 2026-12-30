#pragma once
#include "Lightmap/Exchange.h"
#include <cmath>
#ifdef __CUDACC__
#define ARVO_LM_HD __host__ __device__
#else
#define ARVO_LM_HD
#endif
namespace Arvo::Lightmap::Transport
{
using namespace ArvoLightmap;
struct V
{
    float X=0,Y=0,Z=0;
    ARVO_LM_HD V():X(0),Y(0),Z(0) {}
    ARVO_LM_HD V(float x,float y,float z):X(x),Y(y),Z(z) {}
};
ARVO_LM_HD inline V operator+(V a,V b) { return {a.X+b.X,a.Y+b.Y,a.Z+b.Z}; }
ARVO_LM_HD inline V operator-(V a,V b) { return {a.X-b.X,a.Y-b.Y,a.Z-b.Z}; }
ARVO_LM_HD inline V operator-(V a) { return {-a.X,-a.Y,-a.Z}; }
ARVO_LM_HD inline V operator*(V a,float b) { return {a.X*b,a.Y*b,a.Z*b}; }
ARVO_LM_HD inline V operator/(V a,float b) { return {a.X/b,a.Y/b,a.Z/b}; }
ARVO_LM_HD inline float Dot(V a,V b) { return a.X*b.X+a.Y*b.Y+a.Z*b.Z; }
ARVO_LM_HD inline V Cross(V a,V b) { return {a.Y*b.Z-a.Z*b.Y,a.Z*b.X-a.X*b.Z,a.X*b.Y-a.Y*b.X}; }
template<class T> ARVO_LM_HD inline T Min(T a,T b) { return a<b?a:b; }
template<class T> ARVO_LM_HD inline T Max(T a,T b) { return a>b?a:b; }
template<class T> ARVO_LM_HD inline T Clamp(T a,T lo,T hi) { return Min(Max(a,lo),hi); }
template<class T> struct Span
{
    const T* Data=nullptr; uint32_t Count=0;
    ARVO_LM_HD const T& operator[](size_t i) const { return Data[i]; }
    ARVO_LM_HD const T* begin() const { return Data; }
    ARVO_LM_HD const T* end() const { return Data+Count; }
};
struct Image { uint32_t Width=0,Height=0; const uint8_t* Pixels=nullptr; };
struct Node;
struct Scene
{
    Settings Options;
    Span<Image> Textures;
    Span<Material> Materials;
    Span<Triangle> Triangles;
    uint32_t EnvironmentSide=0;
    Span<Vec3> EnvironmentFaces;
    Span<Light> Lights;
    Span<Receiver> Receivers;
    Span<Node> Nodes;
    Span<uint32_t> Order;
};
constexpr float Pi=3.14159265358979323846f;
ARVO_LM_HD inline V Vector(Vec3 v) { return {v.X,v.Y,v.Z}; }
ARVO_LM_HD inline V RGB(Vec4 v) { return {v.X,v.Y,v.Z}; }
ARVO_LM_HD inline V Mul(V a,V b) { return {a.X*b.X,a.Y*b.Y,a.Z*b.Z}; }
ARVO_LM_HD inline V Unit(V v,V fallback={0,1,0}) { const float l=Dot(v,v); return l>1e-20f? v/sqrtf(l):fallback; }
ARVO_LM_HD inline float Max(V v) { return Max(Max(v.X,v.Y),v.Z); }
ARVO_LM_HD inline bool Finite(V v) {
#ifdef __CUDA_ARCH__
    return isfinite(v.X)&&isfinite(v.Y)&&isfinite(v.Z);
#else
    return std::isfinite(v.X)&&std::isfinite(v.Y)&&std::isfinite(v.Z);
#endif
}
struct Random
{
    uint64_t State;
    ARVO_LM_HD float Next()
    {
        State+=0x9e3779b97f4a7c15ull;
        uint64_t z=State; z=(z^(z>>30))*0xbf58476d1ce4e5b9ull; z=(z^(z>>27))*0x94d049bb133111ebull;
        return float((z^(z>>31))>>40)*(1.0f/16777216.0f);
    }
};
ARVO_LM_HD inline V Hemisphere(V n,Random& random)
{
    const float u=random.Next(),phi=2*Pi*random.Next(),r=sqrtf(u);
    const V t=Unit(Cross(fabsf(n.Y)<0.999f?V(0,1,0):V(1,0,0),n)),b=Cross(n,t);
    return Unit(t*(r*cosf(phi))+b*(r*sinf(phi))+n*sqrtf(1-u));
}
ARVO_LM_HD inline float Decode(float x) { return x<=0.04045f?x/12.92f:powf((x+0.055f)/1.055f,2.4f); }
ARVO_LM_HD inline Vec4 ReadTexel(const Image& image, int64_t x, int64_t y, bool srgb)
{
    x = (x % image.Width + image.Width) % image.Width;
    y = (y % image.Height + image.Height) % image.Height;
    const size_t at = (size_t(y) * image.Width + x) * 4;
    Vec4 color{image.Pixels[at] / 255.f, image.Pixels[at + 1] / 255.f,
               image.Pixels[at + 2] / 255.f, image.Pixels[at + 3] / 255.f};
    if (srgb)
    {
        color.X = Decode(color.X);
        color.Y = Decode(color.Y);
        color.Z = Decode(color.Z);
    }
    return color;
}
ARVO_LM_HD inline Vec4 MixTexels(Vec4 a, Vec4 b, float factor)
{
    return {a.X + (b.X - a.X) * factor, a.Y + (b.Y - a.Y) * factor,
            a.Z + (b.Z - a.Z) * factor, a.W + (b.W - a.W) * factor};
}
ARVO_LM_HD inline Vec4 Sample(const Scene& job,uint32_t id,Vec2 uv,bool srgb)
{
    if(id==Missing)
        return {1,1,1,1};
    const Image& image=job.Textures[id];
    const double x=(double(uv.X)-floor(double(uv.X)))*image.Width-0.5;
    const double y=(-double(uv.Y)-floor(-double(uv.Y)))*image.Height-0.5;
    const int64_t ix=int64_t(floor(x)),iy=int64_t(floor(y));
    return MixTexels(
        MixTexels(ReadTexel(image, ix, iy, srgb), ReadTexel(image, ix + 1, iy, srgb), float(x - ix)),
        MixTexels(ReadTexel(image, ix, iy + 1, srgb), ReadTexel(image, ix + 1, iy + 1, srgb), float(x - ix)),
        float(y - iy));
}
ARVO_LM_HD inline V ReadEnvironmentTexel(const Scene& job, uint32_t face, uint32_t side, int x, int y)
{
    return Vector(job.EnvironmentFaces[(size_t(face) * side + Clamp(y, 0, int(side) - 1)) * side +
                                      Clamp(x, 0, int(side) - 1)]);
}
ARVO_LM_HD inline V Environment(const Scene& job,V direction)
{
    if(!job.EnvironmentSide)
        return Vector(job.Options.Environment);
    const V d{direction.X,direction.Y,-direction.Z};
    const float ax=fabsf(d.X),ay=fabsf(d.Y),az=fabsf(d.Z);
    uint32_t face; float u,v,major;
    if (ax >= ay && ax >= az)
    {
        face = d.X >= 0 ? 0u : 1u;
        u = d.X >= 0 ? -d.Z : d.Z;
        v = -d.Y;
        major = ax;
    }
    else if (ay >= az)
    {
        face = d.Y >= 0 ? 2u : 3u;
        u = d.X;
        v = d.Y >= 0 ? d.Z : -d.Z;
        major = ay;
    }
    else
    {
        face = d.Z >= 0 ? 4u : 5u;
        u = d.Z >= 0 ? d.X : -d.X;
        v = -d.Y;
        major = az;
    }
    const uint32_t side=job.EnvironmentSide;
    const float x=(u/major+1)*0.5f*side-0.5f,y=(v/major+1)*0.5f*side-0.5f;
    const int ix=int(floor(x)),iy=int(floor(y));
    const float fx=x-ix,fy=y-iy;
    return (ReadEnvironmentTexel(job, face, side, ix, iy) * (1 - fx) +
            ReadEnvironmentTexel(job, face, side, ix + 1, iy) * fx) * (1 - fy) +
           (ReadEnvironmentTexel(job, face, side, ix, iy + 1) * (1 - fx) +
            ReadEnvironmentTexel(job, face, side, ix + 1, iy + 1) * fx) * fy;
}
struct Surface
{
    V Position;
    V Normal;
    V Geometric;
    V Albedo;
    V Emission;
    bool Accepted = true;
    bool FrontFace = true;
};

ARVO_LM_HD inline bool IsTriangleAccepted(const Scene& job, const Triangle& triangle, V weights)
{
    const Material& m = job.Materials[triangle.Material];
    const Vertex* corners = reinterpret_cast<const Vertex*>(&triangle.Corners);
    const Vertex& a = corners[0];
    const Vertex& b = corners[1];
    const Vertex& c = corners[2];
    if (m.AlphaCutoff <= 0.0f && m.Base.W >= 0.0f &&
        a.Color.W >= 0.0f && b.Color.W >= 0.0f && c.Color.W >= 0.0f)
    {
        return true;
    }
    const Vec2 uv{
        a.UV.X * weights.X + b.UV.X * weights.Y + c.UV.X * weights.Z,
        a.UV.Y * weights.X + b.UV.Y * weights.Y + c.UV.Y * weights.Z};
    const Vec4 texture = Sample(job, m.Diffuse, uv, true);
    const float alpha =
        (a.Color.W * weights.X + b.Color.W * weights.Y + c.Color.W * weights.Z) *
        m.Base.W * texture.W * Sample(job, m.Opacity, uv, false).X;
    return alpha >= m.AlphaCutoff;
}

ARVO_LM_HD inline V ClampShadingNormal(V normal, V geometric)
{
    const float cosine = Dot(normal, geometric);
    if (cosine >= 1.0e-3f)
    {
        return normal;
    }
    const V clamped = normal - geometric * Min(0.0f, cosine) + geometric * 1.0e-3f;
    return Unit(clamped, geometric);
}

ARVO_LM_HD inline Surface Evaluate(const Scene& job, const Triangle& triangle, V weights, bool back = false)
{
    const Vertex* corners = reinterpret_cast<const Vertex*>(&triangle.Corners);
    const Vertex& a = corners[0];
    const Vertex& b = corners[1];
    const Vertex& c = corners[2];
    const Material& m = job.Materials[triangle.Material];
    const Vec2 uv{
        a.UV.X * weights.X + b.UV.X * weights.Y + c.UV.X * weights.Z,
        a.UV.Y * weights.X + b.UV.Y * weights.Y + c.UV.Y * weights.Z};
    const Vec4 texture = Sample(job, m.Diffuse, uv, true);
    V color = RGB(a.Color) * weights.X + RGB(b.Color) * weights.Y + RGB(c.Color) * weights.Z;
    const float alpha =
        (a.Color.W * weights.X + b.Color.W * weights.Y + c.Color.W * weights.Z) *
        m.Base.W * texture.W * Sample(job, m.Opacity, uv, false).X;
    Surface s;
    s.Accepted = alpha >= m.AlphaCutoff;
    s.FrontFace = !back;
    const V e1 = Vector(b.Position) - Vector(a.Position);
    const V e2 = Vector(c.Position) - Vector(a.Position);
    s.Position = Vector(a.Position) * weights.X + Vector(b.Position) * weights.Y + Vector(c.Position) * weights.Z;
    s.Geometric = Unit(Cross(e1, e2)) * (back ? -1.0f : 1.0f);
    s.Normal = Unit(
        Vector(a.Normal) * weights.X + Vector(b.Normal) * weights.Y + Vector(c.Normal) * weights.Z,
        s.Geometric) * (back ? -1.0f : 1.0f);
    if (Dot(s.Normal, s.Geometric) < 0.0f)
    {
        s.Normal = -s.Normal;
    }
    s.Normal = ClampShadingNormal(s.Normal, s.Geometric);
    if (m.Normal != Missing)
    {
        const Vec2 d1{b.UV.X - a.UV.X, a.UV.Y - b.UV.Y};
        const Vec2 d2{c.UV.X - a.UV.X, a.UV.Y - c.UV.Y};
        const float determinant = d1.X * d2.Y - d1.Y * d2.X;
        if (fabsf(determinant) > 1.0e-8f)
        {
            V t = (e1 * d2.Y - e2 * d1.Y) / determinant;
            V bt = (e2 * d1.X - e1 * d2.X) / determinant;
            t = Unit(t - s.Normal * Dot(t, s.Normal));
            bt = Cross(s.Normal, t) * (Dot(Cross(s.Normal, t), bt) < 0.0f ? -1.0f : 1.0f);
            const Vec4 map = Sample(job, m.Normal, uv, false);
            const V mapped = Unit(
                t * (2.0f * map.X - 1.0f) + bt * (2.0f * map.Y - 1.0f) + s.Normal * (2.0f * map.Z - 1.0f),
                s.Normal);
            s.Normal = ClampShadingNormal(mapped, s.Geometric);
        }
    }
    const float metallic = Clamp(m.Metallic * Sample(job, m.MetallicMap, uv, false).Z, 0.0f, 1.0f);
    color = Mul(Mul(color, RGB(m.Base)), RGB(texture)) * (m.DiffuseScale * (1.0f - metallic));
    s.Albedo = {Clamp(color.X, 0.0f, 1.0f), Clamp(color.Y, 0.0f, 1.0f), Clamp(color.Z, 0.0f, 1.0f)};
    s.Emission = Vector(m.Emission);
    return s;
}
struct Bounds
{
    V Lo={1e30f,1e30f,1e30f},Hi={-1e30f,-1e30f,-1e30f};
    ARVO_LM_HD void Add(V p) { Lo={Min(Lo.X,p.X),Min(Lo.Y,p.Y),Min(Lo.Z,p.Z)}; Hi={Max(Hi.X,p.X),Max(Hi.Y,p.Y),Max(Hi.Z,p.Z)}; }
    ARVO_LM_HD bool Hit(V o,V d,float near,float far) const
    {
        const float origin[]={o.X,o.Y,o.Z},dir[]={d.X,d.Y,d.Z},lo[]={Lo.X,Lo.Y,Lo.Z},hi[]={Hi.X,Hi.Y,Hi.Z};
        for (int i = 0; i < 3; ++i)
        {
            if (dir[i] == 0)
            {
                if (origin[i] < lo[i] || origin[i] > hi[i])
                    return false;
            }
            else
            {
                float a = (lo[i] - origin[i]) / dir[i], b = (hi[i] - origin[i]) / dir[i];
                if (a > b)
                {
                    const float temp = a;
                    a = b;
                    b = temp;
                };
                near = Max(near, a);
                far = Min(far, b);
                if (far < near)
                    return false;
            }
        }
        return true;
    }
};
struct Node { Bounds Box; uint32_t Begin=0,Count=0,Left=0,Right=0; };
ARVO_LM_HD inline bool CheckTriangle(const Scene& scene,uint32_t id,V o,V d,float near,float far,
                                     bool shadow,float& distance,uint32_t& closest,Surface& surface)
{
    const Triangle& t=scene.Triangles[id];
    if(shadow && !t.CastShadow)
    {
        return false;
    }
    const Vertex* corners=reinterpret_cast<const Vertex*>(&t.Corners);
    const V a=Vector(corners[0].Position),e1=Vector(corners[1].Position)-a,e2=Vector(corners[2].Position)-a;
    const V p=Cross(d,e2);
    const float determinant=Dot(e1,p);
    if(fabsf(determinant)<1e-8f)
    {
        return false;
    }
    const float inverse=1/determinant;
    const V offset=o-a;
    const float u=Dot(offset,p)*inverse;
    if(u<0 || u>1)
    {
        return false;
    }
    const V q=Cross(offset,e1);
    const float v=Dot(d,q)*inverse;
    if(v<0 || u+v>1)
    {
        return false;
    }
    const float candidate=Dot(e2,q)*inverse;
    if(!(candidate>near && candidate<far) || candidate>distance || (candidate==distance && id>=closest))
    {
        return false;
    }
    const Surface material=Evaluate(scene,t,{1-u-v,u,v},determinant<0);
    if(!material.Accepted)
    {
        return false;
    }
    distance=candidate;
    closest=id;
    surface=material;
    return true;
}
#if defined(ARVO_OPTIX) && defined(__CUDACC__)
__device__ uint32_t ClosestTriangle(V o, V d, float near, float far, bool shadow);
#endif
// Rejected alpha hits never shorten the traversal interval.
ARVO_LM_HD inline bool Trace(const Scene& scene, V o, V d, float near, float far,
                             Surface& surface, bool shadow = false, float* outDistance = nullptr)
{
    if (!scene.Nodes.Count || near >= far)
    {
        return false;
    }
    uint32_t closest = Missing;
    float distance = far;
#if defined(ARVO_OPTIX) && defined(__CUDA_ARCH__)
    const uint32_t first = ClosestTriangle(o, d, near, far, shadow);
    if (first == Missing)
    {
        return false;
    }
    if (CheckTriangle(scene, first, o, d, near, far, shadow, distance, closest, surface))
    {
        if (outDistance != nullptr)
        {
            *outDistance = distance;
        }
        return true;
    }
    // Hardware any-hit filters cutouts and non-shadow-casters; software BVH remains a watertight edge fallback.
#endif
    uint32_t stack[64];
    uint32_t count = 1;
    stack[0] = 0;
    while (count)
    {
        const Node& node = scene.Nodes[stack[--count]];
        if (!node.Box.Hit(o, d, near, distance))
        {
            continue;
        }
        if (!node.Count)
        {
            stack[count++] = node.Left;
            stack[count++] = node.Right;
            continue;
        }
        for (uint32_t i = 0; i < node.Count; ++i)
        {
            const uint32_t id = scene.Order[node.Begin + i];
            if (CheckTriangle(scene, id, o, d, near, far, shadow, distance, closest, surface) && shadow)
            {
                if (outDistance != nullptr)
                {
                    *outDistance = distance;
                }
                return true;
            }
        }
    }
    if (closest != Missing && outDistance != nullptr)
    {
        *outDistance = distance;
    }
    return closest != Missing;
}
ARVO_LM_HD inline V Direct(const Scene& job,const Surface& s,Random& random)
{
    V result;
    for(const Light& light:job.Lights)
    {
        V direction,endpoint=Vector(light.Position); float weight=1,distance=1e30f;
        if(light.Type==DirectionalLight)
            direction=Unit(Vector(light.Direction));
        else
        {
            V emitterNormal;
            if(light.Type==RectangleLight)
            {
                emitterNormal=Unit(Vector(light.Direction));
                const V tangent=Unit(Cross(fabsf(emitterNormal.Y)<0.999f?V(0,1,0):V(1,0,0),emitterNormal));
                const float u=random.Next(),v=random.Next();
                endpoint=endpoint+tangent*((u-0.5f)*light.Size.X)+Cross(emitterNormal,tangent)*((v-0.5f)*light.Size.Y);
            }
            const V offset=endpoint-s.Position; const float squared=Dot(offset,offset);
            if(squared<=1e-20f)
                continue;
            distance=sqrtf(squared); direction=offset/distance; weight=1/squared;
            if (light.Range > 0)
            {
                const float r = squared / (light.Range * light.Range);
                const float window = Max(1 - r * r, 0.f);
                weight *= window * window;
            }
            if(light.Type==RectangleLight)
                weight*=light.Size.X*light.Size.Y*Max(0.f,Dot(emitterNormal,-direction));
            if(light.Type==SpotLight)
            {
                // Match Evans: squared cosine interpolation, with a hard edge
                // when the inner and outer cone half angles are identical.
                const float cosine=Dot(Unit(Vector(light.Direction)),-direction);
                const float width=light.Size.X-light.Size.Y;
                const float cone=width>0 ? Clamp((cosine-light.Size.Y)/width,0.f,1.f) :
                    (cosine>=light.Size.Y?1.f:0.f);
                weight*=cone*cone;
            }
        }
        const float cosine=Max(0.f,Dot(s.Normal,direction));
        if(cosine==0 || Dot(s.Geometric,direction)<=0 || weight==0)
            continue;
        if(light.CastShadow)
        {
            const V origin=s.Position+s.Geometric*job.Options.Bias;
            V shadowDirection=direction; float limit=distance;
            if (light.Type != DirectionalLight)
            {
                const V segment = endpoint - origin;
                limit = sqrtf(Dot(segment, segment));
                shadowDirection = segment / limit;
            }
            Surface blocker;
            if(Trace(job,origin,shadowDirection,job.Options.Bias*0.1f,limit-job.Options.Bias,blocker,true))
                continue;
        }
        result=result+Vector(light.Color)*(light.Intensity*weight*cosine/Pi);
    }
    return result;
}
ARVO_LM_HD inline V Integrate(const Scene& job, Surface receiver, Random& random)
{
    if (job.Options.Bounces == 0 && job.Options.IndirectOnly != 0)
    {
        return V();
    }
    V radiance = job.Options.IndirectOnly ? V() : Direct(job, receiver, random);
    V throughput(1.0f, 1.0f, 1.0f);
    Surface current = receiver;
    for (uint32_t bounce = 0; bounce <= job.Options.Bounces; ++bounce)
    {
        V direction = Hemisphere(current.Normal, random);
        const float geometricCosine = Dot(current.Geometric, direction);
        if (geometricCosine <= 0.0f)
        {
            // Fold grazing sub-horizon samples across the geometric plane so tilted
            // shading normals remain above both horizons without losing furnace energy.
            direction = direction - current.Geometric * (2.0f * geometricCosine);
        }
        if (Dot(current.Geometric, direction) <= 1.0e-4f)
        {
            direction = Unit(direction + current.Geometric * 1.0e-3f, current.Geometric);
        }
        Surface hit;
        if (!Trace(job, current.Position + current.Geometric * job.Options.Bias, direction, job.Options.Bias * 0.1f, 1.0e30f, hit))
        {
            if (bounce > 0 || !job.Options.IndirectOnly)
            {
                radiance = radiance + Mul(throughput, Environment(job, direction));
            }
            break;
        }
        if (bounce > 0 || !job.Options.IndirectOnly)
        {
            radiance = radiance + Mul(throughput, hit.Emission);
        }
        if (bounce == job.Options.Bounces)
        {
            break;
        }
        radiance = radiance + Mul(Mul(throughput, hit.Albedo), Direct(job, hit, random));
        throughput = Mul(throughput, hit.Albedo);
        if (Max(throughput) == 0.0f)
        {
            break;
        }
        if (bounce >= 2)
        {
            const float survive = Clamp(Max(throughput), 0.05f, 0.95f);
            if (random.Next() >= survive)
            {
                break;
            }
            throughput = throughput / survive;
        }
        current = hit;
    }
    return radiance;
}
// A triangle clipped against a texel has at most seven vertices.
struct Footprint
{
    V Weights[7]; double Cumulative[5]={};
    double Area=0;
    uint32_t ReceiverIndex=0,Pixel=0,Fans=0;
};
struct Estimate { V Front,Back; uint32_t Accepted=0; };
#if defined(ARVO_OPTIX)
struct BakeLaunch
{
    unsigned long long Geometry;
    const Scene* Job;
    const Footprint* Tasks;
    Estimate* Estimates;
    uint32_t First,End;
};
#endif
ARVO_LM_HD inline float ComputeReceiverTexelWorldSize(const Scene& scene, const Receiver& receiver)
{
    const Vertex* corners = reinterpret_cast<const Vertex*>(&receiver.Surface.Corners);
    const V a = Vector(corners[0].Position);
    const V e1 = Vector(corners[1].Position) - a;
    const V e2 = Vector(corners[2].Position) - a;
    const V crossWorld = Cross(e1, e2);
    const float worldArea2 = sqrtf(Dot(crossWorld, crossWorld));
    const float uvArea2 = fabsf(
        (receiver.UV[1].X - receiver.UV[0].X) * (receiver.UV[2].Y - receiver.UV[0].Y) -
        (receiver.UV[1].Y - receiver.UV[0].Y) * (receiver.UV[2].X - receiver.UV[0].X));
    const float resolution = float(scene.Options.Resolution);
    const float texelCoverage = uvArea2 * resolution * resolution;
    if (texelCoverage > 1.0e-12f)
    {
        return sqrtf(worldArea2 / texelCoverage);
    }
    return sqrtf(Max(worldArea2, 0.0f));
}

ARVO_LM_HD inline bool IsEnclosedInteriorSample(const Scene& scene, const Surface& surface, float closeLimit)
{
    if (!scene.Nodes.Count)
    {
        return false;
    }
    const V n = surface.Geometric;
    const V tangent = Unit(Cross(fabsf(n.Y) < 0.999f ? V(0.0f, 1.0f, 0.0f) : V(1.0f, 0.0f, 0.0f), n));
    const V bitangent = Cross(n, tangent);
    constexpr float Horizontal = 0.8660254f;
    constexpr float Vertical = 0.5f;
    const V directions[5] = {
        n,
        tangent * Horizontal + n * Vertical,
        tangent * (-Horizontal) + n * Vertical,
        bitangent * Horizontal + n * Vertical,
        bitangent * (-Horizontal) + n * Vertical};
    const V origin = surface.Position + n * scene.Options.Bias;
    const float nearDistance = scene.Options.Bias * 0.1f;
    uint32_t backFaceHits = 0;
    uint32_t closeBackFaceHits = 0;
    for (uint32_t index = 0; index < 5; ++index)
    {
        Surface probeHit;
        float hitDistance = 1.0e30f;
        if (Trace(scene, origin, directions[index], nearDistance, 1.0e30f, probeHit, false, &hitDistance) &&
            !probeHit.FrontFace)
        {
            ++backFaceHits;
            if (hitDistance <= closeLimit)
            {
                ++closeBackFaceHits;
            }
        }
    }
    return closeBackFaceHits > 0 && backFaceHits >= 3;
}

ARVO_LM_HD inline bool FootprintHasExteriorSample(
    const Scene& scene,
    const Footprint& task,
    const Triangle& triangle,
    float closeLimit)
{
    const uint32_t vertexCount = task.Fans + 2;
    for (uint32_t index = 0; index < vertexCount && index < 7; ++index)
    {
        const Surface corner = Evaluate(scene, triangle, task.Weights[index]);
        if (corner.Accepted && !IsEnclosedInteriorSample(scene, corner, closeLimit))
        {
            return true;
        }
    }
    for (uint32_t fan = 0; fan < task.Fans && fan + 2 < 7; ++fan)
    {
        const V centroid = (task.Weights[0] + task.Weights[fan + 1] + task.Weights[fan + 2]) * (1.0f / 3.0f);
        const Surface center = Evaluate(scene, triangle, centroid);
        if (center.Accepted && !IsEnclosedInteriorSample(scene, center, closeLimit))
        {
            return true;
        }
    }
    return false;
}

ARVO_LM_HD inline void SampleRange(const Scene& scene, const Footprint& task, uint32_t first, uint32_t end, Estimate& result)
{
    const Receiver& receiver = scene.Receivers[task.ReceiverIndex];
    const Triangle& triangle = receiver.Surface;
    const float texelSize = ComputeReceiverTexelWorldSize(scene, receiver);
    const float closeLimit = Max(texelSize * 4.0f, scene.Options.Bias * 64.0f);
    int exteriorKnown = -1;
    for (uint32_t sample = first; sample < end; ++sample)
    {
        // Independent sample streams allow bounded CUDA launches without changing results.
        Random random{
            uint64_t(scene.Options.Seed) ^
            ((uint64_t(task.ReceiverIndex) + 1) * 0x9e3779b97f4a7c15ull) ^
            task.Pixel ^
            ((uint64_t(sample) + 1) * 0xd1b54a32d192ed03ull)};
        const double pick = random.Next() * task.Area;
        uint32_t fan = 0;
        while (fan + 1 < task.Fans && pick >= task.Cumulative[fan])
        {
            ++fan;
        }
        const float root = sqrtf(random.Next());
        const float v = random.Next();
        const V w = task.Weights[0] * (1.0f - root) +
            task.Weights[fan + 1] * (root * (1.0f - v)) +
            task.Weights[fan + 2] * (root * v);
        const Surface surface = Evaluate(scene, triangle, w);
        if (!surface.Accepted)
        {
            continue;
        }
        if (IsEnclosedInteriorSample(scene, surface, closeLimit))
        {
            if (exteriorKnown < 0)
            {
                exteriorKnown = FootprintHasExteriorSample(scene, task, triangle, closeLimit) ? 1 : 0;
            }
            if (exteriorKnown > 0)
            {
                continue;
            }
        }
        ++result.Accepted;
        result.Front = result.Front + Integrate(scene, surface, random);
        if (scene.Options.BackFaces)
        {
            result.Back = result.Back + Integrate(scene, Evaluate(scene, triangle, w, true), random);
        }
    }
}
}
#undef ARVO_LM_HD
