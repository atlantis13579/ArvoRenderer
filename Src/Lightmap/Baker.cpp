#include "Lightmap/Baker.h"
#include "Lightmap/Compute.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <future>
#include <mutex>
#include <numeric>
#include <thread>

namespace Arvo::Lightmap
{
namespace
{
using namespace ArvoLightmap;
using namespace Transport;
void Require(bool valid, const char *error)
{
    if (!valid)
        throw std::runtime_error(error);
}
template<class T> Span<T> View(const std::vector<T>& values) { return {values.data(),uint32_t(values.size())}; }
float TriangleCenterKey(const Job& job, uint32_t index, int axis)
{
    const Triangle& triangle = job.Triangles[index];
    const V center = Vector(triangle.Corners[0].Position) + Vector(triangle.Corners[1].Position) +
                     Vector(triangle.Corners[2].Position);
    return axis == 0 ? center.X : axis == 1 ? center.Y : center.Z;
}

class Accelerator
{
    const Job& Source;
    uint32_t Build(uint32_t begin,uint32_t end)
    {
        Node node; Bounds centers;
        for (uint32_t i = begin; i < end; ++i)
        {
            const ArvoLightmap::Triangle &t = Source.Triangles[Order[i]];
            node.Box.Add(Vector(t.Corners[0].Position));
            node.Box.Add(Vector(t.Corners[1].Position));
            node.Box.Add(Vector(t.Corners[2].Position));
            centers.Add((Vector(t.Corners[0].Position) + Vector(t.Corners[1].Position) + Vector(t.Corners[2].Position)) / 3);
        }
        const uint32_t id=uint32_t(Nodes.size()); Nodes.push_back(node);
        if (end - begin <= 4)
        {
            Nodes[id].Begin = begin;
            Nodes[id].Count = end - begin;
            return id;
        }
        const V span=centers.Hi-centers.Lo; const int axis=span.X>span.Y?(span.X>span.Z?0:2):(span.Y>span.Z?1:2);
        const uint32_t mid=begin+(end-begin)/2;
        std::nth_element(Order.begin() + begin, Order.begin() + mid, Order.begin() + end,
            [&](uint32_t a, uint32_t b) {
                return TriangleCenterKey(Source, a, axis) < TriangleCenterKey(Source, b, axis);
            });
        const uint32_t left=Build(begin,mid),right=Build(mid,end); Nodes[id].Left=left; Nodes[id].Right=right; return id;
    }
public:
    std::vector<uint32_t> Order;
    std::vector<Node> Nodes;
    explicit Accelerator(const Job& job):Source(job)
    {
        Order.resize(job.Triangles.size()); std::iota(Order.begin(),Order.end(),0u);
        if(!Order.empty())
            Build(0,uint32_t(Order.size()));
    }
};
struct Point { double X,Y; V Weights; };
double ClipPlaneDistance(const Point& point, int plane)
{
    const double value = plane < 2 ? point.X : point.Y;
    return plane % 2 ? 1 - value : value;
}
std::vector<Point> Clip(const Receiver& r,uint32_t side,int x,int y)
{
    std::vector<Point> points;
    for (int i = 0; i < 3; ++i)
        points.push_back({double(r.UV[i].X) * side - x, double(r.UV[i].Y) * side - y, V(i == 0 ? 1.f : 0.f, i == 1 ? 1.f : 0.f, i == 2 ? 1.f : 0.f)});
    for(int plane=0;plane<4 && !points.empty();++plane)
    {
        std::vector<Point> next; Arvo::Lightmap::Point a=points.back(); double da=ClipPlaneDistance(a,plane);
        for (const Arvo::Lightmap::Point &b : points)
        {
            const double db = ClipPlaneDistance(b, plane);
            if ((da >= 0) != (db >= 0))
            {
                const double f = da / (da - db);
                next.push_back({a.X + (b.X - a.X) * f, a.Y + (b.Y - a.Y) * f, a.Weights + (b.Weights - a.Weights) * float(f)});
            }
            if (db >= 0)
                next.push_back(b);
            a = b;
            da = db;
        }
        points=std::move(next);
    }
    return points;
}
void ValidateTriangle(const Job& job, const Triangle& triangle)
{
    Require(triangle.Material < job.Materials.size(), "Invalid material index");
    for (const Vertex& vertex : triangle.Corners)
        Require(Finite(Vector(vertex.Position)) &&
                Max({std::abs(vertex.Position.X), std::abs(vertex.Position.Y), std::abs(vertex.Position.Z)}) < 1e12f &&
                Finite(Vector(vertex.Normal)) && Finite(RGB(vertex.Color)) && std::isfinite(vertex.Color.W) &&
                std::isfinite(vertex.UV.X) && std::isfinite(vertex.UV.Y), "Invalid vertex");
}
void Validate(const Job& job)
{
    const ArvoLightmap::Settings& s=job.Options;
    Require(s.Resolution>=4 && s.Resolution<=4096 && s.Samples>=1 && s.Samples<=65536 && s.Bounces<=32 && s.BackFaces<=1 && s.IndirectOnly<=1 && s.Threads<=256 && std::isfinite(s.Bias) && s.Bias>0,"Invalid bake settings");
    Require(Finite(Vector(s.Environment)) && std::min({s.Environment.X,s.Environment.Y,s.Environment.Z})>=0,"Invalid environment");
    Require(job.EnvironmentSide<=4096 && job.EnvironmentFaces.size()==uint64_t(job.EnvironmentSide)*job.EnvironmentSide*6,"Invalid environment cube");
    for (const ArvoLightmap::Vec3 &value : job.EnvironmentFaces)
        Require(Finite(Vector(value)) && std::min({value.X, value.Y, value.Z}) >= 0, "Invalid environment texel");
    for(const ArvoLightmap::Texture& t:job.Textures)
        Require(t.Width && t.Height && t.Width<=32768 && t.Height<=32768 && t.Pixels.size()==uint64_t(t.Width)*t.Height*4,"Invalid texture");
    for(const ArvoLightmap::Material& m:job.Materials)
    {
        Require(Finite(RGB(m.Base)) && std::isfinite(m.Base.W) && Finite(Vector(m.Emission)) && std::isfinite(m.AlphaCutoff) && std::isfinite(m.DiffuseScale) && std::isfinite(m.Metallic) && m.DiffuseScale>=0 && m.DiffuseScale<=1,"Invalid material");
        for(unsigned int id:{m.Diffuse,m.Opacity,m.Normal,m.MetallicMap})
            Require(id==Missing || id<job.Textures.size(),"Invalid texture index");
    }
    for(const ArvoLightmap::Triangle& t:job.Triangles)
        ValidateTriangle(job, t);
    for(const ArvoLightmap::Light& l:job.Lights)
    {
        Require(l.Type<=SpotLight && Finite(Vector(l.Position)) && Finite(Vector(l.Direction)) &&
            (l.Type==PointLight || Dot(Vector(l.Direction),Vector(l.Direction))>0) && Finite(Vector(l.Color)) &&
            std::isfinite(l.Intensity) && l.Intensity>=0 && std::isfinite(l.Range) && l.Range>=0 &&
            std::isfinite(l.Size.X) && std::isfinite(l.Size.Y) &&
            (l.Type!=RectangleLight || (l.Size.X>0 && l.Size.Y>0)),"Invalid light");
        if(l.Type==SpotLight)
        {
            const float directionSquared=Dot(Vector(l.Direction),Vector(l.Direction));
            Require(std::isfinite(directionSquared) && directionSquared>1e-20f,"Invalid spot light direction");
            Require(l.Size.Y>=0 && l.Size.Y<=l.Size.X && l.Size.X<=1,"Invalid spot light cone");
        }
    }
    std::vector<uint8_t> occupied(size_t(s.Resolution)*s.Resolution);
    for(const ArvoLightmap::Chart& c:job.Charts)
    {
        Require(c.Width && c.Height && c.X<=s.Resolution && c.Y<=s.Resolution && c.Width<=s.Resolution-c.X && c.Height<=s.Resolution-c.Y,"Invalid chart bounds");
        for (uint32_t y = c.Y; y < c.Y + c.Height; ++y)
            for (uint32_t x = c.X; x < c.X + c.Width; ++x)
            {
                unsigned char &owner = occupied[size_t(y) * s.Resolution + x];
                Require(!owner, "Overlapping chart rectangles");
                owner = 1;
            }
    }
    for(const ArvoLightmap::Receiver& r:job.Receivers)
    {
        ValidateTriangle(job, r.Surface); Require(r.Chart<job.Charts.size(),"Invalid receiver chart"); const ArvoLightmap::Chart& c=job.Charts[r.Chart];
        for(const ArvoLightmap::Vec2& uv:r.UV)
            Require(std::isfinite(uv.X) && std::isfinite(uv.Y) && double(uv.X)*s.Resolution>=c.X && double(uv.Y)*s.Resolution>=c.Y && double(uv.X)*s.Resolution<=c.X+c.Width && double(uv.Y)*s.Resolution<=c.Y+c.Height,"Receiver outside chart");
        Require(std::abs((double(r.UV[1].X)-r.UV[0].X)*(double(r.UV[2].Y)-r.UV[0].Y)-(double(r.UV[1].Y)-r.UV[0].Y)*(double(r.UV[2].X)-r.UV[0].X))>0,"Degenerate UV triangle");
    }
}
double EdgeSide(const Vec2& a, const Vec2& b, const Vec2& p)
{
    return (double(b.X) - a.X) * (double(p.Y) - a.Y) - (double(b.Y) - a.Y) * (double(p.X) - a.X);
}

bool HasSeparatingEdge(const Receiver& a, const Receiver& b)
{
    for (unsigned i = 0; i < 3; ++i)
    {
        const Vec2& start = a.UV[i];
        const Vec2& end = a.UV[(i + 1) % 3];
        const double interiorSide = EdgeSide(start, end, a.UV[(i + 2) % 3]);
        const bool positive = interiorSide > 0.0;
        const double dx = double(end.X) - double(start.X);
        const double dy = double(end.Y) - double(start.Y);
        const double edgeLength = std::sqrt(dx * dx + dy * dy);
        const double coordScale = std::max({
            1.0,
            std::abs(double(start.X)),
            std::abs(double(start.Y)),
            std::abs(double(end.X)),
            std::abs(double(end.Y))});
        // Allow float32-quantized collinear T-junction vertices along shared UV edges
        // while keeping the tolerance well below the receiver triangle's own UV height.
        const double tolerance = std::min(
            1.0e-6 * edgeLength * coordScale,
            0.1 * std::abs(interiorSide));
        bool separated = true;
        for (const Vec2& point : b.UV)
        {
            const double side = EdgeSide(start, end, point);
            const double signedSide = positive ? side : -side;
            if (signedSide > tolerance)
            {
                separated = false;
                break;
            }
        }
        if (separated)
        {
            return true;
        }
    }
    return false;
}

// Per-texel area sums cannot distinguish disjoint fragments from two small
// overlapping ones. Sweep the original UVs before clipping or splitting batches.
void ValidateChart(const Job& job, const std::vector<uint32_t>& indices)
{
    struct Bounds
    {
        float Left, Right, Bottom, Top;
        uint32_t Index;
    };
    std::vector<Bounds> sorted;
    sorted.reserve(indices.size());
    for (uint32_t index : indices)
    {
        const Vec2* uv = &job.Receivers[index].UV[0];
        sorted.push_back({std::min({uv[0].X, uv[1].X, uv[2].X}), std::max({uv[0].X, uv[1].X, uv[2].X}),
                          std::min({uv[0].Y, uv[1].Y, uv[2].Y}), std::max({uv[0].Y, uv[1].Y, uv[2].Y}), index});
    }
    std::sort(sorted.begin(), sorted.end(), [](const Bounds& a, const Bounds& b) {
        return a.Left < b.Left;
    });
    for (size_t i = 0; i < sorted.size(); ++i)
    {
        const Bounds& a = sorted[i];
        for (size_t j = i + 1; j < sorted.size() && sorted[j].Left < a.Right; ++j)
        {
            const Bounds& b = sorted[j];
            if (a.Top <= b.Bottom || b.Top <= a.Bottom)
            {
                continue;
            }
            const Receiver& first = job.Receivers[a.Index];
            const Receiver& second = job.Receivers[b.Index];
            Require(HasSeparatingEdge(first, second) || HasSeparatingEdge(second, first),
                    "Overlapping lightmap UV interiors");
        }
    }
}

struct TransportWorker
{
    const Scene& SceneData;
    const std::vector<Footprint>& Tasks;
    std::vector<Estimate>& Estimates;
    std::atomic<size_t>& Next;
    uint32_t Samples;

    void operator()() const
    {
        for (;;)
        {
            const size_t index = Next.fetch_add(1);
            if (index >= Tasks.size())
                break;
            SampleRange(SceneData, Tasks[index], 0, Samples, Estimates[index]);
        }
    }
};

void AddWeighted(Vec4& destination, V value, float weight)
{
    destination.X += value.X * weight;
    destination.Y += value.Y * weight;
    destination.Z += value.Z * weight;
}

struct BatchFlusher
{
    const Scene& SceneData;
    const Settings& SettingsData;
    std::unique_ptr<CudaCompute>& Cuda;
    std::vector<Footprint>& Tasks;
    Result& Output;
    std::vector<double>& AcceptedCoverage;

    void operator()() const
    {
        if (Tasks.empty())
            return;
        std::vector<Estimate> estimates(Tasks.size());
        if (Cuda)
            Cuda->Run(Tasks, estimates);
        else
        {
            std::atomic<size_t> next{0};
            const TransportWorker worker{SceneData, Tasks, estimates, next, SettingsData.Samples};
            const unsigned int count = std::max(1u, std::min(uint32_t(Tasks.size()),
                SettingsData.Threads ? SettingsData.Threads : std::max(1u, std::thread::hardware_concurrency())));
            std::vector<std::future<void>> workers;
            for (uint32_t i = 1; i < count; ++i)
                workers.push_back(std::async(std::launch::async, worker));
            worker();
            for (std::future<void>& thread : workers)
                thread.get();
        }
        for (size_t i = 0; i < Tasks.size(); ++i)
        {
            const Footprint& task = Tasks[i];
            const Estimate& value = estimates[i];
            const uint32_t at = task.Pixel;
            Require(Finite(value.Front) && Finite(value.Back), "Non-finite lightmap radiance");
            AcceptedCoverage[at] += task.Area * value.Accepted / SettingsData.Samples;
            const float weight = float(task.Area / SettingsData.Samples);
            AddWeighted(Output.Front[at], value.Front, weight);
            if (SettingsData.BackFaces)
                AddWeighted(Output.Back[at], value.Back, weight);
            if (value.Accepted)
                Output.Kinds[at] = 1;
        }
        Tasks.clear();
    }
};

void NormalizeTexel(Vec4& value, double acceptedCoverage)
{
    const float weight = float(1 / acceptedCoverage);
    value.X *= weight;
    value.Y *= weight;
    value.Z *= weight;
    value.W = 1;
}

struct DilationContext
{
    const Chart& ChartData;
    uint32_t Side;
    bool BackFaces;
    std::vector<uint8_t>& Populated;
    std::vector<uint8_t>& Queued;
    std::vector<uint32_t>& NextRing;
    Result& Output;

    void EnqueueCandidate(uint32_t next) const
    {
        if (Populated[next] != 0 || Queued[next] != 0)
        {
            return;
        }
        Queued[next] = 1;
        NextRing.push_back(next);
    }

    void Fill(uint32_t localIndex) const
    {
        const uint32_t x = localIndex % ChartData.Width;
        const uint32_t y = localIndex / ChartData.Width;
        Vec4 frontSum{0.0f, 0.0f, 0.0f, 0.0f};
        Vec4 backSum{0.0f, 0.0f, 0.0f, 0.0f};
        float weightSum = 0.0f;
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                if (dx == 0 && dy == 0)
                {
                    continue;
                }
                const int nx = int(x) + dx;
                const int ny = int(y) + dy;
                if (nx < 0 || nx >= int(ChartData.Width) || ny < 0 || ny >= int(ChartData.Height))
                {
                    continue;
                }
                const uint32_t neighborLocal = uint32_t(ny) * ChartData.Width + uint32_t(nx);
                if (Populated[neighborLocal] == 0)
                {
                    continue;
                }
                const float weight = (dx == 0 || dy == 0) ? 1.0f : 0.70710678f;
                const uint32_t neighborAt =
                    (ChartData.Y + uint32_t(ny)) * Side + ChartData.X + uint32_t(nx);
                frontSum.X += Output.Front[neighborAt].X * weight;
                frontSum.Y += Output.Front[neighborAt].Y * weight;
                frontSum.Z += Output.Front[neighborAt].Z * weight;
                if (BackFaces)
                {
                    backSum.X += Output.Back[neighborAt].X * weight;
                    backSum.Y += Output.Back[neighborAt].Y * weight;
                    backSum.Z += Output.Back[neighborAt].Z * weight;
                }
                weightSum += weight;
            }
        }
        if (weightSum <= 0.0f)
        {
            return;
        }
        const float invWeight = 1.0f / weightSum;
        const uint32_t at = (ChartData.Y + y) * Side + ChartData.X + x;
        Output.Front[at] = {
            frontSum.X * invWeight,
            frontSum.Y * invWeight,
            frontSum.Z * invWeight,
            1.0f};
        if (BackFaces)
        {
            Output.Back[at] = {
                backSum.X * invWeight,
                backSum.Y * invWeight,
                backSum.Z * invWeight,
                1.0f};
        }
        Output.Kinds[at] = 2;
    }
};
}
ArvoLightmap::Result Bake(const ArvoLightmap::Job& job,const std::function<void(uint32_t,uint32_t)>& progress,Backend backend)
{
    Validate(job); Accelerator bvh(job);
    std::vector<Image> textures;
    for (const ArvoLightmap::Texture &image : job.Textures)
        textures.push_back({image.Width, image.Height, image.Pixels.data()});
    const Scene scene{job.Options,View(textures),View(job.Materials),View(job.Triangles),job.EnvironmentSide,
        View(job.EnvironmentFaces),View(job.Lights),View(job.Receivers),View(bvh.Nodes),View(bvh.Order)};
    std::unique_ptr<CudaCompute> cuda;
    if(backend==Backend::CUDA)
        cuda=CreateCudaCompute(scene);
    const ArvoLightmap::Settings& settings=job.Options; const uint32_t side=settings.Resolution;
    Result output; output.Resolution=side; output.Front.resize(size_t(side)*side); output.Kinds.resize(output.Front.size());
    if(settings.BackFaces)
        output.Back.resize(output.Front.size());
    std::vector<double> coverage(output.Front.size()),acceptedCoverage(output.Front.size());
    std::vector<std::vector<uint32_t>> charts(job.Charts.size());
    for(uint32_t i=0;i<job.Receivers.size();++i)
        charts[job.Receivers[i].Chart].push_back(i);
    for (const std::vector<uint32_t>& chart : charts)
    {
        ValidateChart(job, chart);
    }
    std::vector<Footprint> tasks; tasks.reserve(8192);
    const BatchFlusher flush{scene, settings, cuda, tasks, output, acceptedCoverage};
    for(uint32_t ci=0;ci<charts.size();++ci)
    {
        const ArvoLightmap::Chart& chart=job.Charts[ci];
        for(unsigned int id:charts[ci])
        {
            const ArvoLightmap::Receiver& r=job.Receivers[id];
            const int minX=std::max(int(chart.X),int(std::floor(std::min({r.UV[0].X,r.UV[1].X,r.UV[2].X})*side)));
            const int maxX=std::min(int(chart.X+chart.Width),int(std::ceil(std::max({r.UV[0].X,r.UV[1].X,r.UV[2].X})*side)));
            const int minY=std::max(int(chart.Y),int(std::floor(std::min({r.UV[0].Y,r.UV[1].Y,r.UV[2].Y})*side)));
            const int maxY=std::min(int(chart.Y+chart.Height),int(std::ceil(std::max({r.UV[0].Y,r.UV[1].Y,r.UV[2].Y})*side)));
            for (int y = minY; y < maxY; ++y)
                for (int x = minX; x < maxX; ++x)
                {
                    const std::vector<Point> polygon = Clip(r, side, x, y);
                    if (polygon.size() < 3)
                        continue;
                    Require(polygon.size() <= 7, "Invalid clipped footprint");
                    Footprint task;
                    task.ReceiverIndex = id;
                    task.Pixel = uint32_t(y) * side + x;
                    task.Fans = uint32_t(polygon.size() - 2);
                    for (size_t i = 0; i < polygon.size(); ++i)
                        task.Weights[i] = polygon[i].Weights;
                    for (size_t i = 1; i + 1 < polygon.size(); ++i)
                    {
                        const Arvo::Lightmap::Point &a = polygon[0];
                        const Arvo::Lightmap::Point &b = polygon[i];
                        const Arvo::Lightmap::Point &c = polygon[i + 1];
                        task.Area += std::abs((b.X - a.X) * (c.Y - a.Y) - (b.Y - a.Y) * (c.X - a.X)) * 0.5;
                        task.Cumulative[i - 1] = task.Area;
                    }
                    if (task.Area <= 1e-15)
                        continue;
                    coverage[task.Pixel] += task.Area;
                    Require(coverage[task.Pixel] <= 1.001, "Overlapping lightmap UV interiors");
                    tasks.push_back(task);
                    if (tasks.size() == 8192)
                        flush();
                }
        }
        // Drain periodically so progress describes completed transport work.
        if (ci + 1 == charts.size() || (ci + 1) % 256 == 0)
        {
            flush();
            if (progress)
                progress(ci + 1, uint32_t(charts.size()));
        }
    }
    for (const ArvoLightmap::Chart& chart : job.Charts)
    {
        const size_t chartSize = size_t(chart.Width) * chart.Height;
        std::vector<uint8_t> populated(chartSize, 0);
        std::vector<uint8_t> queued(chartSize, 0);
        std::vector<uint32_t> currentRing;
        std::vector<uint32_t> nextRing;
        const DilationContext dilation{
            chart,
            side,
            settings.BackFaces != 0,
            populated,
            queued,
            nextRing,
            output};
        for (uint32_t y = 0; y < chart.Height; ++y)
        {
            for (uint32_t x = 0; x < chart.Width; ++x)
            {
                const uint32_t localIndex = y * chart.Width + x;
                const uint32_t at = (chart.Y + y) * side + chart.X + x;
                if (output.Kinds[at] != 1)
                {
                    continue;
                }
                NormalizeTexel(output.Front[at], acceptedCoverage[at]);
                if (settings.BackFaces)
                {
                    NormalizeTexel(output.Back[at], acceptedCoverage[at]);
                }
                populated[localIndex] = 1;
                currentRing.push_back(localIndex);
            }
        }
        // Multi-source wavefront dilation averages all populated 8-neighbors per ring.
        while (!currentRing.empty())
        {
            nextRing.clear();
            for (uint32_t index : currentRing)
            {
                const uint32_t x = index % chart.Width;
                const uint32_t y = index / chart.Width;
                for (int dy = -1; dy <= 1; ++dy)
                {
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        if (dx == 0 && dy == 0)
                        {
                            continue;
                        }
                        const int nx = int(x) + dx;
                        const int ny = int(y) + dy;
                        if (nx >= 0 && nx < int(chart.Width) && ny >= 0 && ny < int(chart.Height))
                        {
                            dilation.EnqueueCandidate(uint32_t(ny) * chart.Width + uint32_t(nx));
                        }
                    }
                }
            }
            for (uint32_t next : nextRing)
            {
                dilation.Fill(next);
            }
            for (uint32_t next : nextRing)
            {
                populated[next] = 1;
            }
            currentRing.swap(nextRing);
        }
    }
    return output;
}
}
