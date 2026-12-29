#include "Renderer/SubsurfaceValidation.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace Arvo::RayTracing
{
namespace
{
constexpr size_t NoRegion = std::numeric_limits<size_t>::max();
using Point = std::array<double, 3>;
using Transform = std::array<float, 12>;
constexpr Transform Identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
double BoundaryClearance(double coordinateScale)
{
    // All five PT backends currently use this world-space surface offset.
    // Leave room for both interfaces, in addition to transform roundoff.
    constexpr double SurfaceRayOffset = 1.e-4, TransformUlps = 32;
    return 2 * SurfaceRayOffset + TransformUlps * std::numeric_limits<float>::epsilon() * coordinateScale;
}
struct Bounds
{
    Point Low{INFINITY, INFINITY, INFINITY}, High{-INFINITY, -INFINITY, -INFINITY};
    void Add(Point point)
    {
        for (size_t axis = 0; axis < point.size(); ++axis)
        {
            if (!std::isfinite(point[axis]))
                throw std::runtime_error("SSS geometry must be finite");
            Low[axis] = std::min(Low[axis], point[axis]);
            High[axis] = std::max(High[axis], point[axis]);
        }
    }
};
Point Position(Float3 p)
{
    return {p.X, p.Y, p.Z};
}
Point World(Point p, const Transform& transform)
{
    Point result{};
    constexpr size_t AffineStride = 4;
    for (size_t row = 0; row < result.size(); ++row)
        result[row] = transform[row * AffineStride] * p[0] + transform[row * AffineStride + 1] * p[1] +
                      transform[row * AffineStride + 2] * p[2] + transform[row * AffineStride + 3];
    return result;
}
Point Difference(Point a, Point b)
{
    for (size_t axis = 0; axis < a.size(); ++axis)
        a[axis] -= b[axis];
    return a;
}
double Determinant(Point a, Point b, Point c)
{
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
           a[2] * (b[0] * c[1] - b[1] * c[0]);
}
Point CrossProduct(Point a, Point b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
struct Primitive
{
    Bounds Box;
    size_t Region = NoRegion;
    std::vector<Point> Vertices, Edges, Normals;
};
struct Region
{
    Bounds Box;
    uint32_t Material = 0;
    std::vector<Point> Vertices, Edges, Normals;
};
struct Edge
{
    size_t Triangle = 0;
    bool Forward = false;
    unsigned Count = 0;
};
void Require(bool valid, const char* message)
{
    if (!valid)
        throw std::runtime_error(message);
}
bool InteriorOverlap(const Bounds& region, const Bounds& primitive)
{
    // Foreign surfaces must have a positive gap: coincident contacts do not
    // define which material interface a single nearest-hit query should cross.
    for (size_t axis = 0; axis < region.Low.size(); ++axis)
    {
        const double scale = std::max({1.0, std::abs(region.Low[axis]), std::abs(region.High[axis])});
        const double tolerance = BoundaryClearance(scale);
        if (primitive.High[axis] < region.Low[axis] - tolerance ||
            primitive.Low[axis] > region.High[axis] + tolerance)
            return false;
    }
    return true;
}
std::pair<double, double> ProjectionInterval(const std::vector<Point>& points, const Point& axis)
{
    std::pair<double, double> range{INFINITY, -INFINITY};
    for (const Point& point : points)
    {
        const double distance = point[0] * axis[0] + point[1] * axis[1] + point[2] * axis[2];
        range.first = std::min(range.first, distance);
        range.second = std::max(range.second, distance);
    }
    return range;
}
bool Separated(Point axis, const Region& region, const Primitive& primitive)
{
    const double square = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
    if (!(square > std::numeric_limits<double>::min()))
        return false;
    const double inverseLength = 1 / std::sqrt(square);
    for (double& value : axis)
        value *= inverseLength;
    const std::pair<double, double> a = ProjectionInterval(region.Vertices, axis);
    const std::pair<double, double> b = ProjectionInterval(primitive.Vertices, axis);
    const double scale =
        std::max({1.0, std::abs(a.first), std::abs(a.second), std::abs(b.first), std::abs(b.second)});
    const double tolerance = BoundaryClearance(scale);
    return a.second < b.first - tolerance || b.second < a.first - tolerance;
}
bool PotentialInteriorOverlap(const Region& region, const Primitive& primitive)
{
    if (!InteriorOverlap(region.Box, primitive.Box))
        return false;
    // A separating-axis certificate avoids rejecting the two rotated Cornell
    // boxes merely because their world AABBs overlap. Nonconvex shapes and
    // affine spheres retain conservative convex bounds, never false admission.
    for (const Point& normal : region.Normals)
        if (Separated(normal, region, primitive))
            return false;
    for (const Point& normal : primitive.Normals)
        if (Separated(normal, region, primitive))
            return false;
    for (const Point& edge : region.Edges)
        for (const Point& other : primitive.Edges)
            if (Separated(CrossProduct(edge, other), region, primitive))
                return false;
    return true;
}
void AddPrimitive(Primitive primitive, std::vector<Primitive>& primitives, std::vector<Region>& regions)
{
    if (primitive.Region != NoRegion)
    {
        Arvo::RayTracing::Region& region = regions[primitive.Region];
        region.Box.Add(primitive.Box.Low);
        region.Box.Add(primitive.Box.High);
        region.Vertices.insert(region.Vertices.end(), primitive.Vertices.begin(), primitive.Vertices.end());
        region.Edges.insert(region.Edges.end(), primitive.Edges.begin(), primitive.Edges.end());
        region.Normals.insert(region.Normals.end(), primitive.Normals.begin(), primitive.Normals.end());
    }
    primitives.push_back(std::move(primitive));
}
void AppendGeometry(const SceneGeometry& geometry, const Scene& scene, const Transform& transform,
                    std::vector<Primitive>& primitives, std::vector<Region>& regions)
{
    struct SubsurfaceCallable
    {
        const Scene& scene;

        bool operator()(uint32_t material) const
        {
            Require(material < scene.Materials.size(), "SSS validation found an invalid material index");
            return scene.Materials[material].SubsurfaceMeanFreePath > 0;
        }
    };
    const SubsurfaceCallable subsurface{scene};
    std::vector<size_t> parent(geometry.Triangles.size());
    std::iota(parent.begin(), parent.end(), 0);
    struct RootCallable
    {
        std::vector<size_t>& parent;

        size_t operator()(size_t triangle) const
        {
            while (parent[triangle] != triangle)
            {
                parent[triangle] = parent[parent[triangle]];
                triangle = parent[triangle];
            }
            return triangle;
        }
    };
    const RootCallable root{parent};
    std::map<Point, size_t> vertices;
    std::map<std::tuple<uint32_t, size_t, size_t>, Edge> edges;
    for (size_t index = 0; index < geometry.Triangles.size(); ++index)
    {
        const Arvo::RayTracing::Triangle& triangle = geometry.Triangles[index];
        if (!subsurface(triangle.MaterialIndex))
            continue;
        const Point points[]{Position(triangle.Position0), Position(triangle.Position1),
                             Position(triangle.Position2)};
        size_t ids[std::size(points)];
        Bounds finite;
        for (size_t corner = 0; corner < std::size(points); ++corner)
        {
            finite.Add(points[corner]);
            const std::pair<std::map<Point, size_t>::iterator, bool> inserted = vertices.emplace(points[corner], vertices.size());
            ids[corner] = inserted.first->second;
        }
        for (size_t corner = 0; corner < std::size(points); ++corner)
        {
            const size_t a = ids[corner], b = ids[(corner + 1) % std::size(points)];
            Require(a != b, "SSS triangles must have distinct vertices");
            Arvo::RayTracing::Edge& edge = edges[{triangle.MaterialIndex, std::min(a, b), std::max(a, b)}];
            if (!edge.Count)
                edge = {index, a < b, 1};
            else
            {
                Require(edge.Count == 1 && edge.Forward != (a < b),
                        "SSS requires consistently oriented manifold surfaces; remove duplicate faces");
                ++edge.Count;
                parent[root(index)] = root(edge.Triangle);
            }
        }
    }
    for (const std::pair<const std::tuple<uint32_t, size_t, size_t>, Edge>& edge : edges)
        Require(edge.second.Count == 2,
                "SSS requires a closed solid with one material on every boundary face");
    struct Component
    {
        size_t Region;
        Point Reference;
        double SignedVolume = 0;
    };
    std::map<size_t, Component> components;
    for (size_t index = 0; index < geometry.Triangles.size(); ++index)
    {
        const Arvo::RayTracing::Triangle& triangle = geometry.Triangles[index];
        Primitive primitive;
        const Point points[]{Position(triangle.Position0), Position(triangle.Position1),
                             Position(triangle.Position2)};
        for (const Arvo::RayTracing::Point& point : points)
        {
            const Arvo::RayTracing::Point world = World(point, transform);
            primitive.Box.Add(world);
            primitive.Vertices.push_back(world);
        }
        for (size_t corner = 0; corner < primitive.Vertices.size(); ++corner)
            primitive.Edges.push_back(Difference(primitive.Vertices[(corner + 1) % primitive.Vertices.size()],
                                                 primitive.Vertices[corner]));
        primitive.Normals.push_back(CrossProduct(primitive.Edges[0], primitive.Edges[1]));
        if (subsurface(triangle.MaterialIndex))
        {
            const std::pair<std::map<size_t, Component>::iterator, bool> inserted = components.emplace(root(index), Component{regions.size(), points[0], 0});
            if (inserted.second)
                regions.push_back({{}, triangle.MaterialIndex});
            Component& component = inserted.first->second;
            primitive.Region = component.Region;
            component.SignedVolume += Determinant(Difference(points[0], component.Reference),
                                                  Difference(points[1], component.Reference),
                                                  Difference(points[2], component.Reference));
        }
        AddPrimitive(std::move(primitive), primitives, regions);
    }
    for (const std::pair<const size_t, Component>& entry : components)
        Require(entry.second.SignedVolume > 0 && std::isfinite(entry.second.SignedVolume),
                "SSS requires outward-facing closed surfaces with positive volume");
    for (const Arvo::RayTracing::Sphere& sphere : geometry.Spheres)
    {
        Primitive primitive;
        if (subsurface(sphere.MaterialIndex))
        {
            Require(sphere.Radius > 0 && std::isfinite(sphere.Radius),
                    "SSS spheres require a positive finite radius");
            primitive.Region = regions.size();
            regions.push_back({{}, sphere.MaterialIndex});
        }
        // Transformed local boxes conservatively enclose affine sphere instances.
        for (unsigned corner = 0; corner < (1u << 3); ++corner)
        {
            Point point = Position(sphere.Center);
            for (unsigned axis = 0; axis < point.size(); ++axis)
                point[axis] += ((corner >> axis) & 1 ? 1 : -1) * double(sphere.Radius);
            const Arvo::RayTracing::Point world = World(point, transform);
            primitive.Box.Add(world);
            primitive.Vertices.push_back(world);
        }
        for (unsigned axis = 0; axis < 3; ++axis)
            primitive.Edges.push_back(
                Difference(primitive.Vertices[size_t{1} << axis], primitive.Vertices[0]));
        for (size_t axis = 0; axis < primitive.Edges.size(); ++axis)
            primitive.Normals.push_back(
                CrossProduct(primitive.Edges[axis], primitive.Edges[(axis + 1) % primitive.Edges.size()]));
        AddPrimitive(std::move(primitive), primitives, regions);
    }
}
struct Crossing
{
    double Distance;
    uint32_t MaterialIndex;
    bool Entering;
};

// Follow an oblique half-line to infinity. Its parameter is kept in world
// units across instances, including non-uniform and mirrored transforms.
void FindCrossings(const SceneGeometry& geometry, const Scene& scene, const Transform& transform,
                   Point origin, std::vector<Crossing>& crossings)
{
    const Point x{transform[0], transform[4], transform[8]};
    const Point y{transform[1], transform[5], transform[9]};
    const Point z{transform[2], transform[6], transform[10]};
    const double determinant = Determinant(x, y, z);
    if (determinant == 0)
    {
        return;
    }
    const auto local = [&](Point v) -> Point {
        return {Determinant(v, y, z) / determinant, Determinant(x, v, z) / determinant,
                Determinant(x, y, v) / determinant};
    };
    const auto dielectric = [&](uint32_t material) {
        return material < scene.Materials.size() && scene.Materials[material].Model == MaterialModel::Dielectric;
    };
    const auto dot = [](Point a, Point b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    const Point start = local(Difference(origin, {transform[3], transform[7], transform[11]}));
    const Point direction = local({0.272019649514, 0.643594252906, 1});
    const double lengthSquared = dot(direction, direction);
    for (const Sphere& sphere : geometry.Spheres)
    {
        if (!dielectric(sphere.MaterialIndex))
        {
            continue;
        }
        const Point delta = Difference(start, Position(sphere.Center));
        const double c = dot(delta, delta) - double(sphere.Radius) * sphere.Radius;
        if (c < 0)
        {
            // A sphere not enclosing the origin contributes only a paired
            // entry and exit. Keep just the positive root of enclosing ones.
            const double b = dot(delta, direction);
            const double root = std::sqrt(b * b - lengthSquared * c);
            const double exit = b > 0 ? -c / (root + b) : (root - b) / lengthSquared;
            crossings.push_back({exit, sphere.MaterialIndex, false});
        }
    }
    for (const Triangle& face : geometry.Triangles)
    {
        if (!dielectric(face.MaterialIndex))
        {
            continue;
        }
        const Point a = Difference(Position(face.Position0), start);
        const Point b = Difference(Position(face.Position1), start);
        const Point c = Difference(Position(face.Position2), start);
        const double u = Determinant(direction, b, c);
        const double v = Determinant(direction, c, a);
        const double w = Determinant(direction, a, b);
        if ((std::min({u, v, w}) < 0 && std::max({u, v, w}) > 0) || u + v + w == 0)
        {
            continue;
        }
        const double distance = Determinant(a, b, c) / (u + v + w);
        if (distance > 0 && std::isfinite(distance))
        {
            crossings.push_back({distance, face.MaterialIndex, u + v + w < 0});
        }
    }
}
} // namespace

bool HasAttenuatingInterior(const Scene& scene)
{
    return std::any_of(scene.Materials.begin(), scene.Materials.end(), [](const Material& m) {
        const Float3 a = m.InteriorAbsorption;
        return m.SubsurfaceMeanFreePath > 0 || a.X > 0 || a.Y > 0 || a.Z > 0;
    });
}

InteriorStack InitialInterior(const Scene& scene, Float3 origin)
{
    InteriorStack layers;
    layers.fill(InvalidRayPrimitiveIndex);
    std::vector<Crossing> crossings;
    FindCrossings(scene, scene, Identity, Position(origin), crossings);
    for (const GeometryInstance& instance : scene.Instances)
    {
        if (instance.GeometryIndex < scene.Geometries.size() && scene.Geometries[instance.GeometryIndex])
        {
            FindCrossings(*scene.Geometries[instance.GeometryIndex], scene, instance.ObjectToWorld,
                          Position(origin), crossings);
        }
    }
    std::sort(crossings.begin(), crossings.end(), [](const Crossing& a, const Crossing& b) {
        return a.Distance < b.Distance;
    });
    // Unmatched outward crossings enumerate solids from inside out.
    size_t count = 0;
    // Two triangles sharing an edge can report the same crossing.
    size_t depth = 0;
    const Crossing* previous = nullptr;
    for (const Crossing& hit : crossings)
    {
        if (previous && previous->Entering == hit.Entering && previous->MaterialIndex == hit.MaterialIndex &&
            hit.Distance - previous->Distance <= 32 * std::numeric_limits<double>::epsilon() * hit.Distance)
        {
            continue;
        }
        previous = &hit;
        if (hit.Entering)
        {
            ++depth;
        }
        else if (depth == 0)
        {
            layers[count++] = hit.MaterialIndex;
            if (count == layers.size())
            {
                break;
            }
        }
        else
        {
            --depth;
        }
    }
    return layers;
}

uint32_t CameraInteriorCache::Resolve(const Scene& scene, const Camera& camera, InteriorParents& parents)
{
    // A moving origin may change sides during the shutter. In that case
    // leave the first back-face test to the ray at its sampled time.
    if (camera.Motion.Enabled)
    {
        parents.fill(InvalidRayPrimitiveIndex);
        return InvalidRayPrimitiveIndex;
    }
    const Float3 p = camera.Position;
    if (!Valid || Origin.X != p.X || Origin.Y != p.Y || Origin.Z != p.Z)
    {
        if (HasAttenuatingInterior(scene) && !HasSceneMotion(scene))
        {
            Layers = InitialInterior(scene, p);
        }
        else
        {
            Layers.fill(InvalidRayPrimitiveIndex);
        }
        Origin = p;
        Valid = true;
    }
    std::copy(Layers.begin() + 1, Layers.end(), parents.begin());
    return Layers.front();
}

bool HasSubsurfaceMaterials(const Scene& scene)
{
    return std::any_of(scene.Materials.begin(), scene.Materials.end(),
                       [](const Material& material) { return material.SubsurfaceMeanFreePath != 0; });
}
bool ValidateSubsurfaceScene(const Scene& scene, const RenderSettings& settings, std::string& error)
{
    if (!HasSubsurfaceMaterials(scene))
        return true;
    try
    {
        Require(settings.Integrator == Algorithm::PathTracing ||
                    settings.Integrator == Algorithm::DistributedRayTracing ||
                    settings.Integrator == Algorithm::BidirectionalPathTracing ||
                    settings.Integrator == Algorithm::MetropolisLightTransport ||
                    settings.Integrator == Algorithm::PhotonMapping ||
                    settings.Integrator == Algorithm::ProgressivePhotonMapping ||
                    settings.Integrator == Algorithm::VertexConnectionMerging ||
                    settings.Integrator == Algorithm::PointBasedGlobalIllumination,
                "Subsurface random walks are not implemented for this integrator");
        Require(settings.ShadowsEnabled && settings.ShadowStrength == 1,
                "SSS requires full geometric shadow visibility");
        Require(!HasSceneMotion(scene),
                "SSS solid validation currently requires static geometry; camera motion is supported");
        for (const Arvo::RayTracing::Material& material : scene.Materials)
            if (!ValidateMaterialScattering(material, error))
                return false;
        for (const Arvo::RayTracing::PointLight& light : scene.PointLights)
            Require(light.CastShadows, "SSS lights must cast shadows");
        for (const Arvo::RayTracing::DirectionalLight& light : scene.DirectionalLights)
            Require(light.CastShadows, "SSS lights must cast shadows");
        for (const Arvo::RayTracing::RectAreaLight& light : scene.RectAreaLights)
            Require(light.CastShadows, "SSS lights must cast shadows");
        std::vector<Primitive> primitives;
        std::vector<Region> regions;
        AppendGeometry(scene, scene, Identity, primitives, regions);
        for (const Arvo::RayTracing::GeometryInstance& instance : scene.Instances)
        {
            Require(instance.GeometryIndex < scene.Geometries.size() &&
                        scene.Geometries[instance.GeometryIndex],
                    "SSS validation found an invalid instance geometry");
            AppendGeometry(*scene.Geometries[instance.GeometryIndex], scene, instance.ObjectToWorld,
                           primitives, regions);
        }
        for (size_t index = 0; index < regions.size(); ++index)
            for (const Arvo::RayTracing::Primitive& primitive : primitives)
                if (primitive.Region != index && PotentialInteriorOverlap(regions[index], primitive))
                    throw std::runtime_error(
                        "SSS solid overlaps or is too close to foreign geometry (material " +
                        std::to_string(regions[index].Material) + ")");
        return true;
    }
    catch (const std::exception& failure)
    {
        error = failure.what();
        return false;
    }
}
} // namespace Arvo::RayTracing
