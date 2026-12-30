#include "Renderer/SubsurfaceValidation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace Arvo::RayTracing
{
    namespace
    {
        constexpr std::size_t NoRegion = std::numeric_limits<std::size_t>::max();
        using Point = std::array<double, 3>;
        using Transform = std::array<float, 12>;
        constexpr Transform IdentityTransform{ 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };

        double BoundaryClearance(double coordinateScale)
        {
            constexpr double SurfaceRayOffset = 1.0e-4;
            constexpr double TransformUlps = 32.0;
            return 2.0 * SurfaceRayOffset
                + TransformUlps * static_cast<double>(std::numeric_limits<float>::epsilon()) * coordinateScale;
        }

        struct Bounds
        {
            Point Low{
                std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity()
            };
            Point High{
                -std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity()
            };

            void Add(const Point& point)
            {
                for (std::size_t axis = 0; axis < point.size(); ++axis)
                {
                    if (!std::isfinite(point[axis]))
                    {
                        throw std::runtime_error("SSS geometry must be finite");
                    }
                    Low[axis] = std::min(Low[axis], point[axis]);
                    High[axis] = std::max(High[axis], point[axis]);
                }
            }

            void AddBounds(const Bounds& other)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    Low[axis] = std::min(Low[axis], other.Low[axis]);
                    High[axis] = std::max(High[axis], other.High[axis]);
                }
            }

            double Center(std::size_t axis) const
            {
                return (Low[axis] + High[axis]) * 0.5;
            }
        };

        Point ToPoint(Float3 p)
        {
            return { p.X, p.Y, p.Z };
        }

        Point ToWorld(const Point& p, const Transform& transform)
        {
            Point result{};
            constexpr std::size_t AffineStride = 4;
            for (std::size_t row = 0; row < result.size(); ++row)
            {
                result[row] = static_cast<double>(transform[row * AffineStride]) * p[0]
                    + static_cast<double>(transform[row * AffineStride + 1]) * p[1]
                    + static_cast<double>(transform[row * AffineStride + 2]) * p[2]
                    + static_cast<double>(transform[row * AffineStride + 3]);
            }
            return result;
        }

        Point Difference(Point a, const Point& b)
        {
            for (std::size_t axis = 0; axis < a.size(); ++axis)
            {
                a[axis] -= b[axis];
            }
            return a;
        }

        double Determinant(const Point& a, const Point& b, const Point& c)
        {
            return a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }

        Point CrossProduct(const Point& a, const Point& b)
        {
            return {
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0]
            };
        }

        struct Primitive
        {
            Bounds Box;
            std::size_t Region = NoRegion;
            std::size_t ComponentId = 0;
            std::vector<Point> Vertices;
            std::vector<Point> Edges;
            std::vector<Point> Normals;
        };

        struct RegionInfo
        {
            Bounds Box;
            uint32_t Material = 0;
        };

        struct EdgeRecord
        {
            std::size_t Triangle = 0;
            bool Forward = false;
            unsigned int Count = 0;
        };

        void Require(bool valid, const char* message)
        {
            if (!valid)
            {
                throw std::runtime_error(message);
            }
        }

        bool BoxesWithinClearance(const Bounds& a, const Bounds& b)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double scale = std::max({
                    1.0,
                    std::abs(a.Low[axis]),
                    std::abs(a.High[axis]),
                    std::abs(b.Low[axis]),
                    std::abs(b.High[axis])
                });
                const double tolerance = BoundaryClearance(scale);
                if (b.High[axis] < a.Low[axis] - tolerance || b.Low[axis] > a.High[axis] + tolerance)
                {
                    return false;
                }
            }
            return true;
        }

        std::pair<double, double> ProjectPoints(const std::vector<Point>& points, const Point& axis)
        {
            std::pair<double, double> range{
                std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity()
            };
            for (std::size_t index = 0; index < points.size(); ++index)
            {
                const Point& p = points[index];
                const double distance = p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2];
                range.first = std::min(range.first, distance);
                range.second = std::max(range.second, distance);
            }
            return range;
        }

        bool SeparatedAlongAxis(Point axis, const Primitive& first, const Primitive& second)
        {
            const double square = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
            if (!(square > std::numeric_limits<double>::min()))
            {
                return false;
            }
            const double inverseLength = 1.0 / std::sqrt(square);
            for (std::size_t i = 0; i < 3; ++i)
            {
                axis[i] *= inverseLength;
            }
            const std::pair<double, double> a = ProjectPoints(first.Vertices, axis);
            const std::pair<double, double> b = ProjectPoints(second.Vertices, axis);
            const double scale = std::max({
                1.0,
                std::abs(a.first),
                std::abs(a.second),
                std::abs(b.first),
                std::abs(b.second)
            });
            const double tolerance = BoundaryClearance(scale);
            return a.second < b.first - tolerance || b.second < a.first - tolerance;
        }

        bool PrimitivesOverlapWithinClearance(const Primitive& sssPrim, const Primitive& otherPrim)
        {
            if (!BoxesWithinClearance(sssPrim.Box, otherPrim.Box))
            {
                return false;
            }
            for (std::size_t i = 0; i < sssPrim.Normals.size(); ++i)
            {
                if (SeparatedAlongAxis(sssPrim.Normals[i], sssPrim, otherPrim))
                {
                    return false;
                }
            }
            for (std::size_t i = 0; i < otherPrim.Normals.size(); ++i)
            {
                if (SeparatedAlongAxis(otherPrim.Normals[i], sssPrim, otherPrim))
                {
                    return false;
                }
            }
            for (std::size_t i = 0; i < sssPrim.Edges.size(); ++i)
            {
                for (std::size_t j = 0; j < otherPrim.Edges.size(); ++j)
                {
                    if (SeparatedAlongAxis(CrossProduct(sssPrim.Edges[i], otherPrim.Edges[j]), sssPrim, otherPrim))
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        struct SssBvhNode
        {
            Bounds Box;
            uint32_t Left = 0;
            uint32_t Right = 0;
            uint32_t Begin = 0;
            uint32_t Count = 0;
        };

        class SssBoundaryBvh
        {
        public:
            void Build(const std::vector<Primitive>& primitives)
            {
                m_Primitives = &primitives;
                m_Order.clear();
                for (std::size_t index = 0; index < primitives.size(); ++index)
                {
                    if (primitives[index].Region != NoRegion)
                    {
                        m_Order.push_back(static_cast<uint32_t>(index));
                    }
                }
                m_Nodes.clear();
                if (!m_Order.empty())
                {
                    m_Nodes.reserve(m_Order.size() * 2);
                    BuildNode(0, static_cast<uint32_t>(m_Order.size()), 0);
                }
            }

            bool FindOverlappingRegion(const Primitive& query, std::size_t& outRegion) const
            {
                if (m_Nodes.empty() || m_Primitives == nullptr)
                {
                    return false;
                }
                std::array<uint32_t, 65> stack{};
                uint32_t top = 1;
                stack[0] = 0;
                while (top > 0)
                {
                    const SssBvhNode& node = m_Nodes[stack[--top]];
                    if (!BoxesWithinClearance(node.Box, query.Box))
                    {
                        continue;
                    }
                    if (node.Count == 0)
                    {
                        stack[top++] = node.Right;
                        stack[top++] = node.Left;
                        continue;
                    }
                    for (uint32_t offset = 0; offset < node.Count; ++offset)
                    {
                        const Primitive& sssPrim = (*m_Primitives)[m_Order[node.Begin + offset]];
                        if (sssPrim.Region == query.Region)
                        {
                            continue;
                        }
                        if (PrimitivesOverlapWithinClearance(sssPrim, query))
                        {
                            outRegion = sssPrim.Region;
                            return true;
                        }
                    }
                }
                return false;
            }

        private:
            uint32_t BuildNode(uint32_t begin, uint32_t end, uint32_t depth)
            {
                const uint32_t nodeIdx = static_cast<uint32_t>(m_Nodes.size());
                m_Nodes.emplace_back();
                Bounds box;
                Bounds centroidBox;
                for (uint32_t index = begin; index < end; ++index)
                {
                    const Bounds& b = (*m_Primitives)[m_Order[index]].Box;
                    box.AddBounds(b);
                    centroidBox.Add({ b.Center(0), b.Center(1), b.Center(2) });
                }
                m_Nodes[nodeIdx].Box = box;
                const uint32_t count = end - begin;
                if (count <= 4 || depth >= 48)
                {
                    m_Nodes[nodeIdx].Begin = begin;
                    m_Nodes[nodeIdx].Count = count;
                    return nodeIdx;
                }
                std::size_t axis = 0;
                for (std::size_t candidate = 1; candidate < 3; ++candidate)
                {
                    if (centroidBox.High[candidate] - centroidBox.Low[candidate]
                        > centroidBox.High[axis] - centroidBox.Low[axis])
                    {
                        axis = candidate;
                    }
                }
                const uint32_t mid = begin + count / 2;
                std::nth_element(
                    m_Order.begin() + begin,
                    m_Order.begin() + mid,
                    m_Order.begin() + end,
                    [&](uint32_t a, uint32_t b)
                    {
                        return (*m_Primitives)[a].Box.Center(axis) < (*m_Primitives)[b].Box.Center(axis);
                    });
                const uint32_t left = BuildNode(begin, mid, depth + 1);
                const uint32_t right = BuildNode(mid, end, depth + 1);
                m_Nodes[nodeIdx].Left = left;
                m_Nodes[nodeIdx].Right = right;
                return nodeIdx;
            }

            const std::vector<Primitive>* m_Primitives = nullptr;
            std::vector<uint32_t> m_Order;
            std::vector<SssBvhNode> m_Nodes;
        };

        void AppendGeometry(
            const SceneGeometry& geometry,
            const Scene& scene,
            const Transform& transform,
            std::vector<Primitive>& primitives,
            std::vector<RegionInfo>& regions,
            std::size_t& nextForeignComponent)
        {
            struct SubsurfaceQuery
            {
                const Scene& SceneRef;

                bool IsSubsurface(uint32_t material) const
                {
                    Require(material < SceneRef.Materials.size(), "SSS validation found an invalid material index");
                    return SceneRef.Materials[material].SubsurfaceMeanFreePath > 0.0f;
                }
            };
            const SubsurfaceQuery query{ scene };

            std::vector<std::size_t> parent(geometry.Triangles.size());
            std::iota(parent.begin(), parent.end(), 0);
            struct DisjointSet
            {
                std::vector<std::size_t>& Parent;

                std::size_t Find(std::size_t triangle) const
                {
                    while (Parent[triangle] != triangle)
                    {
                        Parent[triangle] = Parent[Parent[triangle]];
                        triangle = Parent[triangle];
                    }
                    return triangle;
                }
            };
            const DisjointSet dsu{ parent };

            std::map<Point, std::size_t> vertices;
            std::map<std::tuple<uint32_t, std::size_t, std::size_t>, EdgeRecord> edges;
            std::map<std::pair<std::size_t, std::size_t>, std::size_t> foreignEdges;

            for (std::size_t index = 0; index < geometry.Triangles.size(); ++index)
            {
                const Triangle& triangle = geometry.Triangles[index];
                const Point points[3] = {
                    ToPoint(triangle.Position0),
                    ToPoint(triangle.Position1),
                    ToPoint(triangle.Position2)
                };
                std::size_t ids[3]{};
                for (std::size_t corner = 0; corner < 3; ++corner)
                {
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        Require(std::isfinite(points[corner][axis]), "SSS geometry must be finite");
                    }
                    const std::pair<std::map<Point, std::size_t>::iterator, bool> inserted =
                        vertices.emplace(points[corner], vertices.size());
                    ids[corner] = inserted.first->second;
                }

                if (!query.IsSubsurface(triangle.MaterialIndex))
                {
                    for (std::size_t corner = 0; corner < 3; ++corner)
                    {
                        const std::size_t a = ids[corner];
                        const std::size_t b = ids[(corner + 1) % 3];
                        if (a == b)
                        {
                            continue;
                        }
                        const std::pair<std::size_t, std::size_t> key{ std::min(a, b), std::max(a, b) };
                        const std::pair<std::map<std::pair<std::size_t, std::size_t>, std::size_t>::iterator, bool> ins =
                            foreignEdges.emplace(key, index);
                        if (!ins.second)
                        {
                            parent[dsu.Find(index)] = dsu.Find(ins.first->second);
                        }
                    }
                    continue;
                }

                for (std::size_t corner = 0; corner < 3; ++corner)
                {
                    const std::size_t a = ids[corner];
                    const std::size_t b = ids[(corner + 1) % 3];
                    Require(a != b, "SSS triangles must have distinct vertices");
                    EdgeRecord& edge = edges[{ triangle.MaterialIndex, std::min(a, b), std::max(a, b) }];
                    if (edge.Count == 0)
                    {
                        edge = { index, a < b, 1 };
                    }
                    else
                    {
                        Require(
                            edge.Count == 1 && edge.Forward != (a < b),
                            "SSS requires consistently oriented manifold surfaces; remove duplicate faces");
                        ++edge.Count;
                        parent[dsu.Find(index)] = dsu.Find(edge.Triangle);
                    }
                }
            }

            for (std::map<std::tuple<uint32_t, std::size_t, std::size_t>, EdgeRecord>::const_iterator it = edges.begin();
                 it != edges.end();
                 ++it)
            {
                Require(
                    it->second.Count == 2,
                    "SSS requires a closed solid with one material on every boundary face");
            }

            struct ComponentVolume
            {
                std::size_t Region;
                Point Reference;
                double SignedVolume = 0.0;
            };
            std::map<std::size_t, ComponentVolume> components;
            std::map<std::size_t, std::size_t> foreignComponents;

            for (std::size_t index = 0; index < geometry.Triangles.size(); ++index)
            {
                const Triangle& triangle = geometry.Triangles[index];
                Primitive primitive;
                primitive.Vertices.reserve(3);
                primitive.Edges.reserve(3);
                primitive.Normals.reserve(1);

                const Point points[3] = {
                    ToPoint(triangle.Position0),
                    ToPoint(triangle.Position1),
                    ToPoint(triangle.Position2)
                };
                for (std::size_t corner = 0; corner < 3; ++corner)
                {
                    const Point world = ToWorld(points[corner], transform);
                    primitive.Box.Add(world);
                    primitive.Vertices.push_back(world);
                }
                for (std::size_t corner = 0; corner < 3; ++corner)
                {
                    primitive.Edges.push_back(
                        Difference(primitive.Vertices[(corner + 1) % 3], primitive.Vertices[corner]));
                }
                primitive.Normals.push_back(CrossProduct(primitive.Edges[0], primitive.Edges[1]));

                if (query.IsSubsurface(triangle.MaterialIndex))
                {
                    const std::pair<std::map<std::size_t, ComponentVolume>::iterator, bool> inserted =
                        components.emplace(dsu.Find(index), ComponentVolume{ regions.size(), points[0], 0.0 });
                    if (inserted.second)
                    {
                        regions.push_back({ {}, triangle.MaterialIndex });
                    }
                    ComponentVolume& comp = inserted.first->second;
                    primitive.Region = comp.Region;
                    regions[comp.Region].Box.AddBounds(primitive.Box);
                    comp.SignedVolume += Determinant(
                        Difference(points[0], comp.Reference),
                        Difference(points[1], comp.Reference),
                        Difference(points[2], comp.Reference));
                }
                else
                {
                    const std::pair<std::map<std::size_t, std::size_t>::iterator, bool> inserted =
                        foreignComponents.emplace(dsu.Find(index), nextForeignComponent);
                    if (inserted.second)
                    {
                        ++nextForeignComponent;
                    }
                    primitive.ComponentId = inserted.first->second;
                }
                primitives.push_back(std::move(primitive));
            }

            for (std::map<std::size_t, ComponentVolume>::const_iterator it = components.begin();
                 it != components.end();
                 ++it)
            {
                Require(
                    it->second.SignedVolume > 0.0 && std::isfinite(it->second.SignedVolume),
                    "SSS requires outward-facing closed surfaces with positive volume");
            }

            for (std::size_t index = 0; index < geometry.Spheres.size(); ++index)
            {
                const Sphere& sphere = geometry.Spheres[index];
                Primitive primitive;
                if (query.IsSubsurface(sphere.MaterialIndex))
                {
                    Require(
                        sphere.Radius > 0.0f && std::isfinite(sphere.Radius),
                        "SSS spheres require a positive finite radius");
                    primitive.Region = regions.size();
                    regions.push_back({ {}, sphere.MaterialIndex });
                }
                else
                {
                    primitive.ComponentId = nextForeignComponent++;
                }

                primitive.Vertices.reserve(8);
                for (unsigned int corner = 0; corner < 8u; ++corner)
                {
                    Point point = ToPoint(sphere.Center);
                    for (unsigned int axis = 0; axis < 3u; ++axis)
                    {
                        const double sign = ((corner >> axis) & 1u) != 0 ? 1.0 : -1.0;
                        point[axis] += sign * static_cast<double>(sphere.Radius);
                    }
                    const Point world = ToWorld(point, transform);
                    primitive.Box.Add(world);
                    primitive.Vertices.push_back(world);
                }
                for (unsigned int axis = 0; axis < 3u; ++axis)
                {
                    primitive.Edges.push_back(
                        Difference(primitive.Vertices[std::size_t{ 1 } << axis], primitive.Vertices[0]));
                }
                for (std::size_t axis = 0; axis < primitive.Edges.size(); ++axis)
                {
                    primitive.Normals.push_back(
                        CrossProduct(primitive.Edges[axis], primitive.Edges[(axis + 1) % primitive.Edges.size()]));
                }
                if (primitive.Region != NoRegion)
                {
                    regions[primitive.Region].Box.AddBounds(primitive.Box);
                }
                primitives.push_back(std::move(primitive));
            }
        }

        struct Crossing
        {
            double Distance;
            uint32_t MaterialIndex;
            bool Entering;
        };

        // Returns false if the ray passes dangerously close to a triangle edge or vertex,
        // allowing InitialInterior to retry with an alternative probe direction.
        bool FindCrossingsAlongDirection(
            const SceneGeometry& geometry,
            const Scene& scene,
            const Transform& transform,
            const Point& origin,
            const Point& worldRayDir,
            std::vector<Crossing>& crossings)
        {
            const Point x{ transform[0], transform[4], transform[8] };
            const Point y{ transform[1], transform[5], transform[9] };
            const Point z{ transform[2], transform[6], transform[10] };
            const double determinant = Determinant(x, y, z);
            if (determinant == 0.0)
            {
                return true;
            }
            const Point translated = Difference(origin, { transform[3], transform[7], transform[11] });
            const Point start{
                Determinant(translated, y, z) / determinant,
                Determinant(x, translated, z) / determinant,
                Determinant(x, y, translated) / determinant
            };
            const Point direction{
                Determinant(worldRayDir, y, z) / determinant,
                Determinant(x, worldRayDir, z) / determinant,
                Determinant(x, y, worldRayDir) / determinant
            };
            const double lengthSquared = direction[0] * direction[0]
                + direction[1] * direction[1]
                + direction[2] * direction[2];

            for (std::size_t index = 0; index < geometry.Spheres.size(); ++index)
            {
                const Sphere& sphere = geometry.Spheres[index];
                if (sphere.MaterialIndex >= scene.Materials.size()
                    || scene.Materials[sphere.MaterialIndex].Model != MaterialModel::Dielectric)
                {
                    continue;
                }
                const Point delta = Difference(start, ToPoint(sphere.Center));
                const double c = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                    - static_cast<double>(sphere.Radius) * sphere.Radius;
                if (c < 0.0)
                {
                    const double b = delta[0] * direction[0] + delta[1] * direction[1] + delta[2] * direction[2];
                    const double root = std::sqrt(std::max(0.0, b * b - lengthSquared * c));
                    const double exitDist = b > 0.0 ? (-c / (root + b)) : ((root - b) / lengthSquared);
                    crossings.push_back({ exitDist, sphere.MaterialIndex, false });
                }
            }

            for (std::size_t index = 0; index < geometry.Triangles.size(); ++index)
            {
                const Triangle& face = geometry.Triangles[index];
                if (face.MaterialIndex >= scene.Materials.size()
                    || scene.Materials[face.MaterialIndex].Model != MaterialModel::Dielectric)
                {
                    continue;
                }
                const Point a = Difference(ToPoint(face.Position0), start);
                const Point b = Difference(ToPoint(face.Position1), start);
                const Point c = Difference(ToPoint(face.Position2), start);
                const double u = Determinant(direction, b, c);
                const double v = Determinant(direction, c, a);
                const double w = Determinant(direction, a, b);
                const double sum = u + v + w;
                if ((std::min({ u, v, w }) < 0.0 && std::max({ u, v, w }) > 0.0) || sum == 0.0)
                {
                    continue;
                }
                const double distance = Determinant(a, b, c) / sum;
                if (distance > 0.0 && std::isfinite(distance))
                {
                    const double absSum = std::abs(u) + std::abs(v) + std::abs(w);
                    const double minBary = std::min({ std::abs(u), std::abs(v), std::abs(w) });
                    if (minBary <= 1.0e-9 * absSum)
                    {
                        return false;
                    }
                    crossings.push_back({ distance, face.MaterialIndex, sum < 0.0 });
                }
            }
            return true;
        }
    }

    bool HasAttenuatingInterior(const Scene& scene)
    {
        return std::any_of(
            scene.Materials.begin(),
            scene.Materials.end(),
            [](const Material& m)
            {
                const Float3 a = m.InteriorAbsorption;
                return m.SubsurfaceMeanFreePath > 0.0f || a.X > 0.0f || a.Y > 0.0f || a.Z > 0.0f;
            });
    }

    InteriorStack InitialInterior(const Scene& scene, Float3 origin)
    {
        constexpr std::array<Point, 5> ProbeDirections{ {
            { 0.272019649514, 0.643594252906, 1.0 },
            { -0.754877666247, 0.569840290998, 0.839286755214 },
            { 0.414213562373, -0.732050807569, 0.618033988750 },
            { -0.314159265359, -0.271828182846, -0.915965594177 },
            { 0.866025403784, 0.141421356237, -0.577350269190 }
        } };

        std::vector<Crossing> crossings;
        const Point worldOrigin = ToPoint(origin);

        for (std::size_t attempt = 0; attempt < ProbeDirections.size(); ++attempt)
        {
            crossings.clear();
            const Point& rayDir = ProbeDirections[attempt];
            bool clean = FindCrossingsAlongDirection(scene, scene, IdentityTransform, worldOrigin, rayDir, crossings);
            if (clean)
            {
                for (std::size_t instIdx = 0; instIdx < scene.Instances.size(); ++instIdx)
                {
                    const GeometryInstance& instance = scene.Instances[instIdx];
                    if (instance.GeometryIndex < scene.Geometries.size() && scene.Geometries[instance.GeometryIndex])
                    {
                        if (!FindCrossingsAlongDirection(
                            *scene.Geometries[instance.GeometryIndex],
                            scene,
                            instance.ObjectToWorld,
                            worldOrigin,
                            rayDir,
                            crossings))
                        {
                            clean = false;
                            break;
                        }
                    }
                }
            }
            if (clean)
            {
                break;
            }
        }

        std::sort(
            crossings.begin(),
            crossings.end(),
            [](const Crossing& a, const Crossing& b)
            {
                if (a.Distance != b.Distance)
                {
                    return a.Distance < b.Distance;
                }
                return a.Entering && !b.Entering;
            });

        InteriorStack layers;
        layers.fill(InvalidRayPrimitiveIndex);
        std::size_t count = 0;
        std::size_t depth = 0;
        const Crossing* previous = nullptr;
        for (std::size_t index = 0; index < crossings.size(); ++index)
        {
            const Crossing& hit = crossings[index];
            if (previous != nullptr
                && previous->Entering == hit.Entering
                && previous->MaterialIndex == hit.MaterialIndex
                && hit.Distance - previous->Distance <= 32.0 * std::numeric_limits<double>::epsilon() * hit.Distance)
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
        return std::any_of(
            scene.Materials.begin(),
            scene.Materials.end(),
            [](const Material& material)
            {
                return material.SubsurfaceMeanFreePath != 0.0f;
            });
    }

    bool ValidateSubsurfaceScene(const Scene& scene, const RenderSettings& settings, std::string& error)
    {
        if (!HasSubsurfaceMaterials(scene))
        {
            return true;
        }
        try
        {
            Require(
                settings.Integrator == Algorithm::PathTracing
                    || settings.Integrator == Algorithm::DistributedRayTracing
                    || settings.Integrator == Algorithm::BidirectionalPathTracing
                    || settings.Integrator == Algorithm::MetropolisLightTransport
                    || settings.Integrator == Algorithm::PhotonMapping
                    || settings.Integrator == Algorithm::ProgressivePhotonMapping
                    || settings.Integrator == Algorithm::VertexConnectionMerging
                    || settings.Integrator == Algorithm::PointBasedGlobalIllumination,
                "Subsurface random walks are not implemented for this integrator");
            Require(
                settings.ShadowsEnabled && settings.ShadowStrength == 1.0f,
                "SSS requires full geometric shadow visibility");
            Require(
                !HasSceneMotion(scene),
                "SSS solid validation currently requires static geometry; camera motion is supported");

            for (std::size_t i = 0; i < scene.Materials.size(); ++i)
            {
                if (!ValidateMaterialScattering(scene.Materials[i], error))
                {
                    return false;
                }
            }
            for (std::size_t i = 0; i < scene.PointLights.size(); ++i)
            {
                Require(scene.PointLights[i].CastShadows, "SSS lights must cast shadows");
            }
            for (std::size_t i = 0; i < scene.DirectionalLights.size(); ++i)
            {
                Require(scene.DirectionalLights[i].CastShadows, "SSS lights must cast shadows");
            }
            for (std::size_t i = 0; i < scene.RectAreaLights.size(); ++i)
            {
                Require(scene.RectAreaLights[i].CastShadows, "SSS lights must cast shadows");
            }

            std::vector<Primitive> primitives;
            std::vector<RegionInfo> regions;
            std::size_t nextForeignComponent = 1;
            AppendGeometry(scene, scene, IdentityTransform, primitives, regions, nextForeignComponent);
            for (std::size_t i = 0; i < scene.Instances.size(); ++i)
            {
                const GeometryInstance& instance = scene.Instances[i];
                Require(
                    instance.GeometryIndex < scene.Geometries.size() && scene.Geometries[instance.GeometryIndex],
                    "SSS validation found an invalid instance geometry");
                AppendGeometry(
                    *scene.Geometries[instance.GeometryIndex],
                    scene,
                    instance.ObjectToWorld,
                    primitives,
                    regions,
                    nextForeignComponent);
            }

            // 1. Exact per-primitive boundary intersection and clearance validation via BVH.
            // This runs in O(T log T) and permits valid foreign objects inside concavities
            // of non-convex SSS meshes (such as the Stanford Dragon).
            SssBoundaryBvh boundaryBvh;
            boundaryBvh.Build(primitives);
            std::vector<bool> testedForeignComponent(nextForeignComponent, false);

            for (std::size_t i = 0; i < primitives.size(); ++i)
            {
                const Primitive& prim = primitives[i];
                std::size_t hitRegion = NoRegion;
                if (boundaryBvh.FindOverlappingRegion(prim, hitRegion))
                {
                    throw std::runtime_error(
                        "SSS solid overlaps or is too close to foreign geometry (material "
                        + std::to_string(regions[hitRegion].Material) + ")");
                }

                // 2. Once per connected foreign component whose AABB overlaps an SSS region AABB,
                // verify a representative vertex is not completely enclosed inside an SSS solid.
                if (prim.Region == NoRegion
                    && prim.ComponentId < testedForeignComponent.size()
                    && !testedForeignComponent[prim.ComponentId]
                    && !prim.Vertices.empty())
                {
                    bool insideAnyRegionBox = false;
                    for (std::size_t r = 0; r < regions.size(); ++r)
                    {
                        if (BoxesWithinClearance(regions[r].Box, prim.Box))
                        {
                            insideAnyRegionBox = true;
                            break;
                        }
                    }
                    if (insideAnyRegionBox)
                    {
                        testedForeignComponent[prim.ComponentId] = true;
                        const Point& v = prim.Vertices[0];
                        const Float3 samplePoint{
                            static_cast<float>(v[0]),
                            static_cast<float>(v[1]),
                            static_cast<float>(v[2])
                        };
                        const InteriorStack enclosing = InitialInterior(scene, samplePoint);
                        for (std::size_t layer = 0; layer < enclosing.size(); ++layer)
                        {
                            const uint32_t matIdx = enclosing[layer];
                            if (matIdx == InvalidRayPrimitiveIndex)
                            {
                                break;
                            }
                            if (matIdx < scene.Materials.size() && scene.Materials[matIdx].SubsurfaceMeanFreePath > 0.0f)
                            {
                                throw std::runtime_error(
                                    "SSS solid encloses foreign geometry (material "
                                    + std::to_string(matIdx) + ")");
                            }
                        }
                    }
                }
            }
            return true;
        }
        catch (const std::exception& failure)
        {
            error = failure.what();
            return false;
        }
    }
}
