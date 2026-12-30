#pragma once

#include "Renderer/EmissionCatalog.h"
#include "Renderer/EmitterData.h"
#include "Renderer/EnvironmentData.h"
#include "Renderer/MotionData.h"
#include "Renderer/RayTracing.h"
#include "Renderer/SpectralSceneData.h"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace Arvo::RayTracing::HostBuilders
{
    bool ValidRigidMotionTrack(const MotionData::Track& track);
    MotionData::Pose InterpolateRigidMotion(const MotionData::Track& track, float time);
    bool TryComposeAffineWithRigidPose(
        const std::array<float, 12>& objectToWorld,
        const MotionData::Pose& pose,
        std::array<double, 12>& outComposed);
    bool TryComposeAffineFloatWithRigidPose(
        const std::array<float, 12>& objectToWorld,
        const MotionData::Pose& pose,
        std::array<float, 12>& outComposed);

    // Exact shortest-arc SLERP circular-trajectory extremum bound with roundoff margin.
    bool ComputeSweptRigidBounds(
        const MotionData::RigidMotion& motion,
        const std::array<double, 3>& low,
        const std::array<double, 3>& high,
        std::array<double, 3>& resultLow,
        std::array<double, 3>& resultHigh);

    bool InvertAffineTransform(
        const std::array<float, 12>& objectToWorld,
        std::array<double, 12>& outInverse);

    void ComputeSphereBoundsOutward(
        Float3 center,
        float radius,
        std::array<float, 3>& outMin,
        std::array<float, 3>& outMax);

    EmissionCatalog BuildEmissionCatalog(const Scene& scene);
    PreparedEmissionScene PrepareEmissionScene(
        const Scene& scene,
        bool prepareEnvironment = false,
        std::shared_ptr<const EnvironmentDistribution> environment = {});

    RenderStatus BuildSpectralSceneInputs(
        const Scene& scene,
        const SpectralSceneData::Cancellation& cancel,
        SpectralSceneData::Scene& output,
        std::string& error);
    RenderStatus BuildSpectralGpuInputs(
        const Scene& scene,
        const MediumOptions& medium,
        const SpectralSceneData::Cancellation& cancel,
        SpectralSceneData::GpuScene& output,
        std::string& error);

    enum class TreeChildLayout : uint8_t
    {
        PreorderRightChild,
        SiblingPairs
    };

    struct BvhPrimitive
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        std::array<float, 3> Centroid{};
        uint32_t Reference = 0;
    };

    struct BvhOptions
    {
        uint32_t LeafPrimitiveLimit = 8;
        uint32_t MaxDepth = 48;
    };

    struct BvhNode
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        uint32_t LeftChild = 0;
        uint32_t RightChild = 0;
        uint32_t EscapeIndex = 0;
        uint32_t FirstReference = 0;
        uint32_t PrimitiveCount = 0;
    };

    struct BvhTree
    {
        std::vector<BvhNode> Nodes;
        std::vector<uint32_t> References;
    };

    bool BuildBvh(
        const std::vector<BvhPrimitive>& primitives,
        const BvhOptions& options,
        const std::function<bool()>& cancelled,
        BvhTree& tree,
        std::string& error,
        bool* outCancelled = nullptr);

    struct SpatialBvhPrimitive
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        uint32_t Reference = 0;
    };

    struct SpatialBvhOptions
    {
        uint32_t LeafPrimitiveLimit = 8;
        uint32_t MaxDepth = 48;
        uint64_t MaxNodes = std::numeric_limits<uint32_t>::max();
        double RelativeTraversalCost = 0.75;
    };

    struct SpatialBvhNode
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        uint32_t FirstOrEscape = 0;
        uint32_t PrimitiveCount = 0;
    };

    struct SpatialBvhTree
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        std::vector<SpatialBvhNode> Nodes;
        std::vector<uint32_t> References;
        uint64_t SpatialSplits = 0;
    };

    bool BuildSpatialBvh(
        const std::vector<SpatialBvhPrimitive>& primitives,
        const SpatialBvhOptions& options,
        const std::function<bool()>& cancelled,
        SpatialBvhTree& tree,
        std::string& error,
        bool* outCancelled = nullptr);

    bool BuildSpatialBvhFromGeometry(
        const SceneGeometry& geometry,
        const SpatialBvhOptions& options,
        const std::function<bool()>& cancelled,
        SpatialBvhTree& tree,
        std::string& error,
        bool* outCancelled = nullptr);

    struct KdTreePrimitive
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        uint32_t Reference = 0;
    };

    struct KdTreeOptions
    {
        uint32_t MaxDepth = 48;
        uint32_t LeafPrimitiveLimit = 8;
        uint64_t ReferenceMultiplier = 8;
        uint64_t MaxNodes = std::numeric_limits<uint32_t>::max();
        bool ExpandRootOutward = false;
        TreeChildLayout Layout = TreeChildLayout::PreorderRightChild;
    };

    struct KdTreeNode
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        float SplitPosition = 0.0f;
        uint32_t SplitAxis = 3;
        uint32_t ChildIndex = 0;
        uint32_t FirstReference = 0;
        uint32_t PrimitiveCount = 0;
    };

    struct KdTreeOutput
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        std::vector<KdTreeNode> Nodes;
        std::vector<uint32_t> References;
    };

    bool BuildKdTree(
        const std::vector<KdTreePrimitive>& primitives,
        const KdTreeOptions& options,
        const std::function<bool()>& cancelled,
        KdTreeOutput& tree,
        std::string& error,
        bool* outCancelled = nullptr);

    bool BuildKdTreeFromGeometry(
        const SceneGeometry& geometry,
        const KdTreeOptions& options,
        const std::function<bool()>& cancelled,
        KdTreeOutput& tree,
        std::string& error,
        bool* outCancelled = nullptr);

    struct BihPrimitive
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        uint32_t Reference = 0;
    };

    struct BihOptions
    {
        uint32_t MaxDepth = 48;
        uint32_t LeafPrimitiveLimit = 8;
        uint64_t MaxNodes = std::numeric_limits<uint32_t>::max();
        bool ExpandRootOutward = false;
        TreeChildLayout Layout = TreeChildLayout::PreorderRightChild;
    };

    struct BihNode
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        float LeftMaximum = 0.0f;
        float RightMinimum = 0.0f;
        uint32_t Axis = 3;
        uint32_t ChildIndex = 0;
        uint32_t FirstReference = 0;
        uint32_t PrimitiveCount = 0;
    };

    struct BihOutput
    {
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        std::vector<BihNode> Nodes;
        std::vector<uint32_t> References;
    };

    bool BuildBih(
        const std::vector<BihPrimitive>& primitives,
        const BihOptions& options,
        const std::function<bool()>& cancelled,
        BihOutput& tree,
        std::string& error,
        bool* outCancelled = nullptr);

    bool BuildBihFromGeometry(
        const SceneGeometry& geometry,
        const BihOptions& options,
        const std::function<bool()>& cancelled,
        BihOutput& tree,
        std::string& error,
        bool* outCancelled = nullptr);

    struct InstancingLimits
    {
        uint64_t MaxInstances = std::numeric_limits<uint32_t>::max() / 2 - 1;
        uint64_t MaxGeometries = std::numeric_limits<uint32_t>::max() / 2 - 1;
        uint64_t MaxLocalPrimitives = (uint64_t{1} << 31) - 1;
        uint64_t MaxLocalTriangles = std::numeric_limits<uint32_t>::max();
        uint64_t MaxHardwareSubInstances = std::numeric_limits<uint64_t>::max();
        bool ValidateGeometryAttributes = false;

        static InstancingLimits ForCpu()
        {
            InstancingLimits limits;
            limits.MaxLocalPrimitives = InvalidRayPrimitiveIndex;
            return limits;
        }
        static InstancingLimits ForCuda()
        {
            return InstancingLimits{};
        }
        static InstancingLimits ForCompute()
        {
            return InstancingLimits{};
        }
        static InstancingLimits ForMetal()
        {
            InstancingLimits limits;
            limits.MaxGeometries = std::numeric_limits<uint32_t>::max();
            limits.ValidateGeometryAttributes = true;
            return limits;
        }
        static InstancingLimits ForDxr()
        {
            InstancingLimits limits;
            limits.MaxInstances = (uint64_t{1} << 24) - 1;
            limits.MaxGeometries = std::numeric_limits<uint32_t>::max();
            limits.MaxLocalPrimitives = InvalidRayPrimitiveIndex - 1;
            limits.MaxLocalTriangles = std::numeric_limits<uint32_t>::max() / 3;
            limits.MaxHardwareSubInstances = uint64_t{1} << 24;
            return limits;
        }
    };

    struct InstancingObjectInfo
    {
        const SceneGeometry* Geometry = nullptr;
        std::array<double, 3> RestMinimum{};
        std::array<double, 3> RestMaximum{};
        uint32_t TriangleCount = 0;
        uint32_t SphereCount = 0;
    };

    struct InstancingRecord
    {
        std::array<double, 12> Inverse{};
        std::array<float, 12> Transform{};
        std::array<double, 3> WorldMinimumDouble{};
        std::array<double, 3> WorldMaximumDouble{};
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        MotionData::RigidMotion Motion{};
        uint32_t ObjectIndex = 0;
        uint32_t FirstPrimitive = 0;
        uint32_t Placement = 0;
    };

    struct InstancingNode
    {
        std::array<double, 3> MinimumDouble{};
        std::array<double, 3> MaximumDouble{};
        std::array<float, 3> Minimum{};
        std::array<float, 3> Maximum{};
        uint32_t FirstOrEscape = 0;
        uint32_t Count = 0;
    };

    struct InstancingHierarchy
    {
        std::vector<InstancingObjectInfo> Objects;
        std::vector<InstancingRecord> Records;
        std::vector<InstancingNode> Nodes;
        bool BoundedTransforms = true;
    };

    bool ValidateInstancing(
        const Scene& scene,
        const InstancingLimits& limits,
        std::string& error);

    bool BuildInstancing(
        const Scene& scene,
        const InstancingLimits& limits,
        const std::function<bool()>& cancelled,
        InstancingHierarchy& output,
        std::string& error,
        bool* outCancelled = nullptr);

    struct PointGiSurfel
    {
        Float3 Position{};
        Float3 GeometricNormal{};
        Float3 ShadingNormal{};
        Float3 Color{};
        Float2 TexCoord{};
        uint32_t Material = 0;
        uint32_t Primitive = 0;
        uint32_t Patch = 0;
        uint32_t HasTexCoord = 1;
        double Area = 0.0;
        double Radius = 0.0;
        double RadiusSquared = 0.0;
    };

    struct PointGiNode
    {
        std::array<double, 3> Minimum{};
        std::array<double, 3> Maximum{};
        uint32_t Begin = 0;
        uint32_t Count = 0;
        uint32_t Left = 0xffffffffu;
        uint32_t Right = 0xffffffffu;
        uint32_t Escape = 0;
    };

    struct PointGiGeometryOutput
    {
        std::vector<PointGiSurfel> Surfels;
        std::vector<PointGiNode> Nodes;
        std::vector<uint32_t> Indices;
    };

    bool BuildPointGiGeometry(
        const Scene& scene,
        const PointGiOptions& options,
        const InstancingLimits& limits,
        const std::function<bool()>& cancelled,
        PointGiGeometryOutput& output,
        std::string& error);
}
