#include "MotionInterpolation.cu"
#include "MotionInstancing.cu"
#if defined(ARVO_OPTIX)
#include "OptixTraversal.cu"
#endif
    // Mechanical selection only; each accelerator owns its traversal algorithm.
    constexpr unsigned int BvhAcceleration = 0u;
    constexpr unsigned int KdTreeAcceleration = 1u;
    constexpr unsigned int BihAcceleration = 2u;

    __device__ bool IntersectGeometry(
        const PackedAccelerationNode* nodes,
        const PackedPrimitiveRef* primitiveRefs,
        const PackedTriangle* triangles,
        const PackedSphere* spheres,
        const FrameConstants& constants,
        const Ray& ray,
        bool anyHit,
        Hit& hit,
        unsigned long long& primitiveTests, float sceneTime = 0, unsigned objectIndex = 0)
    {
#if defined(ARVO_OBSERVE_PATH_TIME)
        ARVO_OBSERVE_PATH_TIME(sceneTime, anyHit, false);
#endif
#if defined(ARVO_OPTIX)
        return IntersectOptix(nodes, primitiveRefs, triangles, spheres, constants, ray, anyHit, hit,
                              primitiveTests, objectIndex);
#else
        if (constants.Acceleration == BvhAcceleration)
            return IntersectBvh(nodes, primitiveRefs, triangles, spheres, constants,
                ray, anyHit, hit, primitiveTests);
        if (constants.Acceleration == KdTreeAcceleration)
            return IntersectKdTree(nodes, primitiveRefs, triangles, spheres, constants,
                ray, anyHit, hit, primitiveTests);
        if (constants.Acceleration == BihAcceleration)
            return IntersectBih(nodes, primitiveRefs, triangles, spheres, constants,
                ray, anyHit, hit, primitiveTests);
        hit.PrimitiveIndex = InvalidPrimitiveIndex;
        return false;
#endif
    }

#include "Instancing.cu"

#if defined(ARVO_OPTIX)
    // A single continuation keeps OptiX from duplicating the entire instance
    // walker and surface evaluation at every bounce and visibility call site.
    extern "C" __device__ unsigned __continuation_callable__intersect(
        const PackedAccelerationNode* nodes, const PackedPrimitiveRef* references,
        const PackedTriangle* triangles, const PackedSphere* spheres, const FrameConstants* scene,
        const Ray* source, unsigned visibility, Hit* result, unsigned long long* counters, float sceneTime)
    {
        if (scene->InstanceNodeCount != 0)
        {
            return IntersectInstances(nodes, references, triangles, spheres, *scene, *source,
                                      visibility != 0, *result, *counters, sceneTime);
        }
        return IntersectGeometry(nodes, references, triangles, spheres, *scene, *source,
                                 visibility != 0, *result, *counters, sceneTime);
    }
#endif

    __device__ bool IntersectScene(
        const PackedAccelerationNode* nodes, const PackedPrimitiveRef* references,
        const PackedTriangle* triangles, const PackedSphere* spheres, const FrameConstants& constants,
        const Ray& ray, bool anyHit, Hit& hit, unsigned long long& tests, float sceneTime = 0)
    {
#if defined(ARVO_OBSERVE_PATH_TIME)
        ARVO_OBSERVE_PATH_TIME(sceneTime, anyHit, true);
#endif
#if defined(ARVO_OPTIX)
        return optixContinuationCall<unsigned>(0, nodes, references, triangles, spheres, &constants,
                                                &ray, unsigned(anyHit), &hit, &tests, sceneTime) != 0;
#else
        if (constants.InstanceNodeCount != 0)
            return IntersectInstances(nodes, references, triangles, spheres, constants, ray, anyHit, hit, tests, sceneTime);
        return IntersectGeometry(nodes, references, triangles, spheres, constants, ray, anyHit, hit, tests, sceneTime);
#endif
    }
