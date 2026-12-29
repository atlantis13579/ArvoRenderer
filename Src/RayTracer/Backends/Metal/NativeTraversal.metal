// Metal supplies the candidate set. Non-opaque geometry keeps coverage,
// open intervals, transformed normals and tie breaking identical to the BLAS.
bool IntersectNative(ObjectGeometry object, RayData source, bool anyHit, thread HitData& hit,
                     thread uint2& tests)
{
    raytracing::ray ray;
    ray.origin = source.Origin;
    ray.direction = source.Direction;
    ray.min_distance = source.MinimumDistance;
    ray.max_distance = min(hit.Distance, source.MaximumDistance);
    raytracing::intersection_params params;
    raytracing::intersection_query<raytracing::triangle_data> query(ray, object.Native->Structure, params);
    hit.PrimitiveIndex = InvalidPrimitiveIndex;
    while (query.next())
    {
        const uint index = query.get_candidate_primitive_id();
        const bool triangle = query.get_candidate_intersection_type() == raytracing::intersection_type::triangle;
        const uint primitive = triangle ? index : object.TriangleCount + index;
        IncrementCounter(tests);
        HitData candidate = hit;
        const bool covered = triangle
            ? IntersectTriangle(object.Triangles[index], object.Surface, source, candidate)
            : IntersectSphere(object.Spheres[index], object.Surface, source, candidate);
        if (!covered || candidate.Distance > hit.Distance ||
            (candidate.Distance == hit.Distance && primitive >= hit.PrimitiveIndex))
        {
            continue;
        }
        candidate.PrimitiveIndex = primitive;
        hit = candidate;
        if (anyHit)
        {
            query.abort();
            return true;
        }
        if (triangle)
        {
            query.commit_triangle_intersection();
        }
        else
        {
            query.commit_bounding_box_intersection(candidate.Distance);
        }
    }
    return hit.PrimitiveIndex != InvalidPrimitiveIndex;
}
