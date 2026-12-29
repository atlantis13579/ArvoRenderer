// One link per bounce. At depth d a transmitted branch writes slot d;
// deferred Whitted siblings refer only to slots at shallower depths.
// Parent values 0..32 count exits from solids containing the origin.
// Higher values refer to the saved link at depth (parent - 33).
struct InteriorLayers
{
    unsigned Material[33];
    unsigned Parent[33];
};
__device__ bool CrossInterior(InteriorLayers& layers, unsigned& current, unsigned& parent,
                   unsigned depth, bool entering, unsigned boundary)
{
    if (entering)
    {
        layers.Material[depth] = current;
        layers.Parent[depth] = parent;
        parent = depth + 33u;
        current = boundary;
    }
    else if (parent >= 33u)
    {
        const unsigned slot = parent - 33u;
        current = layers.Material[slot];
        parent = layers.Parent[slot];
    }
    else
    {
        current = ~0u;
        return true;
    }
    return false;
}

// A deterministic connection on the outside of a back face must use
// the enclosing layer without consuming the continuation's stack.
__device__ unsigned CameraParent(const InteriorLayers& layers, unsigned parent, const unsigned* cameraParents)
{
    if (parent >= 33u)
    {
        return layers.Material[parent - 33u];
    }
    if (parent < 32u)
    {
        return cameraParents[parent];
    }
    return ~0u;
}

__device__ void CrossCameraInterior(InteriorLayers& layers, unsigned& current, unsigned& parent,
                         unsigned depth, bool entering, unsigned boundary,
                         const unsigned* cameraParents)
{
    if (CrossInterior(layers, current, parent, depth, entering, boundary) && parent < 32u)
    {
        current = cameraParents[parent];
        ++parent;
    }
}
