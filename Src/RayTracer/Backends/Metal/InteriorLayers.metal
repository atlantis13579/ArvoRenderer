// One link per bounce. At depth d a transmitted branch writes slot d;
// deferred Whitted siblings refer only to slots at shallower depths.
// Parent values 0..32 count exits from solids containing the origin.
// Higher values refer to the saved link at depth (parent - 33).
struct InteriorLayers
{
    uint Material[33];
    uint Parent[33];
};
bool CrossInterior(thread InteriorLayers& layers, thread uint& current, thread uint& parent,
                   uint depth, bool entering, uint boundary)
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
        const uint slot = parent - 33u;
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
uint CameraParent(thread const InteriorLayers& layers, uint parent, constant uint* cameraParents)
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

void CrossCameraInterior(thread InteriorLayers& layers, thread uint& current, thread uint& parent,
                         uint depth, bool entering, uint boundary,
                         constant uint* cameraParents)
{
    if (CrossInterior(layers, current, parent, depth, entering, boundary) && parent < 32u)
    {
        current = cameraParents[parent];
        ++parent;
    }
}
