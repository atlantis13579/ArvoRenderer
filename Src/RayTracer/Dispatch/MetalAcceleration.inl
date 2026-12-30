// Included in MetalRayTracingRHI::Impl. The serial Metal queue owns the scene
// and the indirect resources referenced by its Tier 2 argument buffer.
bool NativeTraversal = false;
mutable Buffer NativeObjects;
mutable std::vector<id> NativeStructures;

void ConfigureTraversal(MTLCompileOptions* options) const
{
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *))
    {
        if (NativeTraversal)
        {
            options.languageVersion = MTLLanguageVersion3_0;
            options.preprocessorMacros = @{ @"ARVO_METAL_RT" : @1 };
        }
    }
#endif
}

void ReleaseNativeStructures() const
{
    NativeObjects.Reset();
    for (id structure : NativeStructures)
    {
        ReleaseObject(structure);
    }
    NativeStructures.clear();
}

void BindNativeStructures(id<MTLComputeCommandEncoder> encoder) const
{
    if (!NativeTraversal)
    {
        return;
    }
    if (NativeObjects.Handle)
    {
        [encoder setBuffer:NativeObjects.Handle offset:0 atIndex:30];
        for (id structure : NativeStructures)
        {
            [encoder useResource:structure usage:MTLResourceUsageRead];
        }
    }
    else
    {
        // A null resource ID selects the original software traversal.
        const uint64_t empty = 0;
        [encoder setBytes:&empty length:sizeof(empty) atIndex:30];
    }
}

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
bool BuildNativeStructures(const std::vector<const SceneGeometry*>& objects,
                           const Detail::CancellationProbe& cancellation) const API_AVAILABLE(macos(14.0))
{
    std::string error;
    std::vector<MTLResourceID> handles;
    handles.reserve(objects.size());
    id<MTLCommandBuffer> commands = [CommandQueue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
    if (!encoder)
    {
        return false;
    }
    for (const SceneGeometry* geometry : objects)
    {
        if (cancellation())
        {
            break;
        }
        NSMutableArray* descriptors = [NSMutableArray arrayWithCapacity:2];
        Buffer triangles, spheres;
        if (!geometry->Triangles.empty())
        {
            std::vector<Float3> vertices;
            vertices.reserve(3 * geometry->Triangles.size());
            for (const Triangle& t : geometry->Triangles)
            {
                vertices.push_back(t.Position0);
                vertices.push_back(t.Position1);
                vertices.push_back(t.Position2);
            }
            if (!CreateVectorBuffer(triangles, vertices, "Metal RT vertices", error))
            {
                break;
            }
            MTLAccelerationStructureTriangleGeometryDescriptor* descriptor =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            descriptor.vertexBuffer = triangles.Handle;
            descriptor.vertexStride = sizeof(Float3);
            descriptor.triangleCount = geometry->Triangles.size();
            descriptor.opaque = NO;
            [descriptors addObject:descriptor];
        }
        if (!geometry->Spheres.empty())
        {
            std::vector<MTLAxisAlignedBoundingBox> bounds;
            bounds.reserve(geometry->Spheres.size());
            const float finiteLimit = std::numeric_limits<float>::max();
            for (const Sphere& sphere : geometry->Spheres)
            {
                const Float3& c = sphere.Center;
                const double r = static_cast<double>(sphere.Radius);
                MTLAxisAlignedBoundingBox box{};
                box.min = MTLPackedFloat3Make(
                    std::nextafter(static_cast<float>(static_cast<double>(c.X) - r), -finiteLimit),
                    std::nextafter(static_cast<float>(static_cast<double>(c.Y) - r), -finiteLimit),
                    std::nextafter(static_cast<float>(static_cast<double>(c.Z) - r), -finiteLimit));
                box.max = MTLPackedFloat3Make(
                    std::nextafter(static_cast<float>(static_cast<double>(c.X) + r), finiteLimit),
                    std::nextafter(static_cast<float>(static_cast<double>(c.Y) + r), finiteLimit),
                    std::nextafter(static_cast<float>(static_cast<double>(c.Z) + r), finiteLimit));
                bounds.push_back(box);
            }
            if (!CreateVectorBuffer(spheres, bounds, "Metal RT bounds", error))
            {
                break;
            }
            MTLAccelerationStructureBoundingBoxGeometryDescriptor* descriptor =
                [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
            descriptor.boundingBoxBuffer = spheres.Handle;
            descriptor.boundingBoxStride = sizeof(MTLAxisAlignedBoundingBox);
            descriptor.boundingBoxCount = bounds.size();
            descriptor.opaque = NO;
            [descriptors addObject:descriptor];
        }
        if (!descriptors.count)
        {
            break;
        }
        MTLPrimitiveAccelerationStructureDescriptor* descriptor =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        descriptor.geometryDescriptors = descriptors;
        const MTLAccelerationStructureSizes sizes = [Device accelerationStructureSizesWithDescriptor:descriptor];
        id<MTLAccelerationStructure> structure = [Device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        if (!structure)
        {
            break;
        }
        NativeStructures.push_back(structure);
        id<MTLBuffer> scratch = [Device newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 1)
                                                   options:MTLResourceStorageModePrivate];
        if (!scratch)
        {
            break;
        }
        [encoder buildAccelerationStructure:structure descriptor:descriptor scratchBuffer:scratch scratchBufferOffset:0];
        ReleaseObject(scratch);
        handles.push_back(structure.gpuResourceID);
    }
    [encoder endEncoding];
    if (handles.size() != objects.size() || cancellation())
    {
        return false;
    }
    return CommitAndWait(commands, "Metal RT acceleration build", cancellation, error)
        && CreateVectorBuffer(NativeObjects, handles, "Metal RT objects", error);
}
#endif
