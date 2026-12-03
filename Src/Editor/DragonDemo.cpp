#include "Editor/Demos.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace Arvo::Editor
{
namespace
{
constexpr float DragonLength = 1.7f, DragonSpacing = 2.25f, FloorClearance = 0.04f;
// Keep the scan's smallest nonzero faces above native float geometry thresholds.
// Scale the entire optical scene, including interior scattering distances.
constexpr float WorldUnitsPerMeter = 10;
constexpr float GlassIndex = 1.5f, FrostedSlope = 0.14f;
constexpr float WaterIndex = 1.333f, WaterHeight = 0.68f, WaterBottom = 0.025f;
constexpr float WaterLeft = -1.1f, WaterRight = 1.1f, WaterBack = 1.05f, WaterFront = 2.75f;
constexpr unsigned WaterColumns = 48, WaterRows = 40;
constexpr float FrontRowOffsetX = 1.15f, FrontRowZ = 1.9f;
constexpr const char* WaterMaterialName = "Clear water";
constexpr const char* BathingDragonMaterialName = "Bathing dragon";
constexpr const char* WaterNodeName = "Water pool";
constexpr float JadeMeanFreePath = 0.18f, JadeAlbedoScale = 0.98f, JadeAnisotropy = 0.2f;
constexpr float RoomWidth = 9, RoomDepth = 6, RoomHeight = 3.6f;
constexpr float CeilingLightRadiance = 1;
constexpr Color CeilingLightColor{1, 0.96f, 0.9f, 1};
constexpr float PoolLightWidth = 0.55f, PoolLightHeight = 3.45f, PoolLightRadiance = 16;
constexpr Color PoolLightColor{0.8f, 0.9f, 1, 1};
constexpr unsigned FloorColumns = 12, FloorRows = 8;
constexpr Color FloorIvory{0.82f, 0.84f, 0.87f, 1};
constexpr Color FloorSlate{0.26f, 0.31f, 0.38f, 1};
constexpr Color LeftWallRed{0.63f, 0.065f, 0.05f, 1};
constexpr Color RightWallGreen{0.14f, 0.45f, 0.091f, 1};
constexpr unsigned BackdropPanels = 6;
constexpr Color BackdropBlue{0.18f, 0.38f, 0.65f, 1};
constexpr Color BackdropAmber{0.8f, 0.54f, 0.25f, 1};
constexpr Float3 CameraPosition{0, 3.8f, 8.3f}, CameraTarget{0, 0.8f, 0};
constexpr float CameraVerticalFieldOfView = 45;
constexpr std::array<const char*, 3> DielectricDragonMaterials{
    "Clear glass", "Frosted glass", "Jade scattering"};

Float3 WorldPosition(Float3 meters)
{
    return {meters.X * WorldUnitsPerMeter, meters.Y * WorldUnitsPerMeter, meters.Z * WorldUnitsPerMeter};
}

Material DiffuseMaterial(const char* name, Color color)
{
    Material result;
    result.Name = name;
    result.Diffuse = color;
    result.Scattering.Model = RayTracing::MaterialModel::Diffuse;
    return result;
}

void Quad(MeshAsset& mesh, const std::array<Float3, 4>& corners, Float3 normal, const char* material)
{
    const uint32_t firstVertex = static_cast<uint32_t>(mesh.Vertices.size());
    const uint32_t firstIndex = static_cast<uint32_t>(mesh.Indices.size());
    for (const Arvo::Editor::Float3& position : corners)
    {
        Vertex vertex;
        vertex.Position = position;
        vertex.Normal = normal;
        mesh.Vertices.push_back(vertex);
    }
    for (const uint32_t corner : {0u, 1u, 2u, 0u, 2u, 3u})
        mesh.Indices.push_back(firstVertex + corner);
    mesh.Sections.push_back({material, firstIndex, static_cast<uint32_t>(mesh.Indices.size()) - firstIndex});
}
struct WaterWave
{
    float X, Z, Amplitude, Frequency, Speed;
};
constexpr std::array<WaterWave, 5> WaterWaves{{
    {0.94f, 0.34f, 0.013f, 13.1f, 1.7f},
    {-0.48f, 0.88f, 0.010f, 19.7f, 2.3f},
    {0.17f, -0.98f, 0.008f, 26.4f, 3.1f},
    {0.72f, -0.69f, 0.006f, 34.2f, 3.8f},
    {-0.86f, -0.51f, 0.004f, 41.5f, 4.6f}}};

float WaterWavePhase(uint32_t index)
{
    uint32_t value = 0x93ad6b57u ^ (index + 1) * 0x9e3779b9u;
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return float(value & 0xffffffu) * (6.283185307179586f / 16777216.0f);
}

Float3 WaterSurface(float x, float z, float seconds, Float3& normal)
{
    float height = WaterHeight, slopeX = 0, slopeZ = 0;
    for (size_t index = 0; index < WaterWaves.size(); ++index)
    {
        const WaterWave& wave = WaterWaves[index];
        const float phase = wave.Frequency * (wave.X * x + wave.Z * z) - wave.Speed * seconds +
                            WaterWavePhase(static_cast<uint32_t>(index));
        height += wave.Amplitude * std::sin(phase);
        const float slope = wave.Amplitude * wave.Frequency * std::cos(phase);
        slopeX += slope * wave.X;
        slopeZ += slope * wave.Z;
    }
    const float inverseLength = 1 / std::sqrt(1 + slopeX * slopeX + slopeZ * slopeZ);
    normal = {-slopeX * inverseLength, inverseLength, -slopeZ * inverseLength};
    return {x, height, z};
}

std::shared_ptr<MeshAsset> DragonWaterMesh(float seconds)
{
    std::shared_ptr<MeshAsset> mesh = std::make_shared<MeshAsset>();
    mesh->Name = WaterNodeName;
    mesh->Vertices.reserve((WaterColumns + 1) * (WaterRows + 1) +
                           8 * (WaterColumns + WaterRows) + 4);
    mesh->Indices.reserve(6 * WaterColumns * WaterRows + 12 * (WaterColumns + WaterRows) + 6);
    for (unsigned row = 0; row <= WaterRows; ++row)
    {
        const float z = WaterBack + (WaterFront - WaterBack) * float(row) / WaterRows;
        for (unsigned column = 0; column <= WaterColumns; ++column)
        {
            const float x = WaterLeft + (WaterRight - WaterLeft) * float(column) / WaterColumns;
            Float3 normal;
            Vertex vertex;
            vertex.Position = WorldPosition(WaterSurface(x, z, seconds, normal));
            vertex.Normal = normal;
            vertex.TexCoord = {float(column) / WaterColumns, float(row) / WaterRows};
            mesh->Vertices.push_back(vertex);
        }
    }
    for (unsigned row = 0; row < WaterRows; ++row)
    {
        for (unsigned column = 0; column < WaterColumns; ++column)
        {
            const uint32_t a = row * (WaterColumns + 1) + column;
            const uint32_t b = a + 1, c = a + WaterColumns + 1, d = c + 1;
            for (uint32_t corner : {a, c, d, a, d, b})
            {
                mesh->Indices.push_back(corner);
            }
        }
    }
    for (unsigned column = 0; column < WaterColumns; ++column)
    {
        const float x0 = WaterLeft + (WaterRight - WaterLeft) * float(column) / WaterColumns;
        const float x1 = WaterLeft + (WaterRight - WaterLeft) * float(column + 1) / WaterColumns;
        Float3 normal;
        const Float3 front0 = WaterSurface(x0, WaterFront, seconds, normal);
        const Float3 front1 = WaterSurface(x1, WaterFront, seconds, normal);
        const Float3 back0 = WaterSurface(x0, WaterBack, seconds, normal);
        const Float3 back1 = WaterSurface(x1, WaterBack, seconds, normal);
        Quad(*mesh, {{{x0, WaterBottom, WaterFront}, {x1, WaterBottom, WaterFront},
                      front1, front0}}, {0, 0, 1}, WaterMaterialName);
        Quad(*mesh, {{{x1, WaterBottom, WaterBack}, {x0, WaterBottom, WaterBack},
                      back0, back1}}, {0, 0, -1}, WaterMaterialName);
    }
    for (unsigned row = 0; row < WaterRows; ++row)
    {
        const float z0 = WaterBack + (WaterFront - WaterBack) * float(row) / WaterRows;
        const float z1 = WaterBack + (WaterFront - WaterBack) * float(row + 1) / WaterRows;
        Float3 normal;
        const Float3 left0 = WaterSurface(WaterLeft, z0, seconds, normal);
        const Float3 left1 = WaterSurface(WaterLeft, z1, seconds, normal);
        const Float3 right0 = WaterSurface(WaterRight, z0, seconds, normal);
        const Float3 right1 = WaterSurface(WaterRight, z1, seconds, normal);
        Quad(*mesh, {{{WaterLeft, WaterBottom, z0}, {WaterLeft, WaterBottom, z1},
                      left1, left0}}, {-1, 0, 0}, WaterMaterialName);
        Quad(*mesh, {{{WaterRight, WaterBottom, z1}, {WaterRight, WaterBottom, z0},
                      right0, right1}}, {1, 0, 0}, WaterMaterialName);
    }
    Quad(*mesh, {{{WaterLeft, WaterBottom, WaterBack}, {WaterRight, WaterBottom, WaterBack},
                  {WaterRight, WaterBottom, WaterFront}, {WaterLeft, WaterBottom, WaterFront}}},
         {0, -1, 0}, WaterMaterialName);
    mesh->Sections.clear();
    mesh->Sections.push_back({WaterMaterialName, 0, static_cast<uint32_t>(mesh->Indices.size())});
    const uint32_t topVertexCount = (WaterColumns + 1) * (WaterRows + 1);
    for (uint32_t index = topVertexCount; index < mesh->Vertices.size(); ++index)
    {
        mesh->Vertices[index].Position = WorldPosition(mesh->Vertices[index].Position);
    }
    return mesh;
}
}

void AnimateDragonWater(SceneSnapshot& scene, float seconds)
{
    if (scene.Demo != DemoId::StanfordDragon)
    {
        return;
    }
    for (SceneNode& node : scene.Nodes)
    {
        if (node.Name == WaterNodeName)
        {
            node.Mesh = DragonWaterMesh(seconds);
            return;
        }
    }
}

// The 87,130-triangle Stanford dragon is the mesh distributed with Sebastian
// Lague's Coding Adventure ray tracer. Preserve the downloaded OBJ; author only
// framing, lighting and materials here. See Contents/Scenes/Dragon/copyright.txt.
// Dielectric transmission uses Fresnel/Snell transport, not alpha blending.
// The jade object's closed boundary activates each offline backend's interior
// random walk. Preview adapters retain their own bounded approximations.
SceneSnapshot DemoCatalog::LoadDragonDemo(const std::filesystem::path& relativePath) const
{
    LoadedModel model = FileResourceLoader::LoadModel(ContentRoot_ / relativePath);
    if (model.Geometry.Meshes.size() != 1 || model.Geometry.Meshes.front().Vertices.empty())
        throw std::runtime_error("Dragon demo requires the single closed source mesh");
    Arvo::Editor::MeshAsset& source = model.Geometry.Meshes.front();
    Float3 low{INFINITY, INFINITY, INFINITY}, high{-INFINITY, -INFINITY, -INFINITY};
    for (const Arvo::Editor::Vertex& vertex : source.Vertices)
    {
        low.X = std::min(low.X, vertex.Position.X); high.X = std::max(high.X, vertex.Position.X);
        low.Y = std::min(low.Y, vertex.Position.Y); high.Y = std::max(high.Y, vertex.Position.Y);
        low.Z = std::min(low.Z, vertex.Position.Z); high.Z = std::max(high.Z, vertex.Position.Z);
    }
    const float extent = std::max({high.X - low.X, high.Y - low.Y, high.Z - low.Z});
    if (!(extent > 0))
        throw std::runtime_error("Dragon demo has empty bounds");
    const float scale = DragonLength * WorldUnitsPerMeter / extent;
    const float centerX = (low.X + high.X) / 2, centerZ = (low.Z + high.Z) / 2;
    for (Arvo::Editor::Vertex& vertex : source.Vertices)
    {
        const Arvo::Editor::Float3 p = vertex.Position, n = vertex.Normal;
        // A proper quarter turn exposes the long profile without mirroring the boundary.
        vertex.Position = {(p.Z - centerZ) * scale, (p.Y - low.Y) * scale + FloorClearance * WorldUnitsPerMeter,
                           -(p.X - centerX) * scale};
        vertex.Normal = {n.Z, n.Y, -n.X};
    }

    SceneSnapshot scene;
    scene.Demo = DemoId::StanfordDragon;
    scene.Revision = 1;
    const auto addDragon = [&](const Material& material, Float3 position, const std::string& name)
    {
        scene.Materials.push_back(material);
        std::shared_ptr<MeshAsset> mesh = std::make_shared<MeshAsset>(source);
        mesh->Name = name;
        for (MeshSection& section : mesh->Sections)
        {
            section.MaterialName = material.Name;
        }
        SceneNode node;
        node.Id = scene.Nodes.size() + 1;
        node.Name = mesh->Name;
        node.Mesh = std::move(mesh);
        node.LocalTransform.Translation = WorldPosition(position);
        scene.Nodes.push_back(std::move(node));
    };
    for (size_t index = 0; index < DielectricDragonMaterials.size(); ++index)
    {
        Material material;
        material.Name = DielectricDragonMaterials[index];
        material.Scattering.Model = RayTracing::MaterialModel::Dielectric;
        material.Scattering.MicrofacetSlope = index == 1 ? FrostedSlope : 0;
        material.Scattering.InteriorIndex = GlassIndex;
        if (index == 2)
        {
            material.Diffuse = {0.65f, 0.92f, 0.75f, 1};
            material.Scattering.SubsurfaceMeanFreePath = JadeMeanFreePath * WorldUnitsPerMeter;
            material.Scattering.SubsurfaceAlbedoScale = JadeAlbedoScale;
            material.Scattering.SubsurfaceAnisotropy = JadeAnisotropy;
        }
        const Float3 position = index == 1 ? Float3{-FrontRowOffsetX, 0, FrontRowZ} :
            Float3{(static_cast<float>(index) - 1) * DragonSpacing, 0, 0};
        addDragon(material, position, material.Name + " dragon");
    }
    Material mirror;
    mirror.Name = "Mirror metal";
    mirror.Scattering.Model = RayTracing::MaterialModel::Conductor;
    mirror.Scattering.ConductorIndex = {0.16f, 0.16f, 0.16f};
    mirror.Scattering.ConductorExtinction = {3.5f, 3.5f, 3.5f};
    addDragon(mirror, {0, 0, 0}, "Mirror metal dragon");
    addDragon(DiffuseMaterial(BathingDragonMaterialName, {0.64f, 0.33f, 0.14f, 1}),
        {FrontRowOffsetX, 0, FrontRowZ}, BathingDragonMaterialName);

    Material water;
    water.Name = WaterMaterialName;
    water.Scattering.Model = RayTracing::MaterialModel::Dielectric;
    water.Scattering.MicrofacetSlope = 0;
    water.Scattering.InteriorIndex = WaterIndex;
    water.Scattering.InteriorAbbeNumber = 55;
    water.Scattering.InteriorAbsorption = {0.04f, 0.012f, 0.0035f};
    scene.Materials.push_back(water);
    SceneNode waterNode;
    waterNode.Id = scene.Nodes.size() + 1;
    waterNode.Name = WaterNodeName;
    waterNode.Mesh = DragonWaterMesh(0);
    waterNode.LocalTransform.Translation.X = FrontRowOffsetX * WorldUnitsPerMeter;
    scene.Nodes.push_back(std::move(waterNode));

    scene.Materials.push_back(DiffuseMaterial("Ivory floor", FloorIvory));
    scene.Materials.push_back(DiffuseMaterial("Slate floor", FloorSlate));
    scene.Materials.push_back(DiffuseMaterial("Left wall red", LeftWallRed));
    scene.Materials.push_back(DiffuseMaterial("Right wall green", RightWallGreen));
    scene.Materials.push_back(DiffuseMaterial("Blue backdrop", BackdropBlue));
    scene.Materials.push_back(DiffuseMaterial("Amber backdrop", BackdropAmber));
    std::shared_ptr<MeshAsset> room = std::make_shared<MeshAsset>();
    room->Name = "Cornell room";
    const float halfWidth = RoomWidth / 2, halfDepth = RoomDepth / 2;
    // Leave the camera-facing side open; room faces and the emitting ceiling point inward.
    // Colored diffuse walls provide reflected color through glass and GI bounces.
    const float cellWidth = RoomWidth / FloorColumns, cellDepth = RoomDepth / FloorRows;
    for (unsigned row = 0; row < FloorRows; ++row)
        for (unsigned column = 0; column < FloorColumns; ++column)
        {
            const float x = column * cellWidth - halfWidth, z = row * cellDepth - halfDepth;
            Quad(*room, {{{x, 0, z}, {x, 0, z + cellDepth}, {x + cellWidth, 0, z + cellDepth},
                          {x + cellWidth, 0, z}}}, {0, 1, 0},
                 (column + row) % 2 ? "Slate floor" : "Ivory floor");
        }
    const float panelWidth = RoomWidth / BackdropPanels;
    for (unsigned panel = 0; panel < BackdropPanels; ++panel)
    {
        const float x = panel * panelWidth - halfWidth;
        Quad(*room, {{{x, 0, -halfDepth}, {x + panelWidth, 0, -halfDepth},
                      {x + panelWidth, RoomHeight, -halfDepth}, {x, RoomHeight, -halfDepth}}},
             {0, 0, 1}, panel % 2 ? "Amber backdrop" : "Blue backdrop");
    }
    Quad(*room, {{{-halfWidth, 0, halfDepth}, {-halfWidth, 0, -halfDepth},
                  {-halfWidth, RoomHeight, -halfDepth}, {-halfWidth, RoomHeight, halfDepth}}},
         {1, 0, 0}, "Left wall red");
    Quad(*room, {{{halfWidth, 0, -halfDepth}, {halfWidth, 0, halfDepth},
                  {halfWidth, RoomHeight, halfDepth}, {halfWidth, RoomHeight, -halfDepth}}},
         {-1, 0, 0}, "Right wall green");
    for (Arvo::Editor::Vertex& vertex : room->Vertices)
        vertex.Position = WorldPosition(vertex.Position);
    SceneNode enclosure;
    enclosure.Id = scene.Nodes.size() + 1;
    enclosure.Name = room->Name;
    enclosure.Mesh = std::move(room);
    scene.Nodes.push_back(std::move(enclosure));

    Arvo::Editor::Material emitterMaterial = DiffuseMaterial("Ceiling light", {0, 0, 0, 1});
    emitterMaterial.Emissive = {CeilingLightColor.R * CeilingLightRadiance,
                               CeilingLightColor.G * CeilingLightRadiance,
                               CeilingLightColor.B * CeilingLightRadiance, 1};
    emitterMaterial.SampledEmitter = true;
    scene.Materials.push_back(emitterMaterial);
    std::shared_ptr<MeshAsset> emitter = std::make_shared<MeshAsset>();
    emitter->Name = emitterMaterial.Name;
    Quad(*emitter, {{{-halfWidth, RoomHeight, -halfDepth}, {halfWidth, RoomHeight, -halfDepth},
                     {halfWidth, RoomHeight, halfDepth}, {-halfWidth, RoomHeight, halfDepth}}},
         {0, -1, 0}, emitterMaterial.Name.c_str());
    for (Arvo::Editor::Vertex& vertex : emitter->Vertices)
        vertex.Position = WorldPosition(vertex.Position);
    SceneNode ceilingLight;
    ceilingLight.Id = scene.Nodes.size() + 1;
    ceilingLight.Name = emitter->Name;
    ceilingLight.Mesh = std::move(emitter);
    scene.Nodes.push_back(std::move(ceilingLight));
    // The downward light's tangent runs along Z, so its local size is depth/width.
    // Match mesh emission to the sampled rectangle without counting it twice.
    scene.Lights.push_back({LightType::Area, {0, RoomHeight, 0}, {0, -1, 0}, CeilingLightColor,
                           CeilingLightRadiance * RoomWidth * RoomDepth,
                           {RoomDepth, RoomWidth}, true});

    Material poolEmitter = DiffuseMaterial("Pool caustic light", {0, 0, 0, 1});
    poolEmitter.Emissive = {PoolLightColor.R * PoolLightRadiance,
                            PoolLightColor.G * PoolLightRadiance,
                            PoolLightColor.B * PoolLightRadiance, 1};
    poolEmitter.SampledEmitter = true;
    scene.Materials.push_back(poolEmitter);
    std::shared_ptr<MeshAsset> poolLight = std::make_shared<MeshAsset>();
    poolLight->Name = poolEmitter.Name;
    const float halfPoolLight = PoolLightWidth * 0.5f;
    Quad(*poolLight, {{{FrontRowOffsetX - halfPoolLight, PoolLightHeight, FrontRowZ - halfPoolLight},
                       {FrontRowOffsetX + halfPoolLight, PoolLightHeight, FrontRowZ - halfPoolLight},
                       {FrontRowOffsetX + halfPoolLight, PoolLightHeight, FrontRowZ + halfPoolLight},
                       {FrontRowOffsetX - halfPoolLight, PoolLightHeight, FrontRowZ + halfPoolLight}}},
         {0, -1, 0}, poolEmitter.Name.c_str());
    for (Vertex& vertex : poolLight->Vertices)
    {
        vertex.Position = WorldPosition(vertex.Position);
    }
    SceneNode poolLightNode;
    poolLightNode.Id = scene.Nodes.size() + 1;
    poolLightNode.Name = poolEmitter.Name;
    poolLightNode.Mesh = std::move(poolLight);
    scene.Nodes.push_back(std::move(poolLightNode));
    scene.Lights.push_back({LightType::Area, {FrontRowOffsetX, PoolLightHeight, FrontRowZ}, {0, -1, 0},
                           PoolLightColor, PoolLightRadiance * PoolLightWidth * PoolLightWidth,
                           {PoolLightWidth, PoolLightWidth}, true});

    scene.SceneCamera.Position = WorldPosition(CameraPosition);
    scene.SceneCamera.Target = WorldPosition(CameraTarget);
    scene.SceneCamera.VerticalFieldOfViewDegrees = CameraVerticalFieldOfView;
    for (Arvo::Editor::Light& light : scene.Lights)
    {
        light.Position = WorldPosition(light.Position);
        light.AreaSize.X *= WorldUnitsPerMeter;
        light.AreaSize.Y *= WorldUnitsPerMeter;
        // Area-light intensity is area-integrated; preserve emitted radiance.
        light.Intensity *= WorldUnitsPerMeter * WorldUnitsPerMeter;
    }
    return scene;
}
} // namespace Arvo::Editor
