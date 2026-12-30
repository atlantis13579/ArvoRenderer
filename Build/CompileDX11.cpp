#include "Renderer/DX11Shading.h"
#include "Renderer/RealtimeShader.h"
#include <chrono>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#define NOMINMAX
#include <Windows.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

// Compile DX11 HLSL during the build into an embedded bytecode header.
extern "C" __declspec(dllexport) int CompileDX11(const wchar_t* outputPath, int debug)
try
{
    if (outputPath == nullptr || *outputPath == L'\0')
    {
        throw std::runtime_error("Missing DX11 output header path");
    }
    namespace R = Arvo::Renderer;
    std::string source;
    std::string error;
    if (!R::BuildDX11ShaderSource(source, error))
    {
        throw std::runtime_error(error);
    }
    UINT flags = D3DCOMPILE_ENABLE_STRICTNESS;
    if (debug != 0)
    {
        flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
    }
    else
    {
        flags |= D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_WARNINGS_ARE_ERRORS;
    }
    struct Stage
    {
        R::RealtimeShaderStage Id;
        const char* Name;
        const char* Target;
    };
    const Stage stages[] = {
        {R::RealtimeShaderStage::Vertex, "Vertex", "vs_5_0"},
        {R::RealtimeShaderStage::Fragment, "Fragment", "ps_5_0"},
        {R::RealtimeShaderStage::Shadow, "Shadow", "ps_5_0"},
        {R::RealtimeShaderStage::Outline, "Outline", "ps_5_0"}};
    std::ostringstream header;
    header << "// Built from the independent DX11 source. Do not edit.\n#pragma once\n"
              "namespace Arvo::Renderer::DX11Shaders\n{\n";
    constexpr size_t BytesPerLine = 16;
    for (const Stage& stage : stages)
    {
        const Arvo::Renderer::RealtimeShaderStageEntry* entry = R::BuiltinRealtimeShader().Program.FindStage(stage.Id);
        Microsoft::WRL::ComPtr<ID3DBlob> bytecode;
        Microsoft::WRL::ComPtr<ID3DBlob> diagnostics;
        const std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
        if (FAILED(D3DCompile(source.data(), source.size(), "ArvoDX11.hlsl", nullptr, nullptr,
                             entry->HLSL.c_str(), stage.Target, flags, 0, &bytecode, &diagnostics)))
        {
            throw std::runtime_error(diagnostics ? static_cast<const char*>(diagnostics->GetBufferPointer())
                                                 : "DX11 shader compilation failed");
        }
        if (diagnostics)
        {
            std::cerr << static_cast<const char*>(diagnostics->GetBufferPointer());
        }
        header << "inline constexpr unsigned char " << stage.Name << "[] = {\n";
        const unsigned char* bytes = static_cast<const unsigned char*>(bytecode->GetBufferPointer());
        for (size_t index = 0; index < bytecode->GetBufferSize(); ++index)
        {
            header << "0x" << std::hex << std::setfill('0') << std::setw(2) << unsigned(bytes[index]) << ',';
            if ((index + 1) % BytesPerLine == 0)
            {
                header << '\n';
            }
        }
        header << "\n};\n";
        std::cout << entry->HLSL << ": " << std::dec << bytecode->GetBufferSize() << " bytes, "
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()
                  << " ms\n";
    }
    header << "}\n";
    const std::filesystem::path destination = std::filesystem::absolute(outputPath);
    std::filesystem::create_directories(destination.parent_path());
    std::filesystem::path temporary = destination;
    temporary += ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output << header.str();
        output.close();
        if (!output)
        {
            throw std::runtime_error("Could not write the DX11 bytecode header");
        }
    }
    if (!MoveFileExW(temporary.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    {
        throw std::runtime_error("Could not publish the DX11 bytecode header");
    }
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}

int wmain(int argc, wchar_t** argv)
{
    if (argc != 3 || (std::wcscmp(argv[2], L"0") != 0 && std::wcscmp(argv[2], L"1") != 0))
    {
        std::cerr << "Usage: ArvoShaderCompiler <output-header> <debug:0|1>\n";
        return 1;
    }
    return CompileDX11(argv[1], argv[2][0] == L'1' ? 1 : 0);
}
