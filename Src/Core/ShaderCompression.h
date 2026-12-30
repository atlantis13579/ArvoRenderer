#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace Arvo::Core
{
    inline constexpr std::size_t CompressedShaderHeaderBytes = 12;

    inline std::uint32_t ReadLittleEndian32(const unsigned char* bytes) noexcept
    {
        return static_cast<std::uint32_t>(bytes[0])
            | (static_cast<std::uint32_t>(bytes[1]) << 8u)
            | (static_cast<std::uint32_t>(bytes[2]) << 16u)
            | (static_cast<std::uint32_t>(bytes[3]) << 24u);
    }

    inline bool HasCompressedShaderMagic(const unsigned char* data) noexcept
    {
        if (data == nullptr)
        {
            return false;
        }
        return data[0] == 'A' && data[1] == 'R' && data[2] == 'V' && data[3] == 'Z';
    }

    inline void DecompressLz4Block(
        const unsigned char* source,
        std::size_t compressedBytes,
        unsigned char* destination,
        std::size_t uncompressedBytes)
    {
        std::size_t srcOffset = 0;
        std::size_t dstOffset = 0;
        while (srcOffset < compressedBytes)
        {
            const unsigned int token = source[srcOffset];
            ++srcOffset;

            std::size_t literalLength = static_cast<std::size_t>(token >> 4u);
            if (literalLength == 15u)
            {
                while (true)
                {
                    if (srcOffset >= compressedBytes)
                    {
                        throw std::runtime_error("Corrupt compressed shader literal length.");
                    }
                    const unsigned int extra = source[srcOffset];
                    ++srcOffset;
                    literalLength += extra;
                    if (extra != 255u)
                    {
                        break;
                    }
                }
            }

            if (literalLength > compressedBytes - srcOffset || literalLength > uncompressedBytes - dstOffset)
            {
                throw std::runtime_error("Corrupt compressed shader literal range.");
            }
            if (literalLength > 0u)
            {
                std::memcpy(destination + dstOffset, source + srcOffset, literalLength);
                srcOffset += literalLength;
                dstOffset += literalLength;
            }

            if (srcOffset >= compressedBytes)
            {
                break;
            }

            if (compressedBytes - srcOffset < 2u)
            {
                throw std::runtime_error("Corrupt compressed shader match offset.");
            }
            const std::size_t matchOffset =
                static_cast<std::size_t>(source[srcOffset])
                | (static_cast<std::size_t>(source[srcOffset + 1u]) << 8u);
            srcOffset += 2u;
            if (matchOffset == 0u || matchOffset > dstOffset)
            {
                throw std::runtime_error("Invalid compressed shader back-reference offset.");
            }

            std::size_t matchLength = static_cast<std::size_t>(token & 0x0Fu) + 4u;
            if ((token & 0x0Fu) == 15u)
            {
                while (true)
                {
                    if (srcOffset >= compressedBytes)
                    {
                        throw std::runtime_error("Corrupt compressed shader match length.");
                    }
                    const unsigned int extra = source[srcOffset];
                    ++srcOffset;
                    matchLength += extra;
                    if (extra != 255u)
                    {
                        break;
                    }
                }
            }

            if (matchLength > uncompressedBytes - dstOffset)
            {
                throw std::runtime_error("Corrupt compressed shader match range.");
            }
            for (std::size_t index = 0; index < matchLength; ++index)
            {
                destination[dstOffset] = destination[dstOffset - matchOffset];
                ++dstOffset;
            }
        }

        if (dstOffset != uncompressedBytes)
        {
            throw std::runtime_error("Compressed shader decoded size mismatch.");
        }
    }

    inline std::vector<unsigned char> DecodeEmbeddedBlob(
        const unsigned char* data,
        std::size_t size)
    {
        if (data == nullptr || size == 0u)
        {
            return {};
        }
        if (size >= CompressedShaderHeaderBytes && HasCompressedShaderMagic(data))
        {
            const std::size_t compressedBytes = ReadLittleEndian32(data + 4u);
            const std::size_t uncompressedBytes = ReadLittleEndian32(data + 8u);
            if (CompressedShaderHeaderBytes + compressedBytes <= size)
            {
                std::vector<unsigned char> output(uncompressedBytes);
                if (uncompressedBytes > 0u)
                {
                    DecompressLz4Block(
                        data + CompressedShaderHeaderBytes,
                        compressedBytes,
                        output.data(),
                        uncompressedBytes);
                }
                return output;
            }
        }
        return std::vector<unsigned char>(data, data + size);
    }

    inline std::string DecodeEmbeddedText(const unsigned char* data)
    {
        if (data == nullptr)
        {
            return {};
        }
        if (HasCompressedShaderMagic(data))
        {
            const std::size_t compressedBytes = ReadLittleEndian32(data + 4u);
            const std::size_t uncompressedBytes = ReadLittleEndian32(data + 8u);
            std::string output(uncompressedBytes, '\0');
            if (uncompressedBytes > 0u)
            {
                DecompressLz4Block(
                    data + CompressedShaderHeaderBytes,
                    compressedBytes,
                    reinterpret_cast<unsigned char*>(output.data()),
                    uncompressedBytes);
            }
            return output;
        }
        return std::string(reinterpret_cast<const char*>(data));
    }
} // namespace Arvo::Core
