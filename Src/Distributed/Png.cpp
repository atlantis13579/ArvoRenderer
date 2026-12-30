#include "Distributed/Distributed.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace Arvo::Distributed
{
namespace
{

void CheckCancellation(const std::function<bool()>& cancelled)
{
    if (cancelled && cancelled())
    {
        throw std::runtime_error("output save cancelled");
    }
}

class TemporaryFile
{
public:
    explicit TemporaryFile(const std::filesystem::path& target)
    {
        static std::atomic<std::uint64_t> sequence{0};
#ifdef _WIN32
        const DWORD process = GetCurrentProcessId();
#else
        const pid_t process = getpid();
#endif
        for (unsigned attempt = 0; attempt < 128; ++attempt)
        {
            Path_ = target;
            Path_ += ".partial-" + std::to_string(process) + "-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
                std::to_string(sequence.fetch_add(1));
#ifdef _WIN32
            Handle_ = CreateFileW(Path_.c_str(), GENERIC_WRITE, 0, nullptr,
                                  CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (Handle_ != INVALID_HANDLE_VALUE)
            {
                return;
            }
            const DWORD error = GetLastError();
            if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS)
            {
                throw std::system_error(static_cast<int>(error), std::system_category(), "Cannot create temporary output");
            }
#else
            // Use 0666 so the user's OS umask controls published file permissions.
            Handle_ = open(Path_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
            if (Handle_ >= 0)
            {
                return;
            }
            if (errno != EEXIST)
            {
                throw std::system_error(errno, std::generic_category(), "Cannot create temporary output");
            }
#endif
        }
        throw std::runtime_error("Cannot reserve a unique temporary output path");
    }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    ~TemporaryFile()
    {
        CloseHandleOnly();
        if (!Published_)
        {
            std::error_code ignored;
            std::filesystem::remove(Path_, ignored);
        }
    }

    void Write(const void* data, std::size_t length)
    {
        const std::uint8_t* cursor = static_cast<const std::uint8_t*>(data);
        while (length > 0)
        {
            const std::size_t count = std::min<std::size_t>(length, 1024U * 1024U * 1024U);
#ifdef _WIN32
            DWORD written = 0;
            if (!WriteFile(Handle_, cursor, static_cast<DWORD>(count), &written, nullptr) || written == 0)
            {
                throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "Writing output failed");
            }
#else
            const ssize_t written = write(Handle_, cursor, count);
            if (written < 0 && errno == EINTR)
            {
                continue;
            }
            if (written <= 0)
            {
                throw std::system_error(errno, std::generic_category(), "Writing output failed");
            }
#endif
            cursor += written;
            length -= static_cast<std::size_t>(written);
        }
    }

    void Publish(const std::filesystem::path& target, const std::function<bool()>& cancelled)
    {
        CheckCancellation(cancelled);
#ifdef _WIN32
        if (!FlushFileBuffers(Handle_))
        {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "Flushing output failed");
        }
        CloseHandleOnly();
        for (unsigned attempt = 0; ; ++attempt)
        {
            CheckCancellation(cancelled);
            if (MoveFileExW(Path_.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            {
                break;
            }
            const DWORD error = GetLastError();
            // Concurrent atomic replacements can briefly hold the destination entry.
            if (attempt == 39 || (error != ERROR_SHARING_VIOLATION && error != ERROR_ACCESS_DENIED))
            {
                throw std::system_error(static_cast<int>(error), std::system_category(), "Publishing output failed");
            }
            Sleep(5);
        }
#else
        if (fsync(Handle_) != 0)
        {
            throw std::system_error(errno, std::generic_category(), "Flushing output failed");
        }
        const int handle = Handle_;
        Handle_ = -1;
        if (close(handle) != 0)
        {
            throw std::system_error(errno, std::generic_category(), "Closing output failed");
        }
        CheckCancellation(cancelled);
        std::filesystem::rename(Path_, target);
#endif
        Published_ = true;
    }

private:
    void CloseHandleOnly() noexcept
    {
#ifdef _WIN32
        if (Handle_ != INVALID_HANDLE_VALUE)
        {
            CloseHandle(Handle_);
        }
        Handle_ = INVALID_HANDLE_VALUE;
#else
        if (Handle_ >= 0)
        {
            close(Handle_);
        }
        Handle_ = -1;
#endif
    }

    std::filesystem::path Path_;
    bool Published_ = false;
#ifdef _WIN32
    HANDLE Handle_ = INVALID_HANDLE_VALUE;
#else
    int Handle_ = -1;
#endif
};

void StoreBigEndian32(std::uint8_t* destination, std::uint32_t value)
{
    destination[0] = static_cast<std::uint8_t>(value >> 24);
    destination[1] = static_cast<std::uint8_t>(value >> 16);
    destination[2] = static_cast<std::uint8_t>(value >> 8);
    destination[3] = static_cast<std::uint8_t>(value);
}

std::uint32_t UpdateCrc(std::uint32_t crc, const std::uint8_t* bytes, std::size_t count)
{
    static const std::array<std::uint32_t, 256> table = []()
    {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t index = 0; index < values.size(); ++index)
        {
            std::uint32_t value = index;
            for (int bit = 0; bit < 8; ++bit)
            {
                value = (value >> 1) ^ ((value & 1U) ? 0xedb88320U : 0U);
            }
            values[index] = value;
        }
        return values;
    }();
    std::uint32_t value = crc;
    for (std::size_t index = 0; index < count; ++index)
    {
        value = table[(value ^ bytes[index]) & 255U] ^ (value >> 8);
    }
    return value;
}

void WriteChunk(TemporaryFile& stream, const char* name, const std::uint8_t* data, std::size_t size)
{
    if (size > 0x7fffffffU)
    {
        throw std::runtime_error("PNG chunk size exceeds specification limit");
    }
    std::uint8_t prefix[8];
    StoreBigEndian32(prefix, static_cast<std::uint32_t>(size));
    std::memcpy(prefix + 4, name, 4);

    std::uint32_t crc = 0xffffffffU;
    crc = UpdateCrc(crc, reinterpret_cast<const std::uint8_t*>(name), 4);
    if (size > 0)
    {
        crc = UpdateCrc(crc, data, size);
    }
    crc ^= 0xffffffffU;

    std::uint8_t suffix[4];
    StoreBigEndian32(suffix, crc);

    stream.Write(prefix, sizeof(prefix));
    if (size > 0)
    {
        stream.Write(data, size);
    }
    stream.Write(suffix, sizeof(suffix));
}

struct Adler32State
{
    std::uint32_t A = 1;
    std::uint32_t B = 0;

    void Update(const std::uint8_t* data, std::size_t length)
    {
        constexpr std::uint32_t Base = 65521U;
        constexpr std::size_t NMax = 5552U;
        const std::uint8_t* cursor = data;
        std::size_t remaining = length;
        while (remaining > 0)
        {
            const std::size_t block = std::min<std::size_t>(remaining, NMax);
            for (std::size_t index = 0; index < block; ++index)
            {
                A += cursor[index];
                B += A;
            }
            A %= Base;
            B %= Base;
            cursor += block;
            remaining -= block;
        }
    }

    std::uint32_t Digest() const
    {
        return (B << 16) | A;
    }
};

struct BoundedIdatWriter
{
    static constexpr std::size_t MaxChunkBytes = 1024U * 1024U;
    TemporaryFile& Stream;
    const std::function<bool()>& Cancelled;
    std::vector<std::uint8_t> Buffer;

    BoundedIdatWriter(TemporaryFile& stream, const std::function<bool()>& cancelled)
        : Stream(stream), Cancelled(cancelled)
    {
        Buffer.reserve(MaxChunkBytes);
    }

    void Append(const std::uint8_t* data, std::size_t length)
    {
        const std::uint8_t* cursor = data;
        std::size_t remaining = length;
        while (remaining > 0)
        {
            const std::size_t space = MaxChunkBytes - Buffer.size();
            const std::size_t take = std::min<std::size_t>(space, remaining);
            Buffer.insert(Buffer.end(), cursor, cursor + take);
            cursor += take;
            remaining -= take;
            if (Buffer.size() == MaxChunkBytes)
            {
                Flush();
            }
        }
    }

    void Flush()
    {
        if (!Buffer.empty())
        {
            CheckCancellation(Cancelled);
            WriteChunk(Stream, "IDAT", Buffer.data(), Buffer.size());
            Buffer.clear();
        }
    }
};

} // namespace

void WritePng(const std::filesystem::path& path, std::uint32_t width,
              std::uint32_t height, const std::vector<std::uint8_t>& rgba,
              const std::function<bool()>& cancelled)
{
    CheckCancellation(cancelled);
    if (width == 0 || height == 0 || width > 0x7fffffffU || height > 0x7fffffffU)
    {
        throw std::runtime_error("Invalid PNG image dimensions");
    }
    const std::uint64_t pixelCount = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    constexpr std::uint64_t MaxSizeT = static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    if (pixelCount > (MaxSizeT - static_cast<std::uint64_t>(height)) / 4ULL)
    {
        throw std::runtime_error("PNG image byte size overflows addressable memory");
    }
    const std::uint64_t rawBytes = pixelCount * 4ULL;
    if (rawBytes != static_cast<std::uint64_t>(rgba.size()))
    {
        throw std::runtime_error("Invalid PNG image dimensions");
    }
    const std::uint64_t totalFilteredBytes = rawBytes + static_cast<std::uint64_t>(height);
    if (path.empty())
    {
        throw std::runtime_error("PNG output path is empty");
    }
    if (!path.parent_path().empty())
    {
        std::filesystem::create_directories(path.parent_path());
    }

    TemporaryFile stream(path);
    const std::uint8_t signature[8]{137, 80, 78, 71, 13, 10, 26, 10};
    stream.Write(signature, sizeof(signature));

    std::uint8_t ihdr[13];
    StoreBigEndian32(ihdr, width);
    StoreBigEndian32(ihdr + 4, height);
    ihdr[8] = 8;
    ihdr[9] = 6;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    WriteChunk(stream, "IHDR", ihdr, sizeof(ihdr));

    const std::uint8_t srgb = 0;
    WriteChunk(stream, "sRGB", &srgb, 1);

    // Stream stored DEFLATE blocks directly from scanlines into 1 MiB IDAT chunks
    // so large frames never allocate multiple full-image intermediate buffers.
    constexpr std::size_t MaxStoredBlockBytes = 65535U;
    BoundedIdatWriter idat(stream, cancelled);
    const std::uint8_t zlibHeader[2]{0x78, 0x01};
    idat.Append(zlibHeader, sizeof(zlibHeader));

    Adler32State adler;
    std::vector<std::uint8_t> deflateBlock;
    deflateBlock.reserve(MaxStoredBlockBytes);
    std::uint64_t emittedFilteredBytes = 0;
    const std::size_t stride = static_cast<std::size_t>(width) * 4U;

    const std::function<void(bool)> flushDeflateBlock = [&](bool isFinal)
    {
        const std::uint16_t count = static_cast<std::uint16_t>(deflateBlock.size());
        const std::uint16_t inverse = static_cast<std::uint16_t>(~count);
        const std::uint8_t blockHeader[5]{
            static_cast<std::uint8_t>(isFinal ? 1U : 0U),
            static_cast<std::uint8_t>(count & 0xffU),
            static_cast<std::uint8_t>((count >> 8) & 0xffU),
            static_cast<std::uint8_t>(inverse & 0xffU),
            static_cast<std::uint8_t>((inverse >> 8) & 0xffU)
        };
        adler.Update(deflateBlock.data(), deflateBlock.size());
        idat.Append(blockHeader, sizeof(blockHeader));
        idat.Append(deflateBlock.data(), deflateBlock.size());
        emittedFilteredBytes += deflateBlock.size();
        deflateBlock.clear();
    };

    const std::function<void(const std::uint8_t*, std::size_t)> pushFilteredBytes =
        [&](const std::uint8_t* source, std::size_t length)
    {
        const std::uint8_t* cursor = source;
        std::size_t remaining = length;
        while (remaining > 0)
        {
            if (deflateBlock.size() == MaxStoredBlockBytes)
            {
                flushDeflateBlock(false);
            }
            const std::size_t space = MaxStoredBlockBytes - deflateBlock.size();
            const std::size_t take = std::min<std::size_t>(space, remaining);
            deflateBlock.insert(deflateBlock.end(), cursor, cursor + take);
            cursor += take;
            remaining -= take;
        }
    };

    const std::uint8_t filterNone = 0;
    for (std::uint32_t y = 0; y < height; ++y)
    {
        if ((y & 63U) == 0)
        {
            CheckCancellation(cancelled);
        }
        pushFilteredBytes(&filterNone, 1);
        pushFilteredBytes(rgba.data() + static_cast<std::size_t>(y) * stride, stride);
    }

    flushDeflateBlock(true);
    if (emittedFilteredBytes != totalFilteredBytes)
    {
        throw std::runtime_error("Internal PNG stream size mismatch");
    }

    std::uint8_t zlibTrailer[4];
    StoreBigEndian32(zlibTrailer, adler.Digest());
    idat.Append(zlibTrailer, sizeof(zlibTrailer));
    idat.Flush();

    WriteChunk(stream, "IEND", nullptr, 0);
    stream.Publish(path, cancelled);
}

void WriteBinaryAtomic(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes,
                       const std::function<bool()>& cancelled)
{
    WriteStreamAtomic(path, [&](const BinarySink& sink)
    {
        sink(bytes.data(), bytes.size());
    }, cancelled);
}

void WriteStreamAtomic(const std::filesystem::path& path,
                       const std::function<void(const BinarySink&)>& write,
                       const std::function<bool()>& cancelled)
{
    CheckCancellation(cancelled);
    if (!path.parent_path().empty())
    {
        std::filesystem::create_directories(path.parent_path());
    }
    TemporaryFile stream(path);
    constexpr size_t TransferBlockBytes = 64 * 1024;
    write([&](const void* data, size_t size)
    {
        const std::uint8_t* bytes = static_cast<const std::uint8_t*>(data);
        for (size_t at = 0; at < size; at += TransferBlockBytes)
        {
            CheckCancellation(cancelled);
            stream.Write(bytes + at, std::min(TransferBlockBytes, size - at));
        }
    });
    stream.Publish(path, cancelled);
}

} // namespace Arvo::Distributed
