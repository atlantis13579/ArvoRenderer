#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace Arvo::Distributed
{

// Own only the child processes started by this editor. By default, offline rendering
// runs directly in-process and no child worker processes are spawned at startup unless
// ARVO_EXTERNAL_LOCAL_WORKERS=1 is enabled or local worker URLs are explicitly requested.
class LocalWorkers
{
public:
    LocalWorkers(std::filesystem::path contentRoot, std::string token = {},
                 std::array<uint16_t, 2> ports = {7831, 7832}, std::filesystem::path executable = {});
    ~LocalWorkers();
    LocalWorkers(const LocalWorkers&) = delete;
    LocalWorkers& operator=(const LocalWorkers&) = delete;

    static bool IsExternalModeEnabled();
    static std::string LookupManagedToken(const std::string& endpoint);

    void EnsureReady(const std::vector<std::string>& servers, const std::atomic<bool>* cancelled = nullptr);
    [[nodiscard]] std::string Status() const;
    [[nodiscard]] const std::string& Token() const;

private:
    struct Impl;
    std::unique_ptr<Impl> Impl_;
};

} // namespace Arvo::Distributed
