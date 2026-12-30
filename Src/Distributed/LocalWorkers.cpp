#include "Distributed/LocalWorkers.h"
#include "Distributed/Http.h"
#include "Distributed/Protocol.h"
#include "Core/Paths.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cwctype>
#include <future>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

#ifndef _WIN32
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace Arvo::Distributed
{
namespace
{

constexpr std::chrono::seconds StartupTimeout = std::chrono::seconds(20);
constexpr std::chrono::milliseconds StartupPoll = std::chrono::milliseconds(50);
constexpr int ProbeTimeoutSeconds = 1;
constexpr uint32_t ChildExitTimeoutMilliseconds = 2000;

std::mutex& ManagedTokenMutex()
{
    static std::mutex mutex;
    return mutex;
}

std::map<std::string, std::string>& ManagedTokens()
{
    static std::map<std::string, std::string> tokens;
    return tokens;
}

void RegisterManagedToken(const std::string& url, const std::string& token)
{
    std::lock_guard<std::mutex> lock(ManagedTokenMutex());
    ManagedTokens()[url] = token;
}

void UnregisterManagedToken(const std::string& url, const std::string& token)
{
    std::lock_guard<std::mutex> lock(ManagedTokenMutex());
    std::map<std::string, std::string>& tokens = ManagedTokens();
    const auto found = tokens.find(url);
    if (found != tokens.end() && found->second == token)
    {
        tokens.erase(found);
    }
}

std::string GenerateRandomToken256()
{
    static constexpr char HexDigits[] = "0123456789abcdef";
    std::random_device device;
    std::string token;
    token.reserve(64);
    for (std::size_t wordIndex = 0; wordIndex < 8; ++wordIndex)
    {
        const std::uint32_t word = device();
        for (int nibble = 7; nibble >= 0; --nibble)
        {
            token.push_back(HexDigits[(word >> (nibble * 4)) & 0x0fU]);
        }
    }
    return token;
}

#ifdef _WIN32
bool StartsWithCaseInsensitiveWide(const std::wstring& value, const wchar_t* prefix)
{
    const std::size_t prefixLength = std::wcslen(prefix);
    if (value.size() < prefixLength)
    {
        return false;
    }
    for (std::size_t index = 0; index < prefixLength; ++index)
    {
        if (std::towlower(value[index]) != std::towlower(prefix[index]))
        {
            return false;
        }
    }
    return true;
}

std::vector<wchar_t> BuildChildEnvironment(const std::string& token, const std::filesystem::path& logPath)
{
    std::vector<wchar_t> block;
    LPWCH inherited = GetEnvironmentStringsW();
    if (inherited != nullptr)
    {
        const wchar_t* cursor = inherited;
        while (*cursor != L'\0')
        {
            const std::size_t length = std::wcslen(cursor);
            const std::wstring entry(cursor, length);
            if (!StartsWithCaseInsensitiveWide(entry, L"ARVO_WORKER_TOKEN=") &&
                !StartsWithCaseInsensitiveWide(entry, L"ARVO_WORKER_LOG="))
            {
                block.insert(block.end(), entry.begin(), entry.end());
                block.push_back(L'\0');
            }
            cursor += length + 1;
        }
        FreeEnvironmentStringsW(inherited);
    }

    const std::wstring wideToken = std::filesystem::u8path(token).wstring();
    const std::wstring tokenEntry = L"ARVO_WORKER_TOKEN=" + wideToken;
    block.insert(block.end(), tokenEntry.begin(), tokenEntry.end());
    block.push_back(L'\0');

    const std::wstring logEntry = L"ARVO_WORKER_LOG=" + logPath.wstring();
    block.insert(block.end(), logEntry.begin(), logEntry.end());
    block.push_back(L'\0');

    block.push_back(L'\0');
    return block;
}
#endif

struct Child
{
#ifdef _WIN32
    HANDLE Process = nullptr;
    HANDLE Job = nullptr;

    ~Child()
    {
        if (Job != nullptr)
        {
            CloseHandle(Job);
        }
        if (Process != nullptr)
        {
            WaitForSingleObject(Process, ChildExitTimeoutMilliseconds);
            CloseHandle(Process);
        }
    }

    bool Running() const
    {
        return Process != nullptr && WaitForSingleObject(Process, 0) == WAIT_TIMEOUT;
    }

    static std::wstring Quote(const std::wstring& value)
    {
        std::wstring result = L"\"";
        std::size_t slashes = 0;
        for (const wchar_t ch : value)
        {
            if (ch == L'\\')
            {
                ++slashes;
                continue;
            }
            result.append(slashes * (ch == L'\"' ? 2 : 1), L'\\');
            if (ch == L'\"')
            {
                result += L'\\';
            }
            result += ch;
            slashes = 0;
        }
        result.append(slashes * 2, L'\\');
        return result + L'\"';
    }

    void Start(const std::filesystem::path& executable, const std::filesystem::path& content,
               uint16_t port, const std::string& token, const std::filesystem::path& log)
    {
        Job = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (Job == nullptr || !SetInformationJobObject(Job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
        {
            throw std::runtime_error("Cannot create local worker lifetime group");
        }

        // Never pass bearer tokens on the command line, and never inherit parent handles.
        std::wstring command = Quote(executable.wstring()) + L" --bind 127.0.0.1 --port " + std::to_wstring(port) +
            L" --backend auto --content-root " + Quote(content.wstring());
        std::vector<wchar_t> environment = BuildChildEnvironment(token, log);

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION process{};
        const BOOL created = CreateProcessW(
            executable.c_str(),
            command.data(),
            nullptr,
            nullptr,
            FALSE,
            CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT,
            environment.data(),
            executable.parent_path().c_str(),
            &startup,
            &process);
        if (!created)
        {
            throw std::runtime_error("Cannot start ArvoWorker beside ArvoEditor");
        }
        Process = process.hProcess;
        if (!AssignProcessToJobObject(Job, Process) || ResumeThread(process.hThread) == static_cast<DWORD>(-1))
        {
            TerminateProcess(Process, 1);
            CloseHandle(process.hThread);
            throw std::runtime_error("Cannot attach local worker to editor lifetime");
        }
        CloseHandle(process.hThread);
    }
#else
    pid_t Pid = -1;

    ~Child()
    {
        if (Pid > 0)
        {
            kill(Pid, SIGTERM);
            while (waitpid(Pid, nullptr, 0) < 0 && errno == EINTR)
            {
            }
        }
    }

    bool Running()
    {
        if (Pid <= 0)
        {
            return false;
        }
        if (waitpid(Pid, nullptr, WNOHANG) == 0)
        {
            return true;
        }
        Pid = -1;
        return false;
    }

    void Start(const std::filesystem::path& executable, const std::filesystem::path& content,
               uint16_t port, const std::string& token, const std::filesystem::path& log)
    {
        std::vector<std::string> args{
            executable.string(),
            "--bind", "127.0.0.1",
            "--port", std::to_string(port),
            "--backend", "auto",
            "--content-root", content.string()
        };
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (std::string& arg : args)
        {
            argv.push_back(arg.data());
        }
        argv.push_back(nullptr);

        std::vector<std::string> envStrings;
        if (environ != nullptr)
        {
            for (char** cursor = environ; *cursor != nullptr; ++cursor)
            {
                if (std::strncmp(*cursor, "ARVO_WORKER_TOKEN=", 18) != 0 &&
                    std::strncmp(*cursor, "ARVO_WORKER_LOG=", 16) != 0)
                {
                    envStrings.emplace_back(*cursor);
                }
            }
        }
        envStrings.push_back("ARVO_WORKER_TOKEN=" + token);
        std::vector<char*> envp;
        envp.reserve(envStrings.size() + 1);
        for (std::string& entry : envStrings)
        {
            envp.push_back(entry.data());
        }
        envp.push_back(nullptr);

        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
        posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
        posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
        const int error = posix_spawn(&Pid, executable.c_str(), &actions, nullptr, argv.data(), envp.data());
        posix_spawn_file_actions_destroy(&actions);
        if (error != 0)
        {
            Pid = -1;
            throw std::runtime_error("Cannot start ArvoWorker beside ArvoEditor");
        }
    }
#endif
};

} // namespace

struct LocalWorkers::Impl
{
    struct Entry
    {
        uint16_t Port = 0;
        std::string Url;
        std::unique_ptr<Child> Owned;
    };

    std::filesystem::path Content;
    std::filesystem::path Executable;
    std::filesystem::path Logs;
    std::string Token;
    std::vector<Entry> Entries;
    std::atomic<bool> Stopping{false};
    std::mutex StartupMutex;
    mutable std::mutex StatusMutex;
    std::string Message = "In-process rendering ready";
    std::future<void> Startup;

    ~Impl()
    {
        Stopping.store(true);
        if (Startup.valid())
        {
            Startup.wait();
        }
        for (Entry& entry : Entries)
        {
            entry.Owned.reset();
            UnregisterManagedToken(entry.Url, Token);
        }
    }

    void SetStatus(std::string text)
    {
        std::lock_guard<std::mutex> lock(StatusMutex);
        Message = std::move(text);
    }

    bool ShouldStop(const std::atomic<bool>* cancelled) const
    {
        return Stopping.load() || (cancelled != nullptr && cancelled->load());
    }

    bool Probe(const std::string& url)
    {
        try
        {
            const Http::Response response = Http::Request(url, "GET", "/status", "", Token, ProbeTimeoutSeconds, &Stopping);
            if (response.Status != 200)
            {
                return false;
            }
            const std::map<std::string, std::string> fields = Http::ParseFields(Http::Text(response.Body));
            return fields.at("version") == Protocol::Version &&
                   fields.count("backend") != 0 &&
                   fields.count("status") != 0;
        }
        catch (...)
        {
            return false;
        }
    }

    void Ensure(const std::vector<std::string>& servers, const std::atomic<bool>* cancelled)
    {
        std::lock_guard<std::mutex> lock(StartupMutex);
        bool anyMatched = false;
        for (const Entry& entry : Entries)
        {
            if (std::find(servers.begin(), servers.end(), entry.Url) != servers.end())
            {
                anyMatched = true;
                break;
            }
        }
        if (!anyMatched)
        {
            return;
        }

        try
        {
            SetStatus("Starting local workers...");
            for (Entry& entry : Entries)
            {
                if (std::find(servers.begin(), servers.end(), entry.Url) == servers.end())
                {
                    continue;
                }
                if (ShouldStop(cancelled))
                {
                    throw std::runtime_error("Local worker startup cancelled");
                }
                if (Probe(entry.Url))
                {
                    RegisterManagedToken(entry.Url, Token);
                    continue;
                }
                if (!entry.Owned || !entry.Owned->Running())
                {
                    // Probe port availability without SO_REUSEADDR so occupied ports are never hijacked.
                    Http::Socket freePort = Http::InvalidSocket;
                    try
                    {
                        freePort = Http::Listen("127.0.0.1", entry.Port, false);
                    }
                    catch (...)
                    {
                        throw std::runtime_error(entry.Url + " is occupied or requires a different access token");
                    }
                    Http::Close(freePort);
                    if (!std::filesystem::is_regular_file(Executable))
                    {
                        throw std::runtime_error("ArvoWorker executable is missing beside ArvoEditor");
                    }
                    std::filesystem::create_directories(Logs);
                    RegisterManagedToken(entry.Url, Token);
                    entry.Owned = std::make_unique<Child>();
                    entry.Owned->Start(
                        Executable,
                        Content,
                        entry.Port,
                        Token,
                        Logs / ("worker-" + std::to_string(entry.Port) + ".log"));
                }
                const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + StartupTimeout;
                while (!Probe(entry.Url))
                {
                    if (ShouldStop(cancelled))
                    {
                        throw std::runtime_error("Local worker startup cancelled");
                    }
                    if (!entry.Owned->Running() || std::chrono::steady_clock::now() >= deadline)
                    {
                        throw std::runtime_error("Local worker failed to start; see " + Logs.string());
                    }
                    std::this_thread::sleep_for(StartupPoll);
                }
            }
            SetStatus("Local workers ready");
        }
        catch (const std::exception& error)
        {
            SetStatus(error.what());
            throw;
        }
    }
};

bool LocalWorkers::IsExternalModeEnabled()
{
    const char* raw = std::getenv("ARVO_EXTERNAL_LOCAL_WORKERS");
    if (raw == nullptr || *raw == '\0')
    {
        return false;
    }
    std::string value(raw);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

std::string LocalWorkers::LookupManagedToken(const std::string& endpoint)
{
    std::lock_guard<std::mutex> lock(ManagedTokenMutex());
    const std::map<std::string, std::string>& tokens = ManagedTokens();
    const auto found = tokens.find(endpoint);
    if (found != tokens.end())
    {
        return found->second;
    }
    return {};
}

LocalWorkers::LocalWorkers(std::filesystem::path contentRoot, std::string token,
                           std::array<uint16_t, 2> ports, std::filesystem::path executable)
    : Impl_(std::make_unique<Impl>())
{
    Impl_->Content = std::filesystem::absolute(contentRoot);
    if (token.empty())
    {
        Impl_->Token = GenerateRandomToken256();
    }
    else
    {
        Impl_->Token = std::move(token);
    }
    if (executable.empty())
    {
        Impl_->Executable = Core::ExecutableDirectory() /
#ifdef _WIN32
            "ArvoWorker.exe";
#else
            "ArvoWorker";
#endif
    }
    else
    {
        Impl_->Executable = std::filesystem::absolute(executable);
    }
    Impl_->Logs = Core::BinaryRoot() / "Logs";

    std::vector<std::string> servers;
    for (const uint16_t port : ports)
    {
        std::string url = "http://127.0.0.1:" + std::to_string(port);
        servers.push_back(url);
        Impl_->Entries.push_back({port, std::move(url), {}});
    }

    if (IsExternalModeEnabled())
    {
        Impl_->SetStatus("Starting two local workers...");
        Impl_->Startup = std::async(std::launch::async, [state = Impl_.get(), servers]()
        {
            try
            {
                state->Ensure(servers, nullptr);
            }
            catch (...)
            {
                // Status retains the actionable error.
            }
        });
    }
}

LocalWorkers::~LocalWorkers() = default;

void LocalWorkers::EnsureReady(const std::vector<std::string>& servers, const std::atomic<bool>* cancelled)
{
    Impl_->Ensure(servers, cancelled);
}

std::string LocalWorkers::Status() const
{
    std::lock_guard<std::mutex> lock(Impl_->StatusMutex);
    return Impl_->Message;
}

const std::string& LocalWorkers::Token() const
{
    return Impl_->Token;
}

} // namespace Arvo::Distributed
