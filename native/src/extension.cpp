#include "ais/extension.hpp"
#include "ais_plugin.h"
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace ais {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
void transfer(int fd, void* bytes, size_t size, bool writing, Clock::time_point until) {
    auto p = static_cast<char*>(bytes);
    while (size) {
        auto ms = std::chrono::ceil<std::chrono::milliseconds>(until - Clock::now()).count();
        require(ms > 0, "extension timed out");
        pollfd event{fd, static_cast<short>(writing ? POLLOUT : POLLIN), 0};
        int count = poll(&event, 1, static_cast<int>(ms));
        if (count < 0 && errno == EINTR)
            continue;
        require(count > 0, "extension timeout or poll failure");
        auto n =
            writing ? ::send(fd, p, size, MSG_NOSIGNAL | MSG_DONTWAIT) : ::recv(fd, p, size, MSG_DONTWAIT);
        if (n < 0 && (errno == EAGAIN || errno == EINTR))
            continue;
        require(n > 0, "extension disconnected");
        size -= n;
        p += n;
    }
}
Json response(int fd, Clock::time_point until, size_t limit) {
    uint32_t n = 0;
    transfer(fd, &n, sizeof(n), false, until);
    require(n && n <= limit, "extension output length");
    std::string s(n, ' ');
    transfer(fd, s.data(), n, false, until);
    auto value = Json::parse(s, [](int depth, Json::parse_event_t, Json&) {
        require(depth < 48, "extension nesting");
        return true;
    });
    require(value.is_object(), "invalid extension response");
    return value;
}
} // namespace
struct Extension::Worker {
    int fd{-1};
    pid_t pid{-1};
    int timeout{};
    std::atomic<uint64_t> calls{}, failures{}, skips{};
    void stop() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (pid > 0) {
            ::kill(pid, SIGKILL);
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
            }
            pid = -1;
        }
    }
    ~Worker() { stop(); }
    void start(fs::path file) {
        int pair[2];
        require(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) == 0, "extension channel");
        fd = pair[0];
        posix_spawn_file_actions_t actions;
        if (posix_spawn_file_actions_init(&actions) != 0) {
            ::close(pair[1]);
            require(false, "worker actions");
        }
        int err = posix_spawn_file_actions_adddup2(&actions, pair[1], 3);
        for (int i = 0; i < 3 && !err; i++)
            err = posix_spawn_file_actions_addopen(&actions, i, "/dev/null", O_RDWR, 0);
        if (!err)
            err = posix_spawn_file_actions_addclosefrom_np(&actions, 4);
        auto path = fs::canonical("/proc/self/exe").parent_path() / "ais-extension";
        std::string bin = path.string(), serving = "--serve", library = file.string();
        char* argv[] = {bin.data(), serving.data(), library.data(), nullptr};
        std::string lib =
            std::string("LD_LIBRARY_PATH=") + (getenv("LD_LIBRARY_PATH") ? getenv("LD_LIBRARY_PATH") : "");
        char* env[] = {lib.data(), nullptr};
        if (!err)
            err = posix_spawn(&pid, bin.c_str(), &actions, nullptr, argv, env);
        posix_spawn_file_actions_destroy(&actions);
        ::close(pair[1]);
        if (err) {
            pid = -1;
            require(false, "extension spawn");
        }
    }
};

Extension::Extension(const fs::path& home, const Scope& scope, const std::string& digest,
                     const Json& manifest)
    : worker(std::make_unique<Worker>()) {
    require(!home.empty() && digest.size() == 64 &&
                digest.find_first_not_of("0123456789abcdef") == std::string::npos,
            "extension digest");
    auto base = confined(home / "extensions" / scope.tenant / (scope.test ? "test" : "live"), digest);
    auto bytes = read_file(confined(base, "manifest.json"), 256 * 1024);
    require(sha256(bytes) == digest && Json::parse(bytes) == manifest &&
                manifest.at("abi") == AIS_EXTENSION_ABI,
            "extension manifest mismatch");
    auto file = confined(base, "plugin.so");
    require(manifest.at("binary_sha").get<std::string>() == sha_file(file),
            "extension executable digest mismatch");
    worker->timeout = manifest.at("timeout_ms");
    require(worker->timeout >= 1 && worker->timeout <= 250, "extension time budget");
    worker->start(file);
    Json identity;
    for (auto key : {"abi", "id", "version", "input", "output"})
        identity[key] = manifest.at(key);
    require(response(worker->fd, Clock::now() + 2s, 4096) == identity, "extension ABI or port mismatch");
}
Extension::~Extension() = default;
Json Extension::run(const Json& meta, std::span<const uint8_t> pixels) {
    auto& w = *worker;
    if (w.fd < 0) {
        ++w.skips;
        return nullptr;
    }
    ++w.calls;
    try {
        auto until = Clock::now() + std::chrono::milliseconds(w.timeout);
        auto json = meta.dump();
        if (json.size() > 1024 * 1024 || pixels.size() > 3 * 1024 * 1024) {
            ++w.skips;
            return nullptr;
        }
        std::array<uint32_t, 2> sizes{uint32_t(json.size()), uint32_t(pixels.size())};
        transfer(w.fd, sizes.data(), sizeof(sizes), true, until);
        transfer(w.fd, json.data(), json.size(), true, until);
        transfer(w.fd, const_cast<uint8_t*>(pixels.data()), pixels.size(), true, until);
        return response(w.fd, until, 256 * 1024);
    } catch (const std::exception&) {
        reject();
        return nullptr;
    }
}
void Extension::reject() {
    if (worker->fd >= 0) {
        ++worker->failures;
        worker->stop();
    }
}
Json Extension::metrics() const {
    return {{"calls", worker->calls.load()},
            {"failures", worker->failures.load()},
            {"skipped", worker->skips.load()}};
}
} // namespace ais
