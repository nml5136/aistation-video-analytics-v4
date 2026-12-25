#include "ais_plugin.h"
#include <array>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {
bool transfer(void* buf, size_t n, bool send_data) {
    auto pos = static_cast<char*>(buf);
    while (n) {
        auto count = send_data ? ::send(3, pos, n, MSG_NOSIGNAL) : ::recv(3, pos, n, 0);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            return false;
        n -= count;
        pos += count;
    }
    return true;
}
bool reply(char* data, uint32_t n) {
    return transfer(&n, sizeof(n), true) && transfer(data, n, true);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    // The worker never initializes GStreamer, CUDA, TensorRT or a Python VM.
    // Limits contain accidental crashes and runaway allocations. This is not
    // an untrusted-code sandbox.
    rlimit no_core{0, 0};
    setrlimit(RLIMIT_CORE, &no_core);
#if !defined(__SANITIZE_ADDRESS__)
    rlimit memory{512UL << 20, 512UL << 20};
    if (setrlimit(RLIMIT_AS, &memory))
        return 3;
#endif
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
        return 3;
    auto handle = dlopen(argv[2], RTLD_LOCAL | RTLD_NOW);
    if (!handle)
        return 4;
    auto describe = reinterpret_cast<decltype(&ais_describe_v1)>(dlsym(handle, "ais_describe_v1"));
    auto process = reinterpret_cast<decltype(&ais_process_v1)>(dlsym(handle, "ais_process_v1"));
    if (!describe || !process)
        return 5;
    const auto* desc = describe();
    if (!desc || !*desc || strnlen(desc, 4097) > 4096)
        return 6;
    std::string hello(desc);
    if (!strcmp(argv[1], "--probe")) {
        std::cout << hello << std::endl;
        return 0;
    }
    if (strcmp(argv[1], "--serve") || !reply(hello.data(), hello.size()))
        return 7;
    std::vector<char> output(256 * 1024);
    std::vector<uint8_t> rgb;
    std::string json;
    while (true) {
        std::array<uint32_t, 2> sizes{};
        if (!transfer(sizes.data(), sizeof(sizes), false))
            return 0;
        if (sizes[0] > 1024 * 1024 || sizes[1] > 3 * 1024 * 1024)
            return 8;
        json.resize(sizes[0]);
        rgb.resize(sizes[1]);
        if (!transfer(json.data(), json.size(), false) || !transfer(rgb.data(), rgb.size(), false))
            return 9;
        size_t used = 0;
        ais_input_v1 input{json.data(), json.size(), rgb.empty() ? nullptr : rgb.data(), rgb.size()};
        auto rc = process(&input, output.data(), output.size(), &used);
        if (rc || !used || used > output.size())
            return 10;
        if (!reply(output.data(), used))
            return 11;
    }
}
