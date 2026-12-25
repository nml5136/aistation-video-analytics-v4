// Fault injection in an isolated fixture process, never installed.
#include "ais_plugin.h"
#include <cstring>
#include <unistd.h>
extern "C" const char* ais_describe_v1() {
    return R"({"abi":"ais-extension/1","id":"failure","version":"1","input":"track","output":"predicate"})";
}
extern "C" int ais_process_v1(const ais_input_v1* input, char* output, size_t capacity, size_t* used) {
    if (std::strstr(input->json, "\"malformed\":true")) {
        constexpr char data[] = R"({"items":[{"key":"unrequested-subject","match":true}]})";
        if (sizeof(data) > capacity)
            return 1;
        std::memcpy(output, data, sizeof(data) - 1);
        *used = sizeof(data) - 1;
        return 0;
    }
    if (std::strstr(input->json, "\"hang\":true"))
        usleep(5000000);
    _exit(3);
}
