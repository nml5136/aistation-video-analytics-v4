// Illustrative gauge: a stable blue column, bottom up, 0..100%. Test jig only.
#include "ais_plugin.h"
#include <cstring>
#include <nlohmann/json.hpp>
using Json = nlohmann::json;
extern "C" const char* ais_describe_v1() {
    return R"({"abi":"ais-extension/1","id":"gauge.blue-column","version":"1.0.0","input":"rgb","output":"measurement"})";
}
extern "C" int ais_process_v1(const ais_input_v1* input, char* out, size_t cap, size_t* used) {
    const auto d = Json::parse(input->json, input->json + input->length);
    int w = d.at("width"), h = d.at("height"), margin = d.at("params").at("blue_margin");
    if (w < 8 || h < 8 || !input->rgb || input->rgb_bytes != size_t(3 * w * h))
        return 1;
    int filled = 0, holes = 0;
    for (int y = h - 1; y >= 0; y--) {
        int count = 0;
        for (int x = w / 4; x < 3 * w / 4; x++) {
            auto p = input->rgb + 3 * (y * w + x);
            if (p[2] > p[0] + margin && p[2] > p[1] + margin)
                ++count;
        }
        if (count > w / 3) {
            if (holes > 1) {
                filled = 0;
                break;
            }
            ++filled;
        } else
            ++holes;
    }
    auto result = Json{{"valid", filled > 0 && filled < h}, {"value", 100. * filled / h}}.dump();
    if (result.size() > cap)
        return 2;
    std::memcpy(out, result.data(), result.size());
    *used = result.size();
    return 0;
}
