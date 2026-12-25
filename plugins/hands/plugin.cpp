// COCO shoulders + wrists. Caller-owned state stays isolated by source, session and track.
#include "ais_plugin.h"
#include <cstring>
#include <nlohmann/json.hpp>
using Json = nlohmann::json;
extern "C" const char* ais_describe_v1() {
    return R"({"abi":"ais-extension/1","id":"pose.hands-up","version":"1.0.0","input":"track","output":"predicate"})";
}
extern "C" int ais_process_v1(const ais_input_v1* input, char* out, size_t cap, size_t* used) {
    auto data = Json::parse(input->json, input->json + input->length);
    auto& params = data.at("params");
    double confidence = params.at("confidence");
    int minimum = params.at("frames");
    auto results = Json::array();
    for (const auto& row : data.at("items")) {
        Json result = {{"key", row.at("key")}, {"match", nullptr}};
        const auto& joints = row.at("object").at("pose");
        bool visible = joints.size() == 17;
        for (int i : {5, 6, 9, 10})
            visible = visible && joints.at(i).at(2).get<double>() >= confidence;
        if (visible) {
            bool raised = joints[9][1] < joints[5][1] && joints[10][1] < joints[6][1];
            int count = raised ? std::min(minimum, 1 + row.at("memory").value("hits", 0)) : 0;
            result["memory"] = {{"hits", count}};
            result["match"] = count >= minimum;
            result["facts"] = {{"raised", raised}, {"hits", count}};
        }
        results.push_back(result);
    }
    auto result = Json{{"items", results}}.dump();
    if (result.size() > cap)
        return 2;
    std::memcpy(out, result.data(), result.size());
    *used = result.size();
    return 0;
}
