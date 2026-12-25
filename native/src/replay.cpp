// Metadata-only deterministic contract runner. It never opens a camera or
// emits production evidence and is not a media/inference fallback.
#include "ais/core.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    try {
        ais::require(argc == 3, "usage: ais-replay plan.json frames.ndjson");
        auto plan = std::make_shared<ais::Plan>(ais::Plan::parse(
            ais::Json::parse(ais::read_file(argv[1])), ais::fs::absolute(argv[1]).parent_path(), false));
        ais::require(plan->scope.test, "test graph required");
        ais::Rules rules(plan);
        std::ifstream input(argv[2]);
        ais::require(bool(input), "cannot open replay file");
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty())
                continue;
            auto data = ais::Json::parse(line);
            auto result = data.contains("up")
                              ? rules.health(data.at("source"), "health", data.at("utc_ms"), data.at("up"))
                              : rules.process(data.get<ais::Frame>());
            for (auto& r : result.records) {
                auto record = r.json();
                record["frame"] = result.frame;
                std::cout << record.dump() << '\n';
            }
        }
        std::cerr << rules.metrics().dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
