#pragma once
#include "ais/core.hpp"

namespace ais {
// Only local, reviewed native binaries are installed. Execution occurs in a
// supervised process; the streaming thread has a bounded request deadline.
class Extension {
    struct Worker;
    std::unique_ptr<Worker> worker;

  public:
    Extension(const fs::path& home, const Scope&, const std::string& digest, const Json& manifest);
    ~Extension();
    Json run(const Json& meta, std::span<const uint8_t> crop = {});
    void reject();
    Json metrics() const;
};
} // namespace ais
