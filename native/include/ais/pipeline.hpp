#pragma once
#include "ais/core.hpp"
#include "ais/store.hpp"
#include <atomic>

namespace ais {
struct Runtime {
    fs::path home, ds_root, bin;
    std::string instance;
};
std::vector<std::string> plugins();
std::vector<std::string> devices();
void check_device(const Plan& plan);
Json warm_engine(const Plan& plan, const std::string& placement);

class Pipeline {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    Pipeline(const Runtime&, std::shared_ptr<const Plan>, Store&);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    void start();
    void update(std::shared_ptr<const Plan> plan);
    void request_stop() noexcept;
    void stop();
    bool done() const;
    std::string state() const;
    std::string detail() const;
    Json metrics() const;
};
} // namespace ais
