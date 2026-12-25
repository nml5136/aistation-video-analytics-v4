#pragma once
#include "ais/core.hpp"
#include <functional>
namespace ais {
class Store {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    explicit Store(fs::path home, size_t capacity = 256);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;
    void push(Report report);
    void clip(const Scope& key, std::string token, std::string relative, Millis duration);
    void reject_clip(const Scope& key, std::string token, std::string reason);
    void drain();
    Json metrics() const;
};
} // namespace ais
