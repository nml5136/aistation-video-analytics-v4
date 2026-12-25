#pragma once
#include "ais/core.hpp"
#include <array>
namespace ais {
struct QualitySample {
    std::set<std::string> faults;
    Json facts;
};
class QualityCheck {
    std::vector<unsigned char> previous, reference;
    Millis unchanged_since{-1};

  public:
    static constexpr int width = 160, height = 96;
    QualitySample measure(std::span<const uint8_t> mono, const Json& config, Millis pts);
};

std::array<float, 9> inverse_map(const Json& point, int width, int height);
std::optional<double> interpolate_dial(const Json& scale, double angle);
bool located(const Json& point, const Frame& frame);
Json invalid_reading(const Json& point, const std::string& reason);
class Instrument {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    Instrument();
    ~Instrument();
    // Only the rectified, explicitly bound crop may be analyzed on CPU.
    Json measure(const Json& point, std::span<const uint8_t> rgb,
                 const std::optional<Json>& ocr = std::nullopt, Extension* plugin = nullptr);
    void reset();
};
} // namespace ais
