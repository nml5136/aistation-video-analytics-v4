#pragma once
#include "ais/core.hpp"
#include <algorithm>
#include <array>

namespace ais {
// Calls are buffers for plugin stages and frames for the end-to-end frame clocks.
// Capture all calls in fixed buckets. Never store a per-frame unbounded history.
struct Measure {
    static constexpr std::array<uint32_t, 29> limits{
        100,    250,    500,    1000,   2000,    3000,    5000,    7500,    10000,  15000,
        20000,  25000,  30000,  40000,  50000,   75000,   100000,  125000,  150000, 200000,
        250000, 350000, 500000, 750000, 1000000, 1500000, 2000000, 3000000, 5000000};
    uint64_t calls{}, samples{}, max_us{}, sum_us{};
    std::array<uint32_t, 512> window{};
    std::array<uint64_t, limits.size() + 1> bins{};
    void observe(uint64_t us, size_t batch = 1) {
        window[calls % window.size()] = uint32_t(std::min<uint64_t>(us, UINT32_MAX));
        ++bins[std::lower_bound(limits.begin(), limits.end(), us) - limits.begin()];
        ++calls;
        samples += batch;
        max_us = std::max(max_us, us);
        sum_us += us;
    }
    Json json() const {
        auto w = window;
        const size_t n = std::min<uint64_t>(calls, w.size());
        std::sort(w.begin(), w.begin() + n);
        auto recent = [&](size_t p) { return n ? w[(n * p + 99) / 100 - 1] : 0; };
        Json cumulative = Json::array();
        uint64_t count = 0;
        auto p95 = max_us, p99 = max_us;
        for (size_t i = 0; i < limits.size(); ++i) {
            count += bins[i];
            cumulative.push_back({limits[i], count});
            if (count * 100 >= calls * 95)
                p95 = std::min<uint64_t>(p95, limits[i]);
            if (count * 100 >= calls * 99)
                p99 = std::min<uint64_t>(p99, limits[i]);
        }
        return {{"calls", calls},
                {"samples", samples},
                {"sum_us", sum_us},
                {"mean_us", sum_us / std::max<uint64_t>(1, calls)},
                {"window_calls", n},
                {"p95_us", recent(95)},
                {"p99_us", recent(99)},
                {"max_us", max_us},
                {"lifetime_p95_upper_us", p95},
                {"lifetime_p99_upper_us", p99},
                {"cumulative_us", std::move(cumulative)}};
    }
};
} // namespace ais
