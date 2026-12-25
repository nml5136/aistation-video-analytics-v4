#include "ais/core.hpp"
#include <algorithm>
#include <cmath>

namespace ais {
std::vector<Detection> decode(std::span<const float> t, int w, int h, const std::string& mode,
                              std::span<const float> thresholds, double nms, size_t top) {
    require(!thresholds.empty() && w > 0 && h > 0 && !t.empty() && t.size() % 6 == 0,
            "bad detector tensor");
    require(mode == "grid6" || mode == "xywh6" || mode == "xyxy6", "unknown decoder");
    const bool grid = mode == "grid6";
    if (grid)
        require(w % 32 == 0 && h % 32 == 0 && t.size() / 6 == size_t(w / 32) * (h / 32) * 21,
                "YOLOX grid row count");
    std::vector<Detection> rows;
    rows.reserve(256);
    for (size_t i = 0; i < t.size(); i += 6) {
        const float* r = t.data() + i;
        float score = r[4];
        require(std::isfinite(score) && score >= -.0001f && score <= 1.001f,
                "invalid detection probability");
        require(std::isfinite(r[5]) && r[5] >= 0 && r[5] < thresholds.size() && r[5] == std::floor(r[5]),
                "invalid class index");
        int label = int(r[5]);
        if (score < thresholds[label])
            continue;
        double x = r[0], y = r[1], u = r[2], v = r[3];
        require(std::isfinite(x + y + u + v), "non-finite detector box");
        if (grid) {
            size_t k = i / 6;
            int s = 8;
            while (s < 32) {
                size_t n = size_t(w / s) * (h / s);
                if (k < n)
                    break;
                k -= n;
                s *= 2;
            }
            x = (x + k % (w / s)) * s;
            y = (y + k / (w / s)) * s;
            u = std::exp(u) * s;
            v = std::exp(v) * s;
            require(std::isfinite(u + v), "non-finite grid box");
        }
        if (mode != "xyxy6") {
            x -= u * .5;
            y -= v * .5;
            u += x;
            v += y;
        }
        x = std::clamp(x, 0., double(w));
        y = std::clamp(y, 0., double(h));
        u = std::clamp(u, 0., double(w));
        v = std::clamp(v, 0., double(h));
        if (u - x >= 1 && v - y >= 1)
            rows.push_back({label, std::min(score, 1.f), {x, y, u - x, v - y}});
    }
    if (nms >= 1 && !top)
        return rows;
    std::stable_sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.score > b.score; });
    std::vector<Detection> keep;
    for (const auto& row : rows) {
        if (nms < 1 && std::any_of(
                           keep.begin(), keep.end(),
                           [&](auto& k) { return row.label == k.label && iou(k.box, row.box) > nms; }))
            continue;
        keep.push_back(row);
        if (top && keep.size() >= top)
            break;
    }
    return keep;
}
} // namespace ais
