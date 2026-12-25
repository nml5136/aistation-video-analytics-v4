#include "ais/core.hpp"
#include <algorithm>
#include <cmath>

namespace ais {
constexpr double EPS = 1.e-9;
double Box::area() const {
    return std::max(w, 0.) * std::max(h, 0.);
}
Point Box::center() const {
    return {x + w * .5, y + h * .5};
}
Point Box::foot() const {
    return {x + w * .5, y + h};
}
bool Box::contains(Point p) const {
    return x <= p.x && p.x <= x + w && y <= p.y && p.y <= y + h;
}
void to_json(Json& j, const Point& p) {
    j = Json::array({p.x, p.y});
}
void from_json(const Json& j, Point& p) {
    require(j.is_array() && j.size() == 2, "point must be [x,y]");
    p.x = j.at(0);
    p.y = j.at(1);
    require(std::isfinite(p.x) && std::isfinite(p.y), "non-finite point");
}
void to_json(Json& j, const Box& b) {
    j = Json::array({b.x, b.y, b.w, b.h});
}
void from_json(const Json& j, Box& b) {
    require(j.is_array() && j.size() == 4, "box must be [x,y,w,h]");
    b = {j.at(0), j.at(1), j.at(2), j.at(3)};
    require(b.w > 0 && b.h > 0 && std::isfinite(b.w + b.h + b.x + b.y), "invalid box");
}
double distance(Point a, Point b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}
double intersection(Box a, Box b) {
    return std::max(0., std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x)) *
           std::max(0., std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y));
}
double iou(Box a, Box b) {
    const double v = intersection(a, b);
    return v / std::max(EPS, a.area() + b.area() - v);
}
static double side(Point a, Point b, Point p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}
double signed_distance(Point a, Point b, Point p) {
    return side(a, b, p) / std::max(EPS, distance(a, b));
}
static bool on(Point a, Point b, Point p) {
    return std::abs(side(a, b, p)) <= EPS && std::min(a.x, b.x) - EPS <= p.x &&
           p.x <= std::max(a.x, b.x) + EPS && std::min(a.y, b.y) - EPS <= p.y &&
           p.y <= std::max(a.y, b.y) + EPS;
}
std::optional<Point> cross_segment(Point a, Point b, Point p, Point q) {
    const double d1 = side(a, b, p), d2 = side(a, b, q);
    if (std::abs(d1 - d2) <= EPS)
        return std::nullopt;
    double t = d1 / (d1 - d2);
    if (t < -EPS || t > 1 + EPS)
        return std::nullopt;
    Point r{p.x + t * (q.x - p.x), p.y + t * (q.y - p.y)};
    if (!on(a, b, r))
        return std::nullopt;
    return r;
}
bool contains(const Polygon& vertices, Point p) {
    if (vertices.size() < 3)
        return false;
    bool inside = false;
    Point a = vertices.back();
    for (auto b : vertices) {
        if (on(a, b, p))
            return true;
        if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x)
            inside = !inside;
        a = b;
    }
    return inside;
}
bool valid_polygon(const Polygon& v) {
    size_t n = v.size();
    if (n < 3 || n > 128)
        return false;
    double area = 0;
    for (size_t i = 0; i < n; i++) {
        Point a = v[i], b = v[(i + 1) % n];
        if (a.x < 0 || a.x > 1 || a.y < 0 || a.y > 1 || distance(a, b) < 1.e-6)
            return false;
        area += a.x * b.y - a.y * b.x;
        for (size_t j = i + 1; j < n; j++) {
            if (j == i + 1 || (i == 0 && j == n - 1))
                continue;
            Point c = v[j], d = v[(j + 1) % n];
            if (cross_segment(a, b, c, d) || on(a, b, c) || on(a, b, d) || on(c, d, a))
                return false;
        }
    }
    return std::abs(area) > 1.e-7;
}
Mapping resize_mapping(int sw, int sh, int w, int h, const std::string& pre) {
    require(std::min({sw, sh, w, h}) > 0, "invalid input size");
    Mapping m{w, h};
    if (pre == "bgr114-origin" || pre == "rgb114-center" || pre == "rgb-pose") {
        double r = std::min(double(w) / sw, double(h) / sh);
        m.width = std::clamp(int(std::nearbyint(sw * r)), 1, w);
        m.height = std::clamp(int(std::nearbyint(sh * r)), 1, h);
        if (pre != "bgr114-origin") {
            m.left = (w - m.width) / 2;
            m.top = (h - m.height) / 2;
        }
    }
    m.sx = double(m.width) / sw;
    m.sy = double(m.height) / sh;
    return m;
}
} // namespace ais
