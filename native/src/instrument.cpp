#include "ais/instrument.hpp"
#include "ais/extension.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <regex>

namespace ais {
namespace {
constexpr double rad = std::numbers::pi / 180.;
double wrap(double deg) {
    return std::fmod(std::fmod(deg, 360.) + 360., 360.);
}
double delta(double a, double b) {
    return std::abs(wrap(a - b + 180) - 180);
}
cv::Rect region(const Json& a, cv::Size size) {
    auto b = a.get<Box>();
    int x = std::clamp(cvRound(b.x * size.width), 0, size.width - 1);
    int y = std::clamp(cvRound(b.y * size.height), 0, size.height - 1);
    int r = std::clamp(cvRound((b.x + b.w) * size.width), x + 1, size.width);
    int d = std::clamp(cvRound((b.y + b.h) * size.height), y + 1, size.height);
    return {x, y, r - x, d - y};
}
double fill(const cv::Mat& binary, const cv::Rect& r) {
    return cv::countNonZero(binary(r)) / double(r.area());
}
double fill(const cv::Mat& binary, double x, double y, double w, double h) {
    auto rect = region(Json::array({x, y, w, h}), binary.size());
    return fill(binary, rect);
}
Json base_reading(const Json& c) {
    return {{"point", c.at("id")},  {"type", c.at("kind")}, {"calibration", c.at("version")},
            {"unit", c.at("unit")}, {"valid", false},       {"quality", "INVALID"}};
}
void success(Json& result) {
    result["valid"] = true;
    result["quality"] = "GOOD";
    result.erase("reason");
}
Json rejected(Json result, const std::string& why) {
    result["valid"] = false;
    result["quality"] = "INVALID";
    result["reason"] = why;
    result.erase("value");
    return result;
}
Json numeric(Json result, const Json& point, double value) {
    value *= point.at("scale").get<double>();
    if (!std::isfinite(value) || value < point.at("minimum").get<double>() ||
        value > point.at("maximum").get<double>())
        return rejected(result, "OUT_OF_RANGE");
    result["value"] = value;
    success(result);
    return result;
}
struct Registration {
    int x{}, y{};
    double score{1.};
    bool valid{true};
};
Registration align(const cv::Mat& gray, const Json& c) {
    Registration result;
    if (c.at("anchors").empty())
        return result;
    int max_shift = c.at("max_shift");
    std::vector<cv::Point> shifts;
    double dx = 0, dy = 0;
    for (auto& anchor : c.at("anchors")) {
        auto box = region(anchor.at("box"), gray.size());
        auto pixels = anchor.at("pixels").get<std::vector<uint8_t>>();
        require(pixels.size() == 144, "invalid registration template");
        cv::Mat pattern(12, 12, CV_8UC1, pixels.data()), scaled;
        cv::resize(pattern, scaled, box.size(), 0, 0, cv::INTER_LINEAR);
        // Search outside the acceptance radius as well; a clearly displaced
        // best match must never be "fixed" by snapping to a nearby edge.
        int radius = max_shift + std::max(3, max_shift);
        auto search =
            cv::Rect(box.x - radius, box.y - radius, box.width + 2 * radius, box.height + 2 * radius) &
            cv::Rect(0, 0, gray.cols, gray.rows);
        cv::Mat map;
        cv::matchTemplate(gray(search), scaled, map, cv::TM_CCOEFF_NORMED);
        double peak = 0;
        cv::Point best;
        cv::minMaxLoc(map, nullptr, &peak, nullptr, &best);
        auto shift = best + search.tl() - box.tl();
        result.score = std::min(result.score, peak);
        if (peak < c.at("correlation").get<double>() || std::abs(shift.x) > max_shift ||
            std::abs(shift.y) > max_shift) {
            result.valid = false;
            return result;
        }
        shifts.push_back(shift);
        dx += shift.x;
        dy += shift.y;
    }
    result.x = cvRound(dx / shifts.size());
    result.y = cvRound(dy / shifts.size());
    for (auto shift : shifts)
        if (std::abs(shift.x - result.x) > 2 || std::abs(shift.y - result.y) > 2)
            result.valid = false;
    return result;
}
Json analog(const cv::Mat& gray, const Json& point, Json result) {
    auto& cfg = point.at("analog");
    auto center = cfg.at("center").get<Point>();
    double x = center.x * (gray.cols - 1), y = center.y * (gray.rows - 1);
    double radius = cfg.at("radius").get<double>() * std::min(gray.rows, gray.cols);
    if (radius < 20)
        return rejected(result, "DIAL_TOO_SMALL");
    cv::Mat bw;
    int method = cfg.at("dark_needle").get<bool>() ? cv::THRESH_BINARY_INV : cv::THRESH_BINARY;
    cv::threshold(gray, bw, 0, 255, method | cv::THRESH_OTSU);
    double ink = double(cv::countNonZero(bw)) / bw.total();
    if (ink < .008 || ink > .62)
        return rejected(result, "LOW_CONTRAST");
    auto at = [&](double c, double s, double r) {
        int u = cvRound(x + c * r), v = cvRound(y + s * r);
        return u >= 0 && u < bw.cols && v >= 0 && v < bw.rows && bw.at<uint8_t>(v, u) > 0;
    };
    double best = -1., angle = 0;
    std::array<double, 720> scores{};
    int rim = 0;
    std::array<int, 4> sectors{};
    // Require a supported circular rim as well as a radial, centre-connected
    // needle. A straight scratch on a rectangular instrument cannot pass.
    for (int i = 0; i < 720; i++) {
        double c = std::cos(i * .5 * rad), s = std::sin(i * .5 * rad);
        if (i % 4 == 0) {
            for (double r = .955 * radius; r < 1.045 * radius; r += .75)
                if (at(c, s, r)) {
                    ++rim;
                    ++sectors[i / 180];
                    break;
                }
        }
        double found = 0., length = 0., seen = 0.;
        for (int r = std::max(2, cvRound(.12 * radius)); r <= .83 * radius; r++) {
            ++seen;
            if (at(c, s, r)) {
                found += 1.;
                length = r / radius;
            }
        }
        double score = std::min(found / std::max(1., seen), length / .79);
        scores[i] = score;
        if (score > best) {
            best = score;
            angle = i * .5;
        }
    }
    result["rim"] = rim / 180.;
    result["needle"] = best;
    if (rim / 180. < cfg.at("ring_min").get<double>() ||
        *std::min_element(sectors.begin(), sectors.end()) < 10)
        return rejected(result, "DIAL_RIM");
    if (best < cfg.at("needle_min").get<double>())
        return rejected(result, "NEEDLE_LOST");
    double next = 0, sum = 0, offset = 0;
    int support = 0;
    for (int i = 0; i < 720; i++) {
        double distance = delta(i * .5, angle);
        if (distance > 12)
            next = std::max(next, scores[i]);
        if (distance <= 8 && scores[i] >= best - .10) {
            sum += scores[i];
            offset += (wrap(i * .5 - angle + 180) - 180) * scores[i];
            ++support;
        }
    }
    if (support > 30 || best - next < .15)
        return rejected(result, "AMBIGUOUS_NEEDLE");
    angle = wrap(angle + offset / sum);
    result["angle"] = angle;
    result["runner_up"] = next;
    result["axis"] = Json::array({center, Point{(x + std::cos(angle * rad) * radius * .8) / gray.cols,
                                                (y + std::sin(angle * rad) * radius * .8) / gray.rows}});
    auto val = interpolate_dial(cfg, angle);
    if (!val)
        return rejected(result, "DEAD_ARC");
    return numeric(result, point, *val);
}
Json digital(const cv::Mat& gray, const Json& point, Json result, const std::optional<Json>& ocr) {
    auto& cfg = point.at("digital");
    int decimals = cfg.at("decimals");
    std::string raw;
    if (!cfg.at("ocr").is_null()) {
        if (!ocr || !ocr->value("valid", false))
            return rejected(result, "OCR_UNCERTAIN");
        raw = ocr->at("text").get<std::string>();
        result["raw"] = raw;
        result["confidence"] = ocr->at("score");
        if (raw.starts_with("−"))
            raw.replace(0, std::string("−").size(), "-");
    } else {
        cv::Mat bw;
        cv::threshold(gray, bw, cfg.at("threshold").get<double>(), 255,
                      cfg.at("light_on_dark").get<bool>() ? cv::THRESH_BINARY : cv::THRESH_BINARY_INV);
        for (auto& box : cfg.at("forbidden"))
            if (fill(bw, region(box, bw.size())) > .18)
                return rejected(result, "EXTRA_MARK");
        if (!cfg.at("sign").is_null()) {
            double amount = fill(bw, region(cfg.at("sign"), bw.size()));
            if (amount > .37)
                raw = "-";
            else if (amount > .12)
                return rejected(result, "SIGN_UNCERTAIN");
        }
        if (decimals > 0 && fill(bw, region(cfg.at("dot"), bw.size())) < .38)
            return rejected(result, "DOT_MISSING");
        static constexpr int masks[] = {0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f};
        Json bits = Json::array();
        std::string digits;
        for (const auto& box : cfg.at("digits")) {
            cv::Mat d = bw(region(box, bw.size()));
            if (d.cols < 9 || d.rows < 16)
                return rejected(result, "DIGIT_TOO_SMALL");
            std::array<double, 7> ratios{fill(d, .25, .015, .5, .105),  fill(d, .84, .15, .145, .24),
                                         fill(d, .84, .61, .145, .24),  fill(d, .25, .88, .5, .105),
                                         fill(d, .015, .61, .145, .24), fill(d, .015, .15, .145, .24),
                                         fill(d, .25, .445, .5, .11)};
            int code = 0;
            for (int i = 0; i < 7; i++) {
                if (ratios[i] >= .46)
                    code |= 1 << i;
                else if (ratios[i] > .18)
                    return rejected(result, "SEGMENT_UNCERTAIN");
            }
            auto it = std::find(std::begin(masks), std::end(masks), code);
            if (it == std::end(masks))
                return rejected(result, "ILLEGAL_SEGMENTS");
            digits += char('0' + (it - std::begin(masks)));
            bits.push_back(code);
        }
        result["segments"] = std::move(bits);
        if (decimals > 0)
            digits.insert(digits.size() - decimals, 1, '.');
        raw += digits;
        result["raw"] = raw;
    }
    static const std::regex valid(R"(^[+-]?[0-9]+([.][0-9]+)?$)");
    if (raw.size() > 32 || !std::regex_match(raw, valid))
        return rejected(result, "FIELD_SYNTAX");
    size_t at = raw.find('.');
    int frac = at == std::string::npos ? 0 : int(raw.size() - at - 1);
    int digits = std::count_if(raw.begin(), raw.end(), [](char x) { return x >= '0' && x <= '9'; });
    if (frac != decimals || digits != cfg.at("length").get<int>())
        return rejected(result, "FIELD_LENGTH");
    return numeric(result, point, std::stod(raw));
}
} // namespace

std::optional<double> interpolate_dial(const Json& c, double angle) {
    if (!std::isfinite(angle))
        return {};
    if (c.contains("dead_arcs"))
        for (auto& arc : c.at("dead_arcs")) {
            double a = arc.at(0), b = arc.at(1);
            if (wrap(angle - a) <= wrap(b - a) + 1e-9)
                return {};
        }
    auto& ticks = c.at("ticks");
    if (ticks.size() < 2)
        return {};
    double start = ticks.front().at(0);
    double sign = c.at("clockwise").get<bool>() ? 1. : -1.;
    double t = wrap(sign * (angle - start)), acc = 0;
    std::optional<double> value;
    for (size_t i = 1; i < ticks.size(); ++i) {
        double a = ticks[i - 1][0], b = ticks[i][0], x = ticks[i - 1][1], y = ticks[i][1];
        double span = wrap(sign * (b - a));
        if (span < .5 || acc + span >= 359.5 || y <= x || a < 0 || b < 0 || a >= 360 || b >= 360)
            return {};
        if (t >= acc && t <= acc + span)
            value = x + (t - acc) / span * (y - x);
        acc += span;
    }
    return value;
}
std::array<float, 9> inverse_map(const Json& c, int width, int height) {
    int w = c.at("width"), h = c.at("height");
    auto corners = c.at("quad").get<Polygon>();
    require(corners.size() == 4 && valid_polygon(corners) && w > 1 && h > 1, "invalid perspective");
    cv::Point2f dst[] = {{0, 0}, {float(w - 1), 0}, {float(w - 1), float(h - 1)}, {0, float(h - 1)}};
    cv::Point2f original[4];
    for (int i = 0; i < 4; i++)
        original[i] = {float(corners[i].x * (width - 1)), float(corners[i].y * (height - 1))};
    auto matrix = cv::getPerspectiveTransform(dst, original);
    require(cv::checkRange(matrix) && std::abs(cv::determinant(matrix)) > 1e-10, "singular point mapping");
    std::array<float, 9> inverse{};
    for (int i = 0; i < 9; i++)
        inverse[i] = float(matrix.at<double>(i / 3, i % 3));
    return inverse;
}
bool located(const Json& c, const Frame& f) {
    if (c.at("locator").is_null())
        return true;
    auto name = c.at("locator").get<std::string>();
    if (!f.evaluated.contains(name))
        return false;
    auto q = c.at("quad").get<Polygon>();
    double l = 1, t = 1, r = 0, b = 0;
    for (auto& p : q) {
        l = std::min(l, p.x);
        t = std::min(t, p.y);
        r = std::max(r, p.x);
        b = std::max(b, p.y);
    }
    int matches = 0;
    for (auto& o : f.objects)
        if (o.observed && o.model == name &&
            iou(o.box, {l, t, r - l, b - t}) >= c.at("match_iou").get<double>()) {
            if (c.at("label") != o.label)
                return false;
            ++matches;
        }
    return matches == 1;
}
Json invalid_reading(const Json& c, const std::string& reason) {
    return rejected(base_reading(c), reason);
}
struct Instrument::Impl {
    cv::Mat baseline;
    std::string version;
};
Instrument::Instrument() : p(std::make_unique<Impl>()) {}
Instrument::~Instrument() = default;
void Instrument::reset() {
    p = std::make_unique<Impl>();
}
Json Instrument::measure(const Json& c, std::span<const uint8_t> pixels, const std::optional<Json>& ocr,
                         Extension* plugin) {
    if (c.at("version") != p->version) {
        reset();
        p->version = c.at("version");
    }
    int w = c.at("width"), h = c.at("height");
    require(pixels.size() == size_t(w) * h * 3, "RGB crop size mismatch");
    cv::Mat rgb(h, w, CV_8UC3, const_cast<uint8_t*>(pixels.data())), gray;
    cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
    Json result = base_reading(c);
    cv::Scalar mean, stddev;
    cv::meanStdDev(gray, mean, stddev);
    if (stddev[0] < 5 && c.at("kind") != "lamp")
        return rejected(result, "LOW_CONTRAST");
    auto a = align(gray, c);
    result["registration"] = {
        {"dx", a.x}, {"dy", a.y}, {"score", a.score}, {"anchors", c.at("anchors").size()}};
    if (!a.valid)
        return rejected(result, "MISREGISTERED");
    cv::Mat corrected;
    if (a.x || a.y) {
        auto m = cv::Mat_<double>(2, 3);
        m << 1, 0, -a.x, 0, 1, -a.y;
        cv::warpAffine(rgb, corrected, m, rgb.size(), cv::INTER_NEAREST, cv::BORDER_REPLICATE);
        rgb = corrected;
        cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
    }
    if (c.at("kind") == "extension") {
        if (!plugin || !rgb.isContinuous())
            return rejected(result, "EXTENSION_UNAVAILABLE");
        const auto& impl = c.at("implementation");
        auto answer = plugin->run({{"width", w}, {"height", h}, {"params", impl.at("params")}},
                                  {rgb.data, size_t(w) * h * 3});
        result["plugin"] = impl.at("digest");
        if (answer.is_null())
            return rejected(result, "EXTENSION_UNAVAILABLE");
        if (!answer.is_object() || !answer.contains("valid") || !answer.at("valid").is_boolean()) {
            plugin->reject();
            return rejected(result, "EXTENSION_CONTRACT");
        }
        if (answer.at("valid") != true)
            return rejected(result, "EXTENSION_INVALID");
        if (answer.contains("confidence")) {
            if (!answer.at("confidence").is_number() || answer.at("confidence") < 0 ||
                answer.at("confidence") > 1) {
                plugin->reject();
                return rejected(result, "EXTENSION_CONFIDENCE");
            }
            result["confidence"] = answer.at("confidence");
        }
        if (c.at("output") == "measurement" && answer.contains("value") && answer.at("value").is_number())
            return numeric(result, c, answer.at("value"));
        if (c.at("output") == "state" && answer.contains("state") && answer.at("state").is_string() &&
            identifier(answer.at("state").get<std::string>())) {
            result["state"] = answer.at("state");
            success(result);
            return result;
        }
        plugin->reject();
        return rejected(result, "EXTENSION_CONTRACT");
    }
    if (c.at("kind") == "analog")
        return analog(gray, c, result);
    if (c.at("kind") == "digital") {
        if (ocr && (std::abs(a.x) > 1 || std::abs(a.y) > 1))
            return rejected(result, "OCR_ALIGNMENT");
        return digital(gray, c, result, ocr);
    }
    auto& cfg = c.at("device");
    auto area = region(cfg.at("area"), rgb.size());
    cv::Mat field = gray(area);
    if (c.at("kind") == "lamp") {
        auto color = cv::mean(rgb(area));
        double v = std::max({color[0], color[1], color[2]});
        std::string state = "OFF";
        if (v >= cfg.at("threshold").get<int>()) {
            if (color[0] > color[1] * 1.35 && color[0] > color[2] * 1.35)
                state = "RED";
            else if (color[1] > color[0] * 1.25 && color[1] > color[2] * 1.25)
                state = "GREEN";
            else if (std::min(color[0], color[1]) > color[2] * 1.6)
                state = "AMBER";
            else
                return rejected(result, "GLARE_OR_UNKNOWN_COLOR");
        }
        result["state"] = state;
        result["brightness"] = v;
    } else if (c.at("kind") == "surface") {
        if (p->baseline.empty()) {
            p->baseline = field.clone();
            return rejected(result, "BASELINE");
        }
        cv::Mat diff;
        cv::absdiff(field, p->baseline, diff);
        cv::threshold(diff, diff, cfg.at("threshold").get<double>(), 255, cv::THRESH_BINARY);
        double fraction = double(cv::countNonZero(diff)) / diff.total();
        result["fraction"] = fraction;
        result["state"] = fraction >= cfg.at("change").get<double>() ? "VISIBLE_CHANGE" : "BASELINE";
    } else if (c.at("kind") == "valve") {
        cv::Mat mask;
        cv::threshold(field, mask, cfg.at("threshold").get<double>(), 255, cv::THRESH_BINARY_INV);
        auto m = cv::moments(mask, true);
        if (m.m00 < 16 || m.m00 > field.total() * .55)
            return rejected(result, "MARKER_NOT_FOUND");
        double linear = std::hypot(m.mu20 - m.mu02, 2 * m.mu11) / std::max(1., m.mu02 + m.mu20);
        if (linear < .65)
            return rejected(result, "AXIS_AMBIGUOUS");
        double angle = wrap(.5 * std::atan2(2 * m.mu11, m.mu20 - m.mu02) / rad);
        double d = delta(angle, cfg.at("reference").get<double>());
        d = std::min(d, 180 - d);
        result["angle"] = angle;
        result["state"] = d < 15 ? "ALIGNED" : (d > 75 ? "PERPENDICULAR" : "INTERMEDIATE");
    } else
        return rejected(result, "UNSUPPORTED");
    success(result);
    return result;
}

QualitySample QualityCheck::measure(std::span<const uint8_t> bytes, const Json& cfg, Millis pts) {
    require(bytes.size() == size_t(width * height), "bad diagnostic luma size");
    cv::Mat image(height, width, CV_8UC1, const_cast<uint8_t*>(bytes.data()));
    cv::Scalar mean, stddev, der_mean, der_std;
    cv::Mat lap;
    cv::meanStdDev(image, mean, stddev);
    cv::Laplacian(image, lap, CV_32F);
    cv::meanStdDev(lap, der_mean, der_std);
    double brightness = mean[0], contrast = stddev[0], sharpness = der_std[0] * der_std[0];
    QualitySample out;
    if (brightness < cfg.at("dark").get<double>())
        out.faults.insert("dark");
    else if (brightness > cfg.at("bright").get<double>())
        out.faults.insert("bright");
    else if (contrast < cfg.at("contrast").get<double>())
        out.faults.insert("obscured");
    else if (sharpness < cfg.at("sharpness").get<double>())
        out.faults.insert("blur");
    double diff = -1;
    if (!previous.empty()) {
        cv::Mat old(height, width, CV_8UC1, previous.data());
        diff = cv::norm(old, image, cv::NORM_L1) / bytes.size();
        if (diff > cfg.at("freeze_diff").get<double>() || !out.faults.empty())
            unchanged_since = pts;
        int freeze = cfg.at("freeze_ms");
        if (freeze && !cfg.at("static").get<bool>() && pts - unchanged_since >= freeze)
            out.faults.insert("freeze");
    } else
        unchanged_since = pts;
    previous.assign(bytes.begin(), bytes.end());
    int limit = cfg.at("shift_px");
    double shift = 0;
    if (limit && out.faults.empty()) {
        if (reference.empty())
            reference = previous;
        else {
            cv::Mat ref(height, width, CV_8UC1, reference.data()), a, b;
            ref.convertTo(a, CV_32F);
            image.convertTo(b, CV_32F);
            double response = 0;
            auto offset = cv::phaseCorrelate(a, b, cv::noArray(), &response);
            if (response > .25) {
                shift = std::hypot(offset.x, offset.y);
                if (shift >= limit)
                    out.faults.insert("shift");
            }
        }
    }
    out.facts = {{"brightness", brightness},
                 {"contrast", contrast},
                 {"laplacian", sharpness},
                 {"difference", diff},
                 {"shift_px", shift}};
    return out;
}
} // namespace ais
