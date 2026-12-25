#include "ais/core.hpp"
#include "ais/instrument.hpp"
#include "ais/logic.hpp"
#include "ais/measure.hpp"
#include "ais/store.hpp"
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <sqlite3.h>

using namespace ais;
namespace {
int checks{};
void expect(bool result, std::string_view msg) {
    ++checks;
    if (!result)
        throw std::runtime_error(std::string(msg));
}
template <class Fn> void rejects(Fn fn, std::string_view msg) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    expect(rejected, msg);
}
std::span<const uint8_t> pixels(const cv::Mat& m) {
    return {m.ptr(), m.total() * m.elemSize()};
}
void timing() {
    Measure m;
    expect(m.json().at("lifetime_p95_upper_us") == 0, "no samples");
    for (int i = 0; i < 100; ++i)
        m.observe(180001, 4);
    for (int i = 0; i < 900; ++i)
        m.observe(1000, 2);
    auto j = m.json();
    expect(j.at("window_calls") == 512 && j.at("p95_us") == 1000 && j.at("lifetime_p95_upper_us") == 180001,
           "rolling latency does not hide slow startup");
    m.observe(7000000, 1);
    j = m.json();
    expect(j.at("calls") == 1001 && j.at("samples") == 2201 && j.at("sum_us") == 25900100,
           "batch accounting");
    expect(j.at("lifetime_p95_upper_us") == 200000 && j.at("cumulative_us").back().back() == 1000,
           "overflow and inclusive boundaries");
    expect(j.at("cumulative_us").at(3).back() == 900 && j.at("max_us") == 7000000,
           "exact boundary and overflow");
}
void geometry() {
    Polygon square = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    expect(valid_polygon(square) && contains(square, {.5, .5}) && contains(square, {0, .5}),
           "closed polygon");
    expect(!valid_polygon({{0, 0}, {.8, 1}, {1, 0}, {0, 1}}), "self intersection");
    expect(!cross_segment({.5, .2}, {.5, .8}, {.3, .83}, {.5, .83}), "extension is not a line");
    expect(cross_segment({.5, .2}, {.5, .8}, {.3, .77}, {.5, .77}).has_value(), "endpoint of trajectory");
    expect(!cross_segment({.5, .2}, {.5, .8}, {.5, .4}, {.5, .7}), "collinear");
    auto a = resize_mapping(1920, 1080, 640, 640, "bgr114-origin");
    auto b = resize_mapping(1920, 1080, 640, 640, "rgb114-center");
    auto c = resize_mapping(1920, 1080, 640, 640, "rgb-stretch");
    expect(a.top == 0 && a.height == 360 && a.sx == a.sy, "YOLOX top left");
    expect(b.top == 140 && b.height == 360 && b.sx == b.sy, "FCOS center");
    expect(c.top == 0 && c.height == 640 && c.sx != c.sy, "D-FINE stretch");
}
void decoder() {
    std::vector<float> thresholds{.25f, .25f};
    std::vector<float> detections{50, 50, 20, 20, .9, 1, 52, 52, 20, 20, .8, 1, 51, 51, 20, 20, .7, 0};
    auto hits = decode(detections, 100, 100, "xywh6", thresholds, .5);
    expect(hits.size() == 2 && hits[0].box.x == 40 && hits[1].label == 0, "class aware NMS");
    detections = {5, 10, 80, 90, .65f, 0};
    auto xyxy = decode(detections, 100, 100, "xyxy6", thresholds, 1);
    expect(xyxy.size() == 1 && xyxy[0].box.w == 75 && xyxy[0].box.h == 80, "D-FINE no double scaling");
    detections[5] = 2;
    rejects([&] { decode(detections, 100, 100, "xyxy6", thresholds, 1); }, "wrong class count");
    detections[4] = NAN;
    detections[5] = 1;
    rejects([&] { decode(detections, 100, 100, "xyxy6", thresholds, 1); }, "NaN probability");
    std::vector<float> grid(6 * 8400);
    size_t offset = 6 * (6400 + 41);
    grid[offset + 4] = .8;
    auto g = decode(grid, 640, 640, "grid6", thresholds, .45);
    expect(g.size() == 1 && g[0].box.x == 8 && g[0].box.y == 8 && g[0].box.w == 16, "YOLOX stride 16");
}
void calibration() {
    auto a = Json::parse(R"({"clockwise":true,"ticks":[[315,0],[45,1.6]]})");
    expect(std::abs(interpolate_dial(a, 0).value() - .8) < 1e-8, "D01 crossing zero");
    expect(!interpolate_dial(a, 180), "D01 dead arc");
    a["dead_arcs"] = {{350, 10}};
    expect(!interpolate_dial(a, 355) && !interpolate_dial(a, 5) && !interpolate_dial(a, 10),
           "D03 dead zone");
    a["ticks"] = {{0, 0}, {360, 1}};
    expect(!interpolate_dial(a, 80), "D03 repeated tick");
    a = Json::parse(R"({"clockwise":false,"ticks":[[70,-0.1],[0,0],[300,2.2]]})");
    expect(std::abs(interpolate_dial(a, 330).value() - 1.1) < 1e-8, "D02 descending angles");
    auto c = Json::parse(R"({"id":"P1","version":"r2","kind":"analog","width":256,"height":256,"unit":"MPa",
        "scale":1.0,"minimum":0.0,"maximum":1.6,"quad":[[0,0],[1,0],[1,1],[0,1]],"anchors":[],"max_shift":4,
        "analog":{"center":[0.5,0.5],"radius":0.43,"ticks":[[315,0],[45,1.6]],"clockwise":true,
        "needle_min":0.57,"ring_min":0.49,"dark_needle":true}})");
    auto h = inverse_map(c, 256, 256);
    expect(std::abs(h[0] - 1) < 1e-5 && std::abs(h[4] - 1) < 1e-5, "perspective");
    cv::Mat face(256, 256, CV_8UC3, cv::Scalar::all(245));
    Instrument reader;
    auto color = cv::Scalar::all(12);
    cv::circle(face, {128, 128}, 110, color, 4);
    cv::circle(face, {128, 128}, 9, color, -1);
    cv::line(face, {128, 128}, {213, 128}, color, 4);
    auto result = reader.measure(c, pixels(face));
    expect(result.at("valid").get<bool>() && std::abs(result.at("value").get<double>() - .8) < .045,
           "read radial needle");
    cv::line(face, {128, 128}, {43, 128}, color, 4);
    result = reader.measure(c, pixels(face));
    expect(!result.at("valid").get<bool>() && !result.contains("value"), "ambiguous double pointer");
    face.setTo(cv::Scalar::all(245));
    cv::rectangle(face, {10, 10}, {245, 245}, color, 4);
    cv::line(face, {128, 128}, {218, 128}, color, 4);
    result = reader.measure(c, pixels(face));
    expect(!result.at("valid").get<bool>() && !result.contains("value"), "rectangle plus scratch");
    face.setTo(cv::Scalar::all(0));
    expect(!reader.measure(c, pixels(face)).at("valid").get<bool>(), "black image");
    c["kind"] = "digital";
    c["minimum"] = -100;
    c["digital"] = {{"ocr", "ctc"}, {"decimals", 1}, {"length", 2}};
    for (int x = 0; x < 256; x += 32)
        cv::line(face, {x, 0}, {x, 255}, cv::Scalar::all(255), 6);
    auto read = [&](std::string raw) {
        return reader.measure(c, pixels(face), Json{{"valid", true}, {"text", raw}, {"score", .98}});
    };
    expect(read("−3.2").at("value") == -3.2, "D06 Unicode minus");
    for (auto raw : {" -.5", "12", "3", "ABC12", "ERR", "03.2", "3.2 MPa", "-3..2"})
        expect(!read(raw).contains("value"), "D07 strict field");
}
void frames() {
    auto cfg = Json::parse(
        R"({"dark":12,"bright":245,"contrast":5,"sharpness":4,"freeze_ms":3000,"freeze_diff":0.1,
          "static":false,"shift_px":0})");
    QualityCheck q;
    std::vector<uint8_t> plane(160 * 96);
    expect(q.measure(plane, cfg, 0).faults.contains("dark"), "dark");
    for (size_t i = 0; i < plane.size(); i++)
        plane[i] = uint8_t(i % 211);
    expect(q.measure(plane, cfg, 1000).faults.empty(), "good frame");
    expect(q.measure(plane, cfg, 4000).faults.contains("freeze"), "frozen");
    cfg["static"] = true;
    expect(q.measure(plane, cfg, 5000).faults.empty(), "static meter");
    auto schedule = Json::parse(R"([{"weekdays":[1],"offset_minutes":480,"start":1320,"end":360}])");
    // Monday 2024-01-01, UTC 14:00 = 22:00 UTC+8.
    expect(logic::on_shift(schedule, 1704117600000LL), "Monday night shift");
    expect(logic::on_shift(schedule, 1704135600000LL), "overnight continuation");
    expect(!logic::on_shift(schedule, 1704150000000LL), "shift end");
}
void durability() {
    auto base = fs::temp_directory_path() / ("ais-test-" + random_id());
    {
        Store store(base);
        Frame f;
        f.source = "cam";
        f.session = "run";
        f.seq = 3;
        Report r;
        r.scope = {"tenant", "gate", true};
        r.revision = 1;
        r.frame = f.stamp();
        r.records.push_back({"one",
                             "reading",
                             "gauge",
                             "I01",
                             "GOOD",
                             "P1",
                             {{"valid", true}, {"value", 0}, {"calibration", "v1"}},
                             false,
                             false,
                             false});
        store.push(r);
        store.push(r);
        auto& record = r.records.at(0);
        record.id = "two";
        record.body = {{"valid", false}, {"calibration", "v1"}};
        record.transition = "INVALID";
        store.push(r);
        store.drain();
        auto metrics = store.metrics();
        expect(metrics.at("duplicates") == 1 && metrics.at("committed") == 2, "outbox idempotent");
    }
    sqlite3* db{};
    expect(sqlite3_open((base / "events.db").c_str(), &db) == SQLITE_OK, "reopen");
    sqlite3_stmt* s{};
    sqlite3_prepare_v2(db, "SELECT last_event,good_event FROM last_reading", -1, &s, nullptr);
    expect(sqlite3_step(s) == SQLITE_ROW && std::string((const char*)sqlite3_column_text(s, 0)) == "two" &&
               std::string((const char*)sqlite3_column_text(s, 1)) == "one",
           "invalid cannot overwrite good");
    sqlite3_finalize(s);
    sqlite3_close(db);
    fs::remove_all(base);
}
} // namespace
int main() {
    try {
        cv::setNumThreads(1);
        timing();
        geometry();
        decoder();
        calibration();
        frames();
        durability();
        std::cout << checks << " native checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "failed at " << checks << ": " << e.what() << '\n';
        return 1;
    }
}
