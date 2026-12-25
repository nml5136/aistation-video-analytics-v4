#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ais {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Millis = int64_t;

void require(bool ok, std::string_view reason);
Millis now_ms();
std::string sha256(std::string_view bytes);
std::string sha_file(const fs::path& file);
std::string random_id();
std::string read_file(const fs::path& path, size_t limit = 2 * 1024 * 1024);
void write_atomic(const fs::path& path, std::string_view bytes);
bool identifier(std::string_view id);
fs::path confined(const fs::path& root, const fs::path& relative);

struct Point {
    double x{}, y{};
};
struct Box {
    double x{}, y{}, w{}, h{};
    double area() const;
    Point center() const;
    Point foot() const;
    bool contains(Point p) const;
};
using Polygon = std::vector<Point>;
void to_json(Json&, const Point&);
void from_json(const Json&, Point&);
void to_json(Json&, const Box&);
void from_json(const Json&, Box&);
double distance(Point a, Point b);
double iou(Box a, Box b);
double intersection(Box a, Box b);
bool contains(const Polygon&, Point);
double signed_distance(Point a, Point b, Point p);
std::optional<Point> cross_segment(Point a, Point b, Point p, Point q);
bool valid_polygon(const Polygon&);

struct Mapping {
    int width{}, height{}, left{}, top{};
    double sx{}, sy{};
};
Mapping resize_mapping(int sw, int sh, int w, int h, const std::string& pre);
struct Detection {
    int label{};
    float score{};
    Box box;
};
// TensorRT GPU projection -> network pixel boxes. Does not rescale a second time.
std::vector<Detection> decode(std::span<const float> tensor, int w, int h, const std::string& mode,
                              std::span<const float> thresholds, double nms, size_t top = 300);

struct Scope {
    std::string tenant, graph;
    bool test{};
    std::string str() const;
    auto operator<=>(const Scope&) const = default;
};
struct Model {
    std::string id, artifact, mode, family, preprocess, decoder, input;
    fs::path path;
    std::vector<std::string> labels, outputs;
    std::set<std::string> sources;
    int uid{}, width{}, height{}, batch{}, period_ms{}, limit{}, sm{};
    double threshold{}, nms{}, margin{};
    std::string gpu;
    std::set<std::string> targets;
    std::string via;
    size_t stage{};
    Box window{0, 0, 1, 1};
    double min_score{};
    int min_width{8}, min_height{8};
    bool detector() const;
};
struct Source {
    std::string id, ref, uri, source_sha;
    int period_ms{}, silence_ms{};
    bool live{}, loop{};
    Json quality;
};
struct Node {
    std::string id, op;
    std::vector<size_t> deps;
    Json args;
};
struct Binding {
    std::string id, code, source, mode;
    size_t root{};
    std::vector<size_t> steps;
    int period_ms{}, hits{}, hold_ms{}, max_gap_ms{}, recover_ms{}, recover_hits{}, cooldown_ms{},
        repeat_ms{};
    bool evidence{}, review{}, record{};
    Json schedule, limits, review_config;
    std::string fingerprint;
};
class Extension;
struct Plan {
    std::map<std::string, std::shared_ptr<Extension>> extensions;
    Scope scope;
    uint64_t revision{};
    int gpu{}, timeout_us{}, queue{}, latency_ms{}, pre_sec{}, post_sec{}, budget{};
    std::string tracker, surface;
    bool live{}, trace{};
    std::vector<Source> sources;
    std::vector<Model> models;
    std::vector<Node> nodes;
    std::vector<Binding> bindings;
    std::map<std::string, Json> points;
    std::map<std::string, std::string> producers; // point -> sample binding, if explicitly scheduled
    int live_slots{};
    // Runtime pad indexes are stable across source-list reordering, and may be sparse.
    std::map<unsigned, std::string> pads;
    std::map<std::string, std::string> source_hashes;
    std::string geometry_hash, shared_hash;
    bool can_update(const Plan& next) const;
    const Model& model(const std::string&) const;
    const Source& source(const std::string&) const;
    static Plan parse(const Json&, const fs::path& home, bool verify = true);
};
const std::set<std::string>& operators();

struct Landmark {
    Point point{};
    double score{};
};
struct Object {
    std::string model, label, track;
    Box box;
    double score{};
    bool observed{true};
    std::vector<Landmark> pose;
    std::map<std::string, Json> attributes;
};
void to_json(Json&, const Object&);
void from_json(const Json&, Object&);

struct Frame {
    std::string source, session;
    int width{}, height{};
    uint64_t seq{}, epoch{}, decoded_ordinal{};
    Millis pts{}, utc{}, decoded_ms{};
    bool live{}, discontinuity{};
    std::vector<Object> objects;
    std::set<std::string> evaluated;
    std::set<std::string> due;
    bool scheduled{};
    std::set<std::string> faults;
    std::map<std::string, Json> readings;
    std::string key() const;
    Json stamp() const;
};
void from_json(const Json&, Frame&);

struct Record {
    std::string id, kind, binding, code, transition, subject;
    Json body;
    bool evidence{}, review{}, record{};
    Json json() const;
};
struct Preview {
    Millis pts{};
    std::string jpeg;
};
struct Report {
    Scope scope;
    uint64_t revision{};
    Json frame;
    std::vector<Record> records;
    std::string jpeg; // encoded event preview only, no raw surface pointers
    std::string clip;
    std::vector<Preview> context;
    std::map<std::string, bool> follow; // event ID -> last requested post-event preview
    std::string follow_jpeg;
    Json trace;
};

class Rules {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    explicit Rules(std::shared_ptr<const Plan>);
    ~Rules();
    Rules(Rules&&) noexcept;
    Rules& operator=(Rules&&) noexcept;
    Report process(const Frame&);
    Report health(const std::string& source, const std::string& session, Millis utc, bool up);
    void update(std::shared_ptr<const Plan> next);
    Json metrics() const;
};
} // namespace ais
