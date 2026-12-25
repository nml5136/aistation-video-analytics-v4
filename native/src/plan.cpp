#include "ais/core.hpp"
#include "ais/extension.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <fcntl.h>
#include <fstream>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <stdexcept>
#include <unistd.h>

namespace ais {
void require(bool ok, std::string_view reason) {
    if (!ok)
        throw std::invalid_argument(std::string(reason));
}
Millis now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}
static std::string hex(const unsigned char* data, size_t n) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; i++) {
        s += digits[data[i] >> 4];
        s += digits[data[i] & 15];
    }
    return s;
}
std::string random_id() {
    unsigned char id[16];
    require(RAND_bytes(id, sizeof(id)) == 1, "random source failed");
    return hex(id, sizeof(id));
}
std::string sha256(std::string_view bytes) {
    unsigned char out[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    require(EVP_Digest(bytes.data(), bytes.size(), out, &len, EVP_sha256(), nullptr) == 1, "digest failed");
    return hex(out, len);
}
std::string sha_file(const fs::path& file) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    require(md && EVP_DigestInit_ex(md.get(), EVP_sha256(), nullptr) == 1, "digest init failed");
    std::ifstream in(file, std::ios::binary);
    require(bool(in), "engine unavailable");
    std::array<char, 65536> buf;
    while (in) {
        in.read(buf.data(), buf.size());
        require(EVP_DigestUpdate(md.get(), buf.data(), in.gcount()) == 1, "hash failed");
    }
    require(in.eof(), "cannot read artifact");
    unsigned char out[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    require(EVP_DigestFinal_ex(md.get(), out, &len) == 1, "digest failed");
    return hex(out, len);
}
std::string read_file(const fs::path& path, size_t limit) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    require(bool(in) && in.tellg() >= 0 && uint64_t(in.tellg()) <= limit, "missing or oversized file");
    std::string s(size_t(in.tellg()), '\0');
    in.seekg(0);
    require(bool(in.read(s.data(), s.size())), "short read");
    return s;
}
void write_atomic(const fs::path& path, std::string_view bytes) {
    fs::create_directories(path.parent_path());
    fs::path tmp = path.string() + ".tmp." + random_id();
    int fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0)
        throw std::runtime_error("cannot create file");
    try {
        while (!bytes.empty()) {
            ssize_t n = ::write(fd, bytes.data(), bytes.size());
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("write failed");
            bytes.remove_prefix(size_t(n));
        }
        if (::fsync(fd))
            throw std::runtime_error("sync failed");
        ::close(fd);
        fd = -1;
        fs::rename(tmp, path);
        int dir = ::open(path.parent_path().c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
        if (dir >= 0) {
            ::fsync(dir);
            ::close(dir);
        }
    } catch (...) {
        if (fd >= 0)
            ::close(fd);
        std::error_code ec;
        fs::remove(tmp, ec);
        throw;
    }
}
bool identifier(std::string_view s) {
    auto alnum = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    if (s.empty() || s.size() > 63 || !alnum(s.front()))
        return false;
    for (char c : s)
        if (!alnum(c) && c != '_' && c != '-' && c != '.')
            return false;
    return true;
}
fs::path confined(const fs::path& root, const fs::path& relative) {
    auto path = fs::canonical(root / relative);
    auto rel = path.lexically_relative(fs::canonical(root));
    require(!rel.empty() && rel != "." && *rel.begin() != "..", "artifact outside allowed directory");
    return path;
}
static bool digest(std::string_view s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}
static std::string name(const Json& j, const char* key) {
    auto str = j.at(key).get<std::string>();
    require(identifier(str), "invalid identifier");
    return str;
}
static int integer(const Json& j, const char* k, int lo, int hi) {
    auto& x = j.at(k);
    require(x.is_number_integer() && x >= lo && x <= hi, "integer out of range");
    return x.get<int>();
}
std::string Scope::str() const {
    return tenant + "/" + (test ? "test" : "live") + "/" + graph;
}
bool Model::detector() const {
    return decoder == "grid6" || decoder == "xywh6" || decoder == "xyxy6";
}
const Model& Plan::model(const std::string& id) const {
    for (const auto& m : models)
        if (m.id == id)
            return m;
    throw std::invalid_argument("unknown model");
}
const Source& Plan::source(const std::string& id) const {
    for (const auto& s : sources)
        if (s.id == id)
            return s;
    throw std::invalid_argument("unknown source");
}
const std::set<std::string>& operators() {
    static const std::set<std::string> ops = {
        "objects", "inside",   "cross",   "direction", "stationary", "associate", "clusters", "attribute",
        "gesture", "fall",     "climb",   "occupancy", "count",      "all",       "any",      "not",
        "hold",    "sequence", "quality", "heartbeat", "reading",    "device",    "inspect",  "gate",
        "compare", "state_is", "roi",     "extension", "conflict"};
    return ops;
}
static Model read_model(const Json& j, const fs::path& home, bool verify) {
    Model m;
    m.id = name(j, "id");
    m.artifact = j.at("artifact");
    require(digest(m.artifact), "invalid artifact");
    m.uid = integer(j, "uid", 1, 1024);
    m.mode = j.at("mode");
    if (m.mode == "object") {
        const auto& sel = j.at("selector");
        m.targets = sel.at("labels").get<std::set<std::string>>();
        if (sel.contains("via") && !sel.at("via").is_null())
            m.via = name(sel, "via");
        m.window = sel.at("window").get<Box>();
        const auto& w = m.window;
        m.min_score = sel.at("min_score");
        m.min_width = integer(sel, "min_width", 1, 4096);
        m.min_height = integer(sel, "min_height", 1, 4096);
        require(!m.targets.empty() && w.x >= 0 && w.y >= 0 && w.x + w.w <= 1.000001 &&
                    w.y + w.h <= 1.000001 && m.min_score >= 0 && m.min_score <= 1,
                "invalid target selector");
    }
    m.period_ms = integer(j, "period_ms", 1, 3600000);
    m.limit = integer(j, "limit", 1, 128);
    m.margin = j.at("margin").get<double>();
    require(m.margin >= 0 && m.margin <= 1, "invalid margin");
    m.sources = j.at("sources").get<std::set<std::string>>();
    const auto& e = j.at("engine");
    if (verify) {
        auto path = confined(home / "artifacts", m.artifact);
        auto bytes = read_file(confined(path, "manifest.json"));
        require(sha256(bytes) == m.artifact && Json::parse(bytes) == e, "engine manifest mismatch");
        m.path = confined(path, "model.engine");
        require(sha_file(m.path) == e.at("engine_sha").get<std::string>(), "engine SHA mismatch");
    }
    require(e.at("abi") == "ais-engine/1" && e.at("trt") == "10.16.0", "engine ABI mismatch");
    m.width = integer(e, "width", 8, 4096);
    m.height = integer(e, "height", 8, 4096);
    m.batch = integer(e, "batch", 1, 64);
    m.input = name(e, "input");
    m.labels = e.at("labels").get<std::vector<std::string>>();
    if (j.contains("canonical_labels")) {
        auto labels = j.at("canonical_labels").get<std::vector<std::string>>();
        require(labels.size() == m.labels.size() &&
                    std::set<std::string>(labels.begin(), labels.end()).size() == labels.size() &&
                    e.at("family") != "simcc" && e.at("family") != "ctc",
                "invalid canonical label map");
        m.labels = std::move(labels);
    }
    m.outputs = e.at("outputs").get<std::vector<std::string>>();
    require(!m.labels.empty() && m.labels.size() <= 2048, "invalid class table");
    for (auto& label : m.labels)
        require(!label.empty() && label.find_first_of("\n\r;") == std::string::npos, "bad class label");
    for (auto& out : m.outputs)
        require(identifier(out), "invalid output name");
    m.family = e.at("family");
    m.preprocess = e.at("preprocess");
    m.decoder = e.at("decoder");
    m.threshold = e.at("threshold");
    m.nms = e.at("nms");
    m.sm = e.at("sm");
    m.gpu = e.at("gpu");
    require(m.threshold > 0 && m.threshold <= 1 && m.nms > 0 && m.nms <= 1, "invalid thresholds");
    const std::map<std::string, std::string> approved{
        {"yolox", "bgr114-origin/grid6"},  {"fcos", "rgb114-center/xywh6"},
        {"yolo11", "rgb114-center/xywh6"}, {"dfine", "rgb-stretch/xyxy6"},
        {"xyxy", "rgb-stretch/xyxy6"},     {"imagenet", "rgb-imagenet/logits"},
        {"simcc", "rgb-pose/simcc"},       {"ctc", "rgb-text/ctc"}};
    require(approved.contains(m.family) && approved.at(m.family) == m.preprocess + "/" + m.decoder,
            "parser mismatch");
    require((m.detector() && (m.mode == "primary" || m.mode == "frame")) || m.mode == "object" ||
                (m.decoder == "ctc" && m.mode == "field"),
            "unsupported inference placement");
    require(m.outputs.size() == (m.decoder == "simcc" ? 2 : 1), "output count");
    if (m.detector())
        require(m.outputs.front() == "ais_detections", "output name");
    return m;
}

Plan Plan::parse(const Json& j, const fs::path& home, bool verify) {
    require(j.at("abi") == "ais-graph/4", "unsupported graph ABI");
    Plan p;
    auto& k = j.at("key");
    p.scope = {name(k, "tenant"), name(k, "graph"), k.at("test").get<bool>()};
    require(j.at("revision").is_number_unsigned() && j.at("revision") > 0, "invalid revision");
    p.revision = j.at("revision");
    p.gpu = integer(j, "gpu", 0, 63);
    const auto& g = j.at("pipeline");
    p.timeout_us = integer(g, "timeout_us", 1000, 500000);
    p.queue = integer(g, "queue", 1, 64);
    p.latency_ms = integer(g, "latency_ms", 0, 60000);
    p.pre_sec = integer(g, "pre_sec", 0, 90);
    p.post_sec = integer(g, "post_sec", 1, 180);
    p.budget = integer(g, "budget_mb", 128, 65536);
    p.tracker = g.at("tracker");
    p.surface = g.value("surface", "nv12");
    require(p.surface == "nv12" || p.surface == "rgba", "unsupported surface layout");
    require(p.tracker == "iou" || p.tracker == "nvdcf" || p.tracker == "nvsort" || p.tracker == "off",
            "unknown tracker");
    p.trace = g.at("trace");
    require(!p.trace || p.scope.test, "frame trace is test-only");
    p.live = j.at("live");
    p.live_slots = g.contains("live_slots") ? integer(g, "live_slots", 0, 64) : 0;
    require(!p.live_slots || (p.live && j.at("sources").size() <= size_t(p.live_slots)),
            "invalid RTSP slot budget");
    require(!j.at("sources").empty() && j.at("sources").size() <= 64, "source count");
    std::set<std::string> ids, refs;
    for (const auto& x : j.at("sources")) {
        Source s;
        s.id = name(x, "id");
        s.ref = name(x, "ref");
        s.source_sha = x.at("source_sha");
        require(ids.insert(s.id).second && refs.insert(s.ref).second && digest(s.source_sha),
                "duplicate source or bad SHA");
        s.period_ms = integer(x, "period_ms", 1, 60000);
        s.silence_ms = integer(x, "silence_ms", 500, 600000);
        s.loop = x.at("loop");
        s.live = p.live;
        s.quality = x.at("quality");
        require(!s.loop || (!s.live && p.scope.test), "loop only for test files");
        if (verify) {
            auto file = confined(home / "sources", fs::path(p.scope.tenant) / (s.ref + ".json"));
            auto data = read_file(file, 32768);
            require(sha256(data) == s.source_sha, "source entry changed");
            auto item = Json::parse(data);
            require(item.at("test") == p.scope.test, "source namespace mismatch");
            s.uri = item.at("uri").get<std::string>();
            bool rtsp = s.uri.starts_with("rtsp://") || s.uri.starts_with("rtsps://");
            require((s.live && rtsp) || (!s.live && s.uri.starts_with("file:///")),
                    "unsupported source transport");
            require(s.uri.find_first_of("\n\r") == std::string::npos &&
                        s.uri.find('\0') == std::string::npos,
                    "bad source");
        }
        p.pads.emplace(p.sources.size(), s.id);
        p.sources.push_back(std::move(s));
    }
    require(j.at("models").size() <= 24, "model count");
    std::set<std::string> model_ids;
    int primary = 0;
    for (const auto& x : j.at("models")) {
        Model m = read_model(x, home, verify);
        require(model_ids.insert(m.id).second && m.uid == int(p.models.size()) + 1, "model id or order");
        require(!m.sources.empty(), "model without sources");
        for (auto& id : m.sources)
            p.source(id);
        if (m.mode == "primary")
            require(++primary == 1 && m.uid == 1, "only one primary, first in group");
        if (m.mode == "object") {
            require(primary == 1 && p.tracker != "off", "object crops require tracks");
            const auto& parent = m.via.empty() ? p.models.front() : p.model(m.via);
            if (!m.via.empty()) {
                require(parent.mode == "object" && parent.detector() && m.decoder != "simcc",
                        "ROI parent detector required");
                m.stage = parent.stage + 1;
                require(m.stage < 4, "ROI depth exceeded");
            }
            const auto& labels = parent.labels;
            for (const auto& label : m.targets)
                require(std::find(labels.begin(), labels.end(), label) != labels.end(),
                        "unknown target class");
            require(m.decoder != "simcc" || m.targets == std::set<std::string>{"person"}, "pose selector");
        }
        p.models.push_back(std::move(m));
    }
    require(primary > 0 || p.tracker == "off", "tracker requires primary");
    auto plugins = j.value("extensions", Json::object());
    require(plugins.is_object() && plugins.size() <= 16, "invalid plugin declarations");
    auto resolve = [&](const Json& config, const std::string& output) {
        auto key = config.at("implementation").at("digest").get<std::string>();
        const auto& manifest = plugins.at(key);
        require(manifest.at("output") == output && config.at("implementation").at("params").is_object(),
                "extension contract mismatch");
        if (!p.extensions.contains(key))
            p.extensions[key] = std::make_shared<Extension>(home, p.scope, key, manifest);
    };
    for (auto& [id, c] : j.at("points").items()) {
        require(identifier(id) && c.at("id") == id, "point id");
        p.source(c.at("source").get<std::string>());
        auto quad = c.at("quad").get<Polygon>();
        require(quad.size() == 4 && valid_polygon(quad), "invalid point quad");
        integer(c, "width", 32, 1024);
        integer(c, "height", 24, 1024);
        if (c.at("kind") == "extension")
            resolve(c, c.at("output").get<std::string>());
        p.points[id] = c;
    }
    std::map<std::string, size_t> refs_nodes;
    std::vector<size_t> evidence_cost, depth;
    require(j.at("nodes").size() <= 256, "node count");
    for (const auto& x : j.at("nodes")) {
        Node n;
        n.id = name(x, "id");
        n.op = name(x, "op");
        n.args = x.at("args");
        require(operators().contains(n.op) && n.args.is_object(), "invalid operator");
        for (const auto& in : x.at("deps")) {
            auto id = in.get<std::string>();
            require(refs_nodes.contains(id), "dependencies must be topologically sorted");
            n.deps.push_back(refs_nodes.at(id));
        }
        size_t cost = 1, levels = 1;
        for (auto idx : n.deps) {
            cost += evidence_cost.at(idx);
            levels = std::max(levels, 1 + depth.at(idx));
        }
        require(cost <= 512 && levels <= 32, "expanded evidence budget exceeded");
        depth.push_back(levels);
        evidence_cost.push_back(cost);
        auto count = n.deps.size();
        if (n.op == "objects" || n.op == "quality" || n.op == "heartbeat" || n.op == "reading" ||
            n.op == "device" || n.op == "inspect")
            require(count == 0, "unexpected upstream nodes");
        else if (n.op == "all" || n.op == "any" || n.op == "sequence" || n.op == "gate" ||
                 n.op == "conflict")
            require(count >= 2 && count <= 16, "bad fan-in");
        else
            require(count == 1, "node must have one input");
        if (n.op == "extension") {
            resolve(n.args, "predicate");
            auto key = n.args.at("implementation").at("digest").get<std::string>();
            n.args["max_items"] = integer(plugins.at(key), "max_items", 1, 128);
        }
        if (n.args.contains("model"))
            p.model(n.args.at("model").get<std::string>());
        if (n.op == "inside" || n.op == "occupancy")
            require(valid_polygon(n.args.at("zone").get<Polygon>()), "invalid zone");
        if (n.op == "cross" || n.op == "climb") {
            auto line = n.args.at("line").get<Polygon>();
            require(line.size() == 2 && distance(line[0], line[1]) > 1.e-6, "invalid line");
        }
        if (n.op == "reading" || n.op == "device")
            require(p.points.contains(n.args.at("point").get<std::string>()), "unknown point");
        require(refs_nodes.emplace(n.id, p.nodes.size()).second, "duplicate node");
        p.nodes.push_back(std::move(n));
    }
    require(!j.at("bindings").empty() && j.at("bindings").size() <= 512, "binding count");
    std::set<std::string> binding_ids;
    for (auto& x : j.at("bindings")) {
        Binding b;
        b.id = name(x, "id");
        b.code = name(x, "code");
        b.source = name(x, "source");
        b.mode = name(x, "mode");
        require(binding_ids.insert(b.id).second, "duplicate binding");
        auto& src = p.source(b.source);
        b.root = refs_nodes.at(name(x, "root"));
        std::set<size_t> needed{b.root};
        for (size_t i = b.root + 1; i-- > 0;) {
            if (!needed.contains(i))
                continue;
            const auto& d = p.nodes[i];
            needed.insert(d.deps.begin(), d.deps.end());
            if (d.args.contains("point"))
                require(p.points.at(d.args.at("point").get<std::string>()).at("source") == src.id,
                        "wrong point for camera");
        }
        b.steps.assign(needed.begin(), needed.end());
        b.period_ms = integer(x, "period_ms", src.period_ms, 3600000);
        b.hits = integer(x, "hits", 1, 100000);
        b.hold_ms = integer(x, "hold_ms", 0, 86400000);
        b.max_gap_ms = integer(x, "max_gap_ms", b.period_ms, 86400000);
        b.recover_ms = integer(x, "recover_ms", 0, 86400000);
        b.recover_hits = integer(x, "recover_hits", 1, 100000);
        b.cooldown_ms = integer(x, "cooldown_ms", 0, 86400000);
        b.repeat_ms = integer(x, "repeat_ms", 0, 86400000);
        b.evidence = x.at("evidence");
        b.review = x.at("review");
        if (x.contains("review_config")) {
            b.review_config = x.at("review_config");
            require(b.review && digest(b.review_config.at("digest").get<std::string>()),
                    "invalid review policy");
            integer(b.review_config, "before_frames", 0, 3);
            integer(b.review_config, "after_frames", 0, 3);
            integer(b.review_config, "spacing_ms", 100, 1500);
        }
        b.record = x.at("record");
        require(!b.review || b.evidence, "review requires evidence");
        require(!b.record || p.live, "smart record requires RTSP");
        b.schedule = x.at("schedule");
        b.limits = x.at("limits");
        b.fingerprint = x.at("fingerprint");
        require(digest(b.fingerprint), "invalid binding signature");
        const auto& op = p.nodes[b.root].op;
        require((b.mode == "sample" && (op == "reading" || op == "device")) ||
                    (b.mode == "health" && op == "heartbeat") ||
                    (b.mode == "alarm" || b.mode == "pulse" || b.mode == "counter"),
                "binding type mismatch");
        if (b.mode == "sample")
            require(p.producers.emplace(p.nodes[b.root].args.at("point").get<std::string>(), b.id).second,
                    "duplicate sample producer");
        p.bindings.push_back(std::move(b));
    }
    Json physical = {{"pipeline", g},
                     {"gpu", p.gpu},
                     {"live", p.live},
                     {"models", j.at("models")},
                     {"sources", j.at("sources")}};
    std::set<std::string> record_sources;
    for (auto& binding : p.bindings)
        if (binding.record)
            record_sources.insert(binding.source);
    physical["smart_record"] = record_sources;
    // Only transport/engine changes need a new pipeline. Sampling periods,
    // bindings and quality thresholds can change at a tagged batch boundary.
    for (auto& source : physical["sources"]) {
        source.erase("period_ms");
        source.erase("quality");
        const auto id = source.at("id").get<std::string>();
        p.source_hashes[id] = sha256(Json::array({source, record_sources.contains(id)}).dump());
    }
    for (auto& model : physical["models"]) {
        model.erase("period_ms");
        model.erase("sources");
    }
    p.geometry_hash = sha256(physical.dump());
    physical.erase("sources");
    physical.erase("smart_record");
    p.shared_hash = sha256(physical.dump());
    return p;
}
bool Plan::can_update(const Plan& next) const {
    if (geometry_hash == next.geometry_hash)
        return true;
    if (!live_slots || !live || shared_hash != next.shared_hash)
        return false;
    size_t retained = 0;
    for (const auto& [id, signature] : source_hashes) {
        auto it = next.source_hashes.find(id);
        if (it == next.source_hashes.end())
            continue;
        if (it->second != signature)
            return false;
        ++retained;
    }
    // Changes of the stream set are staged in one direction at a time.
    // A full replacement or simultaneous swap remains a physical deployment.
    return retained == std::min(sources.size(), next.sources.size());
}
void to_json(Json& j, const Object& o) {
    j = {{"model", o.model}, {"label", o.label}, {"track", o.track},
         {"box", o.box},     {"score", o.score}, {"observed", o.observed}};
    if (!o.pose.empty()) {
        j["pose"] = Json::array();
        for (auto& k : o.pose)
            j["pose"].push_back({k.point.x, k.point.y, k.score});
    }
    if (!o.attributes.empty())
        j["attributes"] = o.attributes;
}
void from_json(const Json& j, Object& o) {
    o.model = j.at("model");
    o.label = j.at("label");
    o.track = j.value("track", "");
    o.box = j.at("box").get<Box>();
    o.score = j.at("score");
    o.observed = j.value("observed", true);
    require(o.box.x >= 0 && o.box.y >= 0 && o.box.x + o.box.w <= 1.00001 && o.box.y + o.box.h <= 1.00001 &&
                o.score >= 0 && o.score <= 1,
            "object outside frame");
    if (j.contains("pose"))
        for (auto& k : j.at("pose"))
            o.pose.push_back({{k.at(0), k.at(1)}, k.at(2)});
    if (j.contains("attributes"))
        o.attributes = j.at("attributes").get<std::map<std::string, Json>>();
}
std::string Frame::key() const {
    return source + "/" + session + "/" + std::to_string(seq) + "/" + std::to_string(pts);
}
Json Frame::stamp() const {
    return {{"source", source},        {"session", session}, {"seq", seq},
            {"pts_ms", pts},           {"utc_ms", utc},      {"width", width},
            {"height", height},        {"live", live},       {"discontinuity", discontinuity},
            {"faults", faults},        {"epoch", epoch},     {"decoded_ordinal", decoded_ordinal},
            {"decoded_ms", decoded_ms}};
}
void from_json(const Json& j, Frame& f) {
    f.source = name(j, "source");
    f.session = name(j, "session");
    f.seq = j.at("seq");
    f.epoch = j.value("epoch", uint64_t{});
    f.decoded_ordinal = j.value("decoded_ordinal", uint64_t{});
    f.decoded_ms = j.value("decoded_ms", Millis{});
    f.pts = j.at("pts_ms");
    f.utc = j.value("utc_ms", f.pts);
    f.width = j.value("width", 1920);
    f.height = j.value("height", 1080);
    f.live = j.value("live", false);
    f.discontinuity = j.value("discontinuity", false);
    f.objects = j.value("objects", std::vector<Object>{});
    f.evaluated = j.value("evaluated", std::set<std::string>{});
    f.faults = j.value("faults", std::set<std::string>{});
    f.readings = j.value("readings", std::map<std::string, Json>{});
    require(f.width > 0 && f.height > 0 && f.pts >= 0 && f.utc >= 0, "invalid frame clock");
}
Json Record::json() const {
    return {{"id", id},
            {"kind", kind},
            {"binding", binding},
            {"code", code},
            {"transition", transition},
            {"subject", subject},
            {"body", body},
            {"evidence", evidence},
            {"review", review},
            {"record", record}};
}
} // namespace ais
