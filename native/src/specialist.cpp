#include "ais/instrument.hpp"
#include "ais/stages.hpp"
#include <NvInfer.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace ais {
namespace {
namespace trt = nvinfer1;
class Logger final : public trt::ILogger {
  public:
    void log(Severity level, const char* message) noexcept override {
        if (level <= Severity::kERROR)
            g_printerr("TensorRT: %s\n", message);
    }
};
Logger logger;
struct Crop {
    BatchItem item;
    size_t target{};
    std::string point;
    gpu::Region region{};
};
struct Output {
    gpu::Device device;
    gpu::Host host;
    size_t stride{};
    std::span<const float> data(size_t n) { return {host.get<float>() + n * stride, stride}; }
};
size_t elements(const trt::Dims& dims, int batch) {
    require(dims.nbDims >= 2 && dims.d[0] == batch, "bad specialist batch");
    size_t size = 1;
    for (int i = 1; i < dims.nbDims; i++) {
        require(dims.d[i] > 0 && dims.d[i] < 16 * 1024 * 1024, "unresolved model output");
        size *= dims.d[i];
        require(size < 32 * 1024 * 1024, "oversized specialist output");
    }
    return size;
}
std::pair<int, double> classify(std::span<const float> x) {
    require(!x.empty(), "empty logits");
    auto best = std::max_element(x.begin(), x.end());
    double denominator = 0;
    for (auto v : x) {
        require(std::isfinite(v), "non-finite logits");
        denominator += std::exp(v - *best);
    }
    return {int(best - x.begin()), 1. / denominator};
}
gpu::Region crop(Box b, gpu::Surface s, double margin) {
    int x = std::clamp(int(std::floor((b.x - b.w * margin) * s.width)), 0, s.width - 1);
    int y = std::clamp(int(std::floor((b.y - b.h * margin) * s.height)), 0, s.height - 1);
    int r = std::clamp(int(std::ceil((b.x + b.w * (1 + margin)) * s.width)), x + 1, s.width);
    int d = std::clamp(int(std::ceil((b.y + b.h * (1 + margin)) * s.height)), y + 1, s.height);
    return {x, y, r - x, d - y};
}
class Runner {
    const Model m;
    gpu::Stream stream;
    std::unique_ptr<trt::IRuntime> runtime;
    std::unique_ptr<trt::ICudaEngine> engine;
    std::unique_ptr<trt::IExecutionContext> context;
    gpu::Device input;
    std::vector<Output> outputs;
    std::vector<Crop> pending;
    size_t cursor{}, inflight{};
    uint64_t batches{}, samples{}, over_limit{}, empty{}, ambiguous{};
    size_t per_input;
    bool dynamic{};
    void shape(int n) {
        if (dynamic)
            require(context->setInputShape(m.input.c_str(), trt::Dims4{n, 3, m.height, m.width}),
                    "invalid shape profile");
        else
            require(n == 1, "static model requires batch one");
    }
    std::vector<Landmark> pose(std::span<const float> x, std::span<const float> y, const Crop& c) {
        size_t nx = m.width * 2, ny = m.height * 2;
        require(x.size() == 17 * nx && y.size() == 17 * ny, "bad SimCC output shape");
        auto map = resize_mapping(c.region.w, c.region.h, m.width, m.height, m.preprocess);
        std::vector<Landmark> joints;
        for (size_t k = 0; k < 17; k++) {
            auto xs = x.subspan(k * nx, nx), ys = y.subspan(k * ny, ny);
            auto ix = std::max_element(xs.begin(), xs.end()), iy = std::max_element(ys.begin(), ys.end());
            double rx = ((ix - xs.begin()) * .5 - map.left) / map.sx;
            double ry = ((iy - ys.begin()) * .5 - map.top) / map.sy;
            double score = std::clamp(double(std::min(*ix, *iy)), 0., 1.);
            if (rx < 0 || ry < 0 || rx >= c.region.w || ry >= c.region.h)
                score = 0;
            Point pt{(c.region.x + rx) / c.item.surface.width, (c.region.y + ry) / c.item.surface.height};
            joints.push_back({pt, score});
        }
        return joints;
    }
    Json text(std::span<const float> x) {
        int previous = -1;
        std::string raw;
        double confidence = 1;
        auto k = m.labels.size();
        require(k && x.size() % k == 0, "invalid text logits");
        for (size_t pos = 0; pos < x.size(); pos += k) {
            auto [best, score] = classify(x.subspan(pos, k));
            if (best != 0 && best != previous) {
                raw += m.labels.at(best);
                confidence = std::min(confidence, score);
            }
            previous = best;
        }
        return {{"text", raw}, {"score", confidence}, {"valid", !raw.empty() && confidence >= m.threshold}};
    }
    void append(const Crop& c, size_t slot) {
        auto& f = c.item.work->frame;
        auto x = outputs[0].data(slot);
        if (m.decoder == "ctc") {
            if (c.point.empty())
                f.objects.at(c.target).attributes[m.id] = text(x);
            else
                f.readings[c.point] = text(x);
        } else if (m.decoder == "logits") {
            require(x.size() == m.labels.size(), "classifier vocabulary mismatch");
            auto [best, score] = classify(x);
            f.objects.at(c.target).attributes[m.id] = {{"label", m.labels.at(best)}, {"score", score}};
        } else if (m.decoder == "simcc") {
            auto& person = f.objects.at(c.target);
            person.pose = pose(x, outputs[1].data(slot), c);
            person.attributes[m.id] = {{"joints", 17}};
        } else {
            auto mapping = resize_mapping(c.region.w, c.region.h, m.width, m.height, m.preprocess);
            std::vector<float> thresholds(m.labels.size(), float(m.threshold));
            auto dets = decode(x, m.width, m.height, m.decoder, thresholds, m.nms);
            // A completed empty crop is distinct from the budget excluding a target.
            f.objects.at(c.target).attributes[m.id] = {{"evaluated", true}, {"detections", dets.size()}};
            for (auto& det : dets) {
                auto& b = det.box;
                auto project = [&](double x, double y) {
                    return Point{
                        (c.region.x + std::clamp((x - mapping.left) / mapping.sx, 0., double(c.region.w))) /
                            f.width,
                        (c.region.y + std::clamp((y - mapping.top) / mapping.sy, 0., double(c.region.h))) /
                            f.height};
                };
                Point a = project(b.x, b.y), z = project(b.x + b.w, b.y + b.h);
                if (a.x >= z.x || a.y >= z.y)
                    continue;
                Object o;
                o.model = m.id;
                o.label = m.labels.at(det.label);
                o.score = det.score;
                o.box = {a.x, a.y, z.x - a.x, z.y - a.y};
                o.attributes["parent"] = f.objects.at(c.target).track;
                f.objects.push_back(std::move(o));
            }
        }
        if (!m.via.empty()) {
            auto& attr = f.objects.at(c.target).attributes.at(m.id);
            attr["via"] = m.via;
            attr["crop_px"] = {c.region.x, c.region.y, c.region.w, c.region.h};
        }
        f.evaluated.insert(m.id);
    }

  public:
    Runner(int gpu, const Model& model)
        : m(model), stream(gpu), runtime(trt::createInferRuntime(logger)),
          per_input(3ULL * m.width * m.height) {
        require(runtime != nullptr, "TensorRT runtime unavailable");
        auto bytes = read_file(m.path, 2ULL * 1024 * 1024 * 1024);
        engine.reset(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
        require(engine && engine->getNbIOTensors() == int(m.outputs.size()) + 1,
                "invalid specialist engine");
        require(engine->getTensorIOMode(m.input.c_str()) == trt::TensorIOMode::kINPUT &&
                    engine->getTensorDataType(m.input.c_str()) == trt::DataType::kFLOAT,
                "model input mismatch");
        auto dims = engine->getTensorShape(m.input.c_str());
        require(dims.nbDims == 4 && dims.d[1] == 3 && dims.d[2] == m.height && dims.d[3] == m.width,
                "model input geometry");
        dynamic = dims.d[0] < 0;
        context.reset(engine->createExecutionContext());
        require(bool(context), "cannot create execution context");
        input.reserve(m.batch * per_input * sizeof(float));
        shape(m.batch);
        require(context->setTensorAddress(m.input.c_str(), input.get()), "failed to bind input");
        for (const auto& name : m.outputs) {
            require(engine->getTensorIOMode(name.c_str()) == trt::TensorIOMode::kOUTPUT &&
                        engine->getTensorDataType(name.c_str()) == trt::DataType::kFLOAT,
                    "model output mismatch");
            auto& output = outputs.emplace_back();
            output.stride = elements(context->getTensorShape(name.c_str()), m.batch);
            size_t n = output.stride * m.batch * sizeof(float);
            output.device.reserve(n);
            output.host.reserve(n);
            require(context->setTensorAddress(name.c_str(), output.device.get()), "failed to bind output");
        }
    }
    ~Runner() { cudaStreamSynchronize(stream); }
    // Preflight is a separate short-lived process, never the production stream.
    // A full batch plus batch one exercises the selected optimization profile.
    Json warmup() {
        stream.use();
        auto start = g_get_monotonic_time();
        std::set<int> sizes{1, m.batch};
        for (auto size : sizes) {
            shape(size);
            gpu::check(cudaMemsetAsync(input.get(), 0, per_input * size * sizeof(float), stream));
            for (size_t i = 0; i < outputs.size(); i++) {
                auto dims = context->getTensorShape(m.outputs[i].c_str());
                require(elements(dims, size) == outputs[i].stride, "preflight dynamic stride");
                if (m.detector())
                    require(dims.nbDims == 3 && dims.d[2] == 6, "invalid detector shape");
                if (m.decoder == "logits")
                    require(dims.nbDims == 2 && size_t(dims.d[1]) == m.labels.size(), "invalid classifier");
                if (m.decoder == "ctc")
                    require(dims.nbDims == 3 && size_t(dims.d[2]) == m.labels.size(), "invalid OCR");
                if (m.decoder == "simcc")
                    require(dims.nbDims == 3 && dims.d[1] == 17 &&
                                dims.d[2] == 2 * (i ? m.height : m.width),
                            "invalid pose");
            }
            require(context->enqueueV3(stream), "preflight failed to enqueue");
            for (auto& out : outputs)
                gpu::check(cudaMemcpyAsync(out.host.get(), out.device.get(),
                                           size * out.stride * sizeof(float), cudaMemcpyDeviceToHost,
                                           stream));
            stream.sync();
            for (auto& out : outputs)
                for (int i = 0; i < size; i++) {
                    auto values = out.data(i);
                    require(
                        std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
                        "invalid warmup values");
                    if (m.detector())
                        decode(values, m.width, m.height, m.decoder,
                               std::vector<float>(m.labels.size(), float(m.threshold)), m.nms);
                }
        }
        return {{"artifact", m.artifact},
                {"batches", sizes},
                {"elapsed_us", g_get_monotonic_time() - start},
                {"gpu", m.gpu},
                {"placement", m.id}};
    }
    void prepare(std::span<BatchItem> items) {
        pending.clear();
        cursor = inflight = 0;
        for (auto& item : items) {
            Work& w = *item.work;
            auto& f = w.frame;
            if (!w.models.contains(m.id))
                continue;
            size_t count = pending.size();
            if (m.mode == "object") {
                auto& primary = w.plan->models.front();
                // key is always the root track; child detections never acquire
                // another track identity or leak to another camera's batch item.
                struct Target {
                    size_t root;
                    Box box;
                };
                std::vector<Target> targets;
                std::map<std::string, size_t> roots;
                for (size_t i = 0; i < f.objects.size(); ++i) {
                    const auto& o = f.objects[i];
                    if (o.model != primary.id || !o.observed || o.track.empty())
                        continue;
                    if (!m.via.empty())
                        roots.emplace(o.track, i);
                    else if (m.targets.contains(o.label) && o.score >= m.min_score)
                        targets.push_back({i, o.box});
                }
                if (!m.via.empty()) {
                    std::map<size_t, std::optional<Box>> grouped;
                    for (const auto& child : f.objects) {
                        if (child.model != m.via || !child.observed || !m.targets.contains(child.label) ||
                            child.score < m.min_score || !child.attributes.contains("parent"))
                            continue;
                        auto it = roots.find(child.attributes.at("parent").get<std::string>());
                        if (it == roots.end())
                            continue;
                        auto [pos, fresh] = grouped.emplace(it->second, child.box);
                        if (!fresh)
                            pos->second.reset();
                    }
                    for (auto& [root, b] : grouped) {
                        if (b)
                            targets.push_back({root, *b});
                        else
                            ++ambiguous;
                    }
                }
                std::stable_sort(targets.begin(), targets.end(),
                                 [](const auto& a, const auto& b) { return a.box.area() > b.box.area(); });
                for (size_t k = 0; k < targets.size(); k++) {
                    if (k >= size_t(m.limit)) {
                        ++over_limit;
                        continue;
                    }
                    const auto& [i, b] = targets[k];
                    auto roi = crop({b.x + b.w * m.window.x, b.y + b.h * m.window.y, b.w * m.window.w,
                                     b.h * m.window.h},
                                    item.surface, m.margin);
                    if (roi.w >= m.min_width && roi.h >= m.min_height)
                        pending.push_back({item, i, {}, roi});
                }
            } else
                for (auto& id : w.points) {
                    const auto& p = w.plan->points.at(id);
                    if (!p.at("digital").is_null() && p.at("digital").at("ocr") == m.id &&
                        !f.readings.contains(id))
                        pending.push_back({item, 0, id, {}});
                }
            if (count == pending.size())
                ++empty;
        }
    }
    bool submit() {
        if (cursor >= pending.size())
            return false;
        auto count = std::min<size_t>(m.batch, pending.size() - cursor);
        stream.use();
        shape(int(count));
        for (size_t i = 0; i < count; ++i) {
            auto& c = pending[cursor + i];
            auto* ptr = input.get<float>() + i * per_input;
            if (m.mode == "field") {
                auto point = c.item.work->plan->points.at(c.point);
                point["width"] = m.width;
                point["height"] = m.height;
                gpu::Transform h{};
                auto inverse = inverse_map(point, c.item.surface.width, c.item.surface.height);
                std::copy(inverse.begin(), inverse.end(), h.m);
                gpu::check(gpu::text_input(c.item.surface, h, m.width, m.height, ptr, stream));
            } else
                gpu::check(gpu::normalize(c.item.surface, gpu::params(m, c.region), ptr, stream));
        }
        for (size_t k = 0; k < outputs.size(); k++)
            require(elements(context->getTensorShape(m.outputs[k].c_str()), int(count)) ==
                        outputs[k].stride,
                    "output changed with batch");
        require(context->enqueueV3(stream), "TensorRT enqueue failure");
        for (auto& out : outputs)
            gpu::check(cudaMemcpyAsync(out.host.get(), out.device.get(), count * out.stride * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        inflight = count;
        ++batches;
        samples += count;
        return true;
    }
    void collect() {
        if (!inflight)
            return;
        stream.sync();
        for (size_t i = 0; i < inflight; i++)
            append(pending[cursor + i], i);
        cursor += inflight;
        inflight = 0;
    }
    void metrics(Json& j) const {
        j[m.id] = {{"batches", batches},
                   {"crops", samples},
                   {"over_limit", over_limit},
                   {"empty", empty},
                   {"ambiguous", ambiguous}};
    }
};
} // namespace
Json warm_engine(const Plan& plan, const std::string& placement) {
    return Runner(plan.gpu, plan.model(placement)).warmup();
}
struct Specialists::Impl {
    std::vector<std::vector<std::unique_ptr<Runner>>> levels;
    explicit Impl(const Plan& p) {
        for (auto& m : p.models)
            if (m.mode == "object" || m.mode == "field") {
                if (levels.size() <= m.stage)
                    levels.resize(m.stage + 1);
                levels[m.stage].emplace_back(std::make_unique<Runner>(p.gpu, m));
            }
    }
};
Specialists::Specialists(const Plan& plan) : p(std::make_unique<Impl>(plan)) {}
Specialists::~Specialists() = default;
void Specialists::run(std::span<BatchItem> items) {
    for (auto& level : p->levels) {
        for (auto& r : level)
            r->prepare(items);
        bool more;
        do {
            more = false;
            for (auto& r : level)
                if (r->submit())
                    more = true;
            for (auto& r : level)
                r->collect();
        } while (more);
    }
}
Json Specialists::metrics() const {
    Json j = Json::object();
    for (auto& level : p->levels)
        for (auto& r : level)
            r->metrics(j);
    return j;
}
} // namespace ais
