#include "ais/pipeline.hpp"
#include "ais/ingress.hpp"
#include "ais/stages.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <gst-nvdssr.h>
#include <gst-nvquery.h>
#include <mutex>
#include <sstream>
#include <thread>

namespace ais {
using namespace std::chrono_literals;
std::vector<std::string> plugins() {
    std::vector<std::string> list;
    for (auto name : {"nvurisrcbin", "nvv4l2decoder", "nvvideoconvert", "nvstreammux", "nvinfer",
                      "nvtracker", "nvdspreprocess", "nvdsanalytics", "nvdsosd"}) {
        if (auto* f = gst_element_factory_find(name)) {
            list.emplace_back(name);
            gst_object_unref(f);
        }
    }
    return list;
}
std::vector<std::string> devices() {
    int count = 0;
    gpu::check(cudaGetDeviceCount(&count));
    std::vector<std::string> result;
    for (int i = 0; i < count; i++) {
        cudaDeviceProp prop{};
        gpu::check(cudaGetDeviceProperties(&prop, i));
        result.emplace_back(prop.name);
    }
    return result;
}
void check_device(const Plan& plan) {
    cudaDeviceProp prop{};
    gpu::check(cudaGetDeviceProperties(&prop, plan.gpu));
    require(!prop.integrated, "this build requires a CUDA dGPU");
    for (const auto& model : plan.models)
        require(model.sm == prop.major * 10 + prop.minor && model.gpu == prop.name,
                "rebuild TensorRT plan for this GPU");
    gpu::check(cudaSetDevice(plan.gpu));
    size_t available = 0, total = 0;
    gpu::check(cudaMemGetInfo(&available, &total));
    size_t reserve = 0;
    for (const auto& model : plan.models) {
        reserve += fs::file_size(model.path);
        size_t frames = model.mode == "primary" || model.mode == "frame"
                            ? std::max(plan.sources.size(), size_t(plan.live_slots))
                            : model.batch;
        reserve += 12ULL * model.width * model.height * frames * 2;
    }
    require(reserve <= size_t(plan.budget) * 1024 * 1024 && reserve + 128 * 1024 * 1024 < available,
            "insufficient GPU budget even for engine and input tensors");
}
namespace {
struct Pad {
    GstPad* value;
    explicit Pad(GstPad* p) : value(p) { require(p != nullptr, "missing GStreamer pad"); }
    ~Pad() { gst_object_unref(value); }
};
void link(GstElement* a, GstElement* b) {
    if (!gst_element_link(a, b))
        throw std::runtime_error(std::string("link ") + GST_ELEMENT_NAME(a) + " -> " + GST_ELEMENT_NAME(b) +
                                 " failed");
}
std::string config_path(const fs::path& path) {
    auto s = path.string();
    require(path.is_absolute() && s.find_first_of("\n\r;\\") == std::string::npos,
            "invalid DeepStream path");
    return s;
}
std::string infer_config(const Runtime& rt, const Plan& p, const Model& m) {
    std::ostringstream s;
    auto func = m.decoder == "grid6" ? "AisGrid6" : (m.decoder == "xywh6" ? "AisXywh6" : "AisXyxy6");
    s << "[property]\n"
      << "gpu-id=" << p.gpu << "\ngie-unique-id=" << m.uid << "\nprocess-mode=1\nnetwork-type=0\n"
      << "model-engine-file=" << config_path(m.path) << "\nbatch-size=" << m.batch << "\n"
      << "num-detected-classes=" << m.labels.size() << "\n"
      << "input-tensor-from-meta=1\noutput-blob-names=ais_detections\n"
      << "custom-lib-path=" << config_path(rt.bin / "libais_parsers.so") << "\n"
      << "parse-bbox-func-name=" << func << "\n"
      << "cluster-mode=" << (m.nms < 1 ? 2 : 4) << "\n"
      << "interval=0\n"
      << "[class-attrs-all]\npre-cluster-threshold=" << m.threshold << "\n"
      << "nms-iou-threshold=" << m.nms << "\ntopk=300\ndetected-min-w=1\ndetected-min-h=1\n";
    return s.str();
}
Millis monotonic_ms() {
    return g_get_monotonic_time() / 1000;
}
} // namespace

struct Pipeline::Impl {
    enum class Mode { Staging, Rejected, Active, Retiring };
    using Phase = std::shared_ptr<std::atomic<Mode>>;
    struct Input {
        Impl* self;
        Source spec;
        GstElement *source{}, *queue{}, *filter{};
        unsigned port{};
        bool pad_requested{};
        gulong sample_probe{};
        Phase phase = std::make_shared<std::atomic<Mode>>(Mode::Active);
        std::mutex admission;
        bool enabled = true;
        std::atomic<bool> previewed{};
        void fault(std::string message) {
            Mode staging = Mode::Staging;
            if (!phase->compare_exchange_strong(staging, Mode::Rejected) && staging == Mode::Active)
                self->fail(std::move(message));
        }
        std::atomic<uint64_t> decoded{}, selected{}, invalid_pts{}, reconnects{}, lost{};
        std::atomic<Millis> last_seen{}, last_pts{-1};
        std::atomic<bool> linked{}, hw{}, offline{};
        bool smart{};
        std::map<Millis, Millis> deadlines;
        uint64_t revision{}, epoch{};
        std::atomic<std::shared_ptr<const Plan>> demand;
        std::mutex clip_mutex;
        std::condition_variable clip_done;
        std::string clip;
        guint clip_generation{};
        uint64_t clip_epoch{};
        Millis clip_deadline{};
        bool interrupted{};
        NvDsSRSessionId recording{};
        fs::path clip_dir;
    };
    Runtime rt;
    std::shared_ptr<const Plan> plan;
    Store& store;
    std::unique_ptr<Stages> stages;
    fs::path config;
    GstElement *pipeline{}, *mux{};
    GstBus* bus{};
    std::vector<std::unique_ptr<Input>> inputs;
    std::thread monitor;
    std::atomic<bool> quitting{}, data_closed{}, ended{}, failed{};
    std::atomic<uint64_t> warnings{}, clips{}, clip_failures{};
    mutable std::mutex life, members;
    std::mutex topology;
    uint64_t births{}, additions{}, removals{}, add_rejections{};
    const std::string instance = random_id();
    std::mutex consume_gate;
    std::string status{"STARTING"}, error;
    Millis started{}, last_health{};

    Impl(const Runtime& runtime, std::shared_ptr<const Plan> p, Store& sink)
        : rt(runtime), plan(std::move(p)), store(sink),
          config(rt.home / "run" / rt.instance / plan->scope.str() / random_id()) {}
    ~Impl() {
        shutdown();
        if (bus)
            gst_object_unref(bus);
        if (pipeline)
            gst_object_unref(pipeline);
        std::error_code ec;
        fs::remove_all(config, ec);
    }
    void fail(std::string message) {
        std::lock_guard lock(life);
        if (!failed.exchange(true)) {
            error = std::move(message);
            status = "FAILED";
            g_printerr("AIStation pipeline error: %s\n", error.c_str());
        }
        quitting = true;
    }
    GstElement* add(const char* factory, const std::string& name) {
        auto* e = gst_element_factory_make(factory, name.c_str());
        if (!e)
            throw std::runtime_error(std::string("missing GStreamer plugin ") + factory);
        if (!gst_bin_add(GST_BIN(pipeline), e)) {
            gst_object_unref(e);
            throw std::runtime_error("cannot add element");
        }
        return e;
    }
    GstElement* queue(const std::string& name, bool drop) {
        auto* q = add("queue", name);
        g_object_set(q, "max-size-buffers", guint(plan->queue), "max-size-bytes", 0u, "max-size-time",
                     guint64(0), "leaky", drop ? 2 : 0, nullptr);
        return q;
    }
    static void child(GstBin*, GstBin*, GstElement* e, gpointer data) {
        auto& src = *static_cast<Input*>(data);
        auto* factory = gst_element_get_factory(e);
        if (!factory)
            return;
        const char* name = gst_plugin_feature_get_name(factory);
        if (g_strcmp0(name, "nvv4l2decoder") == 0)
            src.hw = true;
        if (g_str_has_prefix(name, "avdec_") || g_str_has_prefix(name, "openh264dec"))
            src.fault("software decoder rejected for " + src.spec.id);
    }
    static void pad_added(GstElement*, GstPad* pad, gpointer data) {
        auto& src = *static_cast<Input*>(data);
        auto* caps = gst_pad_get_current_caps(pad);
        if (!caps)
            caps = gst_pad_query_caps(pad, nullptr);
        if (!caps || gst_caps_is_empty(caps) || gst_caps_is_any(caps)) {
            if (caps)
                gst_caps_unref(caps);
            return;
        }
        auto* structure = gst_caps_get_structure(caps, 0);
        bool video = gst_structure_has_name(structure, "video/x-raw");
        bool nvmm = gst_caps_features_contains(gst_caps_get_features(caps, 0), "memory:NVMM");
        gst_caps_unref(caps);
        if (!video)
            return;
        if (!nvmm) {
            src.fault("source did not negotiate NVMM: " + src.spec.id);
            return;
        }
        auto* sink = gst_element_get_static_pad(src.queue, "sink");
        if (!sink) {
            src.fault("source queue not ready");
            return;
        }
        if (!gst_pad_is_linked(sink)) {
            if (gst_pad_link(pad, sink) != GST_PAD_LINK_OK)
                src.fault("link source pad failed");
            else
                src.linked = true;
        }
        gst_object_unref(sink);
    }
    static GstPadProbeReturn sample(GstPad*, GstPadProbeInfo* info, gpointer data) {
        auto& in = *static_cast<Input*>(data);
        auto* buf = GST_PAD_PROBE_INFO_BUFFER(info);
        if (!buf)
            return GST_PAD_PROBE_OK;
        std::lock_guard lock(in.admission);
        if (!in.enabled) {
            if (GST_BUFFER_PTS_IS_VALID(buf) && in.linked && in.hw)
                in.previewed = true;
            return GST_PAD_PROBE_DROP;
        }
        guint64 ordinal = ++in.decoded;
        auto time = g_get_monotonic_time();
        if (!GST_BUFFER_PTS_IS_VALID(buf)) {
            ++in.invalid_pts;
            return GST_PAD_PROBE_DROP;
        }
        Millis pts = GST_BUFFER_PTS(buf) / GST_MSECOND;
        Millis previous = in.last_pts.load();
        bool discont = GST_BUFFER_FLAG_IS_SET(buf, GST_BUFFER_FLAG_DISCONT);
        if (previous == pts && !discont) {
            ++in.invalid_pts;
            return GST_PAD_PROBE_DROP;
        }
        Millis seen = in.last_seen.exchange(time / 1000);
        bool inactive = seen && time / 1000 - seen > in.spec.silence_ms && in.spec.live;
        in.last_pts = pts;
        // Dispatch the union of independent PTS clocks. Sampling only the
        // fastest clock produces a systematic 100 ms jitter for 200/500 ms.
        try {
            auto plan = in.demand.load();
            if (previous < 0 || pts < previous || discont || inactive) {
                ++in.epoch;
                in.deadlines.clear();
                in.revision = 0;
            }
            if (in.revision != plan->revision) {
                std::map<Millis, Millis> next;
                for (auto& b : plan->bindings)
                    if (b.source == in.spec.id && b.mode != "health") {
                        auto current = in.deadlines.find(b.period_ms);
                        next[b.period_ms] = current == in.deadlines.end() ? pts : current->second;
                    }
                if (next.empty())
                    next[in.spec.period_ms] = pts;
                in.deadlines = std::move(next);
                in.revision = plan->revision;
            }
            bool due = false;
            for (auto& [period, next] : in.deadlines)
                if (pts >= next) {
                    due = true;
                    next += ((pts - next) / period + 1) * period;
                }
            if (!due)
                return GST_PAD_PROBE_DROP;
            Ingress::stamp(info, in.spec.id, in.epoch, ordinal, time);
        } catch (const std::exception& e) {
            in.fault(e.what());
            return GST_PAD_PROBE_DROP;
        }
        ++in.selected;
        return GST_PAD_PROBE_OK;
    }
    static GstPadProbeReturn prepare(GstPad*, GstPadProbeInfo* info, gpointer data) {
        auto& self = *static_cast<Impl*>(data);
        if (self.failed || self.data_closed)
            return GST_PAD_PROBE_DROP;
        try {
            self.stages->prepare(GST_PAD_PROBE_INFO_BUFFER(info));
            return GST_PAD_PROBE_OK;
        } catch (const std::exception& e) {
            self.fail(e.what());
            return GST_PAD_PROBE_DROP;
        }
    }
    struct InferPoint {
        Impl* self;
        int uid;
        bool output;
    };
    static GstPadProbeReturn inference_probe(GstPad*, GstPadProbeInfo* info, gpointer data) {
        auto& probe = *static_cast<InferPoint*>(data);
        try {
            probe.self->stages->plugin(GST_PAD_PROBE_INFO_BUFFER(info), probe.uid, probe.output);
            return GST_PAD_PROBE_OK;
        } catch (const std::exception& e) {
            probe.self->fail(e.what());
            return GST_PAD_PROBE_DROP;
        }
    }
    void tap_plugin(GstElement* plugin, int uid) {
        for (bool output : {false, true}) {
            Pad tap(gst_element_get_static_pad(plugin, output ? "src" : "sink"));
            require(tap.value, "plugin timing pad missing");
            gst_pad_add_probe(tap.value, GST_PAD_PROBE_TYPE_BUFFER, inference_probe,
                              new InferPoint{this, uid, output},
                              [](gpointer ptr) { delete static_cast<InferPoint*>(ptr); });
        }
    }
    static GstPadProbeReturn consume(GstPad*, GstPadProbeInfo* info, gpointer data) {
        auto& self = *static_cast<Impl*>(data);
        std::lock_guard guard(self.consume_gate);
        if (self.failed || self.data_closed)
            return GST_PAD_PROBE_DROP;
        try {
            self.stages->consume(GST_PAD_PROBE_INFO_BUFFER(info));
            return GST_PAD_PROBE_OK;
        } catch (const std::exception& e) {
            self.fail(e.what());
            return GST_PAD_PROBE_DROP;
        }
    }
    // Called under clip_mutex. An unsuccessful Smart Record session does not
    // always produce sr-done (e.g. RTSP loss before the first IDR).
    static void reject_locked(Input& in, const char* reason) {
        ++in.self->clip_failures;
        try {
            in.self->store.reject_clip(in.self->plan->scope, in.clip, reason);
        } catch (...) {
            in.self->fail("could not persist recording failure");
        }
        in.clip.clear();
        in.clip_done.notify_all();
    }
    static void sr_done(GstElement*, gpointer result, gpointer generation, gpointer data) {
        auto& in = *static_cast<Input*>(data);
        auto* record = static_cast<NvDsSRRecordingInfo*>(result);
        std::lock_guard lock(in.clip_mutex);
        if (in.clip.empty() || in.clip_generation != GPOINTER_TO_UINT(generation))
            return; // never attach a late completion to a different connection
        try {
            require(record && record->filename && record->containsVideo && record->width &&
                        record->height && record->duration > 0 && record->duration < 3600000,
                    "invalid smart record completion");
            auto file = confined(in.clip_dir, fs::path(record->filename).filename());
            require(fs::is_regular_file(file) && fs::file_size(file) > 0, "missing smart record file");
            auto relative = file.lexically_relative(in.self->rt.home).string();
            in.self->store.clip(in.self->plan->scope, in.clip, relative, record->duration);
            ++in.self->clips;
            in.clip.clear();
            in.clip_done.notify_all();
        } catch (...) {
            reject_locked(in, "INVALID_RECORDING");
        }
    }
    void watch_clip(Input& in, Millis now, bool offline) {
        std::unique_lock lock(in.clip_mutex);
        if (in.clip.empty())
            return;
        if (offline && !in.interrupted) {
            in.interrupted = true;
            in.clip_deadline = std::min(in.clip_deadline, now + 1500);
            auto id = in.recording;
            lock.unlock();
            g_signal_emit_by_name(in.source, "stop-sr", id);
            return;
        }
        if (now >= in.clip_deadline)
            reject_locked(in, in.interrupted ? "STREAM_INTERRUPTED" : "FINALIZE_TIMEOUT");
    }
    std::string request_clip(const Frame& frame) {
        std::lock_guard list(members);
        for (auto& ptr : inputs) {
            auto& in = *ptr;
            if (!in.smart || in.spec.id != frame.source)
                continue;
            std::string token;
            guint generation;
            {
                std::lock_guard lock(in.clip_mutex);
                if (!in.clip.empty()) {
                    if (in.clip_epoch == frame.epoch && !in.interrupted)
                        return in.clip;
                    // Keep independent stream epochs isolated even when the
                    // new decoder delivers frames before the watchdog tick.
                    if (in.interrupted && monotonic_ms() >= in.clip_deadline)
                        reject_locked(in, "STREAM_INTERRUPTED");
                    else
                        return {};
                }
                gboolean busy = FALSE;
                g_object_get(in.source, "smart-rec-status", &busy, nullptr);
                if (busy)
                    return {};
                token = in.clip = random_id();
                in.clip_epoch = frame.epoch;
                in.interrupted = false;
                in.clip_deadline = monotonic_ms() + 1000 * plan->post_sec + 3000;
                generation = ++in.clip_generation;
            }
            NvDsSRSessionId recording{};
            g_signal_emit_by_name(in.source, "start-sr", &recording, guint(plan->pre_sec),
                                  guint(plan->post_sec), GUINT_TO_POINTER(generation));
            gboolean active = FALSE;
            g_object_get(in.source, "smart-rec-status", &active, nullptr);
            {
                std::lock_guard lock(in.clip_mutex);
                if (in.clip == token)
                    in.recording = recording;
                if (!active && in.clip == token) {
                    in.clip.clear();
                    in.clip_done.notify_all();
                    return {};
                }
            }
            return token;
        }
        return {};
    }

    // The adaptive mux reports its current number of request pads. The low-level
    // tracker allocates once during READY -> PAUSED and must know the upper bound.
    static GstPadProbeReturn capacity_query(GstPad*, GstPadProbeInfo* info, gpointer data) {
        auto* query = GST_PAD_PROBE_INFO_QUERY(info);
        if (!query || !gst_nvquery_is_batch_size(query))
            return GST_PAD_PROBE_OK;
        gst_nvquery_batch_size_set(query, static_cast<Impl*>(data)->plan->live_slots);
        return GST_PAD_PROBE_HANDLED;
    }
    static void mark_branch(GstElement* element, const Phase& phase) {
        g_object_set_data_full(G_OBJECT(element), "ais-source-phase", new Phase(phase),
                               [](gpointer p) { delete static_cast<Phase*>(p); });
    }
    static GstBusSyncReply screen_error(GstBus*, GstMessage* msg, gpointer) {
        if (GST_MESSAGE_TYPE(msg) != GST_MESSAGE_ERROR || !GST_MESSAGE_SRC(msg))
            return GST_BUS_PASS;
        // Resolve ancestry at posting time, before GStreamer releases the parent.
        // Only startup and retirement errors are local to a non-serving branch.
        GstObject* obj = GST_OBJECT(gst_object_ref(GST_MESSAGE_SRC(msg)));
        while (obj) {
            auto* phase = static_cast<Phase*>(g_object_get_data(G_OBJECT(obj), "ais-source-phase"));
            if (phase) {
                Mode seen = Mode::Staging;
                bool rejected = (*phase)->compare_exchange_strong(seen, Mode::Rejected);
                gst_object_unref(obj);
                if (rejected || seen != Mode::Active) {
                    gst_message_unref(msg);
                    return GST_BUS_DROP;
                }
                return GST_BUS_PASS;
            }
            auto* parent = gst_object_get_parent(obj);
            gst_object_unref(obj);
            obj = parent;
        }
        return GST_BUS_PASS;
    }
    void detach(Input& in) {
        in.phase->store(Mode::Retiring);
        for (auto* e : {in.source, in.queue, in.filter})
            if (e) {
                gst_element_set_locked_state(e, TRUE);
                auto result = gst_element_set_state(e, GST_STATE_NULL);
                GstState actual;
                if (result == GST_STATE_CHANGE_FAILURE ||
                    gst_element_get_state(e, &actual, nullptr, 2 * GST_SECOND) ==
                        GST_STATE_CHANGE_FAILURE ||
                    actual != GST_STATE_NULL)
                    fail("source did not reach NULL");
                g_signal_handlers_disconnect_by_data(e, &in);
            }
        if (in.queue && in.sample_probe) {
            Pad sink(gst_element_get_static_pad(in.queue, "sink"));
            gst_pad_remove_probe(sink.value, in.sample_probe);
        }
        if (in.pad_requested) {
            Pad sink(gst_element_get_static_pad(mux, ("sink_" + std::to_string(in.port)).c_str()));
            Pad out(gst_element_get_static_pad(in.filter, "src"));
            if (gst_pad_is_linked(out.value))
                gst_pad_unlink(out.value, sink.value);
            gst_element_release_request_pad(mux, sink.value);
        }
        for (auto* e : {in.source, in.queue, in.filter})
            if (e)
                gst_bin_remove(GST_BIN(pipeline), e);
    }
    void update(std::shared_ptr<const Plan> proposal) {
        std::lock_guard change(topology);
        require(!quitting && !failed, "pipeline is no longer running");
        const auto previous = inputs.front()->demand.load();
        require(previous->can_update(*proposal), "physical graph changed");
        if (!plan->live_slots) {
            stages->update(proposal);
            for (auto& in : inputs)
                in->demand.store(proposal);
            return;
        }
        auto next = std::make_shared<Plan>(*proposal);
        next->pads.clear();
        std::vector<Input*> leaving;
        std::vector<std::unique_ptr<Input>> joining;
        for (auto& in : inputs) {
            if (next->source_hashes.contains(in->spec.id))
                next->pads.emplace(in->port, in->spec.id);
            else
                leaving.push_back(in.get());
        }
        // Stage every new RTSP branch with its frame gate closed. Candidate
        // failures are reported to the caller without replacing the active graph.
        try {
            for (const auto& source : next->sources) {
                if (previous->source_hashes.contains(source.id))
                    continue;
                unsigned port = 0;
                while (next->pads.contains(port))
                    ++port;
                require(port < unsigned(plan->live_slots), "tracker slots exhausted");
                auto& in = *joining.emplace_back(std::make_unique<Input>());
                in.enabled = false;
                in.phase->store(Mode::Staging);
                next->pads.emplace(port, source.id);
                build_source(in, port, source, next);
                for (auto* e : {in.filter, in.queue, in.source})
                    require(gst_element_sync_state_with_parent(e), "could not start input branch");
            }
            auto deadline = monotonic_ms() + 5000;
            for (auto& in : joining) {
                while (!quitting && !in->previewed && in->phase->load() == Mode::Staging &&
                       monotonic_ms() < deadline)
                    std::this_thread::sleep_for(15ms);
                GstState state;
                auto rc = gst_element_get_state(in->source, &state, nullptr, 500 * GST_MSECOND);
                require(!quitting && in->previewed && rc != GST_STATE_CHANGE_FAILURE &&
                            state == GST_STATE_PLAYING,
                        "new RTSP camera did not supply NVDEC video");
            }
            for (auto& in : joining) {
                Mode expected = Mode::Staging;
                require(in->phase->compare_exchange_strong(expected, Mode::Active), "new input failed");
            }
        } catch (...) {
            for (auto& in : joining)
                detach(*in);
            std::lock_guard list(members);
            ++add_rejections;
            throw;
        }
        // Pause just the departing branches. Every accepted buffer is accounted
        // for before the pad can be recycled. Never interrupt an active recording.
        try {
            for (auto* in : leaving) {
                std::lock_guard lock(in->admission);
                in->enabled = false;
            }
            auto deadline = monotonic_ms() + 3000;
            for (auto* in : leaving) {
                auto pending = [&] {
                    return stages->completed(in->spec.id) + in->lost.load() != in->selected.load();
                };
                while (!quitting && pending() && monotonic_ms() < deadline)
                    std::this_thread::sleep_for(10ms);
                require(!quitting && !pending(), "camera has in-flight work");
                std::unique_lock lock(in->clip_mutex);
                require(in->clip_done.wait_for(
                            lock, std::chrono::milliseconds(std::max<Millis>(0, deadline - monotonic_ms())),
                            [&] { return in->clip.empty(); }),
                        "camera still has a recording in progress");
            }
        } catch (...) {
            for (auto* in : leaving) {
                std::lock_guard lock(in->admission);
                in->enabled = true;
            }
            throw;
        }
        {
            std::lock_guard list(members);
            for (auto* in : leaving)
                in->phase->store(Mode::Retiring);
        }
        for (auto* in : leaving)
            detach(*in);
        std::lock_guard list(members);
        for (auto* in : leaving)
            stages->retire(in->spec.id);
        removals += leaving.size();
        additions += joining.size();
        std::erase_if(inputs, [](const auto& in) { return in->phase->load() == Mode::Retiring; });
        for (auto& in : joining)
            inputs.push_back(std::move(in));
        stages->update(next);
        for (auto& in : inputs) {
            std::lock_guard lock(in->admission);
            in->demand.store(next);
            in->enabled = true;
        }
        require(!quitting && !failed, "pipeline stopped during source change");
    }
    void build_source(Input& in, unsigned i, const Source& s, const std::shared_ptr<const Plan>& current) {
        auto name = std::to_string(i);
        in.port = i;
        if (!in.enabled)
            in.epoch = (++births) << 32;
        in.spec = s;
        in.self = this;
        in.demand.store(current);
        auto* src = in.source = add("nvurisrcbin", "source" + name);
        if (plan->live_slots)
            mark_branch(src, in.phase);
        g_object_set(src, "uri", s.uri.c_str(), "type", s.live ? 2 : 1, "source-id", gint(i), "gpu-id",
                     guint(plan->gpu), "cudadec-memtype", 0, "disable-audio", TRUE, "disable-passthrough",
                     FALSE, "num-extra-surfaces", guint(std::min(24, plan->queue + 5)), "file-loop",
                     gboolean(s.loop), nullptr);
        if (s.live) {
            g_object_set(src, "latency", guint(plan->latency_ms), "select-rtp-protocol", 4,
                         "rtsp-reconnect-interval", guint(std::max(1, s.silence_ms / 1000)),
                         "rtsp-reconnect-attempts", -1, "init-rtsp-reconnect-interval", 2u,
                         "drop-on-latency", TRUE, nullptr);
            in.smart = std::any_of(current->bindings.begin(), current->bindings.end(),
                                   [&](auto& b) { return b.source == s.id && b.record; });
            if (in.smart) {
                in.clip_dir = rt.home / "clips" / plan->scope.str() / s.id;
                fs::create_directories(in.clip_dir);
                auto prefix = "ais-" + rt.instance.substr(0, 10) + "-" + random_id().substr(0, 8);
                g_object_set(src, "smart-record", 2, "smart-rec-mode", 1, "smart-rec-cache",
                             guint(plan->pre_sec + 5), "smart-rec-default-duration",
                             guint(plan->post_sec + 3), "smart-rec-dir-path", in.clip_dir.c_str(),
                             "smart-rec-file-prefix", prefix.c_str(), nullptr);
                g_signal_connect(src, "sr-done", G_CALLBACK(sr_done), &in);
            }
        }
        in.queue = queue("ingress" + name, s.live);
        g_signal_connect(in.queue, "overrun", G_CALLBACK(+[](GstElement*, gpointer ptr) {
                             auto& input = *static_cast<Input*>(ptr);
                             if (input.spec.live)
                                 ++input.lost;
                         }),
                         &in);
        g_signal_connect(src, "deep-element-added", G_CALLBACK(child), &in);
        g_signal_connect(src, "pad-added", G_CALLBACK(pad_added), &in);
        Pad sink(gst_element_get_static_pad(in.queue, "sink"));
        in.sample_probe = gst_pad_add_probe(sink.value, GST_PAD_PROBE_TYPE_BUFFER, sample, &in, nullptr);
        // nvurisrcbin already owns nvvideoconvert. Keep native 8-bit NV12 in
        // passthrough mode and negotiate conversion only for other inputs.
        auto* filter = in.filter = add("capsfilter", "nvmm" + name);
        if (plan->live_slots) {
            mark_branch(in.queue, in.phase);
            mark_branch(filter, in.phase);
        }
        auto* caps = gst_caps_from_string(plan->surface == "nv12" ? "video/x-raw(memory:NVMM),format=NV12"
                                                                  : "video/x-raw(memory:NVMM),format=RGBA");
        g_object_set(filter, "caps", caps, nullptr);
        gst_caps_unref(caps);
        link(in.queue, filter);
        Pad src_pad(gst_element_get_static_pad(filter, "src"));
        Pad mux_pad(gst_element_request_pad_simple(mux, ("sink_" + name).c_str()));
        in.pad_requested = true;
        require(gst_pad_link(src_pad.value, mux_pad.value) == GST_PAD_LINK_OK,
                "failed to attach source to mux");
    }
    void build() {
        check_device(*plan);
        require(fs::is_regular_file(rt.bin / "libais_parsers.so"), "parser library missing");
        fs::create_directories(config);
        stages = std::make_unique<Stages>(plan, store, [this](auto& id) { return request_clip(id); });
        pipeline = gst_pipeline_new(nullptr);
        require(pipeline, "cannot create pipeline");
        bus = gst_element_get_bus(pipeline);
        if (plan->live_slots)
            gst_bus_set_sync_handler(bus, screen_error, nullptr, nullptr);
        mux = add("nvstreammux", "heterogeneous_batch");
        // New mux preserves each source's dimensions. It uses overall-min-fps
        // for batch timeout, and never combines two frames of the same source.
        const auto capacity = guint(std::max(size_t(plan->live_slots), plan->sources.size()));
        auto path = config / "mux.ini";
        std::ostringstream options;
        options << "[property]\nalgorithm-type=1\nadaptive-batching=" << (plan->live_slots ? 1 : 0)
                << "\nbatch-size=" << capacity << "\n"
                << "max-same-source-frames=1\noverall-min-fps-n=1000000\noverall-min-fps-d="
                << plan->timeout_us << "\n"
                << "overall-max-fps-n=1000\noverall-max-fps-d=1\nmax-fps-control=0\n";
        write_atomic(path, options.str());
        g_object_set(mux, "config-file-path", path.c_str(), "batch-size", capacity, "sync-inputs", FALSE,
                     "attach-sys-ts", TRUE, nullptr);
        inputs.reserve(capacity);
        for (unsigned i = 0; i < plan->sources.size(); i++)
            build_source(*inputs.emplace_back(std::make_unique<Input>()), i, plan->sources[i], plan);
        Pad out(gst_element_get_static_pad(mux, "src"));
        gst_pad_add_probe(out.value, GST_PAD_PROBE_TYPE_BUFFER, prepare, this, nullptr);
        auto* tail = mux;
        for (auto& m : plan->models) {
            if (m.mode != "primary" && m.mode != "frame")
                continue;
            auto cfg = config / ("infer" + std::to_string(m.uid) + ".ini");
            write_atomic(cfg, infer_config(rt, *plan, m));
            auto* infer = add("nvinfer", "infer" + std::to_string(m.uid));
            g_object_set(infer, "config-file-path", cfg.c_str(), "gpu-id", guint(plan->gpu), "unique-id",
                         guint(m.uid), "batch-size", guint(m.batch), "input-tensor-meta", TRUE,
                         "clip-object-outside-roi", TRUE, nullptr);
            tap_plugin(infer, m.uid);
            link(tail, infer);
            tail = infer;
            if (m.mode == "primary") {
                auto* tracker = add("nvtracker", "tracks");
                if (plan->live_slots) {
                    Pad peer(gst_element_get_static_pad(infer, "src"));
                    gst_pad_add_probe(peer.value, GST_PAD_PROBE_TYPE_QUERY_UPSTREAM, capacity_query, this,
                                      nullptr);
                }
                auto lib = rt.ds_root / "lib/libnvds_nvmultiobjecttracker.so";
                std::string kind = plan->tracker == "nvdcf"
                                       ? "NvDCF_perf"
                                       : (plan->tracker == "nvsort" ? "NvSORT" : "IOU");
                auto config_file =
                    rt.ds_root / "samples/configs/deepstream-app" / ("config_tracker_" + kind + ".yml");
                require(fs::is_regular_file(lib) && fs::is_regular_file(config_file),
                        "tracker configuration missing");
                g_object_set(tracker, "gpu-id", guint(plan->gpu), "ll-lib-file", lib.c_str(),
                             "ll-config-file", config_file.c_str(), "tracker-width", 640u, "tracker-height",
                             384u, "user-meta-pool-size", guint(32 + plan->queue), "display-tracking-id",
                             FALSE, nullptr);
                tap_plugin(tracker, 0);
                link(tail, tracker);
                tail = tracker;
            }
        }
        auto* q = queue("analysis", false);
        auto* sink = add("fakesink", "metadata_sink");
        g_object_set(sink, "sync", FALSE, "async", FALSE, "enable-last-sample", FALSE, "qos", FALSE,
                     nullptr);
        link(tail, q);
        link(q, sink);
        Pad final(gst_element_get_static_pad(sink, "sink"));
        gst_pad_add_probe(final.value, GST_PAD_PROBE_TYPE_BUFFER, consume, this, nullptr);
    }
    void check_health() {
        if (!plan->live)
            return;
        Millis now = monotonic_ms();
        if (now - last_health < 100)
            return;
        last_health = now;
        std::lock_guard list(members);
        for (auto& input : inputs) {
            if (input->phase->load() != Mode::Active)
                continue;
            Millis seen = input->last_seen;
            bool down = (now - (seen ? seen : started)) > input->spec.silence_ms;
            if (input->offline.exchange(down) != down && !down)
                ++input->reconnects;
            if (input->smart)
                watch_clip(*input, now, down);
            stages->health(input->spec.id, !down, now_ms());
        }
    }
    void run_bus() {
        bool eos = false;
        try {
            while (!quitting) {
                auto* msg = gst_bus_timed_pop(bus, 100 * GST_MSECOND);
                if (msg) {
                    switch (GST_MESSAGE_TYPE(msg)) {
                    case GST_MESSAGE_EOS:
                        eos = true;
                        quitting = true;
                        break;
                    case GST_MESSAGE_WARNING:
                        ++warnings;
                        break;
                    case GST_MESSAGE_ERROR: {
                        GError* err = nullptr;
                        gchar* debug = nullptr;
                        gst_message_parse_error(msg, &err, &debug);
                        // Do not expose source URIs or GStreamer debug text in service responses.
                        std::string element = GST_OBJECT_NAME(GST_MESSAGE_SRC(msg));
                        if (!plan->live && plan->scope.test)
                            g_printerr("Replay: %s\n", err->message);
                        fail("GStreamer failure at " + element + " (" + std::to_string(err->code) + ")");
                        g_clear_error(&err);
                        g_free(debug);
                        break;
                    }
                    case GST_MESSAGE_STATE_CHANGED:
                        if (GST_MESSAGE_SRC(msg) == GST_OBJECT(pipeline)) {
                            GstState old, now, pending;
                            gst_message_parse_state_changed(msg, &old, &now, &pending);
                            if (now == GST_STATE_PLAYING) {
                                std::lock_guard lock(life);
                                if (!failed)
                                    status = "RUNNING";
                            }
                        }
                        break;
                    default:
                        break;
                    }
                    gst_message_unref(msg);
                }
                check_health();
            }
            if (eos) {
                std::lock_guard list(members);
                if (plan->live)
                    fail("unexpected live EOS");
                for (auto& s : inputs)
                    if (!s->selected || !s->hw)
                        fail("no NVDEC frames from " + s->spec.id);
            }
        } catch (const std::exception& e) {
            fail(e.what());
        }
        std::lock_guard changes(topology);
        // Stop admission at the decoder first. A stop request is not permission
        // to drop batches that are already in nvstreammux, nvinfer or nvtracker.
        // The encoded branch must continue delivering packets for Smart Record.
        for (auto& s : inputs) {
            std::lock_guard gate(s->admission);
            s->enabled = false;
        }
        auto cutoff = monotonic_ms() + 2500;
        auto drained = [&] {
            return std::all_of(inputs.begin(), inputs.end(), [&](const auto& s) {
                return stages->completed(s->spec.id) + s->lost.load() == s->selected.load();
            });
        };
        while (!failed && !drained() && monotonic_ms() < cutoff)
            std::this_thread::sleep_for(5ms);
        // No new start-sr calls after this barrier. Keep the compressed RTSP
        // branch alive until all terminal callbacks have published the clip row.
        // The deadlines are shared by ALL sources, never multiplied by fan-in.
        {
            std::lock_guard barrier(consume_gate);
            data_closed = true;
            if (!failed && !drained())
                fail("selected frames did not drain before timeout");
        }
        auto await_clips = [&](auto until) {
            bool complete = true;
            for (auto& s : inputs)
                if (s->smart) {
                    std::unique_lock lock(s->clip_mutex);
                    complete &= s->clip_done.wait_until(lock, until, [&] { return s->clip.empty(); });
                }
            return complete;
        };
        using Clock = std::chrono::steady_clock;
        auto grace = std::chrono::seconds(std::min(4, plan->post_sec + 1));
        if (!await_clips(Clock::now() + grace)) {
            for (auto& s : inputs)
                if (s->smart) {
                    std::unique_lock lock(s->clip_mutex);
                    if (!s->clip.empty()) {
                        auto id = s->recording;
                        lock.unlock();
                        g_signal_emit_by_name(s->source, "stop-sr", id);
                    }
                }
            if (!await_clips(Clock::now() + 3s)) {
                for (auto& s : inputs)
                    if (s->smart) {
                        std::lock_guard lock(s->clip_mutex);
                        if (!s->clip.empty())
                            reject_locked(*s, "FINALIZE_TIMEOUT");
                    }
                fail("smart record did not finalize before timeout");
            }
        }
        gst_element_set_state(pipeline, GST_STATE_NULL);
        try {
            store.drain();
        } catch (const std::exception& e) {
            fail(e.what());
        }
        {
            std::lock_guard lock(life);
            if (!failed)
                status = eos ? "EOS" : "STOPPED";
        }
        ended = true;
    }
    void start() {
        build();
        started = monotonic_ms();
        auto rc = gst_element_set_state(pipeline, GST_STATE_PLAYING);
        if (rc == GST_STATE_CHANGE_FAILURE) {
            gst_element_set_state(pipeline, GST_STATE_NULL);
            throw std::runtime_error("DeepStream refused PLAYING state");
        }
        monitor = std::thread([this] { run_bus(); });
    }
    void shutdown() {
        quitting = true;
        if (monitor.joinable())
            monitor.join();
        else if (pipeline && !ended)
            gst_element_set_state(pipeline, GST_STATE_NULL);
    }
    Json snapshot() const {
        std::lock_guard list(members);
        Json sources = Json::object();
        for (auto& s : inputs) {
            sources[s->spec.id] = {
                {"decoded", s->decoded.load()},         {"selected", s->selected.load()},
                {"invalid_pts", s->invalid_pts.load()}, {"nvdec", s->hw.load()},
                {"linked", s->linked.load()},           {"offline", s->offline.load()},
                {"dropped_overload", s->lost.load()},   {"last_pts_ms", s->last_pts.load()},
                {"reconnects", s->reconnects.load()},   {"mux_pad", s->port}};
        }
        return {{"sources", sources},
                {"pipeline_id", instance},
                {"live_slots", plan->live_slots},
                {"added", additions},
                {"removed", removals},
                {"rejected_adds", add_rejections},
                {"warnings", warnings.load()},
                {"clips", clips.load()},
                {"clip_failures", clip_failures.load()},
                {"analysis", stages ? stages->metrics() : Json::object()},
                {"outbox", store.metrics()}};
    }
};

Pipeline::Pipeline(const Runtime& rt, std::shared_ptr<const Plan> plan, Store& store)
    : p(std::make_unique<Impl>(rt, std::move(plan), store)) {}
Pipeline::~Pipeline() = default;
void Pipeline::start() {
    p->start();
}
void Pipeline::update(std::shared_ptr<const Plan> next) {
    p->update(std::move(next));
}
void Pipeline::request_stop() noexcept {
    p->quitting.store(true);
}
void Pipeline::stop() {
    p->shutdown();
}
bool Pipeline::done() const {
    return p->ended.load();
}
std::string Pipeline::state() const {
    std::lock_guard lock(p->life);
    return p->status;
}
std::string Pipeline::detail() const {
    std::lock_guard lock(p->life);
    return p->error;
}
Json Pipeline::metrics() const {
    return p->snapshot();
}
} // namespace ais
