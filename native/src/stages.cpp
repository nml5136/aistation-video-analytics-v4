#include "ais/stages.hpp"
#include "ais/ingress.hpp"
#include "ais/instrument.hpp"
#include "ais/measure.hpp"
#include <algorithm>
#include <deque>
#include <gstnvdsmeta.h>
#include <mutex>
#include <nvdspreprocess_meta.h>

namespace ais {
namespace {
class BufferMap {
    GstBuffer* buffer;
    GstMapInfo info = GST_MAP_INFO_INIT;

  public:
    NvDsBatchMeta* meta{};
    explicit BufferMap(GstBuffer* buf) : buffer(buf) {
        meta = gst_buffer_get_nvds_batch_meta(buf);
        require(meta && meta->frame_meta_list, "missing NvDsBatchMeta");
        require(gst_buffer_map(buffer, &info, GST_MAP_READ), "cannot map surface descriptor");
        if (!info.data || info.size < sizeof(NvBufSurface)) {
            gst_buffer_unmap(buffer, &info);
            throw std::runtime_error("invalid NVMM descriptor");
        }
    }
    ~BufferMap() { gst_buffer_unmap(buffer, &info); }
    gpu::Surface surface(NvDsFrameMeta* f, int device) {
        auto* batch = reinterpret_cast<NvBufSurface*>(info.data);
        require(batch->surfaceList && batch->gpuId == guint(device) && f->batch_id < batch->batchSize,
                "invalid batch index or GPU");
        auto& s = batch->surfaceList[f->batch_id];
        require(s.layout == NVBUF_LAYOUT_PITCH && s.dataPtr && s.width > 0 && s.height > 0 &&
                    s.pitch >= s.width,
                "nonlinear NVMM surface");
        require(s.width <= 16384 && s.height <= 16384, "source resolution exceeds limit");
        gpu::Surface view{static_cast<uint8_t*>(s.dataPtr), int(s.width), int(s.height), int(s.pitch)};
        switch (s.colorFormat) {
        case NVBUF_COLOR_FORMAT_RGBA:
            require(s.pitch >= s.width * 4, "invalid RGBA pitch");
            return view;
        case NVBUF_COLOR_FORMAT_NV12_ER:
            view.full = true;
            [[fallthrough]];
        case NVBUF_COLOR_FORMAT_NV12:
            view.matrix = 1;
            break;
        case NVBUF_COLOR_FORMAT_NV12_709_ER:
            view.full = true;
            [[fallthrough]];
        case NVBUF_COLOR_FORMAT_NV12_709:
            view.matrix = 2;
            break;
        case NVBUF_COLOR_FORMAT_NV12_2020:
            view.matrix = 3;
            break;
        default:
            throw std::runtime_error("unsupported NVMM colorimetry");
        }
        auto& planes = s.planeParams;
        require(planes.num_planes >= 2 && planes.pitch[1] >= s.width &&
                    planes.offset[1] >= s.pitch * s.height && s.width % 2 == 0 && s.height % 2 == 0,
                "invalid NV12 chroma layout");
        view.uv = view.data + planes.offset[1];
        view.uv_pitch = int(planes.pitch[1]);
        return view;
    }
};
NvDsMetaType frame_type() {
    static char key[] = "AISTATION.FRAME.V4";
    static auto type = nvds_get_user_meta_type(key);
    return type;
}
using Tag = std::shared_ptr<Work>;
void attach(NvDsBatchMeta* batch, NvDsFrameMeta* frame, Tag work) {
    auto* user = nvds_acquire_user_meta_from_pool(batch);
    require(user, "frame meta exhausted");
    user->user_meta_data = new Tag(std::move(work));
    user->base_meta.meta_type = frame_type();
    user->base_meta.copy_func = [](gpointer ptr, gpointer) -> gpointer {
        return new Tag(*static_cast<Tag*>(static_cast<NvDsUserMeta*>(ptr)->user_meta_data));
    };
    user->base_meta.release_func = [](gpointer ptr, gpointer) {
        auto* meta = static_cast<NvDsUserMeta*>(ptr);
        delete static_cast<Tag*>(meta->user_meta_data);
        meta->user_meta_data = nullptr;
    };
    nvds_add_user_meta_to_frame(frame, user);
}
Work* tag(NvDsFrameMeta* frame) {
    for (auto l = frame->frame_user_meta_list; l; l = l->next) {
        auto* m = static_cast<NvDsUserMeta*>(l->data);
        if (m->base_meta.meta_type == frame_type())
            return static_cast<Tag*>(m->user_meta_data)->get();
    }
    throw std::runtime_error("frame tag lost");
}
// GstBuffer owns tensor leases through its user meta. Recycling before
// nvinfer's output thread releases the buffer corrupts overlapping batches.
struct TensorPool : std::enable_shared_from_this<TensorPool> {
    std::mutex lock;
    std::vector<std::unique_ptr<gpu::Device>> free;
    size_t total{}, limit{};
    explicit TensorPool(size_t bytes) : limit(bytes) {}
    std::shared_ptr<gpu::Device> take(size_t bytes) {
        std::unique_ptr<gpu::Device> data;
        {
            std::lock_guard guard(lock);
            auto found = free.end();
            for (auto it = free.begin(); it != free.end(); it++)
                if ((*it)->capacity() >= bytes &&
                    (found == free.end() || (*it)->capacity() < (*found)->capacity()))
                    found = it;
            if (found != free.end()) {
                data = std::move(*found);
                free.erase(found);
            } else {
                while (total + bytes > limit && !free.empty()) {
                    total -= free.back()->capacity();
                    free.pop_back();
                }
                require(total + bytes <= limit, "tensor pool budget exceeded");
                data = std::make_unique<gpu::Device>();
                data->reserve(bytes);
                total += bytes;
            }
        }
        return {data.release(), [self = shared_from_this()](gpu::Device* v) {
                    std::lock_guard guard(self->lock);
                    self->free.emplace_back(v);
                }};
    }
};
struct Tensor {
    GstNvDsPreProcessBatchMeta meta{};
    NvDsPreProcessTensorMeta tensor{};
    std::shared_ptr<gpu::Device> buffer;
    Tensor() {
        meta.tensor_meta = &tensor;
        meta.private_data = this;
    }
    ~Tensor() {
        for (auto& r : meta.roi_vector) {
            g_list_free(r.classifier_meta_list);
            g_list_free(r.roi_user_meta_list);
        }
    }
    void bind(NvDsBatchMeta* batch) {
        auto* user = nvds_acquire_user_meta_from_pool(batch);
        require(user, "tensor meta exhausted");
        user->base_meta.meta_type = NVDS_PREPROCESS_BATCH_META;
        user->base_meta.copy_func = nullptr; // like nvdspreprocess, no copies between mux and nvinfer
        user->base_meta.release_func = [](gpointer ptr, gpointer) {
            auto* user = static_cast<NvDsUserMeta*>(ptr);
            auto* batch = static_cast<GstNvDsPreProcessBatchMeta*>(user->user_meta_data);
            if (batch)
                delete static_cast<Tensor*>(batch->private_data);
            user->user_meta_data = nullptr;
        };
        user->user_meta_data = &meta;
        nvds_add_user_meta_to_batch(batch, user);
    }
};
struct Clock {
    Millis previous{-1}, origin{};
    std::string session;
    uint64_t seq{}, epoch{};
    std::map<std::string, Millis> due;
    uint64_t revision{};
};
struct RoiSlot {
    gpu::Device device;
    gpu::Host host;
    void reserve(size_t n) {
        device.reserve(n);
        host.reserve(n);
    }
    void read(size_t n, cudaStream_t stream) {
        gpu::check(cudaMemcpyAsync(host.get(), device.get(), n, cudaMemcpyDeviceToHost, stream));
    }
};
struct Pending {
    Work* work;
    std::string point;
    size_t slot, size;
};
struct BatchFrame {
    NvDsFrameMeta* meta;
    Work* work;
    gpu::Surface surface;
};
} // namespace

struct Stages::Impl {
    std::atomic<std::shared_ptr<const Plan>> requested;
    std::shared_ptr<const Plan> current;
    Store& store;
    Clip clip;
    Rules rules;
    gpu::Stream pre, analysis;
    std::shared_ptr<TensorPool> tensors;
    Specialists specialists;
    std::unique_ptr<Encoder> encoder;
    std::map<std::string, Clock> clocks;
    uint64_t clock_revision{}, cache_revision{};
    struct Ring {
        std::string session;
        uint64_t revision{};
        std::deque<Preview> frames;
        struct Follow {
            std::string id;
            int remaining;
            Millis next, spacing, deadline;
        };
        std::vector<Follow> pending;
    };
    std::map<std::string, Ring> ring;
    std::map<std::string, QualityCheck> qc;
    std::map<std::string, std::string> sessions;
    std::map<std::string, Instrument> instruments;
    std::deque<RoiSlot> slots;
    std::mutex rule_lock, stats_lock;
    uint64_t batches{}, frames{}, objects{}, images{}, skipped_inferences{}, jpeg_errors{}, clip_errors{};
    Json rules_metrics = Json::object(), model_metrics = Json::object();
    std::map<std::string, Measure> timings;
    std::map<std::string, uint64_t> full, per_model, counts;
    std::map<unsigned, uint64_t> histogram;
    std::map<std::string, Json> latest;
    explicit Impl(std::shared_ptr<const Plan> p, Store& s, Clip callback)
        : requested(p), current(p), store(s), clip(std::move(callback)), rules(p), pre(p->gpu),
          analysis(p->gpu), tensors(std::make_shared<TensorPool>(size_t(p->budget) * 1024 * 1024)),
          specialists(*p) {}
    std::shared_ptr<Work> schedule(const std::shared_ptr<const Plan>& plan, NvDsFrameMeta* fm,
                                   gpu::Surface s) {
        require(plan->pads.contains(fm->pad_index) && fm->buf_pts != GST_CLOCK_TIME_NONE,
                "missing source/PTS");
        const auto& src = plan->source(plan->pads.at(fm->pad_index));
        auto& clock = clocks[src.id];
        auto job = std::make_shared<Work>();
        job->start_us = g_get_monotonic_time();
        job->plan = plan;
        auto& f = job->frame;
        f.width = s.width;
        f.height = s.height;
        f.source = src.id;
        f.live = plan->live;
        f.pts = fm->buf_pts / GST_MSECOND;
        auto input = Ingress::read(fm, src.id);
        f.epoch = input.epoch;
        f.decoded_ordinal = input.ordinal;
        f.decoded_ms = input.wall_ms;
        job->decoded_us = input.decoded_us;
        if (clock.previous < 0 || f.pts <= clock.previous || clock.epoch != f.epoch) {
            f.discontinuity = clock.previous >= 0;
            clock = {};
            clock.session = random_id();
            clock.epoch = f.epoch;
            clock.origin = now_ms() - f.pts;
        }
        f.session = clock.session;
        f.seq = ++clock.seq;
        f.utc = f.live ? f.decoded_ms : clock.origin + f.pts;
        clock.previous = f.pts;
        f.scheduled = true;
        if (clock.revision != plan->revision) {
            std::set<std::string> keep;
            for (auto& b : plan->bindings)
                if (b.source == src.id)
                    keep.insert(b.fingerprint);
            std::erase_if(clock.due, [&](auto& kv) { return !keep.contains(kv.first); });
            clock.revision = plan->revision;
        }
        for (auto& b : plan->bindings) {
            if (b.source != f.source || b.mode == "health")
                continue;
            auto [it, inserted] = clock.due.try_emplace(b.fingerprint, f.pts);
            auto& next = it->second;
            if (f.pts < next)
                continue;
            next += ((f.pts - next) / b.period_ms + 1) * b.period_ms;
            f.due.insert(b.id);
            for (auto i : b.steps) {
                auto& a = plan->nodes[i].args;
                for (auto k : {"model", "pose"})
                    if (a.contains(k))
                        job->models.insert(a.at(k).get<std::string>());
                if (!a.contains("point"))
                    continue;
                auto id = a.at("point").get<std::string>();
                // The explicit sampler owns the cadence. Faster consumers only read the
                // most recent valid observation within their declared freshness bound.
                if (auto owner = plan->producers.find(id);
                    owner != plan->producers.end() && owner->second != b.id)
                    continue;
                job->points.insert(id);
                auto& point = plan->points.at(id);
                if (!point.at("locator").is_null())
                    job->models.insert(point.at("locator").get<std::string>());
                if (!point.at("digital").is_null() && !point.at("digital").at("ocr").is_null())
                    job->models.insert(point.at("digital").at("ocr").get<std::string>());
            }
        }
        if (!plan->models.empty() && plan->models.front().mode == "primary") {
            for (auto it = plan->models.rbegin(); it != plan->models.rend(); ++it)
                if (it->mode == "object" && job->models.contains(it->id))
                    job->models.insert(it->via.empty() ? plan->models.front().id : it->via);
        }
        return job;
    }

    void prepare(GstBuffer* buffer) {
        auto plan = requested.load();
        if (clock_revision != plan->revision) {
            std::erase_if(clocks, [&](const auto& v) { return !plan->source_hashes.contains(v.first); });
            clock_revision = plan->revision;
        }
        pre.use();
        auto start = g_get_monotonic_time();
        BufferMap map(buffer);
        std::vector<BatchFrame> frames;
        for (auto* l = map.meta->frame_meta_list; l; l = l->next) {
            auto* fm = static_cast<NvDsFrameMeta*>(l->data);
            auto s = map.surface(fm, plan->gpu);
            auto job = schedule(plan, fm, s);
            frames.push_back({fm, job.get(), s});
            attach(map.meta, fm, std::move(job));
        }
        std::map<std::string, uint64_t> batch_counts;
        std::map<std::string, uint64_t> launches;
        for (auto& m : plan->models) {
            if (m.mode != "primary" && m.mode != "frame")
                continue;
            std::vector<BatchFrame> due;
            for (auto& f : frames)
                if (f.work->models.contains(m.id))
                    due.push_back(f);
            batch_counts[m.id] = due.size();
            // nvinfer internally splits meta tensors above its configured batch.
            // One buffer belongs to one engine; source order follows roi_vector.
            if (due.empty())
                continue;
            auto lease = std::make_unique<Tensor>();
            auto& t = lease->tensor;
            size_t stride = 3ULL * m.width * m.height;
            t.buffer_size = stride * sizeof(float) * due.size();
            lease->buffer = tensors->take(t.buffer_size);
            t.raw_tensor_buffer = lease->buffer->get();
            t.tensor_shape = {int(due.size()), 3, m.height, m.width};
            t.data_type = NvDsDataType_FP32;
            t.tensor_name = m.input;
            t.gpu_id = plan->gpu;
            t.meta_id = m.uid;
            t.maintain_aspect_ratio = m.preprocess != "rgb-stretch";
            lease->meta.target_unique_ids.push_back(m.uid);
            auto& rois = lease->meta.roi_vector;
            rois.reserve(due.size());
            for (auto& f : due) {
                const auto& s = f.surface;
                auto in = gpu::params(m, {0, 0, s.width, s.height});
                gpu::check(gpu::normalize(s, in, lease->buffer->get<float>() + rois.size() * stride, pre));
                NvDsRoiMeta r{};
                r.frame_meta = f.meta;
                r.roi.width = s.width;
                r.roi.height = s.height;
                r.scale_ratio_x = double(in.scaled_w) / s.width;
                r.scale_ratio_y = double(in.scaled_h) / s.height;
                r.offset_left = in.left;
                r.offset_top = in.top;
                rois.push_back(r);
                f.work->frame.evaluated.insert(m.id);
            }
            lease->bind(map.meta);
            (void)lease.release();
            launches[m.id] = (due.size() + m.batch - 1) / m.batch;
        }
        // Input-tensor-meta has no stream field. A single producer-stream fence
        // per batch is required here; never serialize the whole device.
        if (!launches.empty())
            pre.sync();
        std::lock_guard lock(stats_lock);
        ++batches;
        ++histogram[frames.size()];
        for (auto& [id, n] : batch_counts) {
            per_model[id] += n;
            skipped_inferences += frames.size() - n;
            full[id] += launches[id];
        }
        timings["prepare"].observe(g_get_monotonic_time() - start, frames.size());
    }

    // Time in flight from sink to src for a GstBuffer. This includes queueing,
    // batching and postprocessing; it is not an isolated kernel benchmark.
    void plugin(GstBuffer* buf, int uid, bool output) {
        const auto now = g_get_monotonic_time();
        auto* meta = gst_buffer_get_nvds_batch_meta(buf);
        require(meta, "plugin is missing batch metadata");
        size_t scheduled = 0;
        Millis entered = now;
        const Model* model = nullptr;
        for (auto l = meta->frame_meta_list; l; l = l->next) {
            auto* fm = static_cast<NvDsFrameMeta*>(l->data);
            auto& job = *tag(fm);
            if (uid > 0) {
                model = &job.plan->models.at(size_t(uid - 1));
                if (!output)
                    fm->bInferDone = FALSE;
                if (!job.models.contains(model->id))
                    continue;
            }
            if (!output) {
                job.plugin_start_us = now;
                job.plugin_uid = uid;
                continue;
            }
            require(job.plugin_uid == uid && job.plugin_start_us <= now, "unexpected plugin completion");
            entered = std::min(entered, job.plugin_start_us);
            job.plugin_uid = -1;
            ++scheduled;
            if (uid == 0)
                continue;
            require(fm->bInferDone, "missing detector completion for scheduled image");
            job.inference_done.insert(model->id);
            if (job.plan->trace || model->mode == "primary")
                take_objects(job, fm, uid);
        }
        if (scheduled) {
            std::lock_guard lock(stats_lock);
            timings[model ? "nvinfer." + model->id : "nvtracker"].observe(now - entered, scheduled);
        }
    }
    void take_objects(Work& work, NvDsFrameMeta* fm, int snapshot_uid = 0) {
        auto& f = work.frame;
        for (auto l = fm->obj_meta_list; l; l = l->next) {
            const auto& obj = *static_cast<NvDsObjectMeta*>(l->data);
            if (snapshot_uid && obj.unique_component_id != snapshot_uid)
                continue;
            if (obj.unique_component_id <= 0 || size_t(obj.unique_component_id) > work.plan->models.size())
                continue;
            const auto& model = work.plan->models[obj.unique_component_id - 1];
            if (!f.evaluated.contains(model.id))
                continue;
            require(obj.class_id >= 0 && size_t(obj.class_id) < model.labels.size(),
                    "detector returned unknown class");
            auto& r = obj.rect_params;
            const double x = std::clamp(double(r.left) / f.width, 0., 1.);
            const double y = std::clamp(double(r.top) / f.height, 0., 1.);
            const double x1 = std::clamp(double(r.left + r.width) / f.width, 0., 1.);
            const double y1 = std::clamp(double(r.top + r.height) / f.height, 0., 1.);
            if (x >= x1 || y >= y1)
                continue;
            Object o;
            o.model = model.id;
            o.label = model.labels[obj.class_id];
            o.box = {x, y, x1 - x, y1 - y};
            o.observed = obj.confidence >= 0;
            o.score = std::clamp(double(obj.confidence), 0., 1.);
            if (obj.object_id != UNTRACKED_OBJECT_ID && model.mode == "primary")
                o.track = std::to_string(obj.object_id);
            if (snapshot_uid)
                work.predictions.push_back(std::move(o));
            else
                f.objects.push_back(std::move(o));
        }
    }
    void consume(GstBuffer* buffer) {
        analysis.use();
        auto begin = g_get_monotonic_time();
        BufferMap map(buffer);
        std::vector<BatchItem> items;
        std::vector<Pending> pending;
        auto reserve = [&](Work* work, const std::string& id, size_t n) -> RoiSlot& {
            size_t pos = pending.size();
            pending.push_back({work, id, pos, n});
            if (slots.size() <= pos)
                slots.emplace_back();
            auto& slot = slots[pos];
            slot.reserve(n);
            return slot;
        };
        for (auto l = map.meta->frame_meta_list; l; l = l->next) {
            auto* fm = static_cast<NvDsFrameMeta*>(l->data);
            auto* job = tag(fm);
            auto& f = job->frame;
            if (cache_revision != job->plan->revision) {
                auto removed = [&](const auto& entry) {
                    return !job->plan->source_hashes.contains(entry.first);
                };
                std::erase_if(ring, removed);
                std::erase_if(qc, removed);
                std::erase_if(sessions, removed);
                std::erase_if(instruments,
                              [&](const auto& v) { return !job->plan->points.contains(v.first); });
                cache_revision = job->plan->revision;
            }
            auto surface = map.surface(fm, job->plan->gpu);
            require(f.width == surface.width && f.height == surface.height &&
                        f.source == job->plan->pads.at(fm->pad_index) &&
                        f.pts == Millis(fm->buf_pts / GST_MSECOND),
                    "source, PTS or dimensions changed after inference");
            require(job->inference_done == f.evaluated, "incomplete model join");
            take_objects(*job, fm);
            // During tracker probation, valid detections may have no tracked
            // counterpart. Unresolved evidence must veto a zero-count alarm.
            if (!job->plan->models.empty() && job->plan->models[0].mode == "primary") {
                const auto& primary = job->plan->models[0].id;
                for (const auto& raw : job->predictions)
                    if (raw.model == primary) {
                        if (std::none_of(f.objects.begin(), f.objects.end(), [&](auto& o) {
                                return o.model == primary && o.label == raw.label &&
                                       iou(o.box, raw.box) > .35;
                            })) {
                            Object tentative = raw;
                            tentative.observed = false;
                            tentative.track.clear();
                            f.objects.push_back(std::move(tentative));
                        }
                    }
            }
            items.push_back({job, surface});
            constexpr size_t n = QualityCheck::height * QualityCheck::width;
            auto& control = reserve(job, "", n);
            gpu::check(gpu::thumbnail(surface, QualityCheck::width, QualityCheck::height,
                                      control.device.get(), analysis));
            control.read(n, analysis);
            for (auto& id : job->points) {
                auto& point = job->plan->points.at(id);
                if (!located(point, f)) {
                    f.readings[id] = invalid_reading(point, "IDENTITY");
                    continue;
                }
                gpu::Transform h{};
                auto inverse = inverse_map(point, f.width, f.height);
                std::copy(inverse.begin(), inverse.end(), h.m);
                int w = point.at("width"), ht = point.at("height");
                size_t bytes = size_t(w) * ht * 3;
                auto& next = reserve(job, id, bytes);
                gpu::check(gpu::rectify(surface, h, w, ht, next.device.get(), analysis));
                next.read(bytes, analysis);
            }
        }
        // Specialist runners enqueue their own CUDA streams before we wait on
        // thumbnails and sparse instrument crops.
        specialists.run(items);
        analysis.sync();
        for (auto& item : pending) {
            auto& work = *item.work;
            auto& frame = work.frame;
            std::span<const uint8_t> data(slots[item.slot].host.get(), item.size);
            if (item.point.empty()) {
                if (sessions[frame.source] != frame.session) {
                    qc.erase(frame.source);
                    sessions[frame.source] = frame.session;
                    for (auto& [id, point] : work.plan->points)
                        if (point.at("source") == frame.source)
                            instruments.erase(id);
                }
                auto result =
                    qc[frame.source].measure(data, work.plan->source(frame.source).quality, frame.pts);
                frame.faults.insert(result.faults.begin(), result.faults.end());
                std::lock_guard lock(stats_lock);
                latest[frame.source] = {
                    {"quality", result.facts}, {"stamp", frame.stamp()}, {"surface", work.plan->surface}};
                continue;
            }
            auto& point = work.plan->points.at(item.point);
            if (!frame.faults.empty()) {
                frame.readings[item.point] = invalid_reading(point, "FRAME_QUALITY");
                continue;
            }
            auto it = frame.readings.find(item.point);
            std::optional<Json> ocr;
            if (it != frame.readings.end())
                ocr = it->second;
            Extension* plugin = nullptr;
            if (point.contains("implementation"))
                plugin =
                    work.plan->extensions.at(point.at("implementation").at("digest").get<std::string>())
                        .get();
            frame.readings[item.point] = instruments[item.point].measure(point, data, ocr, plugin);
        }
        auto ready = g_get_monotonic_time();
        for (auto& [job, surface] : items) {
            auto& f = job->frame;
            Report report;
            {
                std::lock_guard guard(rule_lock);
                if (job->plan != current) {
                    require(job->plan->revision > current->revision, "out of order deployment");
                    rules.update(job->plan);
                    current = job->plan;
                }
                report = rules.process(f);
            }
            if (job->plan->trace)
                report.trace = {{"predictions", job->predictions},
                                {"objects", f.objects},
                                {"evaluated", f.evaluated},
                                {"due", f.due},
                                {"readings", f.readings}};
            bool need_image = false, need_clip = false;
            for (auto& r : report.records) {
                need_image |= r.evidence;
                need_clip |= r.record;
            }
            if (need_image) {
                try {
                    if (!encoder)
                        encoder = std::make_unique<Encoder>(job->plan->gpu);
                    report.jpeg = encoder->encode(surface);
                } catch (...) {
                    std::lock_guard lock(stats_lock);
                    ++jpeg_errors;
                    for (auto& r : report.records)
                        if (r.evidence)
                            r.body["evidence_error"] = "JPEG_FAILED";
                }
            }
            // Only explicitly review-enabled sources have an evidence ring.
            // Keep compressed, low-rate previews. Never pin a decoder surface.
            auto& history = ring[f.source];
            if (history.session != f.session || history.revision != job->plan->revision) {
                history = {f.session, job->plan->revision, {}, {}};
            }
            Millis spacing = 0;
            for (const auto& b : job->plan->bindings)
                if (b.source == f.source && b.review) {
                    auto step =
                        b.review_config.is_null() ? 1000 : b.review_config.at("spacing_ms").get<int>();
                    if (!spacing || step < spacing)
                        spacing = step;
                }
            if (spacing) {
                auto& q = history.frames;
                while (!q.empty() && f.pts - q.front().pts > 5000)
                    q.pop_front();
                for (auto& request : history.pending) {
                    if (f.pts < request.next || f.pts > request.deadline || !f.faults.empty())
                        continue;
                    report.follow[request.id] = --request.remaining == 0;
                    request.next = f.pts + request.spacing;
                }
                std::erase_if(history.pending, [&](auto& x) { return !x.remaining || f.pts > x.deadline; });
                for (auto& r : report.records) {
                    if (!r.review)
                        continue;
                    if (report.context.empty())
                        report.context.assign(q.begin(), q.end());
                    if (r.body.contains("review_policy")) {
                        auto& config = r.body.at("review_policy");
                        int count = config.at("after_frames"), step = config.at("spacing_ms");
                        if (count > 0 && history.pending.size() < 128 && !report.jpeg.empty())
                            history.pending.push_back({r.id, count, f.pts + step, step, f.pts + 5000});
                    }
                }
                const bool sample = q.empty() || f.pts - q.back().pts >= spacing;
                if ((sample || !report.follow.empty()) && f.faults.empty()) {
                    try {
                        if (!encoder)
                            encoder = std::make_unique<Encoder>(job->plan->gpu);
                        auto jpeg = encoder->encode(surface, 640);
                        if (!report.follow.empty())
                            report.follow_jpeg = jpeg;
                        if (sample)
                            q.push_back({f.pts, std::move(jpeg)});
                        while (q.size() > 51)
                            q.pop_front();
                    } catch (...) {
                        std::lock_guard lock(stats_lock);
                        ++jpeg_errors;
                    }
                }
            }
            if (need_clip) {
                report.clip = clip(f);
                if (report.clip.empty()) {
                    std::lock_guard lock(stats_lock);
                    ++clip_errors;
                    for (auto& r : report.records)
                        if (r.record)
                            r.body["clip_error"] = "SMART_RECORD_UNAVAILABLE";
                }
            }
            if (!report.records.empty() || !report.trace.is_null() || !report.follow_jpeg.empty())
                store.push(std::move(report));
            auto end = g_get_monotonic_time();
            std::lock_guard lock(stats_lock);
            ++frames;
            ++counts[f.source];
            objects += f.objects.size();
            if (need_image)
                ++images;
            timings["mux_to_outbox"].observe(end - job->start_us);
            timings["decoded_to_mux"].observe(job->start_us - job->decoded_us);
            timings["decoded_to_outbox"].observe(end - job->decoded_us);
        }
        Json current_stats;
        {
            std::lock_guard guard(rule_lock);
            current_stats = rules.metrics();
        }
        std::lock_guard lock(stats_lock);
        rules_metrics = std::move(current_stats);
        model_metrics = specialists.metrics();
        timings["roi_quality_specialists"].observe(ready - begin, items.size());
        timings["rules_evidence"].observe(g_get_monotonic_time() - ready, items.size());
    }
    void health(const std::string& src, bool up, Millis utc) {
        std::lock_guard guard(rule_lock);
        if (!current->source_hashes.contains(src))
            return;
        auto result = rules.health(src, "heartbeat", utc, up);
        if (!result.records.empty())
            store.push(std::move(result));
    }
    Json metrics() {
        std::lock_guard guard(stats_lock);
        Json t = Json::object(), hist = Json::object();
        for (auto& [name, m] : timings)
            t[name] = m.json();
        for (auto& [n, c] : histogram)
            hist[std::to_string(n)] = c;
        return {{"mux_batches", batches},
                {"batch_histogram", hist},
                {"frames", frames},
                {"frames_by_source", counts},
                {"detections", objects},
                {"nvinfer_images", per_model},
                {"planned_engine_calls", full},
                {"full_frame_skips", skipped_inferences},
                {"jpeg_requests", images},
                {"jpeg_errors", jpeg_errors},
                {"clip_errors", clip_errors},
                {"latest", latest},
                {"timing", t},
                {"rules", rules_metrics},
                {"specialists", model_metrics}};
    }
};
Stages::Stages(std::shared_ptr<const Plan> p_, Store& store, Clip clip)
    : p(std::make_unique<Impl>(std::move(p_), store, std::move(clip))) {}
Stages::~Stages() = default;
void Stages::prepare(GstBuffer* b) {
    p->prepare(b);
}
void Stages::plugin(GstBuffer* b, int uid, bool output) {
    p->plugin(b, uid, output);
}
void Stages::consume(GstBuffer* b) {
    p->consume(b);
}
void Stages::health(const std::string& s, bool up, Millis utc) {
    p->health(s, up, utc);
}
uint64_t Stages::completed(const std::string& id) const {
    std::lock_guard lock(p->stats_lock);
    auto it = p->counts.find(id);
    return it == p->counts.end() ? 0 : it->second;
}
void Stages::retire(const std::string& id) {
    std::lock_guard lock(p->stats_lock);
    p->counts.erase(id);
    p->latest.erase(id);
}
void Stages::update(std::shared_ptr<const Plan> plan) {
    p->requested.store(std::move(plan));
}
Json Stages::metrics() const {
    return p->metrics();
}
} // namespace ais
