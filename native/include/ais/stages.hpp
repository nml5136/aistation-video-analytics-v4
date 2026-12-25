#pragma once
#include "ais/core.hpp"
#include "ais/gpu.hpp"
#include "ais/pipeline.hpp"
#include <functional>
#include <gst/gst.h>

namespace ais {
struct Work {
    Frame frame;
    std::set<std::string> models, points;
    std::shared_ptr<const Plan> plan;
    Millis start_us{}, decoded_us{}, plugin_start_us{};
    int plugin_uid{-1};
    std::vector<Object> predictions;
    std::set<std::string> inference_done;
};
struct BatchItem {
    Work* work;
    gpu::Surface surface;
};

class Specialists {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    explicit Specialists(const Plan&);
    ~Specialists();
    // TensorRT object crops, pose and field OCR execute independent of the
    // full-frame nvinfer instances. Batches are never mixed by model.
    void run(std::span<BatchItem> batch);
    Json metrics() const;
};
class Encoder {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    explicit Encoder(int gpu);
    ~Encoder();
    std::string encode(gpu::Surface surface, int max_width = 1280);
};

class Stages {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    using Clip = std::function<std::string(const Frame&)>;
    Stages(std::shared_ptr<const Plan> plan, Store& store, Clip clip);
    ~Stages();
    void prepare(GstBuffer* buffer);
    void plugin(GstBuffer* buffer, int uid, bool output);
    void consume(GstBuffer* buffer);
    void health(const std::string& source, bool up, Millis utc);
    uint64_t completed(const std::string& source) const;
    void retire(const std::string& source);
    void update(std::shared_ptr<const Plan> next);
    Json metrics() const;
};
} // namespace ais
