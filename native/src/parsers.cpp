// NvDsInfer custom parser ABI. Grid math is confined to YOLOX. DeepStream
// performs class-specific NMS and restores source coordinates from ROI meta.
#include "ais/core.hpp"
#include <cstdio>
#include <nvdsinfer_custom_impl.h>

namespace {
bool parse(const std::vector<NvDsInferLayerInfo>& outputs, const NvDsInferNetworkInfo& net,
           const NvDsInferParseDetectionParams& params, std::vector<NvDsInferObjectDetectionInfo>& boxes,
           const char* mode) noexcept {
    try {
        ais::require(outputs.size() == 1 && outputs[0].buffer && outputs[0].dataType == FLOAT,
                     "bad tensor type/count");
        const auto& x = outputs.front();
        ais::require(x.layerName && std::string_view(x.layerName) == "ais_detections" &&
                         x.inferDims.numDims >= 2 && x.inferDims.d[x.inferDims.numDims - 1] == 6,
                     "expected [N,6] detections");
        ais::require(params.perClassPreclusterThreshold.size() == params.numClassesConfigured,
                     "class table mismatch");
        auto rows =
            ais::decode({static_cast<const float*>(x.buffer), x.inferDims.numElements}, int(net.width),
                        int(net.height), mode, params.perClassPreclusterThreshold, 1.0, 0);
        boxes.reserve(rows.size());
        for (const auto& r : rows) {
            NvDsInferObjectDetectionInfo d{};
            d.classId = r.label;
            d.left = r.box.x;
            d.top = r.box.y;
            d.width = r.box.w;
            d.height = r.box.h;
            d.detectionConfidence = r.score;
            boxes.push_back(d);
        }
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "AIStation invalid %s output: %s\n", mode, e.what());
        return false;
    }
}
} // namespace
#define AIS_PARSER(NAME, TYPE)                                                                             \
    extern "C" bool NAME(const std::vector<NvDsInferLayerInfo>& o, const NvDsInferNetworkInfo& n,          \
                         const NvDsInferParseDetectionParams& p,                                           \
                         std::vector<NvDsInferObjectDetectionInfo>& b) {                                   \
        return parse(o, n, p, b, TYPE);                                                                    \
    }                                                                                                      \
    CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NAME);
AIS_PARSER(AisGrid6, "grid6")
AIS_PARSER(AisXywh6, "xywh6")
AIS_PARSER(AisXyxy6, "xyxy6")
