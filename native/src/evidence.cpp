#include "ais/stages.hpp"
#include <algorithm>
#include <nvjpeg.h>

namespace ais {
namespace {
void jpeg_ok(nvjpegStatus_t result) {
    if (result != NVJPEG_STATUS_SUCCESS)
        throw std::runtime_error("nvJPEG error " + std::to_string(int(result)));
}
} // namespace
struct Encoder::Impl {
    gpu::Stream stream;
    gpu::Device pixels;
    nvjpegHandle_t handle{};
    nvjpegEncoderState_t state{};
    nvjpegEncoderParams_t params{};
    explicit Impl(int id) : stream(id) {}
    void init() {
        jpeg_ok(nvjpegCreateSimple(&handle));
        jpeg_ok(nvjpegEncoderStateCreate(handle, &state, stream));
        jpeg_ok(nvjpegEncoderParamsCreate(handle, &params, stream));
        jpeg_ok(nvjpegEncoderParamsSetQuality(params, 86, stream));
        jpeg_ok(nvjpegEncoderParamsSetSamplingFactors(params, NVJPEG_CSS_420, stream));
    }
    ~Impl() {
        if (params)
            nvjpegEncoderParamsDestroy(params);
        if (state)
            nvjpegEncoderStateDestroy(state);
        if (handle)
            nvjpegDestroy(handle);
    }
};
Encoder::Encoder(int id) : p(std::make_unique<Impl>(id)) {
    p->init();
}
Encoder::~Encoder() = default;
std::string Encoder::encode(gpu::Surface s, int maximum) {
    p->stream.use();
    int w = std::min(s.width, maximum),
        h = std::max(1, int(std::nearbyint(double(s.height) * w / s.width)));
    p->pixels.reserve(size_t(w) * h * 3);
    gpu::check(gpu::preview(s, w, h, p->pixels.get(), p->stream));
    nvjpegImage_t input{};
    input.channel[0] = p->pixels.get();
    input.pitch[0] = w * 3;
    jpeg_ok(nvjpegEncodeImage(p->handle, p->state, p->params, &input, NVJPEG_INPUT_RGBI, w, h, p->stream));
    size_t size = 0;
    jpeg_ok(nvjpegEncodeRetrieveBitstream(p->handle, p->state, nullptr, &size, p->stream));
    p->stream.sync();
    require(size > 0 && size < 64 * 1024 * 1024, "invalid JPEG size");
    std::string jpg(size, '\0');
    jpeg_ok(nvjpegEncodeRetrieveBitstream(p->handle, p->state, reinterpret_cast<unsigned char*>(jpg.data()),
                                          &size, p->stream));
    p->stream.sync();
    jpg.resize(size);
    return jpg;
}
} // namespace ais
