#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace ais::gpu {
struct Surface {
    const uint8_t* data;
    int width, height, pitch;
    const uint8_t* uv{};
    int uv_pitch{};
    int matrix{}; // 0 RGBA; 1 BT.601; 2 BT.709; 3 BT.2020
    bool full{};
};
struct Region {
    int x, y, w, h;
};
struct Transform {
    float m[9];
};
enum class Color { Bgr255, Rgb01, Imagenet, Pose, Text };
struct Input {
    Region roi;
    int w, h, scaled_w, scaled_h, left, top;
    Color color;
};
cudaError_t normalize(Surface src, Input params, float* nchw, cudaStream_t stream);
cudaError_t text_input(Surface src, Transform inverse, int w, int h, float* out, cudaStream_t stream);
cudaError_t rectify(Surface src, Transform inverse, int w, int h, uint8_t* rgb, cudaStream_t stream);
cudaError_t thumbnail(Surface src, int w, int h, uint8_t* gray, cudaStream_t stream);
cudaError_t preview(Surface src, int w, int h, uint8_t* rgb, cudaStream_t stream);
} // namespace ais::gpu
