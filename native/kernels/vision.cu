#include "ais/vision.hpp"
#include <cuda_runtime.h>

// Sources are CUDA pitch-linear NV12 or RGBA NvBufSurfaces. Kernels never dereference
// a GPU pointer on the CPU and never assume pitch == width * 4.
namespace ais::gpu {
__device__ __forceinline__ float mix(float a, float b, float t) {
    return fmaf(t, b - a, a);
}
__device__ __forceinline__ uchar4 at(Surface src, int x, int y) {
    const auto* row = src.data + size_t(y) * src.pitch;
    if (!src.uv)
        return reinterpret_cast<const uchar4*>(row)[x];
    auto chroma = src.uv + size_t(y >> 1) * src.uv_pitch + (x & ~1);
    float luma = src.full ? float(row[x]) : (row[x] - 16) * 1.16438356f;
    float scale = src.full ? 1.f : 1.13839286f;
    float cb = (chroma[0] - 128) * scale, cr = (chroma[1] - 128) * scale;
    float r, g, b;
    if (src.matrix == 2) {
        r = luma + 1.5748f * cr;
        g = luma - .187324f * cb - .468124f * cr;
        b = luma + 1.8556f * cb;
    } else if (src.matrix == 3) {
        r = luma + 1.4746f * cr;
        g = luma - .164553f * cb - .571353f * cr;
        b = luma + 1.8814f * cb;
    } else {
        r = luma + 1.402f * cr;
        g = luma - .344136f * cb - .714136f * cr;
        b = luma + 1.772f * cb;
    }
    return make_uchar4(__float2uint_rn(__saturatef(r / 255.f) * 255.f),
                       __float2uint_rn(__saturatef(g / 255.f) * 255.f),
                       __float2uint_rn(__saturatef(b / 255.f) * 255.f), 255);
}
__device__ __forceinline__ float3 sample(Surface s, float fx, float fy, Region r) {
    fx = fminf(fmaxf(fx, r.x), r.x + r.w - 1);
    fy = fminf(fmaxf(fy, r.y), r.y + r.h - 1);
    int x = int(fx), y = int(fy), x1 = min(x + 1, r.x + r.w - 1), y1 = min(y + 1, r.y + r.h - 1);
    float tx = fx - x, ty = fy - y;
    auto p = at(s, x, y), q = at(s, x1, y), a = at(s, x, y1), b = at(s, x1, y1);
    return make_float3(nearbyintf(mix(mix(p.x, q.x, tx), mix(a.x, b.x, tx), ty)),
                       nearbyintf(mix(mix(p.y, q.y, tx), mix(a.y, b.y, tx), ty)),
                       nearbyintf(mix(mix(p.z, q.z, tx), mix(a.z, b.z, tx), ty)));
}
__global__ void prepare(Surface src, Input in, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in.w || y >= in.h)
        return;
    int u = x - in.left, v = y - in.top;
    float pad = in.color == Color::Pose ? 0.f : 114.f;
    float3 p = make_float3(pad, pad, pad);
    if (u >= 0 && v >= 0 && u < in.scaled_w && v < in.scaled_h) {
        float sx = (u + .5f) * in.roi.w / in.scaled_w - .5f + in.roi.x;
        float sy = (v + .5f) * in.roi.h / in.scaled_h - .5f + in.roi.y;
        p = sample(src, sx, sy, in.roi);
    }
    if (in.color == Color::Bgr255) {
        p = make_float3(p.z, p.y, p.x);
    } else if (in.color == Color::Imagenet || in.color == Color::Pose) {
        p = make_float3((p.x / 255.f - .485f) / .229f, (p.y / 255.f - .456f) / .224f,
                        (p.z / 255.f - .406f) / .225f);
    } else if (in.color == Color::Text) {
        p = make_float3(p.x / 127.5f - 1, p.y / 127.5f - 1, p.z / 127.5f - 1);
    } else {
        p = make_float3(p.x / 255.f, p.y / 255.f, p.z / 255.f);
    }
    int i = y * in.w + x, n = in.w * in.h;
    out[i] = p.x;
    out[i + n] = p.y;
    out[i + 2 * n] = p.z;
}
template <bool gray, bool project>
__global__ void scale(Surface s, Transform h, int w, int ht, uint8_t* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= ht)
        return;
    float sx, sy;
    if constexpr (project) {
        float div = h.m[6] * x + h.m[7] * y + h.m[8];
        if (fabsf(div) < 1.e-7f)
            div = 1.e-7f;
        sx = (h.m[0] * x + h.m[1] * y + h.m[2]) / div;
        sy = (h.m[3] * x + h.m[4] * y + h.m[5]) / div;
    } else {
        sx = (x + .5f) * s.width / w - .5f;
        sy = (y + .5f) * s.height / ht - .5f;
    }
    auto p = sample(s, sx, sy, {0, 0, s.width, s.height});
    int i = y * w + x;
    if constexpr (gray)
        out[i] = uint8_t((77 * int(p.x) + 150 * int(p.y) + 29 * int(p.z) + 128) >> 8);
    else {
        out[i * 3] = uint8_t(p.x);
        out[i * 3 + 1] = uint8_t(p.y);
        out[i * 3 + 2] = uint8_t(p.z);
    }
}
static dim3 grid(int w, int h) {
    return dim3((w + 31) / 32, (h + 7) / 8);
}
cudaError_t normalize(Surface s, Input p, float* out, cudaStream_t stream) {
    prepare<<<grid(p.w, p.h), dim3(32, 8), 0, stream>>>(s, p, out);
    return cudaPeekAtLastError();
}
__global__ void text_project(Surface s, Transform h, int w, int ht, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= ht)
        return;
    float inv = 1.f / (h.m[6] * x + h.m[7] * y + h.m[8]);
    auto p = sample(s, (h.m[0] * x + h.m[1] * y + h.m[2]) * inv, (h.m[3] * x + h.m[4] * y + h.m[5]) * inv,
                    {0, 0, s.width, s.height});
    int i = y * w + x, n = w * ht;
    out[i] = p.x / 127.5f - 1;
    out[i + n] = p.y / 127.5f - 1;
    out[i + 2 * n] = p.z / 127.5f - 1;
}
cudaError_t text_input(Surface s, Transform h, int w, int ht, float* out, cudaStream_t stream) {
    text_project<<<grid(w, ht), dim3(32, 8), 0, stream>>>(s, h, w, ht, out);
    return cudaPeekAtLastError();
}
cudaError_t rectify(Surface s, Transform h, int w, int ht, uint8_t* out, cudaStream_t stream) {
    scale<false, true><<<grid(w, ht), dim3(32, 8), 0, stream>>>(s, h, w, ht, out);
    return cudaPeekAtLastError();
}
cudaError_t thumbnail(Surface s, int w, int ht, uint8_t* out, cudaStream_t stream) {
    scale<true, false><<<grid(w, ht), dim3(32, 8), 0, stream>>>(s, {}, w, ht, out);
    return cudaPeekAtLastError();
}
cudaError_t preview(Surface s, int w, int ht, uint8_t* out, cudaStream_t stream) {
    scale<false, false><<<grid(w, ht), dim3(32, 8), 0, stream>>>(s, {}, w, ht, out);
    return cudaPeekAtLastError();
}
} // namespace ais::gpu
