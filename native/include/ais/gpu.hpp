#pragma once
#include "ais/core.hpp"
#include "ais/vision.hpp"
#include <stdexcept>
#include <utility>
namespace ais::gpu {
inline void check(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(rc));
}
class Stream {
    int id_;
    cudaStream_t s{};

  public:
    explicit Stream(int gpu) : id_(gpu) {
        check(cudaSetDevice(id_));
        check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() {
        cudaSetDevice(id_);
        cudaStreamDestroy(s);
    }
    void use() const { check(cudaSetDevice(id_)); }
    void sync() const { check(cudaStreamSynchronize(s)); }
    operator cudaStream_t() const { return s; }
};

template <bool pinned = false> class Memory {
    void* data_{};
    size_t reserved_{};
    int gpu_{};

  public:
    Memory() = default;
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    Memory(Memory&& o) noexcept
        : data_(std::exchange(o.data_, nullptr)), reserved_(std::exchange(o.reserved_, 0)), gpu_(o.gpu_) {}
    void reset() noexcept {
        if (data_) {
            if constexpr (pinned)
                cudaFreeHost(data_);
            else {
                cudaSetDevice(gpu_);
                cudaFree(data_);
            }
            data_ = nullptr;
            reserved_ = 0;
        }
    }
    ~Memory() { reset(); }
    void reserve(size_t bytes) {
        if (bytes <= reserved_)
            return;
        reset();
        check(cudaGetDevice(&gpu_));
        if constexpr (pinned)
            check(cudaMallocHost(&data_, bytes));
        else
            check(cudaMalloc(&data_, bytes));
        reserved_ = bytes;
    }
    size_t capacity() const { return reserved_; }
    template <class T = uint8_t> T* get() const { return static_cast<T*>(data_); }
};
using Device = Memory<false>;
using Host = Memory<true>;
inline Color color(const Model& m) {
    if (m.preprocess == "bgr114-origin")
        return Color::Bgr255;
    if (m.preprocess == "rgb-pose")
        return Color::Pose;
    if (m.preprocess == "rgb-imagenet")
        return Color::Imagenet;
    if (m.preprocess == "rgb-text")
        return Color::Text;
    return Color::Rgb01;
}
inline Input params(const Model& m, Region roi) {
    auto map = resize_mapping(roi.w, roi.h, m.width, m.height, m.preprocess);
    return {roi, m.width, m.height, map.width, map.height, map.left, map.top, color(m)};
}
} // namespace ais::gpu
