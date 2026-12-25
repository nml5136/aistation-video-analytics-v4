#pragma once
#include "ais/core.hpp"
#include <gst/gst.h>
#include <gstnvdsmeta.h>

namespace ais {
// nvstreammux2 carries custom upstream GstMeta on the corresponding NvDsFrameMeta.
// A source/PTS lookup table cannot distinguish repeated timestamps across reconnects.
struct Ingress {
    static constexpr auto name = "AisDecodedFrameV4";
    guint64 epoch{}, ordinal{}, pts_ns{};
    gint64 decoded_us{}, wall_ms{};
    static void stamp(GstPadProbeInfo* info, const std::string& id, guint64 epoch, guint64 ordinal,
                      gint64 time) {
        static const auto* definition = [] {
            const char* tags[] = {nullptr};
            return gst_meta_register_custom(name, tags, nullptr, nullptr, nullptr);
        }();
        require(definition, "cannot register ingress metadata");
        auto* buf = GST_PAD_PROBE_INFO_BUFFER(info);
        if (!gst_buffer_is_writable(buf)) {
            // Rewrap the existing NVMM memory, never map or duplicate the pixel plane.
            auto* header = gst_buffer_new();
            require(header, "cannot allocate buffer header");
            auto* first = gst_buffer_peek_memory(buf, 0);
            if (!gst_buffer_copy_into(header, buf, GST_BUFFER_COPY_ALL, 0, gsize(-1)) ||
                gst_buffer_peek_memory(header, 0) != first) {
                gst_buffer_unref(header);
                throw std::runtime_error("cannot share NVMM memory");
            }
            // Keep the decoder pool lease until the new buffer header is released.
            if (!gst_buffer_add_parent_buffer_meta(header, buf)) {
                gst_buffer_unref(header);
                throw std::runtime_error("cannot retain NVMM lease");
            }
            GST_PAD_PROBE_INFO_DATA(info) = header;
            gst_buffer_unref(buf);
            buf = header;
        }
        auto* meta = gst_buffer_add_custom_meta(buf, name);
        require(meta, "cannot tag decoded frame");
        gst_structure_set(gst_custom_meta_get_structure(meta), "source", G_TYPE_STRING, id.c_str(), "epoch",
                          G_TYPE_UINT64, epoch, "ordinal", G_TYPE_UINT64, ordinal, "pts", G_TYPE_UINT64,
                          GST_BUFFER_PTS(buf), "decoded", G_TYPE_INT64, time, "wall", G_TYPE_INT64,
                          gint64(now_ms()), nullptr);
    }
    static Ingress read(NvDsFrameMeta* fm, const std::string& source) {
        for (auto* l = fm->frame_user_meta_list; l; l = l->next) {
            const auto* u = static_cast<const NvDsUserMeta*>(l->data);
            if (int(u->base_meta.meta_type) != int(NVDS_BUFFER_GST_AS_FRAME_USER_META))
                continue;
            auto* buf = static_cast<GstBuffer*>(u->user_meta_data);
            auto* meta = gst_buffer_get_custom_meta(buf, name);
            if (!meta)
                continue;
            auto* row = gst_custom_meta_get_structure(meta);
            auto* id = gst_structure_get_string(row, "source");
            Ingress in;
            require(id && source == id && gst_structure_get_uint64(row, "pts", &in.pts_ns) &&
                        in.pts_ns == fm->buf_pts && gst_structure_get_uint64(row, "epoch", &in.epoch) &&
                        gst_structure_get_uint64(row, "ordinal", &in.ordinal) &&
                        gst_structure_get_int64(row, "decoded", &in.decoded_us) &&
                        gst_structure_get_int64(row, "wall", &in.wall_ms),
                    "invalid ingress metadata");
            return in;
        }
        throw std::runtime_error("mux lost ingress metadata");
    }
};
} // namespace ais
