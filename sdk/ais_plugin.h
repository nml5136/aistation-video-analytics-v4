#ifndef AIS_PLUGIN_H
#define AIS_PLUGIN_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Stable Linux C ABI. No C++ objects, SDK handles or memory ownership cross
 * this boundary. Return 0 for success. Neither function may retain pointers.
 * JSON buffers are UTF-8. Write exactly *used bytes into out, without a NUL.
 * The host owns per-subject state; plugins must not use mutable static state. */
#define AIS_EXTENSION_ABI "ais-extension/1"
typedef struct {
    const char* json;
    size_t length;
    const uint8_t* rgb; /* null or packed, rectified RGB8 at declared dimensions */
    size_t rgb_bytes;
} ais_input_v1;

/* Static JSON with exactly abi, id, version, input and output. */
const char* ais_describe_v1(void);
int ais_process_v1(const ais_input_v1* input, char* out, size_t capacity, size_t* used);
#ifdef __cplusplus
}
#endif
#endif
