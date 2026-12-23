/* Drives vp9e.dll as an application does, linked through its import library.
 *
 *   run checks        the checks calls make of their arguments, which need no GPU
 *   run encode DIR    those, then on every device of each runtime the checks that need a
 *                     session, and a sequence of each kind encoded into
 *                     DIR/RUNTIME-DEVICE-KIND.bin: each frame's length as a little-endian 32-bit
 *                     integer, then its bytes
 *   run d3d11         those of `checks`, then Direct3D 11 input on the default adapter
 *
 * The first check that fails is printed with the library's message, and the program exits 1.
 */

#define _CRT_SECURE_NO_WARNINGS
#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#include "vp9e.h"

#include <windows.h>
#include <d3d11_4.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The sequences, which tests/abi.rs encodes again through the Rust API: odd sizes, rows longer
 * than the picture's, the formats of a kind in turn, and a key frame asked for. */
#define WIDTH 331
#define HEIGHT 193
#define FRAMES 10
#define IN_FLIGHT 3
#define FORCED_KEY 6
#define Q 60
#define LUMA_PITCH (WIDTH + 13)
#define UV_PITCH (2 * ((WIDTH + 1) / 2) + 6)
#define BGRA_PITCH (4 * WIDTH + 12)
/* In samples of 16 bits, and of 32. */
#define LUMA_16_PITCH (WIDTH + 13)
#define UV_16_PITCH (2 * ((WIDTH + 1) / 2) + 6)
#define HALF_PITCH (4 * WIDTH + 8)
#define RGB_10_PITCH (WIDTH + 5)

static uint8_t luma[LUMA_PITCH * HEIGHT];
static uint8_t uv[UV_PITCH * ((HEIGHT + 1) / 2)];
static uint8_t bgra[BGRA_PITCH * HEIGHT];
static uint16_t luma_16[LUMA_16_PITCH * HEIGHT];
static uint16_t uv_16[UV_16_PITCH * ((HEIGHT + 1) / 2)];
static uint16_t half[HALF_PITCH * HEIGHT];
static uint32_t rgb_10[RGB_10_PITCH * HEIGHT];

/* What a session codes: 8 bits, 10 bits in SDR, or HDR. */
enum { SDR_8, SDR_10, HDR, KINDS };

static void check(int line, const char *call, vp9e_status status, vp9e_status expected) {
    if (status != expected) {
        fprintf(stderr, "run.c:%d: %s gave %d, not %d: %s\n", line, call, (int)status,
                (int)expected, vp9e_get_last_error_message());
        exit(1);
    }
}

static void expect(int line, const char *condition, int holds) {
    if (!holds) {
        fprintf(stderr, "run.c:%d: %s does not hold\n", line, condition);
        exit(1);
    }
}

/* The calling thread's last message is the failure of `function`. */
static void message(int line, const char *function) {
    const char *text = vp9e_get_last_error_message();
    size_t n = strlen(function);
    if (strncmp(text, function, n) != 0 || text[n] != ':') {
        fprintf(stderr, "run.c:%d: the last error is \"%s\", not %s's\n", line, text, function);
        exit(1);
    }
}

#define CHECK(call, expected) check(__LINE__, #call, (call), (expected))
#define EXPECT(condition) expect(__LINE__, #condition, (condition) != 0)
#define MESSAGE(function) message(__LINE__, function)

/* Frame `n` of the sequences, in every format. */
static void make(unsigned n) {
    unsigned x, y;
    for (y = 0; y < HEIGHT; y++) {
        for (x = 0; x < WIDTH; x++) {
            uint8_t *pixel = &bgra[y * BGRA_PITCH + 4 * x];
            luma[y * LUMA_PITCH + x] = (uint8_t)(((x + 2 * n) * 3) ^ (y * 5));
            pixel[0] = (uint8_t)(((x + 2 * n) * 3) ^ (y * 5));
            pixel[1] = (uint8_t)(x + y);
            pixel[2] = (uint8_t)(y * 2 + n);
            pixel[3] = 255;
            /* P010's low six bits count for nothing. */
            luma_16[y * LUMA_16_PITCH + x] =
                (uint16_t)(luma[y * LUMA_PITCH + x] << 8 | ((x * 7 + y) & 255));
            /* Half floats from 0.25 to 4, 20 to 320 nits. */
            half[y * HALF_PITCH + 4 * x] = (uint16_t)(0x3400 + (pixel[2] << 4));
            half[y * HALF_PITCH + 4 * x + 1] = (uint16_t)(0x3400 + (pixel[1] << 4));
            half[y * HALF_PITCH + 4 * x + 2] = (uint16_t)(0x3400 + (pixel[0] << 4));
            half[y * HALF_PITCH + 4 * x + 3] = 0x3c00;
            rgb_10[y * RGB_10_PITCH + x] = (uint32_t)pixel[2] << 2 | (uint32_t)pixel[1] << 12 |
                                           (uint32_t)pixel[0] << 22 | 3u << 30;
        }
    }
    for (y = 0; y < (HEIGHT + 1) / 2; y++) {
        for (x = 0; x < (WIDTH + 1) / 2; x++) {
            uv[y * UV_PITCH + 2 * x] = (uint8_t)(128 + ((x + n) & 31));
            uv[y * UV_PITCH + 2 * x + 1] = (uint8_t)(96 + ((y * 3) & 63));
            uv_16[y * UV_16_PITCH + 2 * x] = (uint16_t)(uv[y * UV_PITCH + 2 * x] << 8 | 64);
            uv_16[y * UV_16_PITCH + 2 * x + 1] =
                (uint16_t)(uv[y * UV_PITCH + 2 * x + 1] << 8 | 255);
        }
    }
}

/* Frame `n` to encode, in `format`. */
static vp9e_encode_params picture(vp9e_format format, unsigned n) {
    vp9e_encode_params params;
    memset(&params, 0, sizeof params);
    params.size = (uint32_t)sizeof params;
    params.flags = n == FORCED_KEY ? VP9E_ENCODE_FORCE_KEY : 0;
    params.timestamp = n * 1000ull + 1;
    params.format = format;
    make(n);
    switch (format) {
    case VP9E_FORMAT_NV12:
        params.planes[0] = luma;
        params.pitches[0] = LUMA_PITCH;
        params.planes[1] = uv;
        params.pitches[1] = UV_PITCH;
        break;
    case VP9E_FORMAT_BGRA:
        params.planes[0] = bgra;
        params.pitches[0] = BGRA_PITCH;
        break;
    case VP9E_FORMAT_P010:
        params.planes[0] = (const uint8_t *)luma_16;
        params.pitches[0] = 2 * LUMA_16_PITCH;
        params.planes[1] = (const uint8_t *)uv_16;
        params.pitches[1] = 2 * UV_16_PITCH;
        break;
    case VP9E_FORMAT_RGBA16F:
        params.planes[0] = (const uint8_t *)half;
        params.pitches[0] = 2 * HALF_PITCH;
        break;
    case VP9E_FORMAT_RGB10A2:
        params.planes[0] = (const uint8_t *)rgb_10;
        params.pitches[0] = 4 * RGB_10_PITCH;
        break;
    }
    return params;
}

/* Frame `n` to encode in 8 bits: NV12 when even, BGRA when odd. */
static vp9e_encode_params frame(unsigned n) {
    return picture(n % 2 == 0 ? VP9E_FORMAT_NV12 : VP9E_FORMAT_BGRA, n);
}

/* Frame `n` of a kind's sequence, its formats in turn. */
static vp9e_encode_params frame_of(unsigned kind, unsigned n) {
    static const vp9e_format hdr[3] = {VP9E_FORMAT_P010, VP9E_FORMAT_RGBA16F,
                                       VP9E_FORMAT_RGB10A2};
    switch (kind) {
    case SDR_10:
        return picture(VP9E_FORMAT_P010, n);
    case HDR:
        return picture(hdr[n % 3], n);
    default:
        return frame(n);
    }
}

static vp9e_session_params session_params(vp9e_runtime runtime, uint32_t device) {
    vp9e_session_params params;
    memset(&params, 0, sizeof params);
    params.size = (uint32_t)sizeof params;
    params.runtime = runtime;
    params.device = device;
    params.width = WIDTH;
    params.height = HEIGHT;
    params.rate_mode = VP9E_RATE_CONSTANT_Q;
    params.base_q_idx = Q;
    params.frames_in_flight = IN_FLIGHT;
    return params;
}

/* The same for a kind: HDR's bit depth is its own without being named. */
static vp9e_session_params params_of(unsigned kind, vp9e_runtime runtime, uint32_t device) {
    vp9e_session_params params = session_params(runtime, device);
    params.bit_depth = kind == SDR_10 ? 10 : 0;
    params.color = kind == HDR ? VP9E_COLOR_BT2020_PQ : VP9E_COLOR_BT709;
    return params;
}

/* A change of nothing. */
static vp9e_rate_change rate_change(void) {
    vp9e_rate_change change;
    memset(&change, 0, sizeof change);
    change.size = (uint32_t)sizeof change;
    return change;
}

static vp9e_output empty_output(void) {
    vp9e_output output;
    memset(&output, 0, sizeof output);
    output.size = (uint32_t)sizeof output;
    return output;
}

/* The checks that need no device. */
static void checks(void) {
    vp9e_caps caps;
    vp9e_session_params params = session_params(VP9E_RUNTIME_VULKAN, 1000);
    vp9e_encode_params encode = frame(0);
    vp9e_rate_change change = rate_change();
    vp9e_output output = empty_output();
    vp9e_session *session = NULL;
    uint64_t ticket = 0;
    vp9e_gpu_priority priority = VP9E_GPU_PRIORITY_DEFAULT;
    char codec[VP9E_CODEC_STRING_SIZE];

    /* The process's GPU class: refused arguments, then NORMAL, every process's, which no kernel
     * refuses. */
    CHECK(vp9e_set_process_gpu_priority(VP9E_GPU_PRIORITY_NORMAL, NULL),
          VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_set_process_gpu_priority");
    CHECK(vp9e_set_process_gpu_priority(VP9E_GPU_PRIORITY_REALTIME + 1, &priority),
          VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_set_process_gpu_priority");
    CHECK(vp9e_set_process_gpu_priority(VP9E_GPU_PRIORITY_NORMAL, &priority), VP9E_OK);
    EXPECT(priority == VP9E_GPU_PRIORITY_NORMAL);

    memset(&caps, 0, sizeof caps);
    CHECK(vp9e_query_caps(VP9E_RUNTIME_VULKAN, 0, NULL), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_query_caps");
    caps.size = (uint32_t)sizeof caps - 4;
    CHECK(vp9e_query_caps(VP9E_RUNTIME_VULKAN, 0, &caps), VP9E_ERROR_INVALID_ARGUMENT);
    caps.size = (uint32_t)sizeof caps;
    CHECK(vp9e_query_caps(0, 0, &caps), VP9E_ERROR_INVALID_ARGUMENT);
    CHECK(vp9e_query_caps(VP9E_RUNTIME_CUDA, 1000, &caps), VP9E_ERROR_NO_DEVICE);
    CHECK(vp9e_query_caps(VP9E_RUNTIME_VULKAN, 1000, &caps), VP9E_ERROR_NO_DEVICE);
    MESSAGE("vp9e_query_caps");

    /* A failed create leaves a null handle. */
    session = (vp9e_session *)&caps;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_NO_DEVICE);
    EXPECT(session == NULL);
    MESSAGE("vp9e_session_create");
    CHECK(vp9e_session_create(NULL, &session), VP9E_ERROR_INVALID_ARGUMENT);
    CHECK(vp9e_session_create(&params, NULL), VP9E_ERROR_INVALID_ARGUMENT);
    params.runtime = 3;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params = session_params(VP9E_RUNTIME_CUDA, 1000);
    params.size = 0;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);

    /* Calls without a session. */
    CHECK(vp9e_reconfigure(NULL, &change), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_reconfigure");
    CHECK(vp9e_get_codec_string(NULL, codec, sizeof codec), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_get_codec_string");
    CHECK(vp9e_invalidate_frames(NULL, 0, 0), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_invalidate_frames");
    CHECK(vp9e_encode(NULL, &encode, &ticket), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_encode");
    CHECK(vp9e_lock_output(NULL, 0, 0, &output), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_lock_output");
    CHECK(vp9e_unlock_output(NULL, 0), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_unlock_output");
    vp9e_session_destroy(NULL);
}

/* The checks that need a session: parameters, pictures and tickets a session refuses, and a
 * session destroyed with a frame locked and another pending. */
static void misuse(vp9e_runtime runtime, uint32_t device) {
    vp9e_session_params params = session_params(runtime, device);
    vp9e_encode_params bad;
    vp9e_rate_change change = rate_change();
    vp9e_output output = empty_output();
    vp9e_session *session = NULL;
    uint64_t ticket = 0;
    char codec[VP9E_CODEC_STRING_SIZE];

    params.width = 0;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    EXPECT(session == NULL);
    params = session_params(runtime, device);
    params.frames_in_flight = 1;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params = session_params(runtime, device);
    params.base_q_idx = 256;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params = session_params(runtime, device);
    params.rate_mode = 0;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params = session_params(runtime, device);
    params.rate_mode = VP9E_RATE_CBR;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.bitrate = 1000000;
    params.vbv_unit = 2;
    params.vbv_size = 5;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.vbv_unit = VP9E_VBV_MILLISECONDS;
    params.vbv_initial = 6;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.vbv_initial = 0;
    params.min_q = 200;
    params.max_q = 100;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.min_q = 0;
    params.max_q = 256;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.max_q = 0;
    params.preset = VP9E_PRESET_P7 + 1;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.preset = VP9E_PRESET_P7;
    params.tuning = VP9E_TUNING_LOW_LATENCY + 1;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.tuning = VP9E_TUNING_LOW_LATENCY;
    params.content = VP9E_CONTENT_SCREEN + 1;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params = session_params(runtime, device);
    params.color = VP9E_COLOR_BT2020_PQ + 1;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.color = VP9E_COLOR_BT2020_PQ;
    params.bit_depth = 8;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    params.color = VP9E_COLOR_BT709;
    params.bit_depth = 12;
    CHECK(vp9e_session_create(&params, &session), VP9E_ERROR_INVALID_ARGUMENT);
    EXPECT(session == NULL);
    /* A bitrate session, with every other field set; a worst quantizer finer than the default
       best takes the best along. */
    params = session_params(runtime, device);
    params.rate_mode = VP9E_RATE_CBR;
    params.bitrate = 1000000;
    params.vbv_unit = VP9E_VBV_MILLISECONDS;
    params.vbv_size = 5;
    params.preset = VP9E_PRESET_P7;
    params.tuning = VP9E_TUNING_LOW_LATENCY;
    params.bit_depth = 8;
    params.content = VP9E_CONTENT_SCREEN;
    params.frame_rate_num = 30000;
    params.frame_rate_den = 1001;
    params.timestamp_frequency = 1000;
    params.max_frame_percent = 50;
    params.max_q = 30;
    CHECK(vp9e_session_create(&params, &session), VP9E_OK);
    /* Its bitrate, frame rate and VBV change together or one at a time, between frames or before
       the first; a unit counts only with a size. */
    CHECK(vp9e_reconfigure(session, &change), VP9E_OK);
    change.bitrate = 2000000;
    change.frame_rate_num = 60;
    change.frame_rate_den = 1;
    change.vbv_unit = VP9E_VBV_FRAMES;
    change.vbv_size = 2;
    /* The codec string's level is that of the rates the session has. */
    CHECK(vp9e_get_codec_string(session, codec, sizeof codec), VP9E_OK);
    EXPECT(strcmp(codec, "vp09.00.20.08.00.01.01.01.00") == 0);
    CHECK(vp9e_reconfigure(session, &change), VP9E_OK);
    CHECK(vp9e_get_codec_string(session, codec, sizeof codec), VP9E_OK);
    EXPECT(strcmp(codec, "vp09.00.21.08.00.01.01.01.00") == 0);
    CHECK(vp9e_get_codec_string(session, NULL, sizeof codec), VP9E_ERROR_INVALID_ARGUMENT);
    CHECK(vp9e_get_codec_string(session, codec, sizeof codec - 1), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_get_codec_string");
    bad = frame(0);
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_OK);
    change = rate_change();
    change.bitrate = 500000;
    change.vbv_unit = 2;
    CHECK(vp9e_reconfigure(session, &change), VP9E_OK);
    change.vbv_size = 1;
    CHECK(vp9e_reconfigure(session, &change), VP9E_ERROR_INVALID_ARGUMENT);
    change = rate_change();
    change.frame_rate_num = 60;
    CHECK(vp9e_reconfigure(session, &change), VP9E_ERROR_INVALID_ARGUMENT);
    change = rate_change();
    change.size = 8;
    CHECK(vp9e_reconfigure(session, &change), VP9E_ERROR_INVALID_ARGUMENT);
    CHECK(vp9e_reconfigure(session, NULL), VP9E_ERROR_INVALID_ARGUMENT);
    vp9e_session_destroy(session);
    session = NULL;

    params = session_params(runtime, device);
    CHECK(vp9e_session_create(&params, &session), VP9E_OK);
    /* A constant quantizer has no rate to change. */
    change = rate_change();
    change.bitrate = 500000;
    CHECK(vp9e_reconfigure(session, &change), VP9E_ERROR_INVALID_ARGUMENT);
    MESSAGE("vp9e_reconfigure");
    bad = frame(1);
    bad.format = 99;
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_ERROR_INVALID_ARGUMENT);
    /* A session not made on a Direct3D 11 device takes no texture. */
    bad.format = VP9E_FORMAT_D3D11_TEXTURE;
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_ERROR_UNSUPPORTED);
    bad = frame(1);
    bad.flags = 2;
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_ERROR_INVALID_ARGUMENT);
    bad = frame(1);
    bad.pitches[0] = 4 * WIDTH - 1;
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_ERROR_INVALID_ARGUMENT);
    bad = frame(0);
    bad.planes[1] = NULL;
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_ERROR_INVALID_ARGUMENT);
    bad = frame(0);
    bad.size = 8;
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_ERROR_INVALID_ARGUMENT);
    bad = frame(0);
    CHECK(vp9e_encode(session, &bad, NULL), VP9E_ERROR_INVALID_ARGUMENT);
    /* Nothing is encoded yet. */
    CHECK(vp9e_lock_output(session, 0, 0, &output), VP9E_ERROR_UNKNOWN_TICKET);
    MESSAGE("vp9e_lock_output");

    /* The refused calls took no ticket. */
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_OK);
    EXPECT(ticket == 0);
    /* A frame pending is not unlocked, and an output of another size is refused. */
    CHECK(vp9e_unlock_output(session, 0), VP9E_ERROR_UNKNOWN_TICKET);
    output.size = 8;
    CHECK(vp9e_lock_output(session, 0, VP9E_INFINITE, &output), VP9E_ERROR_INVALID_ARGUMENT);
    output = empty_output();
    CHECK(vp9e_lock_output(session, 0, VP9E_INFINITE, &output), VP9E_OK);
    EXPECT((output.flags & VP9E_FRAME_KEY) != 0);
    bad = frame(1);
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_OK);
    EXPECT(ticket == 1);
    /* The viewer lost frame 1: frame 2 predicts from frame 0. Frames to come are not lost. */
    CHECK(vp9e_invalidate_frames(session, 1, 2), VP9E_ERROR_UNKNOWN_TICKET);
    MESSAGE("vp9e_invalidate_frames");
    CHECK(vp9e_invalidate_frames(session, 1, 0), VP9E_ERROR_UNKNOWN_TICKET);
    CHECK(vp9e_invalidate_frames(session, 1, 1), VP9E_OK);
    bad = frame(2);
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_OK);
    output = empty_output();
    CHECK(vp9e_lock_output(session, 2, VP9E_INFINITE, &output), VP9E_OK);
    EXPECT(output.reference == 0 && (output.flags & VP9E_FRAME_KEY) == 0);
    vp9e_session_destroy(session);
}

/* Locks the frame of `ticket`, checks what the output says of it, writes it to `out` and
 * unlocks it. */
static void take(vp9e_session *session, uint64_t ticket, FILE *out) {
    vp9e_output output = empty_output();
    vp9e_output again = empty_output();
    unsigned n = (unsigned)ticket;
    unsigned char length[4];

    CHECK(vp9e_lock_output(session, ticket, VP9E_INFINITE, &output), VP9E_OK);
    EXPECT(output.ticket == ticket);
    EXPECT(output.timestamp == ticket * 1000 + 1);
    EXPECT(((output.flags & VP9E_FRAME_KEY) != 0) == (n == 0 || n == FORCED_KEY));
    EXPECT(output.reference == ((output.flags & VP9E_FRAME_KEY) != 0 ? ticket : ticket - 1));
    /* Every key frame leaves refinement pending, and no flag is unknown or a bitrate's. */
    EXPECT((output.flags & VP9E_FRAME_KEY) == 0 ||
           (output.flags & VP9E_FRAME_REFINEMENT_PENDING) != 0);
    EXPECT((output.flags &
            ~(uint32_t)(VP9E_FRAME_KEY | VP9E_FRAME_REPLACED | VP9E_FRAME_REFINEMENT_PENDING)) == 0);
    EXPECT(output.base_q_idx == Q);
    EXPECT(output.data != NULL && output.length > 0 && output.length < 0xffffffffu);
    /* A locked frame is not locked again. */
    CHECK(vp9e_lock_output(session, ticket, 0, &again), VP9E_ERROR_UNKNOWN_TICKET);
    length[0] = (unsigned char)output.length;
    length[1] = (unsigned char)(output.length >> 8);
    length[2] = (unsigned char)(output.length >> 16);
    length[3] = (unsigned char)(output.length >> 24);
    EXPECT(fwrite(length, 1, 4, out) == 4);
    EXPECT(fwrite(output.data, 1, output.length, out) == output.length);
    CHECK(vp9e_unlock_output(session, ticket), VP9E_OK);
    /* Nor unlocked again. */
    CHECK(vp9e_unlock_output(session, ticket), VP9E_ERROR_UNKNOWN_TICKET);
}

/* Encodes the sequence of `kind` into `out`, a frame in flight in every slot, after checking the
 * session's codec string and that it refuses the pictures of other kinds. */
static void sequence(unsigned kind, vp9e_runtime runtime, uint32_t device, FILE *out) {
    static const char *const strings[KINDS] = {
        "vp09.00.20.08.00.01.01.01.00",
        "vp09.02.20.10.00.01.01.01.00",
        "vp09.02.20.10.00.09.16.09.00",
    };
    vp9e_session_params params = params_of(kind, runtime, device);
    vp9e_session *session = NULL;
    uint64_t ticket = 0;
    char codec[VP9E_CODEC_STRING_SIZE + 3];
    unsigned n;

    CHECK(vp9e_session_create(&params, &session), VP9E_OK);
    CHECK(vp9e_get_codec_string(session, codec, sizeof codec), VP9E_OK);
    EXPECT(strcmp(codec, strings[kind]) == 0);
    for (n = VP9E_FORMAT_NV12; n <= VP9E_FORMAT_RGB10A2; n++) {
        vp9e_encode_params other = picture(n, 0);
        int taken = kind == SDR_8 ? n == VP9E_FORMAT_NV12 || n == VP9E_FORMAT_BGRA
                                  : n == VP9E_FORMAT_P010 ||
                                        (kind == HDR && n > VP9E_FORMAT_P010);
        if (!taken) {
            CHECK(vp9e_encode(session, &other, &ticket), VP9E_ERROR_UNSUPPORTED);
            MESSAGE("vp9e_encode");
        }
    }
    for (n = 0; n < FRAMES; n++) {
        vp9e_encode_params encode = frame_of(kind, n);
        if (n >= IN_FLIGHT) {
            /* Every slot holds a frame until the oldest is unlocked. */
            CHECK(vp9e_encode(session, &encode, &ticket), VP9E_ERROR_BUSY);
            MESSAGE("vp9e_encode");
            take(session, n - IN_FLIGHT, out);
        }
        CHECK(vp9e_encode(session, &encode, &ticket), VP9E_OK);
        EXPECT(ticket == n);
    }
    for (n = FRAMES - IN_FLIGHT; n < FRAMES; n++) {
        take(session, n, out);
    }
    vp9e_session_destroy(session);
}

static void encode_all(const char *dir) {
    static const vp9e_runtime runtimes[2] = {VP9E_RUNTIME_CUDA, VP9E_RUNTIME_VULKAN};
    static const char *const names[2] = {"cuda", "vulkan"};
    unsigned r;
    for (r = 0; r < 2; r++) {
        uint32_t device;
        for (device = 0;; device++) {
            vp9e_caps caps;
            vp9e_status status;
            char path[1024];
            FILE *out;
            unsigned kind;

            memset(&caps, 0, sizeof caps);
            caps.size = (uint32_t)sizeof caps;
            status = vp9e_query_caps(runtimes[r], device, &caps);
            if (status == VP9E_ERROR_NO_DEVICE) {
                break;
            }
            CHECK(status, VP9E_OK);
            EXPECT(caps.max_width == 65536 && caps.max_height == 65536);
            EXPECT(caps.max_frames_in_flight == 16);
            EXPECT(caps.device_name[0] != 0);
            EXPECT(memchr(caps.device_name, 0, sizeof caps.device_name) != NULL);
            printf("%s %u: %s\n", names[r], device, caps.device_name);

            misuse(runtimes[r], device);
            for (kind = 0; kind < KINDS; kind++) {
                snprintf(path, sizeof path, "%s/%s-%u-%u.bin", dir, names[r], device, kind);
                out = fopen(path, "wb");
                EXPECT(out != NULL);
                sequence(kind, runtimes[r], device, out);
                EXPECT(fclose(out) == 0);
            }
        }
    }
}

/* Direct3D 11 input, as an application on its own device gives it, with each runtime its adapter
 * has, in 8 bits and in HDR: frames drawn into three registered textures after they are submitted,
 * waiting for the application's fence, each with a completion event, code to the bytes the same
 * pictures give from host memory; NV12 textures, those of the other kind and inputs not registered
 * are refused, and so are textures and events in a session not made on a device. */
static void d3d11(void) {
    static const vp9e_runtime runtimes[2] = {VP9E_RUNTIME_CUDA, VP9E_RUNTIME_VULKAN};
    static const char *const names[2] = {"cuda", "vulkan"};
    /* The three textures' formats and the pictures' they match, in 8 bits and in HDR, then the
       other kind's. */
    static const DXGI_FORMAT dxgi[2][4] = {
        {DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM,
         DXGI_FORMAT_R16G16B16A16_FLOAT},
        {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R10G10B10A2_UNORM,
         DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_B8G8R8A8_UNORM}};
    static const vp9e_format formats[2][3] = {
        {VP9E_FORMAT_BGRA, VP9E_FORMAT_BGRA, VP9E_FORMAT_BGRA},
        {VP9E_FORMAT_RGBA16F, VP9E_FORMAT_RGB10A2, VP9E_FORMAT_RGBA16F}};
    ID3D11Device *device = NULL;
    ID3D11DeviceContext *context = NULL;
    ID3D11Device5 *device5 = NULL;
    ID3D11DeviceContext4 *context4 = NULL;
    ID3D11Fence *fence = NULL;
    D3D11_TEXTURE2D_DESC desc;
    uint64_t value = 0;
    unsigned run, opened = 0;

    EXPECT(SUCCEEDED(D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL,
                                       D3D11_CREATE_DEVICE_BGRA_SUPPORT, NULL, 0,
                                       D3D11_SDK_VERSION, &device, NULL, &context)));
    EXPECT(SUCCEEDED(ID3D11Device_QueryInterface(device, &IID_ID3D11Device5, (void **)&device5)));
    EXPECT(SUCCEEDED(ID3D11DeviceContext_QueryInterface(context, &IID_ID3D11DeviceContext4,
                                                        (void **)&context4)));
    EXPECT(SUCCEEDED(ID3D11Device5_CreateFence(device5, 0, D3D11_FENCE_FLAG_SHARED,
                                               &IID_ID3D11Fence, (void **)&fence)));
    memset(&desc, 0, sizeof desc);
    desc.Width = WIDTH;
    desc.Height = HEIGHT;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED;

    for (run = 0; run < 4; run++) {
        unsigned r = run % 2, hdr = run / 2;
        vp9e_session_params params = params_of(hdr ? HDR : SDR_8, runtimes[r], 0);
        vp9e_session *session = NULL, *host = NULL, *plain = NULL;
        ID3D11Texture2D *textures[4];
        ID3D11Texture2D *nv12 = NULL;
        D3D11_TEXTURE2D_DESC nv12_desc = desc;
        uint32_t inputs[3], unused = 0;
        vp9e_encode_params bad;
        vp9e_status status;
        HANDLE event;
        unsigned n, k;

        params.d3d11_device = device;
        params.d3d11_fence = fence;
        status = vp9e_session_create(&params, &session);
        if (status == VP9E_ERROR_NO_DEVICE) {
            printf("%s: no device on the default adapter\n", names[r]);
            continue;
        }
        CHECK(status, VP9E_OK);
        /* Host-memory frames, through a session on the same device. */
        CHECK(vp9e_session_create(&params, &host), VP9E_OK);
        opened++;
        for (k = 0; k < 4; k++) {
            desc.Format = dxgi[hdr][k];
            EXPECT(SUCCEEDED(ID3D11Device_CreateTexture2D(device, &desc, NULL, &textures[k])));
            if (k < 3) {
                CHECK(vp9e_register_input(session, textures[k], &inputs[k]), VP9E_OK);
            } else {
                CHECK(vp9e_register_input(session, textures[k], &unused),
                      VP9E_ERROR_UNSUPPORTED);
            }
        }
        for (n = 0; n < 6; n++) {
            vp9e_encode_params texture, same = picture(formats[hdr][n % 3], n);
            vp9e_output output = empty_output(), reference = empty_output();
            uint64_t ticket = 0, host_ticket = 0;

            same.flags = n == 4 ? VP9E_ENCODE_FORCE_KEY : 0;
            memset(&texture, 0, sizeof texture);
            texture.size = (uint32_t)sizeof texture;
            texture.flags = same.flags;
            texture.format = VP9E_FORMAT_D3D11_TEXTURE;
            texture.input = inputs[n % 3];
            texture.wait_value = ++value;

            /* Submitted before D3D11 draws the picture: the frame waits for the fence. */
            CHECK(vp9e_encode(session, &texture, &ticket), VP9E_OK);
            EXPECT(ticket == n);
            event = CreateEventW(NULL, TRUE, FALSE, NULL);
            EXPECT(event != NULL);
            CHECK(vp9e_set_completion_event(session, ticket, event), VP9E_OK);
            ID3D11DeviceContext_UpdateSubresource(context, (ID3D11Resource *)textures[n % 3], 0,
                                                  NULL, same.planes[0], (UINT)same.pitches[0],
                                                  0);
            EXPECT(SUCCEEDED(ID3D11DeviceContext4_Signal(context4, fence, value)));
            ID3D11DeviceContext_Flush(context);
            EXPECT(WaitForSingleObject(event, 10000) == WAIT_OBJECT_0);
            EXPECT(CloseHandle(event));
            /* The event says the frame is done: a lock that only checks finds it. */
            CHECK(vp9e_lock_output(session, ticket, 0, &output), VP9E_OK);

            CHECK(vp9e_encode(host, &same, &host_ticket), VP9E_OK);
            CHECK(vp9e_lock_output(host, host_ticket, VP9E_INFINITE, &reference), VP9E_OK);
            EXPECT(output.length == reference.length);
            EXPECT(memcmp(output.data, reference.data, output.length) == 0);
            EXPECT(((output.flags & VP9E_FRAME_KEY) != 0) == (n == 0 || n == 4));
            CHECK(vp9e_unlock_output(session, ticket), VP9E_OK);
            CHECK(vp9e_unlock_output(host, host_ticket), VP9E_OK);
        }
        printf("%s: 6 texture frames coded as from host memory, %s\n", names[r],
               hdr ? "HDR" : "8 bits");

        /* An NV12 texture is not taken, nor an input never registered. */
        nv12_desc.Width = WIDTH + 1;
        nv12_desc.Height = HEIGHT + 1;
        nv12_desc.Format = DXGI_FORMAT_NV12;
        EXPECT(SUCCEEDED(ID3D11Device_CreateTexture2D(device, &nv12_desc, NULL, &nv12)));
        CHECK(vp9e_register_input(session, nv12, &unused), VP9E_ERROR_UNSUPPORTED);
        MESSAGE("vp9e_register_input");
        memset(&bad, 0, sizeof bad);
        bad.size = (uint32_t)sizeof bad;
        bad.format = VP9E_FORMAT_D3D11_TEXTURE;
        bad.input = 99;
        CHECK(vp9e_encode(session, &bad, &value), VP9E_ERROR_INVALID_ARGUMENT);
        MESSAGE("vp9e_encode");

        /* A session not made on a device takes neither textures nor events. */
        CHECK(vp9e_session_create(&(vp9e_session_params){0}, &plain),
              VP9E_ERROR_INVALID_ARGUMENT);
        params.d3d11_device = NULL;
        params.d3d11_fence = NULL;
        status = vp9e_session_create(&params, &plain);
        if (status == VP9E_OK) {
            CHECK(vp9e_register_input(plain, textures[0], &unused), VP9E_ERROR_UNSUPPORTED);
            CHECK(vp9e_set_completion_event(plain, 0, textures[0]), VP9E_ERROR_UNSUPPORTED);
            vp9e_session_destroy(plain);
        }

        for (k = 0; k < 3; k++) {
            CHECK(vp9e_unregister_input(session, inputs[k]), VP9E_OK);
        }
        for (k = 0; k < 4; k++) {
            ID3D11Texture2D_Release(textures[k]);
        }
        CHECK(vp9e_unregister_input(session, inputs[0]), VP9E_ERROR_INVALID_ARGUMENT);
        ID3D11Texture2D_Release(nv12);
        vp9e_session_destroy(host);
        vp9e_session_destroy(session);
    }
    EXPECT(opened > 0);
    ID3D11Fence_Release(fence);
    ID3D11DeviceContext4_Release(context4);
    ID3D11Device5_Release(device5);
    ID3D11DeviceContext_Release(context);
    ID3D11Device_Release(device);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "checks") == 0) {
        checks();
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "encode") == 0) {
        checks();
        encode_all(argv[2]);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "d3d11") == 0) {
        checks();
        d3d11();
        return 0;
    }
    fprintf(stderr, "usage: run checks | run encode DIR | run d3d11\n");
    return 2;
}
