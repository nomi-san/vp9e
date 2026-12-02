/* Drives vp9e.dll as an application does, linked through its import library.
 *
 *   run checks        the checks calls make of their arguments, which need no GPU
 *   run encode DIR    those, then on every device of each runtime the checks that need a
 *                     session, and a sequence encoded into DIR/RUNTIME-DEVICE.bin: each frame's
 *                     length as a little-endian 32-bit integer, then its bytes
 *
 * The first check that fails is printed with the library's message, and the program exits 1.
 */

#define _CRT_SECURE_NO_WARNINGS
#include "vp9e.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The sequence, which tests/abi.rs encodes again through the Rust API: odd sizes, rows longer
 * than the picture's, the two formats in turn, and a key frame asked for. */
#define WIDTH 331
#define HEIGHT 193
#define FRAMES 10
#define IN_FLIGHT 3
#define FORCED_KEY 6
#define Q 60
#define LUMA_PITCH (WIDTH + 13)
#define UV_PITCH (2 * ((WIDTH + 1) / 2) + 6)
#define BGRA_PITCH (4 * WIDTH + 12)

static uint8_t luma[LUMA_PITCH * HEIGHT];
static uint8_t uv[UV_PITCH * ((HEIGHT + 1) / 2)];
static uint8_t bgra[BGRA_PITCH * HEIGHT];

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

/* Frame `n` of the sequence, in both formats. */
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
        }
    }
    for (y = 0; y < (HEIGHT + 1) / 2; y++) {
        for (x = 0; x < (WIDTH + 1) / 2; x++) {
            uv[y * UV_PITCH + 2 * x] = (uint8_t)(128 + ((x + n) & 31));
            uv[y * UV_PITCH + 2 * x + 1] = (uint8_t)(96 + ((y * 3) & 63));
        }
    }
}

/* Frame `n` to encode: NV12 when even, BGRA when odd. */
static vp9e_encode_params frame(unsigned n) {
    vp9e_encode_params params;
    memset(&params, 0, sizeof params);
    params.size = (uint32_t)sizeof params;
    params.flags = n == FORCED_KEY ? VP9E_ENCODE_FORCE_KEY : 0;
    params.timestamp = n * 1000ull + 1;
    make(n);
    if (n % 2 == 0) {
        params.format = VP9E_FORMAT_NV12;
        params.planes[0] = luma;
        params.pitches[0] = LUMA_PITCH;
        params.planes[1] = uv;
        params.pitches[1] = UV_PITCH;
    } else {
        params.format = VP9E_FORMAT_BGRA;
        params.planes[0] = bgra;
        params.pitches[0] = BGRA_PITCH;
    }
    return params;
}

static vp9e_session_params session_params(vp9e_runtime runtime, uint32_t device) {
    vp9e_session_params params;
    memset(&params, 0, sizeof params);
    params.size = (uint32_t)sizeof params;
    params.runtime = runtime;
    params.device = device;
    params.width = WIDTH;
    params.height = HEIGHT;
    params.base_q_idx = Q;
    params.frames_in_flight = IN_FLIGHT;
    return params;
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
    vp9e_output output = empty_output();
    vp9e_session *session = NULL;
    uint64_t ticket = 0;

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
    vp9e_output output = empty_output();
    vp9e_session *session = NULL;
    uint64_t ticket = 0;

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
    CHECK(vp9e_session_create(&params, &session), VP9E_OK);
    bad = frame(1);
    bad.format = 3;
    CHECK(vp9e_encode(session, &bad, &ticket), VP9E_ERROR_INVALID_ARGUMENT);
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

/* Encodes the sequence into `out`, a frame in flight in every slot. */
static void sequence(vp9e_runtime runtime, uint32_t device, FILE *out) {
    vp9e_session_params params = session_params(runtime, device);
    vp9e_session *session = NULL;
    uint64_t ticket = 0;
    unsigned n;

    CHECK(vp9e_session_create(&params, &session), VP9E_OK);
    for (n = 0; n < FRAMES; n++) {
        vp9e_encode_params encode = frame(n);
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
            snprintf(path, sizeof path, "%s/%s-%u.bin", dir, names[r], device);
            out = fopen(path, "wb");
            EXPECT(out != NULL);
            sequence(runtimes[r], device, out);
            EXPECT(fclose(out) == 0);
        }
    }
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
    fprintf(stderr, "usage: run checks | run encode DIR\n");
    return 2;
}
