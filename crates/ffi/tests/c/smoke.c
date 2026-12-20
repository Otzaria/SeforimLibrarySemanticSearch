/* The C ABI from C: cc smoke.c -I../../include -L<dir> -lseforim_semantic; run with the
 * make_fixture directory as its argument. Exits 0 when every check passes. */
#include "seforim_semantic.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int checks = 0;

#define CHECK(cond, what)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "check failed: %s (last error: %s)\n", what, sem_last_error()); \
            exit(1);                                                             \
        }                                                                        \
        checks++;                                                                \
    } while (0)

/* A result as a NUL-terminated string (JSON), freed from the library. */
static char *take(uint8_t *data, size_t len) {
    if (!data) return NULL;
    char *text = malloc(len + 1);
    memcpy(text, data, len);
    text[len] = 0;
    sem_bytes_free(data, len);
    return text;
}

static char *call(uint8_t *(*f)(const SemEngine *, const uint8_t *, size_t, size_t *),
                  const SemEngine *engine, const char *request) {
    size_t len = 0;
    return take(f(engine, (const uint8_t *)request, strlen(request), &len), len);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: smoke <fixture dir>\n"); return 2; }
    const char *fx = argv[1];
    char request[4096];
    size_t len = 0;

    CHECK(sem_abi_version() == 1, "abi version");
    CHECK(sem_set_wire_format(9) == -1 && strstr(sem_last_error(), "unknown wire format"), "bad wire format");
    CHECK(sem_set_wire_format(SEM_WIRE_JSON) == 0 && sem_last_error()[0] == 0, "error cleared");

    snprintf(request, sizeof request,
             "{\"vectors_dir\":\"%s/vectors-c\",\"model_path\":\"%s/model/model.onnx\","
             "\"index_url\":\"file://%s/index.json\"}", fx, fx, fx);
    SemUpdate *update = sem_check_for_updates((const uint8_t *)request, strlen(request));
    CHECK(update != NULL, "update starts");
    for (;;) {
        char *progress = take(sem_update_progress(update, &len), len);
        CHECK(progress != NULL, "progress");
        int running = strstr(progress, "\"state\":\"running\"") != NULL;
        free(progress);
        if (!running) break;
        usleep(10000);
    }
    char *outcome = take(sem_update_wait(update, &len), len);
    CHECK(outcome && strstr(outcome, "\"updated\":true") && strstr(outcome, "\"to\":30"), "update installed v30");
    free(outcome);
    sem_update_free(update);

    snprintf(request, sizeof request, "{\"vectors_dir\":\"%s/vectors-c\"}", fx);
    char *dir_info = take(sem_vectors_info((const uint8_t *)request, strlen(request), &len), len);
    CHECK(dir_info && strstr(dir_info, "\"library_version\":30"), "vectors info before open");
    free(dir_info);

    snprintf(request, sizeof request,
             "{\"vectors_dir\":\"%s/vectors-c\",\"model_path\":\"%s/model/model.onnx\"}", fx, fx);
    SemEngine *engine = sem_open((const uint8_t *)request, strlen(request));
    CHECK(engine != NULL, "open");
    CHECK(sem_library_version(engine) == 30, "library version");

    char *result = call(sem_search, engine, "{\"query\":\"ויאמר אלהים יהי אור\",\"k\":5}");
    CHECK(result && strstr(result, "\"hits\":[]") && strstr(result, "resolver"), "search without a resolver");
    free(result);
    result = call(sem_similar, engine, "{\"book_id\":1,\"line_index\":0,\"k\":3}");
    CHECK(result && strstr(result, "\"hits\":[]"), "similar without a resolver");
    free(result);
    result = call(sem_debug_scan, engine, "{\"query\":\"ויאמר אלהים יהי אור\",\"k\":5}");
    CHECK(result && strstr(result, "\"book_id\":1,\"line_index\":2"), "scan finds the line");
    free(result);
    CHECK(call(sem_search, engine, "{\"query\":\"x\",\"k\":0}") == NULL && strstr(sem_last_error(), "k must be"), "error");
    result = call(sem_compact, engine, "{\"force\":true}");
    CHECK(result && strstr(result, "\"compacted\":true"), "compact");
    free(result);
    result = take(sem_info(engine, &len), len);
    CHECK(result && strstr(result, "\"library_version\":30"), "info");
    free(result);
    sem_close(engine);

    printf("C smoke: OK, %d checks, seforim_semantic %s\n", checks, sem_version());
    return 0;
}
