/* C ABI of seforim_semantic (crates/ffi/src/lib.rs). ABI version 1.
 *
 * Requests and results are JSON, or MessagePack after sem_set_wire_format(SEM_WIRE_MSGPACK).
 * A result is owned bytes (ptr + *out_len) freed with sem_bytes_free; NULL on error.
 * Status calls return 0, or -1 on error. sem_last_error() holds the calling thread's message.
 */
#ifndef SEFORIM_SEMANTIC_H
#define SEFORIM_SEMANTIC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SEM_WIRE_JSON 0u
#define SEM_WIRE_MSGPACK 1u

typedef struct SemEngine SemEngine;
typedef struct SemUpdate SemUpdate;

uint32_t sem_abi_version(void);
const char *sem_version(void);
const char *sem_last_error(void);
int32_t sem_set_wire_format(uint32_t format);
uint32_t sem_wire_format(void);
void sem_bytes_free(uint8_t *data, size_t len);

SemEngine *sem_open(const uint8_t *request, size_t len);
void sem_close(SemEngine *engine);
int64_t sem_library_version(const SemEngine *engine);

SemUpdate *sem_check_for_updates(const uint8_t *request, size_t len);
uint8_t *sem_update_progress(const SemUpdate *update, size_t *out_len);
int32_t sem_update_cancel(const SemUpdate *update);
uint8_t *sem_update_wait(const SemUpdate *update, size_t *out_len);
void sem_update_free(SemUpdate *update);

uint8_t *sem_reload(const SemEngine *engine, size_t *out_len);
uint8_t *sem_compact(const SemEngine *engine, const uint8_t *policy, size_t len, size_t *out_len);
uint8_t *sem_info(const SemEngine *engine, size_t *out_len);
uint8_t *sem_search(const SemEngine *engine, const uint8_t *request, size_t len, size_t *out_len);
uint8_t *sem_similar(const SemEngine *engine, const uint8_t *request, size_t len, size_t *out_len);
uint8_t *sem_embed(const SemEngine *engine, const uint8_t *request, size_t len, size_t *out_len);
uint8_t *sem_query_tokens(const SemEngine *engine, const uint8_t *request, size_t len, size_t *out_len);
uint8_t *sem_vectors_info(const uint8_t *request, size_t len, size_t *out_len);
uint8_t *sem_verify(const SemEngine *engine, size_t *out_len);
uint8_t *sem_retire_previous(const SemEngine *engine, size_t *out_len);
uint8_t *sem_debug_scan(const SemEngine *engine, const uint8_t *request, size_t len, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif
