/* Who speaks when: sound in, spans with their speakers out. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct dia_engine dia_engine;    /* the model; any number of sessions may use it, one call at a time each */
typedef struct dia_session dia_session;  /* one recording, whole or while it grows, with one call at a time */

/* From the bytes of a .dia file, which may go afterwards. NULL if it isn't one, or a damaged one. */
dia_engine *dia_load(const uint8_t *file, size_t size);
void dia_unload(dia_engine *);
dia_session *dia_open(void);
void dia_close(dia_session *);

/* Does a part of the work for n samples at 16 kHz in [-1, 1], and gives how much of it is done: call it with the same
   until that is 1, or stop to cancel, which leaves what dia_speakers gives as it was. For a recording that grows, give the last part of it, of which the first sample is
   number `offset` of the whole: what earlier calls computed is used again. At the end, give the whole with offset 0. */
float dia_hear(const dia_engine *, dia_session *, const float *samples, size_t n, size_t offset, size_t threads);

/* Writes up to `most` spans as {start, end, speaker}, times in seconds and speakers from 0 by who speaks first, and gives how
   many there are. `count` is the number of speakers, or 0 if unknown; `near` is how far voices of one speaker may be apart,
   or 0 for the usual. With `most` 0 it only counts the spans. The networks don't run again, so any other count may follow. */
size_t dia_speakers(const dia_session *, size_t count, double near, float *out, size_t most);

/* Whether there is speech at all: Silero VAD. One recording at a time each. */
typedef struct dia_vad dia_vad;
dia_vad *dia_vad_load(const uint8_t *file, size_t size);  /* from the bytes of a .vad file */
void dia_vad_unload(dia_vad *);
void dia_vad_reset(dia_vad *);                            /* before another recording */
float dia_vad_hear(dia_vad *, const float samples[512]);  /* how likely there is speech in the next 512 samples */

void *dia_alloc(size_t);  /* for WebAssembly, whose caller has no other way */
void dia_free(void *, size_t);  /* with the same size */
#ifdef __cplusplus
}
#endif
