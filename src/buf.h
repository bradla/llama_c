/*
 * buf.h - growable byte buffer and small string helpers.
 *
 * This is the C stand-in for Go's bytes.Buffer / strings.Builder, used all
 * over the port for building JSON, HTTP messages, and dynamic strings.
 *
 * Part of the ansi-ollama port. C99, no external dependencies.
 */
#ifndef OLL_BUF_H
#define OLL_BUF_H

#include <stddef.h>

/* A growable, NUL-terminated byte buffer. The bytes [0, len) are the payload;
 * data is always kept NUL-terminated at index len so it can be used directly
 * as a C string for text payloads. */
typedef struct {
    char  *data;  /* heap buffer, always NUL-terminated at [len]; may be NULL when cap==0 */
    size_t len;   /* number of bytes written (excluding the trailing NUL) */
    size_t cap;   /* allocated capacity, excluding room for the trailing NUL */
} Buf;

/* Initialize an empty buffer. Never fails. */
void   buf_init(Buf *b);

/* Release the buffer's storage and reset it to empty. Safe on a zeroed Buf. */
void   buf_free(Buf *b);

/* Reset length to zero without releasing capacity. */
void   buf_reset(Buf *b);

/* Ensure capacity for at least `extra` more bytes. Returns 0 on success,
 * -1 on allocation failure (the buffer is left unchanged on failure). */
int    buf_reserve(Buf *b, size_t extra);

/* Append raw bytes / a C string / a single byte / a formatted string.
 * All return 0 on success, -1 on allocation failure. */
int    buf_append(Buf *b, const void *bytes, size_t n);
int    buf_puts(Buf *b, const char *s);
int    buf_putc(Buf *b, char c);
int    buf_printf(Buf *b, const char *fmt, ...);

/* Detach the underlying string, transferring ownership to the caller and
 * resetting the buffer to empty. The returned pointer must be free()d.
 * Returns NULL only if the buffer never allocated (still a valid empty string
 * via buf_cstr in that case). */
char  *buf_detach(Buf *b);

/* Borrow the contents as a NUL-terminated C string (valid until next mutation).
 * Never returns NULL: an unallocated buffer reads as "". */
const char *buf_cstr(const Buf *b);

#endif /* OLL_BUF_H */
