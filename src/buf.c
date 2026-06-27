/*
 * buf.c - implementation of the growable byte buffer.
 * Part of the ansi-ollama port. C99, no external dependencies.
 */
#include "buf.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void buf_init(Buf *b)
{
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

void buf_free(Buf *b)
{
    free(b->data);
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

void buf_reset(Buf *b)
{
    b->len = 0;
    if (b->data != NULL)
        b->data[0] = '\0';
}

int buf_reserve(Buf *b, size_t extra)
{
    size_t need, ncap;
    char  *p;

    /* room required: current len + extra + 1 for trailing NUL */
    if (extra > (size_t)-1 - b->len - 1)
        return -1; /* size overflow */
    need = b->len + extra + 1;
    if (need <= b->cap + 1)
        return 0; /* already room (cap excludes the NUL slot) */

    ncap = (b->cap == 0) ? 64 : b->cap;
    while (ncap + 1 < need) {
        if (ncap > ((size_t)-1) / 2)
            return -1; /* would overflow on doubling */
        ncap *= 2;
    }

    p = (char *)realloc(b->data, ncap + 1);
    if (p == NULL)
        return -1;
    b->data = p;
    b->cap  = ncap;
    return 0;
}

int buf_append(Buf *b, const void *bytes, size_t n)
{
    if (n == 0)
        return 0;
    if (buf_reserve(b, n) != 0)
        return -1;
    memcpy(b->data + b->len, bytes, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

int buf_puts(Buf *b, const char *s)
{
    return buf_append(b, s, strlen(s));
}

int buf_putc(Buf *b, char c)
{
    if (buf_reserve(b, 1) != 0)
        return -1;
    b->data[b->len++] = c;
    b->data[b->len]   = '\0';
    return 0;
}

int buf_printf(Buf *b, const char *fmt, ...)
{
    va_list ap, ap2;
    int     n;

    va_start(ap, fmt);
    va_copy(ap2, ap);
    n = vsnprintf(NULL, 0, fmt, ap); /* measure */
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return -1;
    }
    if (buf_reserve(b, (size_t)n) != 0) {
        va_end(ap2);
        return -1;
    }
    vsnprintf(b->data + b->len, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
    return 0;
}

char *buf_detach(Buf *b)
{
    char *p = b->data;
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
    return p;
}

const char *buf_cstr(const Buf *b)
{
    return (b->data != NULL) ? b->data : "";
}
