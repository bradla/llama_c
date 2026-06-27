/*
 * http.c - minimal HTTP/1.1 server and client.
 * Part of the ansi-ollama port. C99 + POSIX.
 */
#include "http.h"
#include "net.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* headers                                                             */
/* ------------------------------------------------------------------ */

void headers_init(Headers *h)
{
    h->keys = NULL;
    h->vals = NULL;
    h->len  = 0;
    h->cap  = 0;
}

void headers_free(Headers *h)
{
    size_t i;
    for (i = 0; i < h->len; i++) {
        free(h->keys[i]);
        free(h->vals[i]);
    }
    free(h->keys);
    free(h->vals);
    headers_init(h);
}

static char *dupstr(const char *s)
{
    size_t n = strlen(s) + 1;
    char  *p = (char *)malloc(n);
    if (p != NULL)
        memcpy(p, s, n);
    return p;
}

int headers_add(Headers *h, const char *key, const char *val)
{
    if (h->len == h->cap) {
        size_t ncap = h->cap ? h->cap * 2 : 8;
        char **nk = (char **)realloc(h->keys, ncap * sizeof(char *));
        char **nv = (char **)realloc(h->vals, ncap * sizeof(char *));
        if (nk == NULL || nv == NULL) {
            free(nk); free(nv);
            return -1;
        }
        h->keys = nk;
        h->vals = nv;
        h->cap  = ncap;
    }
    h->keys[h->len] = dupstr(key);
    h->vals[h->len] = dupstr(val);
    if (h->keys[h->len] == NULL || h->vals[h->len] == NULL) {
        free(h->keys[h->len]);
        free(h->vals[h->len]);
        return -1;
    }
    h->len++;
    return 0;
}

static int ci_equal(const char *a, const char *b)
{
    for (; *a && *b; a++, b++)
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b))
            return 0;
    return *a == '\0' && *b == '\0';
}

const char *headers_get(const Headers *h, const char *key)
{
    size_t i;
    for (i = 0; i < h->len; i++)
        if (ci_equal(h->keys[i], key))
            return h->vals[i];
    return NULL;
}

/* ------------------------------------------------------------------ */
/* request / response lifecycle                                        */
/* ------------------------------------------------------------------ */

void http_request_free(HttpRequest *req)
{
    free(req->method);
    free(req->path);
    free(req->query);
    free(req->body);
    headers_free(&req->headers);
    memset(req, 0, sizeof(*req));
}

void http_response_init(HttpResponse *res)
{
    res->status = 200;
    headers_init(&res->headers);
    buf_init(&res->body);
}

void http_response_free(HttpResponse *res)
{
    headers_free(&res->headers);
    buf_free(&res->body);
    res->status = 0;
}

void http_response_json(HttpResponse *res, int status, const char *json)
{
    res->status = status;
    headers_add(&res->headers, "Content-Type", "application/json; charset=utf-8");
    buf_reset(&res->body);
    buf_puts(&res->body, json);
}

void http_response_text(HttpResponse *res, int status, const char *text)
{
    res->status = status;
    headers_add(&res->headers, "Content-Type", "text/plain; charset=utf-8");
    buf_reset(&res->body);
    buf_puts(&res->body, text);
}

const char *http_status_text(int status)
{
    switch (status) {
    case 200: return "OK";
    case 201: return "Created";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    default:  return "Unknown";
    }
}

/* ------------------------------------------------------------------ */
/* request parsing                                                     */
/* ------------------------------------------------------------------ */

/* Read from fd into buf until the byte sequence "\r\n\r\n" appears (end of
 * headers). Returns the offset just past that terminator, or 0 on EOF/error. */
static size_t read_until_headers_end(int fd, Buf *buf)
{
    char tmp[4096];
    for (;;) {
        const char *cstr = buf_cstr(buf);
        const char *hit  = strstr(cstr, "\r\n\r\n");
        long        r;
        if (hit != NULL)
            return (size_t)(hit - cstr) + 4;
        r = net_read(fd, tmp, sizeof(tmp));
        if (r <= 0)
            return 0;
        if (buf_append(buf, tmp, (size_t)r) != 0)
            return 0;
        if (buf->len > 1024 * 1024) /* header flood guard: 1 MiB */
            return 0;
    }
}

/* Parse "Key: Value" header lines from the region [p, end) into h. */
static void parse_header_lines(char *p, char *end, Headers *h)
{
    while (p < end) {
        char *eol = memchr(p, '\n', (size_t)(end - p));
        char *colon;
        char *line_end;
        if (eol == NULL)
            break;
        line_end = eol;
        if (line_end > p && line_end[-1] == '\r')
            line_end--;
        if (line_end == p) { /* blank line: end of headers */
            break;
        }
        *line_end = '\0';
        colon = strchr(p, ':');
        if (colon != NULL) {
            char *val = colon + 1;
            *colon = '\0';
            while (*val == ' ' || *val == '\t')
                val++;
            headers_add(h, p, val);
        }
        p = eol + 1;
    }
}

int http_read_request(int fd, HttpRequest *req)
{
    Buf    raw;
    size_t hdr_end, body_have;
    char  *line_end, *sp1, *sp2, *q;
    long   content_len = 0;
    const char *cl;

    memset(req, 0, sizeof(*req));
    headers_init(&req->headers);
    buf_init(&raw);

    hdr_end = read_until_headers_end(fd, &raw);
    if (hdr_end == 0) {
        buf_free(&raw);
        return -1;
    }

    /* request line: METHOD SP TARGET SP HTTP/x.y CRLF */
    line_end = strstr(raw.data, "\r\n");
    if (line_end == NULL) { buf_free(&raw); return -1; }
    *line_end = '\0';

    sp1 = strchr(raw.data, ' ');
    if (sp1 == NULL) { buf_free(&raw); return -1; }
    *sp1 = '\0';
    sp2 = strchr(sp1 + 1, ' ');
    if (sp2 != NULL) *sp2 = '\0';

    req->method = dupstr(raw.data);

    /* split target into path and query */
    q = strchr(sp1 + 1, '?');
    if (q != NULL) {
        *q = '\0';
        req->query = dupstr(q + 1);
    }
    req->path = dupstr(sp1 + 1);

    /* headers live between the first CRLF and hdr_end-2 */
    parse_header_lines(line_end + 2, raw.data + hdr_end - 2, &req->headers);

    cl = headers_get(&req->headers, "Content-Length");
    if (cl != NULL)
        content_len = strtol(cl, NULL, 10);
    if (content_len < 0)
        content_len = 0;

    /* body: bytes already read past the header terminator, plus the rest */
    body_have = raw.len - hdr_end;
    if (content_len > 0) {
        char *body = (char *)malloc((size_t)content_len + 1);
        size_t got = 0;
        if (body == NULL) { buf_free(&raw); http_request_free(req); return -1; }
        if (body_have > (size_t)content_len)
            body_have = (size_t)content_len;
        if (body_have > 0)
            memcpy(body, raw.data + hdr_end, body_have);
        got = body_have;
        while (got < (size_t)content_len) {
            long r = net_read(fd, body + got, (size_t)content_len - got);
            if (r <= 0)
                break;
            got += (size_t)r;
        }
        body[got] = '\0';
        req->body = body;
        req->body_len = got;
    }

    buf_free(&raw);
    return 0;
}

/* ------------------------------------------------------------------ */
/* response writing                                                    */
/* ------------------------------------------------------------------ */

int http_write_response(int fd, const HttpResponse *res)
{
    Buf    out;
    size_t i;
    int    rc;
    int    has_len = 0, has_conn = 0;

    buf_init(&out);
    buf_printf(&out, "HTTP/1.1 %d %s\r\n", res->status,
               http_status_text(res->status));
    for (i = 0; i < res->headers.len; i++) {
        buf_printf(&out, "%s: %s\r\n", res->headers.keys[i], res->headers.vals[i]);
        if (ci_equal(res->headers.keys[i], "Content-Length")) has_len = 1;
        if (ci_equal(res->headers.keys[i], "Connection"))     has_conn = 1;
    }
    if (!has_len)
        buf_printf(&out, "Content-Length: %lu\r\n", (unsigned long)res->body.len);
    if (!has_conn)
        buf_puts(&out, "Connection: close\r\n");
    buf_puts(&out, "\r\n");
    if (res->body.len > 0)
        buf_append(&out, res->body.data, res->body.len);

    rc = net_write_all(fd, out.data, out.len);
    buf_free(&out);
    return rc;
}

/* ------------------------------------------------------------------ */
/* server loop                                                         */
/* ------------------------------------------------------------------ */

int http_serve(const char *host, int port, HttpHandler handler, void *ctx)
{
    int listen_fd = net_listen(host, port, 64);
    if (listen_fd < 0)
        return -1;

    for (;;) {
        HttpRequest  req;
        HttpResponse res;
        int          fd = net_accept(listen_fd);
        if (fd < 0)
            continue;

        if (http_read_request(fd, &req) == 0) {
            http_response_init(&res);
            handler(&req, &res, ctx);
            http_write_response(fd, &res);
            http_response_free(&res);
            http_request_free(&req);
        }
        net_close(fd);
    }
    /* unreachable */
}

/* ------------------------------------------------------------------ */
/* client                                                              */
/* ------------------------------------------------------------------ */

int http_client_do(const char *host, int port, const char *method,
                   const char *path, const char *content_type,
                   const char *body, size_t body_len, HttpResponse *out)
{
    int    fd;
    Buf    reqbuf, raw;
    size_t hdr_end;
    long   content_len = 0;
    const char *cl;
    char  *sp1, *sp2, *line_end;

    http_response_init(out);

    fd = net_dial(host, port);
    if (fd < 0)
        return -1;

    buf_init(&reqbuf);
    buf_printf(&reqbuf, "%s %s HTTP/1.1\r\n", method, path);
    buf_printf(&reqbuf, "Host: %s:%d\r\n", host, port);
    buf_puts(&reqbuf, "User-Agent: ansi-ollama/0.1\r\n");
    buf_puts(&reqbuf, "Accept: application/json\r\n");
    if (content_type != NULL)
        buf_printf(&reqbuf, "Content-Type: %s\r\n", content_type);
    buf_printf(&reqbuf, "Content-Length: %lu\r\n", (unsigned long)body_len);
    buf_puts(&reqbuf, "Connection: close\r\n\r\n");
    if (body != NULL && body_len > 0)
        buf_append(&reqbuf, body, body_len);

    if (net_write_all(fd, reqbuf.data, reqbuf.len) != 0) {
        buf_free(&reqbuf);
        net_close(fd);
        return -1;
    }
    buf_free(&reqbuf);

    /* read status line + headers */
    buf_init(&raw);
    hdr_end = read_until_headers_end(fd, &raw);
    if (hdr_end == 0) { buf_free(&raw); net_close(fd); return -1; }

    line_end = strstr(raw.data, "\r\n");
    if (line_end == NULL) { buf_free(&raw); net_close(fd); return -1; }
    *line_end = '\0';
    /* "HTTP/1.1 200 OK" */
    sp1 = strchr(raw.data, ' ');
    if (sp1 != NULL) {
        out->status = (int)strtol(sp1 + 1, NULL, 10);
        sp2 = strchr(sp1 + 1, ' ');
        (void)sp2;
    }
    parse_header_lines(line_end + 2, raw.data + hdr_end - 2, &out->headers);

    cl = headers_get(&out->headers, "Content-Length");
    if (cl != NULL)
        content_len = strtol(cl, NULL, 10);

    /* body: leftover bytes plus the remainder. If no Content-Length, read to
     * EOF (Connection: close). */
    {
        size_t have = raw.len - hdr_end;
        if (have > 0)
            buf_append(&out->body, raw.data + hdr_end, have);
        if (cl != NULL) {
            while (out->body.len < (size_t)content_len) {
                char tmp[4096];
                long r = net_read(fd, tmp, sizeof(tmp));
                if (r <= 0) break;
                buf_append(&out->body, tmp, (size_t)r);
            }
        } else {
            for (;;) {
                char tmp[4096];
                long r = net_read(fd, tmp, sizeof(tmp));
                if (r <= 0) break;
                buf_append(&out->body, tmp, (size_t)r);
            }
        }
    }

    buf_free(&raw);
    net_close(fd);
    return 0;
}
