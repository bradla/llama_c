/*
 * http.h - a minimal HTTP/1.1 server and client.
 *
 * The hand-rolled stand-in for Go's net/http. Blocking, one connection at a
 * time per accept loop. Enough to serve and call Ollama's REST API.
 *
 * Part of the ansi-ollama port. C99 + POSIX.
 */
#ifndef OLL_HTTP_H
#define OLL_HTTP_H

#include "buf.h"
#include <stddef.h>

/* Case-insensitive, insertion-ordered list of header key/value pairs. */
typedef struct {
    char **keys;
    char **vals;
    size_t len;
    size_t cap;
} Headers;

void        headers_init(Headers *h);
void        headers_free(Headers *h);
int         headers_add(Headers *h, const char *key, const char *val);
const char *headers_get(const Headers *h, const char *key); /* NULL if absent */

/* A parsed incoming request. Strings are owned by the request. */
typedef struct {
    char   *method;    /* e.g. "GET", "POST" */
    char   *path;      /* decoded path, no query, e.g. "/api/tags" */
    char   *query;     /* raw query string after '?', or NULL */
    Headers headers;
    char   *body;      /* owned, NUL-terminated; NULL if no body */
    size_t  body_len;
} HttpRequest;

/* A response being assembled by a handler. */
typedef struct {
    int     status;    /* default 200 */
    Headers headers;
    Buf     body;
} HttpResponse;

void http_request_free(HttpRequest *req);
void http_response_init(HttpResponse *res);
void http_response_free(HttpResponse *res);

/* Convenience: set body to a JSON string and Content-Type accordingly. */
void http_response_json(HttpResponse *res, int status, const char *json);
void http_response_text(HttpResponse *res, int status, const char *text);

/* Human-readable reason phrase for a status code (e.g. 404 -> "Not Found"). */
const char *http_status_text(int status);

/* ---- server ---- */

/* A route handler. ctx is the user pointer passed to http_serve. */
typedef void (*HttpHandler)(const HttpRequest *req, HttpResponse *res, void *ctx);

/* Read and parse one request from a connected fd. Returns 0 on success, -1 on
 * malformed input or EOF. On success the caller owns *req. */
int http_read_request(int fd, HttpRequest *req);

/* Serialize and send a response on fd. Returns 0 / -1. */
int http_write_response(int fd, const HttpResponse *res);

/* Blocking accept loop on host:port. For each request, invokes handler, sends
 * its response, and closes the connection (HTTP/1.0-style, Connection: close).
 * Never returns unless the listen socket fails. Returns -1 on listen failure. */
int http_serve(const char *host, int port, HttpHandler handler, void *ctx);

/* ---- client ---- */

/* Perform a single blocking request. body may be NULL. On success fills *out
 * (caller must http_response_free it) and returns 0; returns -1 on transport
 * failure. content_type may be NULL. */
int http_client_do(const char *host, int port, const char *method,
                   const char *path, const char *content_type,
                   const char *body, size_t body_len, HttpResponse *out);

#endif /* OLL_HTTP_H */
