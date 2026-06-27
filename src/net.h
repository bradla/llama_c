/*
 * net.h - thin POSIX socket helpers (the parts of Go's net we need).
 *
 * Blocking TCP only: enough to back an HTTP/1.1 server and client.
 * Part of the ansi-ollama port. C99 + POSIX.
 */
#ifndef OLL_NET_H
#define OLL_NET_H

#include <stddef.h>

/* Listen on host:port for TCP connections. host may be NULL/"" to bind all
 * interfaces, or e.g. "127.0.0.1". Returns a listening fd (>=0) or -1. */
int net_listen(const char *host, int port, int backlog);

/* Accept one connection. Returns a connected fd (>=0) or -1. */
int net_accept(int listen_fd);

/* Dial host:port. Returns a connected fd (>=0) or -1. */
int net_dial(const char *host, int port);

/* Read up to n bytes; returns count (>0), 0 on clean EOF, -1 on error.
 * Retries on EINTR. */
long net_read(int fd, void *buf, size_t n);

/* Write all n bytes (handles short writes and EINTR). 0 ok, -1 on error. */
int net_write_all(int fd, const void *buf, size_t n);

/* Close a socket fd (NULL-safe on negative fds). */
void net_close(int fd);

#endif /* OLL_NET_H */
