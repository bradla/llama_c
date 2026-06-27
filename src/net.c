/*
 * net.c - POSIX socket helpers.
 * Part of the ansi-ollama port. C99 + POSIX (200112L).
 */
#include "net.h"

#include <errno.h>
#include <netdb.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>

/* Resolve host:port and return an addrinfo list (caller frees with
 * freeaddrinfo). passive != 0 sets AI_PASSIVE for bind/listen. */
static struct addrinfo *resolve(const char *host, int port, int passive)
{
    struct addrinfo hints, *res = NULL;
    char            portstr[16];
    int             rc;

    if (host != NULL && host[0] == '\0')
        host = NULL;

    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = passive ? AI_PASSIVE : 0;

    snprintf(portstr, sizeof(portstr), "%d", port);
    rc = getaddrinfo(host, portstr, &hints, &res);
    if (rc != 0) {
        fprintf(stderr, "net: getaddrinfo(%s:%d): %s\n",
                host ? host : "*", port, gai_strerror(rc));
        return NULL;
    }
    return res;
}

int net_listen(const char *host, int port, int backlog)
{
    struct addrinfo *res, *ai;
    int              fd = -1;

    res = resolve(host, port, 1);
    if (res == NULL)
        return -1;

    for (ai = res; ai != NULL; ai = ai->ai_next) {
        int yes = 1;
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0)
            continue;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 &&
            listen(fd, backlog) == 0)
            break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0)
        fprintf(stderr, "net: cannot listen on %s:%d: %s\n",
                host ? host : "*", port, strerror(errno));
    return fd;
}

int net_accept(int listen_fd)
{
    int fd;
    do {
        fd = accept(listen_fd, NULL, NULL);
    } while (fd < 0 && errno == EINTR);
    return fd;
}

int net_dial(const char *host, int port)
{
    struct addrinfo *res, *ai;
    int              fd = -1;

    res = resolve(host, port, 0);
    if (res == NULL)
        return -1;

    for (ai = res; ai != NULL; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0)
            continue;
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0)
            break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0)
        fprintf(stderr, "net: cannot connect to %s:%d: %s\n",
                host, port, strerror(errno));
    return fd;
}

long net_read(int fd, void *buf, size_t n)
{
    ssize_t r;
    do {
        r = read(fd, buf, n);
    } while (r < 0 && errno == EINTR);
    return (long)r;
}

int net_write_all(int fd, const void *buf, size_t n)
{
    const char *p = (const char *)buf;
    size_t      left = n;
    while (left > 0) {
        ssize_t w = write(fd, p, left);
        if (w < 0) {
            if (errno == EINTR)
                continue;
            return -1;
        }
        p    += w;
        left -= (size_t)w;
    }
    return 0;
}

void net_close(int fd)
{
    if (fd >= 0)
        close(fd);
}
