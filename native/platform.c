// SPDX-License-Identifier: Apache-2.0
#include <curl/curl.h>
#include <errno.h>
#include <math.h>
#include <netdb.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t locks[] = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER};
static uint64_t shared;
void mesh_set_shared(uint64_t id) { shared = id; }
uint64_t mesh_lock(void) { pthread_mutex_lock(&locks[0]); return shared; }
bool mesh_try(uint64_t i) { return !pthread_mutex_trylock(&locks[i]); }
void mesh_unlock(uint64_t i) { pthread_mutex_unlock(&locks[i]); }
double mesh_clock(bool monotonic) {
    struct timespec t;
    clock_gettime(monotonic ? CLOCK_MONOTONIC : CLOCK_REALTIME, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
void mesh_sleep(double sec) {
    struct timespec t = {(time_t)sec, (long)((sec - floor(sec)) * 1e9)};
    while (nanosleep(&t, &t) && errno == EINTR) {}
}
void mesh_random(void *p, size_t n) { arc4random_buf(p, n); }
void mesh_log(const char *p, size_t n) { fprintf(stderr, "%.*s\n", (int)n, p); }

// A caller takes the response before making another platform call on this thread.
static _Thread_local struct buffer { char *p; size_t len, cap; } output;
static size_t append(char *p, size_t size, size_t count, void *unused) {
    (void)unused;
    size_t n = size * count;
    if (n > SIZE_MAX - output.len) return 0;
    if (output.len + n > output.cap) {
        size_t cap = output.len + n;
        if (cap < SIZE_MAX / 2) cap *= 2;
        char *next = realloc(output.p, cap);
        if (!next) return 0;
        output.p = next;
        output.cap = cap;
    }
    if (n) memcpy(output.p + output.len, p, n);
    output.len += n;
    return n;
}
uint64_t mesh_size(void) { return output.len; }
void mesh_take(void *p, size_t n) {
    if (n && n == output.len) memcpy(p, output.p, n);
    free(output.p);
    output = (struct buffer){0};
}
void mesh_read(const char *p, size_t n, bool variable) {
    char *name = strndup(p, n);
    if (!name) return;
    if (variable) {
        char *s = getenv(name);
        if (s) append(s, 1, strlen(s), NULL);
    } else {
        FILE *f = fopen(name, "rb");
        if (f) {
            char buf[8192];
            size_t len;
            while ((len = fread(buf, 1, sizeof buf, f))) append(buf, 1, len, NULL);
            fclose(f);
        }
    }
    free(name);
}
static size_t header(char *s, size_t size, size_t count, void *ptr) {
    size_t n = size * count;
    if (n > 12 && !strncasecmp(s, "Retry-After:", 12)) {
        char *value = strndup(s + 12, n - 12), *end;
        if (!value) return 0;
        double seconds = strtod(value, &end);
        if (end == value || *end && !strchr(" \t\r\n", *end)) {
            time_t date = curl_getdate(value, NULL);
            seconds = date == -1 ? NAN : difftime(date, time(NULL));
        }
        if (isfinite(seconds)) *(double *)ptr = fmax(0, seconds);
        free(value);
    }
    return n;
}
uint64_t mesh_fetch(const char *url, size_t u, const char *key, size_t k,
                    const char *body, size_t n, double seconds, double *retry) {
    CURL *curl = curl_easy_init();
    if (!curl) return 598;
    char *address = strndup(url, u), *auth = NULL;
    struct curl_slist *headers = NULL;
    long code = 598;
    if (!address || asprintf(&auth, "Authorization: Bearer %.*s", (int)k, k ? key : "") < 0) goto done;
    headers = curl_slist_append(NULL, auth);
    if (!headers) goto done;
    if (n) {
        struct curl_slist *next = curl_slist_append(headers, "Content-Type: application/json");
        if (!next) goto done;
        headers = next;
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)n);
    }
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_URL, address);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, (long)ceil(seconds * 1000));
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, append);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, header);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, retry);
    CURLcode error = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    if (error != CURLE_OK) {
        long reason = 0;
        curl_easy_getinfo(curl, CURLINFO_OS_ERRNO, &reason);
        bool local = error == CURLE_COULDNT_RESOLVE_HOST || error == CURLE_COULDNT_RESOLVE_PROXY ||
            reason == EHOSTUNREACH || reason == ENETUNREACH || reason == ENETDOWN || reason == EHOSTDOWN;
        if (code < 300) code = local ? 0 : 598;
        output.len = 0;
        const char *msg = error == CURLE_OPERATION_TIMEDOUT ? "TimeoutError: timed out" : curl_easy_strerror(error);
        append((char *)msg, 1, strlen(msg), NULL);
    }
done:
    curl_easy_cleanup(curl);
    curl_slist_free_all(headers);
    free(address);
    free(auth);
    return code;
}

int32_t mesh_listen(const char *p, size_t n, uint16_t port) {
    if (curl_global_init(CURL_GLOBAL_DEFAULT)) return -1;
    signal(SIGPIPE, SIG_IGN);
    char *name = strndup(p, n), service[8];
    snprintf(service, sizeof service, "%u", port);
    struct addrinfo hints = {.ai_socktype = SOCK_STREAM, .ai_flags = AI_PASSIVE}, *addresses;
    int err = getaddrinfo(n ? name : NULL, service, &hints, &addresses);
    free(name);
    if (err) return -1;
    int fd = -1, yes = 1;
    for (struct addrinfo *a = addresses; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
        if (!bind(fd, a->ai_addr, a->ai_addrlen) && !listen(fd, SOMAXCONN)) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(addresses);
    return fd;
}
int32_t mesh_accept(int32_t fd) {
    int peer;
    do peer = accept(fd, NULL, NULL); while (peer < 0 && errno == EINTR);
    if (peer >= 0) {
        struct timeval idle = {.tv_sec = 5};
        setsockopt(peer, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof idle);
    }
    return peer;
}
void mesh_close(int32_t fd) { close(fd); }
uint64_t mesh_recv(int32_t fd, void *p, size_t n) {
    ssize_t got;
    do got = recv(fd, p, n, 0); while (got < 0 && errno == EINTR);
    return got > 0 ? (uint64_t)got : 0;
}
bool mesh_send(int32_t fd, const char *p, size_t n) {
    while (n) {
        ssize_t sent = send(fd, p, n, 0);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) return false;
        p += sent;
        n -= sent;
    }
    return true;
}
