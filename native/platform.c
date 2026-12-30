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
#include <sys/stat.h>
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
bool mesh_read(const char *p, size_t n, bool variable) {
    char *name = strndup(p, n);
    if (!name) return false;
    bool ok = true;
    if (variable) {
        char *s = getenv(name);
        if (s) ok = append(s, 1, strlen(s), NULL) == strlen(s);
    } else {
        struct stat st;
        if (stat(name, &st)) {
            ok = errno == ENOENT;
        } else if (S_ISREG(st.st_mode)) {
            FILE *f = fopen(name, "rb");
            ok = f != NULL;
            if (f) {
                char buf[8192];
                size_t len;
                while ((len = fread(buf, 1, sizeof buf, f))) {
                    if (append(buf, 1, len, NULL) != len) { ok = false; break; }
                }
                if (ferror(f)) ok = false;
                fclose(f);
            }
        }
    }
    free(name);
    if (!ok) mesh_take(NULL, 0);
    return ok;
}
static _Thread_local char *phrase;
void mesh_reason(void) {
    if (phrase) append(phrase, 1, strlen(phrase), NULL);
    free(phrase);
    phrase = NULL;
}
static size_t header(char *s, size_t size, size_t count, void *ptr) {
    size_t n = size * count;
    if (n >= 9 && !memcmp(s, "HTTP/", 5)) {
        const char *end = s + n, *p = memchr(s, ' ', n);
        if (p) {
            while (p < end && *p == ' ') ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            while (p < end && *p == ' ') ++p;
            while (end > p && strchr(" \r\n", end[-1])) --end;
            free(phrase);
            phrase = strndup(p, end - p);
        }
    }
    if (n > 12 && !strncasecmp(s, "Retry-After:", 12)) {
        char *value = strndup(s + 12, n - 12), *end;
        if (!value) return 0;
        double seconds = strtod(value, &end);
        while (*end && strchr(" \t\r\n", *end)) ++end;
        if (end == value || *end) {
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
    const char *fields[] = {"Accept:", "Accept-Encoding: identity", "Connection: close",
                            "Expect:", n ? "Content-Type: application/json" : NULL};
    for (int i = 0; i < 5 && fields[i]; ++i) {
        struct curl_slist *next = curl_slist_append(headers, fields[i]);
        if (!next) goto done;
        headers = next;
    }
    if (n) {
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
        char partial[160];
        const char *msg = curl_easy_strerror(error);
        if (error == CURLE_OPERATION_TIMEDOUT) {
            msg = "TimeoutError: timed out";
        } else if (error == CURLE_COULDNT_CONNECT && reason == ECONNREFUSED) {
            snprintf(partial, sizeof partial, "URLError: <urlopen error [Errno %ld] %s>", reason, strerror((int)reason));
            msg = partial;
        } else if (error == CURLE_GOT_NOTHING) {
            msg = "RemoteDisconnected: Remote end closed connection without response";
        } else if (error == CURLE_PARTIAL_FILE) {
            curl_off_t expected = -1;
            curl_easy_getinfo(curl, CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &expected);
            if (expected > (curl_off_t)output.len) {
                snprintf(partial, sizeof partial, "IncompleteRead: IncompleteRead(%zu bytes read, %lld more expected)",
                         output.len, (long long)expected - (long long)output.len);
                msg = partial;
            } else {
                // read1 reports bytes from the unfinished chunk, not previous chunks.
                msg = "IncompleteRead: IncompleteRead(0 bytes read)";
            }
        }
        output.len = 0;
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
    // Only the listener calls this. Workers close their sockets before returning,
    // so they can release descriptors even while the listener is backing off.
    static double next_warning;
    for (;;) {
        int peer = accept(fd, NULL, NULL);
        if (peer >= 0) {
            struct timeval idle = {.tv_sec = 5};
            setsockopt(peer, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof idle);
            return peer;
        }
        int err = errno;
        if (err == EINTR) continue;
        if (err == EBADF || err == EINVAL || err == ENOTSOCK) {
            fprintf(stderr, "listener failed: %s (errno %d)\n", strerror(err), err);
            return -1;
        }
        double t = mesh_clock(true);
        if (t >= next_warning) {
            fprintf(stderr, "accept failed: %s (errno %d); retrying\n", strerror(err), err);
            next_warning = t + 5.0;
        }
        mesh_sleep(0.1);
    }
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
