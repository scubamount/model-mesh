// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static pthread_mutex_t audit_lock = PTHREAD_MUTEX_INITIALIZER;

static bool make_parents(char *path) {
    for (char *p = path + 1; *p; ++p) {
        if (*p != '/') continue;
        *p = 0;
        bool ok = mkdir(path, 0700) == 0 || errno == EEXIST;
        *p = '/';
        if (!ok) return false;
    }
    return true;
}

static bool append_record(const char *path, const char *backup, uint64_t threshold,
                          const uint8_t *line, size_t size) {
    struct stat st;
    if (stat(path, &st) == 0) {
        if (!S_ISREG(st.st_mode)) return false;
        if (threshold && (uint64_t)st.st_size > threshold && rename(path, backup)) return false;
    } else {
        if (errno != ENOENT) return false;
        char *copy = strdup(path);
        if (!copy) return false;
        bool ok = make_parents(copy);
        free(copy);
        if (!ok) return false;
    }
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    while (size) {
        ssize_t n = write(fd, line, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        line += n;
        size -= (size_t)n;
    }
    return close(fd) == 0 && !size;
}

bool mesh_audit_append(const char *path, const char *backup, uint64_t threshold,
                       const uint8_t *line, size_t size) {
    pthread_mutex_lock(&audit_lock);
    bool ok = append_record(path, backup, threshold, line, size);
    pthread_mutex_unlock(&audit_lock);
    return ok;
}

typedef struct {
    FILE *file[2];
    off_t remaining[2];
    int current;
    char *line;
    size_t capacity, pending;
} AuditReader;

// Pin both generations and their lengths under the writer lock, not the scan itself.
AuditReader *mesh_audit_open(const char *path, const char *backup) {
    AuditReader *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    pthread_mutex_lock(&audit_lock);
    for (int i = *backup ? 0 : 1; i < 2; ++i) {
        int fd = open(i ? path : backup, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0) continue;
        struct stat st;
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || !(r->file[i] = fdopen(fd, "r"))) {
            close(fd);
            continue;
        }
        r->remaining[i] = st.st_size;
    }
    pthread_mutex_unlock(&audit_lock);
    if (r->file[0] || r->file[1]) return r;
    free(r);
    return NULL;
}

// A short buffer reports the required length and leaves the line pending.
uint64_t mesh_audit_next(AuditReader *r, uint8_t *out, size_t size) {
    while (!r->pending && r->current < 2) {
        int i = r->current;
        if (r->remaining[i] > 0) {
            ssize_t n = getline(&r->line, &r->capacity, r->file[i]);
            if (n > 0) {
                if (n > r->remaining[i]) n = r->remaining[i];
                r->remaining[i] -= n;
                r->pending = (size_t)n;
                break;
            }
        }
        ++r->current;
    }
    size_t n = r->pending;
    if (n && n <= size) {
        memcpy(out, r->line, n);
        r->pending = 0;
    }
    return n;
}

void mesh_audit_close(AuditReader *r) {
    for (int i = 0; i < 2; ++i) if (r->file[i]) fclose(r->file[i]);
    free(r->line);
    free(r);
}
