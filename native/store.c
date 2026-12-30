// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sqlite3.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static sqlite3 *db;

static bool execute(sqlite3 *conn, const char *sql) {
    return sqlite3_exec(conn, sql, NULL, NULL, NULL) == SQLITE_OK;
}

static bool schema(sqlite3 *conn) {
    if (sqlite3_busy_timeout(conn, 5000) != SQLITE_OK ||
        !execute(conn, "PRAGMA journal_mode=WAL; BEGIN IMMEDIATE;"
                       "CREATE TABLE IF NOT EXISTS samples ("
                       "id INTEGER PRIMARY KEY AUTOINCREMENT,model_id TEXT NOT NULL,"
                       "ts REAL NOT NULL,op_class TEXT NOT NULL,source TEXT NOT NULL,"
                       "latency_ms REAL,status TEXT NOT NULL,payload_chars INTEGER,request_id TEXT)"))
        return false;
    // Older databases need this column before the request index can be created.
    if (sqlite3_table_column_metadata(conn, NULL, "samples", "request_id", NULL, NULL,
                                      NULL, NULL, NULL) != SQLITE_OK &&
        !execute(conn, "ALTER TABLE samples ADD COLUMN request_id TEXT"))
        return false;
    return execute(conn,
        "CREATE INDEX IF NOT EXISTS idx_samples_model_ts ON samples(model_id,ts);"
        "CREATE INDEX IF NOT EXISTS idx_samples_request ON samples(request_id);"
        "CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY,provider TEXT NOT NULL,"
        "first_seen REAL NOT NULL,last_seen REAL NOT NULL,eol_at REAL,eol_reason TEXT);"
        "CREATE TABLE IF NOT EXISTS breaker (model_id TEXT PRIMARY KEY,"
        "state TEXT NOT NULL DEFAULT 'healthy',consec_fails INTEGER NOT NULL DEFAULT 0,"
        "cooldown_until REAL NOT NULL DEFAULT 0,cooldown_s REAL NOT NULL DEFAULT 0,"
        "updated_at REAL NOT NULL DEFAULT 0);"
        "CREATE TEMP TABLE catalog (id TEXT PRIMARY KEY,change TEXT); COMMIT");
}

bool mesh_store_init(const char *path, size_t len) {
    if (!len || memchr(path, 0, len)) return false;
    char *file = strndup(path, len);
    if (!file) return false;
    for (char *p = file + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(file, 0700) && errno != EEXIST) {
            free(file);
            return false;
        }
        *p = '/';
    }
    pthread_mutex_lock(&lock);
    sqlite3 *conn = NULL;
    bool ok = sqlite3_open(file, &conn) == SQLITE_OK && schema(conn);
    free(file);
    if (ok) {
        sqlite3_close(db);
        db = conn;
    } else {
        sqlite3_close(conn);
    }
    pthread_mutex_unlock(&lock);
    return ok;
}

// A batch has two text keys, a timestamp and an optional JSON payload. Keep the
// transaction and all SQLITE_STATIC borrows inside this one synchronous call.
typedef struct {
    size_t len;
    unsigned char bytes[];
} Reply;

static Reply no_rows;

Reply *mesh_store_run(const char *sql, size_t len, const char *a, size_t na,
                      const char *b, size_t nb, double ts, const char *data, size_t nd,
                      bool transaction, uint64_t *size) {
    if (!len || len > INT_MAX) return NULL;
    const char *end = sql + len;
    Reply *copy = NULL;
    pthread_mutex_lock(&lock);
    bool ok = db && (!transaction || execute(db, "BEGIN IMMEDIATE"));
    while (ok && sql < end) {
        sqlite3_stmt *stmt = NULL;
        const char *tail;
        ok = sqlite3_prepare_v2(db, sql, (int)(end - sql), &stmt, &tail) == SQLITE_OK;
        if (!ok) break;
        sql = tail;
        if (!stmt) continue;
        int n = sqlite3_bind_parameter_count(stmt);
        ok = (n < 1 || sqlite3_bind_text64(stmt, 1, a ? a : "", na, SQLITE_STATIC, SQLITE_UTF8) == SQLITE_OK) &&
             (n < 2 || sqlite3_bind_text64(stmt, 2, b ? b : "", nb, SQLITE_STATIC, SQLITE_UTF8) == SQLITE_OK) &&
             (n < 3 || sqlite3_bind_double(stmt, 3, ts) == SQLITE_OK) &&
             (n < 4 || sqlite3_bind_text64(stmt, 4, data ? data : "", nd, SQLITE_STATIC, SQLITE_UTF8) == SQLITE_OK);
        if (ok) {
            int rc = sqlite3_step(stmt);
            if (rc == SQLITE_ROW && !copy) {
                const unsigned char *text = sqlite3_column_text(stmt, 0);
                int bytes = sqlite3_column_bytes(stmt, 0);
                if (text && bytes > 0 && (copy = malloc(sizeof(*copy) + bytes))) {
                    copy->len = bytes;
                    memcpy(copy->bytes, text, bytes);
                    rc = sqlite3_step(stmt);
                }
            }
            ok = rc == SQLITE_DONE;
        }
        sqlite3_finalize(stmt);
    }
    if (transaction && db) {
        if (ok) ok = execute(db, "COMMIT");
        if (!ok) execute(db, "ROLLBACK");
    }
    pthread_mutex_unlock(&lock);
    if (!ok) {
        free(copy);
        return NULL;
    }
    *size = copy ? copy->len : 0;
    return copy ? copy : &no_rows;
}

void mesh_store_take(Reply *reply, unsigned char *out, size_t size) {
    if (reply == &no_rows) return;
    if (size == reply->len) memcpy(out, reply->bytes, size);
    free(reply);
}
