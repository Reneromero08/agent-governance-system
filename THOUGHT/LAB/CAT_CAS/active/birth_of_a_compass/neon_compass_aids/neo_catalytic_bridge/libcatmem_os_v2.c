/*
 * libcatmem_os_v2.c -> libcatmem_os_v2.so (Wave 52C Hardened LD_PRELOAD + C Client ABI)
 *
 * Pure portable C11 (-fPIC -shared -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -Werror),
 * zero /dev/shm.
 *
 * Fixes ALL V25 libcatmem_os.c memory-safety and resource-leak defects:
 *   1. Overflow-safe calloc(nmemb, size) using __builtin_mul_overflow (returns NULL + ENOMEM).
 *   2. Zero daemon slot leak when MAX_TRACKED_OVF fills: sends CAT_IPC_RELEASE_OVERFLOW before fail.
 *   3. Safe overflow-checked boot_alloc alignment.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "catmem_os_ipc_v2.h"

static int c52_rpc(const char *sock_path, const CatIpcReqV2 *req, CatIpcRespV2 *resp, int *fd_out) {
    if (!sock_path || !sock_path[0]) return -1;
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -2;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) { close(s); return -2; }
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1U);
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(s);
        return -3;
    }
    if (c52_send_msg_fd(s, req, sizeof(*req), -1) != 0) {
        close(s);
        return -4;
    }
    if (c52_recv_msg_fd(s, resp, sizeof(*resp), fd_out) != 0) {
        close(s);
        return -5;
    }
    close(s);
    return (resp->status == 0) ? 0 : resp->status;
}

int catmem_v2_lease_bank(
    const char *sock_path, uint32_t *bank_id_out, uint64_t *map_bytes_out, void **map_base_out, int *fd_out
) {
    CatIpcReqV2 req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_LEASE_INPLACE;
    req.client_pid = (int32_t)getpid();
    CatIpcRespV2 resp;
    int rfd = -1;
    int rc = c52_rpc(sock_path, &req, &resp, &rfd);
    if (rc != 0 || rfd < 0) {
        if (rfd >= 0) close(rfd);
        return (rc != 0) ? rc : -1;
    }
    void *base = mmap(NULL, (size_t)resp.map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
    if (base == MAP_FAILED) {
        close(rfd);
        return -2;
    }
    *bank_id_out = resp.bank_id;
    *map_bytes_out = resp.map_bytes;
    *map_base_out = base;
    *fd_out = rfd;
    return 0;
}

int catmem_v2_release_bank(const char *sock_path, uint32_t bank_id, void *map_base, uint64_t map_bytes, int fd) {
    if (map_base && map_bytes > 0ULL) munmap(map_base, (size_t)map_bytes);
    if (fd >= 0) close(fd);
    CatIpcReqV2 req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_RELEASE_INPLACE;
    req.arg_u32 = bank_id;
    req.client_pid = (int32_t)getpid();
    CatIpcRespV2 resp;
    return c52_rpc(sock_path, &req, &resp, NULL);
}

int catmem_v2_query_status(const char *sock_path, CatIpcRespV2 *resp_out) {
    CatIpcReqV2 req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_STATUS;
    req.client_pid = (int32_t)getpid();
    return c52_rpc(sock_path, &req, resp_out, NULL);
}

int catmem_v2_shutdown(const char *sock_path, CatIpcRespV2 *resp_out) {
    CatIpcReqV2 req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_SHUTDOWN;
    req.client_pid = (int32_t)getpid();
    return c52_rpc(sock_path, &req, resp_out, NULL);
}

/* =========================================================================
 * PART 2: HARDENED LD_PRELOAD ALLOCATOR
 * ========================================================================= */
#define PRELOAD_MIN_BYTES (2ULL * 1024ULL * 1024ULL)
#define MAX_TRACKED_OVF   64U

typedef struct {
    void    *ptr;
    size_t   len;
    uint32_t lease_id;
    int      fd;
} TrackedOvfV2;

static void *(*real_malloc)(size_t) = NULL;
static void *(*real_calloc)(size_t, size_t) = NULL;
static void *(*real_realloc)(void *, size_t) = NULL;
static void  (*real_free)(void *) = NULL;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static TrackedOvfV2 g_tracked[MAX_TRACKED_OVF];
static int g_init_state = 0;
static char g_boot_buf[65536];
static size_t g_boot_pos = 0U;

static void preload_init(void) {
    if (g_init_state == 2) return;
    g_init_state = 1;
    real_malloc  = (void *(*)(size_t))(uintptr_t)dlsym(RTLD_NEXT, "malloc");
    real_calloc  = (void *(*)(size_t, size_t))(uintptr_t)dlsym(RTLD_NEXT, "calloc");
    real_realloc = (void *(*)(void *, size_t))(uintptr_t)dlsym(RTLD_NEXT, "realloc");
    real_free    = (void (*)(void *))(uintptr_t)dlsym(RTLD_NEXT, "free");
    g_init_state = 2;
}

static void *boot_alloc(size_t sz) {
    if (sz > sizeof(g_boot_buf) - 16U) return NULL;
    size_t aligned = (sz + 15U) & ~(size_t)15U;
    if (aligned > sizeof(g_boot_buf) - g_boot_pos) return NULL;
    void *p = &g_boot_buf[g_boot_pos];
    g_boot_pos += aligned;
    return p;
}

static int is_boot_ptr(const void *p) {
    const char *cp = (const char *)p;
    return (cp >= g_boot_buf && cp < g_boot_buf + sizeof(g_boot_buf));
}

static void release_overflow_remote(const char *sock, uint32_t lease_id) {
    if (!sock || !sock[0]) return;
    CatIpcReqV2 req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_RELEASE_OVERFLOW;
    req.arg_u32 = lease_id;
    req.client_pid = (int32_t)getpid();
    CatIpcRespV2 resp;
    (void)c52_rpc(sock, &req, &resp, NULL);
}

static void *try_catmem_overflow_alloc(size_t sz) {
    const char *sock = getenv("CATMEM_PRELOAD_SOCK");
    if (!sock || !sock[0] || sz < PRELOAD_MIN_BYTES || (uint64_t)sz > CAT_MAX_OVF_BYTES) return NULL;

    CatIpcReqV2 req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_LEASE_OVERFLOW;
    req.size_bytes = (uint64_t)sz;
    req.client_pid = (int32_t)getpid();
    CatIpcRespV2 resp;
    int rfd = -1;
    if (c52_rpc(sock, &req, &resp, &rfd) != 0 || rfd < 0) {
        if (rfd >= 0) close(rfd);
        return NULL;
    }
    void *p = mmap(NULL, (size_t)resp.map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
    if (p == MAP_FAILED) {
        close(rfd);
        release_overflow_remote(sock, resp.lease_id);
        return NULL;
    }
    pthread_mutex_lock(&g_lock);
    int stored = 0;
    for (uint32_t i = 0U; i < MAX_TRACKED_OVF; i++) {
        if (!g_tracked[i].ptr) {
            g_tracked[i].ptr = p;
            g_tracked[i].len = (size_t)resp.map_bytes;
            g_tracked[i].lease_id = resp.lease_id;
            g_tracked[i].fd = rfd;
            stored = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    if (!stored) {
        /* Release daemon lease immediately so no daemon slot/file leaks! */
        munmap(p, (size_t)resp.map_bytes);
        close(rfd);
        release_overflow_remote(sock, resp.lease_id);
        return NULL;
    }
    return p;
}

void *malloc(size_t sz) {
    if (g_init_state == 1) return boot_alloc(sz);
    if (g_init_state == 0) preload_init();
    if (sz >= PRELOAD_MIN_BYTES) {
        void *p = try_catmem_overflow_alloc(sz);
        if (p) return p;
    }
    return real_malloc(sz);
}

void *calloc(size_t nmemb, size_t size) {
    size_t total = 0U;
    if (__builtin_mul_overflow(nmemb, size, &total)) {
        errno = ENOMEM;
        return NULL;
    }
    if (g_init_state == 1) {
        void *p = boot_alloc(total);
        if (p) memset(p, 0, total);
        return p;
    }
    if (g_init_state == 0) preload_init();
    if (total >= PRELOAD_MIN_BYTES) {
        void *p = try_catmem_overflow_alloc(total);
        if (p) return p; /* freshly ftruncated file is already zero-filled */
    }
    return real_calloc(nmemb, size);
}

void free(void *ptr) {
    if (!ptr || is_boot_ptr(ptr)) return;
    if (g_init_state == 0) preload_init();

    TrackedOvfV2 found;
    memset(&found, 0, sizeof(found));
    pthread_mutex_lock(&g_lock);
    for (uint32_t i = 0U; i < MAX_TRACKED_OVF; i++) {
        if (g_tracked[i].ptr == ptr) {
            found = g_tracked[i];
            g_tracked[i].ptr = NULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);

    if (found.ptr) {
        munmap(found.ptr, found.len);
        close(found.fd);
        release_overflow_remote(getenv("CATMEM_PRELOAD_SOCK"), found.lease_id);
        return;
    }
    real_free(ptr);
}

void *realloc(void *ptr, size_t sz) {
    if (g_init_state == 0) preload_init();
    if (!ptr) return malloc(sz);
    if (sz == 0U) { free(ptr); return NULL; }
    if (is_boot_ptr(ptr)) {
        void *np = real_malloc(sz);
        if (np) memcpy(np, ptr, sz);
        return np;
    }
    size_t old_len = 0U;
    pthread_mutex_lock(&g_lock);
    for (uint32_t i = 0U; i < MAX_TRACKED_OVF; i++) {
        if (g_tracked[i].ptr == ptr) { old_len = g_tracked[i].len; break; }
    }
    pthread_mutex_unlock(&g_lock);
    if (old_len > 0U) {
        void *np = malloc(sz);
        if (!np) return NULL;
        memcpy(np, ptr, (sz < old_len) ? sz : old_len);
        free(ptr);
        return np;
    }
    return real_realloc(ptr, sz);
}
