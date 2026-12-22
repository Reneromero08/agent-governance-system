/*
 * libcatmem_os_v2.c -> libcatmem_os_v2.so (Hardened V27 Zero-AVX Runtime).
 *
 * Closes Neon Wave 51A catches in libcatmem_os.c:
 *   - Strict calloc(nmemb, size) overflow check (`size > SIZE_MAX / nmemb -> ENOMEM`).
 *   - Full MAX_TRACKED_OVF table rolls back the daemon overflow lease cleanly (zero slot leak).
 *   - Clean C ABI + transparent LD_PRELOAD allocator, zero /dev/shm, zero AVX/AVX2/BMI1/BMI2.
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

#include "catmem_os_v2_ipc.h"

static int c27_rpc(const char *sock_path, const CatV27IpcReq *req, CatV27IpcResp *resp, int *fd_out) {
    if (!sock_path || !sock_path[0]) return -1;
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -2;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1U);
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(s);
        return -3;
    }
    if (c27_send_msg_fd(s, req, sizeof(*req), -1) != 0) {
        close(s);
        return -4;
    }
    if (c27_recv_msg_fd(s, resp, sizeof(*resp), fd_out) != 0) {
        close(s);
        return -5;
    }
    close(s);
    return (resp->status == 0) ? 0 : resp->status;
}

int catmem27_raw_rpc(const char *sock_path, const CatV27IpcReq *req, CatV27IpcResp *resp, int *fd_out) {
    return c27_rpc(sock_path, req, resp, fd_out);
}

int catmem27_lease_bank(const char *sock_path, uint32_t *bank_id_out, uint64_t *map_bytes_out, void **map_base_out, int *fd_out) {
    CatV27IpcReq req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_LEASE_INPLACE;
    req.claimed_pid = (int32_t)getpid();
    CatV27IpcResp resp;
    int rfd = -1;
    int rc = c27_rpc(sock_path, &req, &resp, &rfd);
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

int catmem27_release_bank(const char *sock_path, uint32_t bank_id, void *map_base, uint64_t map_bytes, int fd) {
    if (map_base && map_bytes > 0ULL) munmap(map_base, (size_t)map_bytes);
    if (fd >= 0) close(fd);
    CatV27IpcReq req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_RELEASE_INPLACE;
    req.arg_u32 = bank_id;
    req.claimed_pid = (int32_t)getpid();
    CatV27IpcResp resp;
    return c27_rpc(sock_path, &req, &resp, NULL);
}

int catmem27_query_status(const char *sock_path, CatV27IpcResp *resp_out) {
    CatV27IpcReq req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_STATUS;
    req.claimed_pid = (int32_t)getpid();
    return c27_rpc(sock_path, &req, resp_out, NULL);
}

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
    if (g_boot_pos + aligned > sizeof(g_boot_buf)) return NULL;
    void *p = &g_boot_buf[g_boot_pos];
    g_boot_pos += aligned;
    return p;
}

static int is_boot_ptr(const void *p) {
    const char *cp = (const char *)p;
    return (cp >= g_boot_buf && cp < g_boot_buf + sizeof(g_boot_buf));
}

static void send_ovf_release(const char *sock, uint32_t lease_id) {
    CatV27IpcReq req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_RELEASE_OVERFLOW;
    req.arg_u32 = lease_id;
    req.claimed_pid = (int32_t)getpid();
    CatV27IpcResp resp;
    c27_rpc(sock, &req, &resp, NULL);
}

static void *try_catmem_overflow_alloc(size_t sz) {
    const char *sock = getenv("CATMEM_PRELOAD_SOCK");
    if (!sock || !sock[0] || sz < PRELOAD_MIN_BYTES || sz > CAT_IPC_MAX_OVF_BYTES) return NULL;

    CatV27IpcReq req;
    memset(&req, 0, sizeof(req));
    req.op = CAT_IPC_LEASE_OVERFLOW;
    req.size_bytes = (uint64_t)sz;
    req.claimed_pid = (int32_t)getpid();
    CatV27IpcResp resp;
    int rfd = -1;
    if (c27_rpc(sock, &req, &resp, &rfd) != 0 || rfd < 0) {
        if (rfd >= 0) close(rfd);
        return NULL;
    }
    void *p = mmap(NULL, (size_t)resp.map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
    if (p == MAP_FAILED) {
        close(rfd);
        send_ovf_release(sock, resp.lease_id); /* Roll back daemon slot on mmap fail! */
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
        munmap(p, (size_t)resp.map_bytes);
        close(rfd);
        send_ovf_release(sock, resp.lease_id); /* Wave 51A catch: release daemon slot if table full! */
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
    /* Wave 51A catch: strict multiplication overflow check BEFORE allocating! */
    if (nmemb != 0U && size > SIZE_MAX / nmemb) {
        errno = ENOMEM;
        return NULL;
    }
    size_t total = nmemb * size;
    if (g_init_state == 1) {
        void *p = boot_alloc(total);
        if (p) memset(p, 0, total);
        return p;
    }
    if (g_init_state == 0) preload_init();
    if (total >= PRELOAD_MIN_BYTES) {
        void *p = try_catmem_overflow_alloc(total);
        if (p) return p;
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
        const char *sock = getenv("CATMEM_PRELOAD_SOCK");
        if (sock && sock[0]) send_ovf_release(sock, found.lease_id);
        return;
    }
    real_free(ptr);
}

void *realloc(void *ptr, size_t sz) {
    if (g_init_state == 0) preload_init();
    if (!ptr) return malloc(sz);
    if (sz == 0U) { free(ptr); return NULL; }

    size_t old_len = 0U;
    pthread_mutex_lock(&g_lock);
    for (uint32_t i = 0U; i < MAX_TRACKED_OVF; i++) {
        if (g_tracked[i].ptr == ptr) { old_len = g_tracked[i].len; break; }
    }
    pthread_mutex_unlock(&g_lock);

    if (old_len > 0U) {
        void *np = malloc(sz);
        if (!np) return NULL;
        memcpy(np, ptr, (old_len < sz) ? old_len : sz);
        free(ptr);
        return np;
    }
    return real_realloc(ptr, sz);
}
