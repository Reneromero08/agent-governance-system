#ifndef V25_CATMEM_OS_IPC_H
#define V25_CATMEM_OS_IPC_H

/*
 * catmem_os_ipc.h - Pure C11 AF_UNIX + SCM_RIGHTS IPC protocol between `catmemd`
 * (Catalytic Memory OS Daemon) and `libcatmem_os.so` (C ABI + LD_PRELOAD runtime).
 * Zero /dev/shm, zero AVX/AVX2/BMI2, zero external libraries.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#define CAT_IPC_LEASE_INPLACE    1U /* Borrow idle bank inside live BF16 weight slab (true catalytic!) */
#define CAT_IPC_RELEASE_INPLACE  2U /* Release in-place bank lease -> daemon checks SHA-256 restore */
#define CAT_IPC_LEASE_OVERFLOW   3U /* Reclaimable disk-backed MAP_SHARED arena for LD_PRELOAD malloc() */
#define CAT_IPC_RELEASE_OVERFLOW 4U /* Release overflow arena on LD_PRELOAD free() */
#define CAT_IPC_STATUS           5U /* Query daemon live health, crash heals, and BF16 drift counters */
#define CAT_IPC_SHUTDOWN         6U /* Clean daemon shutdown */

typedef struct {
    uint32_t op;
    uint32_t arg_u32;   /* bank_id or lease_id */
    uint64_t size_bytes;
    int32_t  client_pid;
    int32_t  pad;
} CatIpcReq;

typedef struct {
    int32_t  status;    /* 0 = OK, < 0 = error */
    uint32_t lease_id;
    uint32_t bank_id;
    uint32_t has_fd;    /* 1 if SCM_RIGHTS fd attached */
    uint64_t map_bytes;
    uint64_t bank_words;
    /* Telemetry for CAT_IPC_STATUS */
    uint64_t live_bf16_rows;
    uint64_t live_bf16_drift;
    uint64_t live_bf16_nonfinite;
    uint32_t live_bf16_max_reads;
    uint32_t crash_heals;
    uint32_t inplace_leases_ok;
    uint32_t overflow_leases_ok;
    uint32_t slab_sha_ok;
    uint32_t pad2;
} CatIpcResp;

static inline int c25_send_msg_fd(int sock, const void *buf, size_t len, int fd_to_send) {
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    struct iovec iov;
    iov.iov_base = (void *)(uintptr_t)buf;
    iov.iov_len = len;
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } cbuf;

    if (fd_to_send >= 0) {
        memset(&cbuf, 0, sizeof(cbuf));
        msg.msg_control = cbuf.buf;
        msg.msg_controllen = sizeof(cbuf.buf);
        struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cmsg), &fd_to_send, sizeof(int));
    }
    ssize_t r;
    do {
        r = sendmsg(sock, &msg, MSG_NOSIGNAL);
    } while (r < 0 && errno == EINTR);
    return (r == (ssize_t)len) ? 0 : -1;
}

static inline int c25_recv_msg_fd(int sock, void *buf, size_t len, int *fd_out) {
    if (fd_out) *fd_out = -1;
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    struct iovec iov;
    iov.iov_base = buf;
    iov.iov_len = len;
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } cbuf;
    memset(&cbuf, 0, sizeof(cbuf));
    msg.msg_control = cbuf.buf;
    msg.msg_controllen = sizeof(cbuf.buf);

    ssize_t r;
    do {
        r = recvmsg(sock, &msg, MSG_WAITALL);
    } while (r < 0 && errno == EINTR);
    if (r != (ssize_t)len) return -1;

    if (fd_out) {
        struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
        if (cmsg && cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
            cmsg->cmsg_len >= CMSG_LEN(sizeof(int))) {
            int rfd = -1;
            memcpy(&rfd, CMSG_DATA(cmsg), sizeof(int));
            *fd_out = rfd;
        }
    }
    return 0;
}

#endif /* V25_CATMEM_OS_IPC_H */
