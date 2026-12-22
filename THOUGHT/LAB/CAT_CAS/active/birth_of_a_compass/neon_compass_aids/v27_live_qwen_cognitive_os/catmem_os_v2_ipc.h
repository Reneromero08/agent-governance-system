#ifndef V27_CATMEM_OS_V2_IPC_H
#define V27_CATMEM_OS_V2_IPC_H

/*
 * catmem_os_v2_ipc.h - Hardened V27 AF_UNIX + SCM_RIGHTS + SO_PEERCRED IPC Protocol.
 * Closes all Neon Wave 51A security/robustness catches:
 *   - Kernel-authenticated peer credentials (`SO_PEERCRED`: `ucred.pid`, `ucred.uid`).
 *   - Strict overflow cap (`CAT_IPC_MAX_OVF_BYTES = 256 MiB`) preventing uint64 wrap.
 *   - Owner-verified RELEASE / SHUTDOWN (`CAT_IPC_ERR_EPERM = -5`).
 * Zero /dev/shm, zero AVX/AVX2/BMI1/BMI2, zero external dependencies.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#define CAT_IPC_LEASE_INPLACE    1U
#define CAT_IPC_RELEASE_INPLACE  2U
#define CAT_IPC_LEASE_OVERFLOW   3U
#define CAT_IPC_RELEASE_OVERFLOW 4U
#define CAT_IPC_STATUS           5U
#define CAT_IPC_SHUTDOWN         6U

#define CAT_IPC_MAX_OVF_BYTES    (256ULL * 1024ULL * 1024ULL)

#define CAT_IPC_ERR_GENERIC      (-1)
#define CAT_IPC_ERR_DIRTY        (-2)
#define CAT_IPC_ERR_IO           (-3)
#define CAT_IPC_ERR_BADOP        (-4)
#define CAT_IPC_ERR_EPERM        (-5)

typedef struct {
    uint32_t op;
    uint32_t arg_u32;   /* bank_id or lease_id */
    uint64_t size_bytes;
    int32_t  claimed_pid; /* Untrusted hint only; daemon enforces SO_PEERCRED ucred.pid! */
    int32_t  pad;
} CatV27IpcReq;

typedef struct {
    int32_t  status;
    uint32_t lease_id;
    uint32_t bank_id;
    uint32_t has_fd;
    uint64_t map_bytes;
    uint64_t bank_words;
    uint64_t live_bf16_rows;
    uint64_t live_bf16_drift;
    uint64_t live_bf16_nonfinite;
    uint32_t live_bf16_max_reads;
    uint32_t crash_heals;
    uint32_t ovf_reaped;
    uint32_t eperm_rejects;
    uint32_t inplace_leases_ok;
    uint32_t overflow_leases_ok;
    uint32_t slab_sha_ok;
    uint32_t active_ovf_count;
} CatV27IpcResp;

_Static_assert(sizeof(CatV27IpcReq) == 24U, "CatV27IpcReq size mismatch");
_Static_assert(sizeof(CatV27IpcResp) == 88U, "CatV27IpcResp size mismatch");

static inline int c27_get_peer_cred(int sock, int32_t *pid_out, uint32_t *uid_out) {
    struct ucred uc;
    socklen_t len = (socklen_t)sizeof(uc);
    memset(&uc, 0, sizeof(uc));
    if (getsockopt(sock, SOL_SOCKET, SO_PEERCRED, &uc, &len) != 0) return -1;
    if (uc.pid <= 0) return -1;
    if (pid_out) *pid_out = (int32_t)uc.pid;
    if (uid_out) *uid_out = (uint32_t)uc.uid;
    return 0;
}

static inline int c27_send_msg_fd(int sock, const void *buf, size_t len, int fd_to_send) {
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

static inline int c27_recv_msg_fd(int sock, void *buf, size_t len, int *fd_out) {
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

#endif /* V27_CATMEM_OS_V2_IPC_H */
