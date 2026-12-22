#ifndef CATMEM_OS_IPC_V2_H
#define CATMEM_OS_IPC_V2_H

/*
 * catmem_os_ipc_v2.h - Hardened AF_UNIX + SCM_RIGHTS + SO_PEERCRED IPC protocol (Wave 52C)
 * Pure C11, zero /dev/shm, zero AVX/AVX2/BMI1/BMI2.
 *
 * Security upgrades over V25 catmem_os_ipc.h:
 *   - Kernel-authenticated peer credentials (SO_PEERCRED uid/pid); client_pid field is advisory only.
 *   - Explicit overflow/size cap CAT_MAX_OVF_BYTES (256 MiB) preventing align4096 wrap & disk DoS.
 *   - Dedicated fail-closed security error codes (-10 UID, -11 cross-PID, -12 shutdown auth, -13 size).
 *   - Telemetry counters for dead-PID overflow reclaims (`ovf_reclaims`) and rejected spoof/auth ops.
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

#define CAT_MAX_OVF_BYTES        (256ULL * 1024ULL * 1024ULL) /* 256 MiB per overflow arena */

/* Fail-closed security / validation error codes */
#define CAT_ERR_UID_MISMATCH     (-10)
#define CAT_ERR_PID_UNAUTHORIZED (-11)
#define CAT_ERR_SHUTDOWN_DENIED  (-12)
#define CAT_ERR_BAD_SIZE         (-13)
#define CAT_ERR_PEERCRED_FAILED  (-14)

typedef struct {
    uint32_t op;
    uint32_t arg_u32;   /* bank_id or lease_id */
    uint64_t size_bytes;
    int32_t  client_pid; /* advisory only; daemon authenticates via SO_PEERCRED */
    int32_t  pad;
} CatIpcReqV2;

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
    uint32_t inplace_leases_ok;
    uint32_t overflow_leases_ok;
    uint32_t ovf_reclaims;
    uint32_t auth_rejects;
    uint32_t slab_sha_ok;
    uint32_t pad2;
} CatIpcRespV2;

static inline int c52_send_msg_fd(int sock, const void *buf, size_t len, int fd_to_send) {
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

static inline int c52_recv_msg_fd(int sock, void *buf, size_t len, int *fd_out) {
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

#endif /* CATMEM_OS_IPC_V2_H */
