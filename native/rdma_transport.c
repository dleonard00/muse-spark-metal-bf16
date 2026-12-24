#include "rdma_transport.h"

#include <arpa/inet.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <mach/mach_time.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define MAX_RAILS RDMA_MAX_RAILS
#define CQ_ENTRIES 128
#define MAX_WR 32
// 3 MiB/rail x 4 rails = 12 MiB in 1 WQE/rail -> 64.35 GB/s wire saturation, <= 3.5 MiB/rail RECV cap!
#define WIRE_CHUNK_BYTES (3u * 1024u * 1024u)
#define DUAL_RAIL_THRESHOLD RDMA_DUAL_RAIL_THRESHOLD
#define CTRL_MSG_BYTES 64u
#define CTRL_RX_SLOTS 4u
#define WR_TAG_MASK (0xFULL << 60)
#define WR_TAG_SEND (1ULL << 60)
#define WR_TAG_RECV (2ULL << 60)

static uint64_t monotonic_ns(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return mach_absolute_time() * tb.numer / tb.denom;
}

typedef struct {
    int lid;
    int qpn;
    int psn;
    int sgid_index;
    union ibv_gid gid;
} PeerDest;

typedef struct {
    char name[64];
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    struct ibv_mr* mr_send;
    struct ibv_mr* mr_recv;
    PeerDest local;
    PeerDest remote;
} Rail;

typedef struct {
    void* handle;
    struct ibv_device** (*get_device_list)(int*);
    const char* (*get_device_name)(struct ibv_device*);
    uint64_t (*get_device_guid)(struct ibv_device*);
    struct ibv_context* (*open_device)(struct ibv_device*);
    void (*free_device_list)(struct ibv_device**);
    int (*close_device)(struct ibv_context*);
    struct ibv_pd* (*alloc_pd)(struct ibv_context*);
    int (*dealloc_pd)(struct ibv_pd*);
    struct ibv_cq* (*create_cq)(struct ibv_context*, int, void*, struct ibv_comp_channel*, int);
    int (*destroy_cq)(struct ibv_cq*);
    struct ibv_qp* (*create_qp)(struct ibv_pd*, struct ibv_qp_init_attr*);
    int (*destroy_qp)(struct ibv_qp*);
    int (*query_port)(struct ibv_context*, uint8_t, struct ibv_port_attr*);
    int (*query_gid)(struct ibv_context*, uint8_t, int, union ibv_gid*);
    int (*modify_qp)(struct ibv_qp*, struct ibv_qp_attr*, int);
    struct ibv_mr* (*reg_mr)(struct ibv_pd*, void*, size_t, int);
    int (*dereg_mr)(struct ibv_mr*);
} IbvApi;

struct RdmaContext {
    IbvApi api;
    int rank;
    int world_size;
    int num_rails;
    int tcp_fd;
    int watchdog_fd;
    uint32_t poll_timeout_ms;
    uint8_t small_rail_cursor;
    Rail rails[MAX_RAILS];

    // Isolated control QP for 64-byte rendezvous barrier & LIFO teardown safety.
    struct ibv_context* ctrl_ctx;
    struct ibv_pd* ctrl_pd;
    struct ibv_cq* ctrl_cq;
    struct ibv_qp* ctrl_qp;
    struct ibv_mr* mr_ctrl_s;
    struct ibv_mr* mr_ctrl_r;
    PeerDest ctrl_local;
    PeerDest ctrl_remote;

    void* send_buf;
    void* recv_buf;
    void* ctrl_send_buf;
    void* ctrl_recv_buf;
    size_t slot_bytes;
    uint32_t pending_ctrl_recvs;

    // Telemetry counters
    _Atomic uint64_t per_rail_bytes_sent[MAX_RAILS];
    _Atomic uint64_t per_rail_bytes_recv[MAX_RAILS];
    _Atomic uint64_t rdma_allreduce_ops;
    _Atomic uint64_t rdma_allreduce_ns_total;
    _Atomic uint64_t rdma_barrier_ops;
    _Atomic uint64_t timeouts;

    // Coordinator liveness watchdog
    pthread_t watchdog_thread;
    int watchdog_started;
    _Atomic int stop_watchdog;
    _Atomic int peer_dead;
    RdmaPeerDeadCb peer_dead_cb;
    void* peer_dead_arg;

    // Dual-Size Zero-Barrier Ping-Pong Streamed RDMA state (Slot 0 = offset 0, Slot 1 = offset slot_bytes/2)
    size_t stream_nbytes[2];
    int stream_rails[2];
    int stream_rail_base[2];
    int stream_expected[2];
    int stream_done[2];
};

static int load_ibv_api(IbvApi* api) {
    memset(api, 0, sizeof(*api));
    api->handle = dlopen("/usr/lib/librdma.dylib", RTLD_NOW | RTLD_GLOBAL);
    if (!api->handle) {
        api->handle = dlopen("librdma.dylib", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!api->handle) {
        fprintf(stderr, "[rdma] dlopen(librdma.dylib) failed: %s\n", dlerror());
        return -1;
    }
#define SYM(field, symname)                                                   \
    do {                                                                      \
        *(void**)(&api->field) = dlsym(api->handle, #symname);                \
        if (!api->field) {                                                    \
            fprintf(stderr, "[rdma] dlsym(%s) failed: %s\n", #symname, dlerror()); \
            return -1;                                                        \
        }                                                                     \
    } while (0)
    SYM(get_device_list, ibv_get_device_list);
    SYM(get_device_name, ibv_get_device_name);
    SYM(open_device, ibv_open_device);
    SYM(free_device_list, ibv_free_device_list);
    SYM(close_device, ibv_close_device);
    SYM(alloc_pd, ibv_alloc_pd);
    SYM(dealloc_pd, ibv_dealloc_pd);
    SYM(create_cq, ibv_create_cq);
    SYM(destroy_cq, ibv_destroy_cq);
    SYM(create_qp, ibv_create_qp);
    SYM(destroy_qp, ibv_destroy_qp);
    SYM(query_port, ibv_query_port);
    SYM(query_gid, ibv_query_gid);
    SYM(modify_qp, ibv_modify_qp);
    SYM(reg_mr, ibv_reg_mr);
    SYM(dereg_mr, ibv_dereg_mr);
#undef SYM
    *(void**)(&api->get_device_guid) = dlsym(api->handle, "ibv_get_device_guid");
    return 0;
}

static int is_ipv4_mapped_gid(const union ibv_gid* g, char* out_ip, size_t out_len) {
    uint64_t lo = 0;
    uint16_t hi1 = 0, hi2 = 0;
    memcpy(&lo, &g->raw[0], 8);
    memcpy(&hi1, &g->raw[8], 2);
    memcpy(&hi2, &g->raw[10], 2);
    if (lo == 0 && hi1 == 0 && hi2 == 0xffff) {
        if (out_ip && out_len > 0) {
            snprintf(out_ip, out_len, "%u.%u.%u.%u",
                     g->raw[12], g->raw[13], g->raw[14], g->raw[15]);
        }
        return 1;
    }
    return 0;
}

int rdma_discover_devices(RdmaDeviceInfo* out_devs, int max_devs) {
    if (!out_devs || max_devs <= 0) return RDMA_ERR_INVALID;
    IbvApi api;
    if (load_ibv_api(&api) != 0) return RDMA_ERR_IO;

    int num_devs = 0;
    struct ibv_device** devs = api.get_device_list(&num_devs);
    if (!devs || num_devs <= 0) return 0;

    int written = 0;
    for (int i = 0; i < num_devs && written < max_devs; i++) {
        RdmaDeviceInfo info;
        memset(&info, 0, sizeof(info));
        info.sgid_index = -1;
        const char* name = api.get_device_name(devs[i]);
        if (name) strncpy(info.name, name, sizeof(info.name) - 1);
        if (api.get_device_guid) info.node_guid = (uint64_t)api.get_device_guid(devs[i]);

        struct ibv_context* ctx = api.open_device(devs[i]);
        if (ctx) {
            struct ibv_port_attr pattr;
            memset(&pattr, 0, sizeof(pattr));
            if (api.query_port(ctx, 1, &pattr) == 0) {
                info.port_state = (uint32_t)pattr.state;
                info.active_mtu = (uint32_t)pattr.active_mtu;
                info.is_active = (pattr.state == IBV_PORT_ACTIVE) ? 1 : 0;
                for (int g = 0; g < pattr.gid_tbl_len; g++) {
                    union ibv_gid gid;
                    if (api.query_gid(ctx, 1, g, &gid) == 0) {
                        if (is_ipv4_mapped_gid(&gid, info.ipv4, sizeof(info.ipv4))) {
                            info.has_ipv4_gid = 1;
                            info.sgid_index = g;
                            break;
                        }
                    }
                }
            }
            api.close_device(ctx);
        }
        out_devs[written++] = info;
    }
    api.free_device_list(devs);
    return written;
}

static void configure_socket_opts(int fd) {
    int yes = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes));
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#ifdef TCP_KEEPALIVE
    int idle = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#endif
#ifdef TCP_KEEPINTVL
    int intvl = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
#endif
#ifdef TCP_KEEPCNT
    int cnt = 2;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
}

static int tcp_send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int tcp_recv_all_watchdog(RdmaContext* ctx, int fd, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    while (len > 0) {
        if (atomic_load_explicit(&ctx->peer_dead, memory_order_acquire)) {
            return RDMA_ERR_PEER_DISCONNECTED;
        }
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "[rdma] tcp_recv_all_watchdog poll failed: errno=%d (%s)\n", errno, strerror(errno));
            return RDMA_ERR_IO;
        }
        if (pr == 0) continue;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            if (!(pfd.revents & POLLIN)) {
                atomic_store_explicit(&ctx->peer_dead, 1, memory_order_release);
                return RDMA_ERR_PEER_DISCONNECTED;
            }
        }
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            atomic_store_explicit(&ctx->peer_dead, 1, memory_order_release);
            return RDMA_ERR_PEER_DISCONNECTED;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return RDMA_OK;
}

static int tcp_recv_all_timeout(int fd, void* buf, size_t len, uint32_t timeout_ms) {
    uint8_t* p = (uint8_t*)buf;
    uint64_t deadline_ns = monotonic_ns() + (uint64_t)timeout_ms * 1000000ULL;
    while (len > 0) {
        uint64_t now = monotonic_ns();
        if (now >= deadline_ns) {
            fprintf(stderr, "[rdma] tcp_recv_all timed out after %u ms\n", timeout_ms);
            return -1;
        }
        uint64_t rem_ms = (deadline_ns - now + 999999ULL) / 1000000ULL;
        int wait_ms = (rem_ms > 2147483647ULL) ? 2147483647 : (int)rem_ms;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) {
            fprintf(stderr, "[rdma] tcp_recv_all timed out after %u ms\n", timeout_ms);
            return -1;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) && !(pfd.revents & POLLIN)) {
            return -1;
        }
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int accept_with_timeout(int srv, uint32_t timeout_ms, const char* label) {
    uint64_t deadline_ns = monotonic_ns() + (uint64_t)timeout_ms * 1000000ULL;
    while (1) {
        uint64_t now = monotonic_ns();
        if (now >= deadline_ns) {
            fprintf(stderr, "[rdma] accept(%s) timed out after %u ms\n", label, timeout_ms);
            return -1;
        }
        uint64_t rem_ms = (deadline_ns - now + 999999ULL) / 1000000ULL;
        int wait_ms = (rem_ms > 2147483647ULL) ? 2147483647 : (int)rem_ms;
        struct pollfd pfd = { .fd = srv, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            perror("[rdma] poll(accept)");
            return -1;
        }
        if (pr == 0) {
            fprintf(stderr, "[rdma] accept(%s) timed out after %u ms\n", label, timeout_ms);
            return -1;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) && !(pfd.revents & POLLIN)) {
            fprintf(stderr, "[rdma] poll(accept %s) error revents=0x%x\n", label, pfd.revents);
            return -1;
        }
        int fd = accept(srv, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED) {
                continue;
            }
            fprintf(stderr, "[rdma] accept(%s) failed: %s\n", label, strerror(errno));
            return -1;
        }
        // Clear O_NONBLOCK on accepted socket (macOS inherits non-blocking flag from listening fd).
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0 && (flags & O_NONBLOCK)) {
            (void)fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
        }
        return fd;
    }
}

static int tcp_bootstrap(int rank, const char* ip, uint16_t port, uint32_t timeout_ms,
                         int* out_tcp_fd, int* out_wd_fd) {
    *out_tcp_fd = -1;
    *out_wd_fd = -1;
    if (timeout_ms == 0) timeout_ms = 30000u;
    if (rank == 0) {
        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { perror("[rdma] socket"); return -1; }
        int yes = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = (ip && ip[0]) ? inet_addr(ip) : INADDR_ANY;
        if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
            perror("[rdma] bind");
            close(srv);
            return -1;
        }
        if (listen(srv, 4) < 0) {
            perror("[rdma] listen");
            close(srv);
            return -1;
        }
        int srv_flags = fcntl(srv, F_GETFL, 0);
        if (srv_flags >= 0) {
            (void)fcntl(srv, F_SETFL, srv_flags | O_NONBLOCK);
        }
        int cli = accept_with_timeout(srv, timeout_ms, "ctrl");
        if (cli < 0) {
            close(srv);
            return -1;
        }
        configure_socket_opts(cli);

        int wd = accept_with_timeout(srv, timeout_ms, "watchdog");
        close(srv);
        if (wd < 0) {
            close(cli);
            return -1;
        }
        configure_socket_opts(wd);
        *out_tcp_fd = cli;
        *out_wd_fd = wd;
        return 0;
    } else {
        uint64_t deadline_ns = monotonic_ns() + (uint64_t)timeout_ms * 1000000ULL;
        int cli = -1;
        while (monotonic_ns() < deadline_ns) {
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) { perror("[rdma] socket"); return -1; }
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            addr.sin_addr.s_addr = inet_addr(ip);
            if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
                configure_socket_opts(fd);
                cli = fd;
                break;
            }
            close(fd);
            usleep(250000);
        }
        if (cli < 0) {
            fprintf(stderr, "[rdma] connect(%s:%u) timed out after %u ms\n", ip, port, timeout_ms);
            return -1;
        }

        uint64_t wd_deadline_ns = monotonic_ns() + (uint64_t)timeout_ms * 1000000ULL;
        int wd = -1;
        while (monotonic_ns() < wd_deadline_ns) {
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) { close(cli); return -1; }
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            addr.sin_addr.s_addr = inet_addr(ip);
            if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
                configure_socket_opts(fd);
                wd = fd;
                break;
            }
            close(fd);
            usleep(50000);
        }
        if (wd < 0) {
            close(cli);
            fprintf(stderr, "[rdma] connect watchdog(%s:%u) failed after %u ms\n", ip, port, timeout_ms);
            return -1;
        }
        *out_tcp_fd = cli;
        *out_wd_fd = wd;
        return 0;
    }
}

static void* watchdog_thread_fn(void* raw) {
    RdmaContext* ctx = (RdmaContext*)raw;
    if (ctx->rank == 0) {
        while (!atomic_load_explicit(&ctx->stop_watchdog, memory_order_acquire)) {
            struct pollfd pfd = { .fd = ctx->watchdog_fd, .events = POLLIN, .revents = 0 };
            int pr = poll(&pfd, 1, 200);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pr == 0) continue;
            uint8_t msg = 0;
            ssize_t n = recv(ctx->watchdog_fd, &msg, 1, 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                atomic_store_explicit(&ctx->peer_dead, 1, memory_order_release);
                break;
            }
            if (msg == 'B') {
                break;
            }
            if (msg == 'P') {
                uint8_t pong = 'Q';
                if (send(ctx->watchdog_fd, &pong, 1, 0) <= 0) {
                    atomic_store_explicit(&ctx->peer_dead, 1, memory_order_release);
                    break;
                }
            }
        }
    } else {
        while (!atomic_load_explicit(&ctx->stop_watchdog, memory_order_acquire)) {
            uint8_t ping = 'P';
            if (send(ctx->watchdog_fd, &ping, 1, 0) <= 0) {
                if (!atomic_load_explicit(&ctx->stop_watchdog, memory_order_acquire)) {
                    atomic_store_explicit(&ctx->peer_dead, 1, memory_order_release);
                    if (ctx->peer_dead_cb) ctx->peer_dead_cb(ctx->peer_dead_arg);
                }
                break;
            }
            struct pollfd pfd = { .fd = ctx->watchdog_fd, .events = POLLIN, .revents = 0 };
            int pr = poll(&pfd, 1, 1500);
            if (atomic_load_explicit(&ctx->stop_watchdog, memory_order_acquire)) break;
            if (pr <= 0) {
                if (pr < 0 && errno == EINTR) continue;
                fprintf(stderr, "[rdma] Coordinator (Rank 0) watchdog timeout/error -> aborting Rank 1 cleanly\n");
                atomic_store_explicit(&ctx->peer_dead, 1, memory_order_release);
                if (ctx->peer_dead_cb) ctx->peer_dead_cb(ctx->peer_dead_arg);
                break;
            }
            uint8_t msg = 0;
            ssize_t n = recv(ctx->watchdog_fd, &msg, 1, 0);
            if (n <= 0 || msg == 'B') {
                if (!atomic_load_explicit(&ctx->stop_watchdog, memory_order_acquire)) {
                    if (msg != 'B') {
                        fprintf(stderr, "[rdma] Coordinator (Rank 0) disconnected -> aborting Rank 1 cleanly\n");
                    }
                    atomic_store_explicit(&ctx->peer_dead, 1, memory_order_release);
                    if (ctx->peer_dead_cb) ctx->peer_dead_cb(ctx->peer_dead_arg);
                }
                break;
            }
            usleep(250000);
        }
    }
    return NULL;
}

static int connect_qp_uc(RdmaContext* r, struct ibv_qp* qp, const PeerDest* local,
                         const PeerDest* remote, const char* label) {
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.rq_psn = (uint32_t)remote->psn;
    attr.dest_qp_num = (uint32_t)remote->qpn;
    attr.ah_attr.dlid = (uint16_t)remote->lid;
    attr.ah_attr.sl = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.is_global = 0;
    if (remote->gid.global.interface_id) {
        attr.ah_attr.is_global = 1;
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.dgid = remote->gid;
        attr.ah_attr.grh.sgid_index = (uint8_t)local->sgid_index;
    }
    int mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
    int st = r->api.modify_qp(qp, &attr, mask);
    if (st != 0) {
        fprintf(stderr, "[rdma] modify_qp(RTR, %s) failed: %d\n", label, st);
        return -1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = (uint32_t)local->psn;
    mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
    st = r->api.modify_qp(qp, &attr, mask);
    if (st != 0) {
        fprintf(stderr, "[rdma] modify_qp(RTS, %s) failed: %d\n", label, st);
        return -1;
    }
    return 0;
}

static inline int qp_post_recv(struct ibv_qp* qp, void* addr, uint32_t len, uint32_t lkey, uint64_t wr_id) {
    struct ibv_sge sge = { .addr = (uint64_t)(uintptr_t)addr, .length = len, .lkey = lkey };
    struct ibv_recv_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    struct ibv_recv_wr* bad = NULL;
    int rc = ibv_post_recv(qp, &wr, &bad);
    if (rc != 0) {
        fprintf(stderr, "[rdma] ibv_post_recv failed: rc=%d errno=%d len=%u wr_id=0x%llx\n",
                rc, errno, len, (unsigned long long)wr_id);
    }
    return rc;
}

static inline int qp_post_send(struct ibv_qp* qp, const void* addr, uint32_t len, uint32_t lkey, uint64_t wr_id) {
    struct ibv_sge sge = { .addr = (uint64_t)(uintptr_t)addr, .length = len, .lkey = lkey };
    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    struct ibv_send_wr* bad = NULL;
    int rc = ibv_post_send(qp, &wr, &bad);
    if (rc != 0) {
        fprintf(stderr, "[rdma] ibv_post_send failed: rc=%d errno=%d len=%u wr_id=0x%llx\n",
                rc, errno, len, (unsigned long long)wr_id);
    }
    return rc;
}

static inline int ctrl_post_rx_slot(RdmaContext* ctx, uint32_t slot) {
    uint8_t* ptr = (uint8_t*)ctx->ctrl_recv_buf + (size_t)slot * CTRL_MSG_BYTES;
    return qp_post_recv(ctx->ctrl_qp, ptr, CTRL_MSG_BYTES, ctx->mr_ctrl_r->lkey, WR_TAG_RECV | (uint64_t)slot);
}

static int check_poll_deadline(RdmaContext* ctx, uint64_t t_start_ns, const char* op_name) {
    if (atomic_load_explicit(&ctx->peer_dead, memory_order_acquire)) {
        return RDMA_ERR_PEER_DISCONNECTED;
    }
    uint64_t elapsed_ms = (monotonic_ns() - t_start_ns) / 1000000ULL;
    if (elapsed_ms >= (uint64_t)ctx->poll_timeout_ms) {
        atomic_fetch_add_explicit(&ctx->timeouts, 1, memory_order_relaxed);
        fprintf(stderr, "[rdma] %s timed out after %u ms (rank=%d)\n",
                op_name, ctx->poll_timeout_ms, ctx->rank);
        return RDMA_ERR_TIMEOUT;
    }
    return RDMA_OK;
}

static int poll_data_rails(RdmaContext* ctx, int n_rails_used, int expected_completions) {
    int done = 0;
    struct ibv_wc wcs[16];
    uint64_t t0 = monotonic_ns();
    uint32_t idle_spins = 0;
    while (done < expected_completions) {
        int got_any = 0;
        for (int i = 0; i < n_rails_used; i++) {
            int n = ibv_poll_cq(ctx->rails[i].cq, 16, wcs);
            if (n < 0) {
                fprintf(stderr, "[rdma] ibv_poll_cq error on %s: %d\n", ctx->rails[i].name, n);
                return RDMA_ERR_WC;
            }
            if (n > 0) got_any = 1;
            for (int k = 0; k < n; k++) {
                if (wcs[k].status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[rdma] WC error on %s: status=%d wr_id=%llu opcode=%d\n",
                            ctx->rails[i].name, wcs[k].status,
                            (unsigned long long)wcs[k].wr_id, wcs[k].opcode);
                    return RDMA_ERR_WC;
                }
            }
            done += n;
        }
        if (!got_any) {
            idle_spins++;
            if ((idle_spins & 1023u) == 0u) {
                int st = check_poll_deadline(ctx, t0, "poll_data_rails");
                if (st != RDMA_OK) return st;
            }
        } else {
            idle_spins = 0;
        }
    }
    return RDMA_OK;
}

static int poll_specific_rail(RdmaContext* ctx, int rail_idx, int expected_completions) {
    int done = 0;
    struct ibv_wc wcs[16];
    uint64_t t0 = monotonic_ns();
    uint32_t idle_spins = 0;
    while (done < expected_completions) {
        int n = ibv_poll_cq(ctx->rails[rail_idx].cq, 16, wcs);
        if (n < 0) {
            fprintf(stderr, "[rdma] ibv_poll_cq error on %s: %d\n", ctx->rails[rail_idx].name, n);
            return RDMA_ERR_WC;
        }
        for (int k = 0; k < n; k++) {
            if (wcs[k].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[rdma] WC error on %s: status=%d wr_id=%llu opcode=%d\n",
                        ctx->rails[rail_idx].name, wcs[k].status,
                        (unsigned long long)wcs[k].wr_id, wcs[k].opcode);
                return RDMA_ERR_WC;
            }
        }
        done += n;
        if (n == 0) {
            idle_spins++;
            if ((idle_spins & 1023u) == 0u) {
                int st = check_poll_deadline(ctx, t0, "poll_specific_rail");
                if (st != RDMA_OK) return st;
            }
        } else {
            idle_spins = 0;
        }
    }
    return RDMA_OK;
}

static int open_rail(RdmaContext* r, Rail* rail, const char* dev_name,
                     struct ibv_device** devs, int num_devs) {
    memset(rail, 0, sizeof(*rail));
    strncpy(rail->name, dev_name, sizeof(rail->name) - 1);

    struct ibv_device* found = NULL;
    for (int i = 0; i < num_devs; i++) {
        if (strcmp(r->api.get_device_name(devs[i]), dev_name) == 0) {
            found = devs[i];
            break;
        }
    }
    if (!found) {
        fprintf(stderr, "[rdma] Device '%s' not found (%d available)\n", dev_name, num_devs);
        return -1;
    }

    rail->ctx = r->api.open_device(found);
    if (!rail->ctx) { fprintf(stderr, "[rdma] open_device(%s) failed\n", dev_name); return -1; }
    rail->pd = r->api.alloc_pd(rail->ctx);
    if (!rail->pd) { fprintf(stderr, "[rdma] alloc_pd(%s) failed\n", dev_name); return -1; }
    rail->cq = r->api.create_cq(rail->ctx, CQ_ENTRIES, NULL, NULL, 0);
    if (!rail->cq) { fprintf(stderr, "[rdma] create_cq(%s) failed\n", dev_name); return -1; }

    struct ibv_qp_init_attr iattr;
    memset(&iattr, 0, sizeof(iattr));
    iattr.qp_context = rail->ctx;
    iattr.send_cq = rail->cq;
    iattr.recv_cq = rail->cq;
    iattr.cap.max_send_wr = MAX_WR;
    iattr.cap.max_recv_wr = MAX_WR;
    iattr.cap.max_send_sge = 1;
    iattr.cap.max_recv_sge = 1;
    iattr.qp_type = IBV_QPT_UC;

    rail->qp = r->api.create_qp(rail->pd, &iattr);
    if (!rail->qp) {
        fprintf(stderr, "[rdma] create_qp(%s) failed: errno=%d (%s)\n", dev_name, errno, strerror(errno));
        return -1;
    }

    struct ibv_port_attr pattr;
    memset(&pattr, 0, sizeof(pattr));
    if (r->api.query_port(rail->ctx, 1, &pattr) != 0) {
        fprintf(stderr, "[rdma] query_port(%s) failed\n", dev_name);
        return -1;
    }
    if (pattr.state != IBV_PORT_ACTIVE) {
        fprintf(stderr, "[rdma] Port 1 on %s is not active (state=%d)\n", dev_name, pattr.state);
        return -1;
    }

    union ibv_gid gid;
    memset(&gid, 0, sizeof(gid));
    int found_gid = 0;
    int sgid_idx = 0;
    for (int i = 0; i < pattr.gid_tbl_len; i++) {
        union ibv_gid tmp;
        if (r->api.query_gid(rail->ctx, 1, i, &tmp) == 0) {
            if (is_ipv4_mapped_gid(&tmp, NULL, 0)) {
                gid = tmp;
                sgid_idx = i;
                found_gid = 1;
                break;
            }
        }
    }
    if (!found_gid) {
        fprintf(stderr, "[rdma] No IPv4-mapped GID on %s (check com.muse-spark.tb-net)\n", dev_name);
        return -1;
    }

    rail->local.lid = pattr.lid;
    rail->local.qpn = (int)rail->qp->qp_num;
    rail->local.psn = 7;
    rail->local.sgid_index = sgid_idx;
    rail->local.gid = gid;

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    rail->mr_send = r->api.reg_mr(rail->pd, r->send_buf, r->slot_bytes, access);
    rail->mr_recv = r->api.reg_mr(rail->pd, r->recv_buf, r->slot_bytes, access);
    if (!rail->mr_send || !rail->mr_recv) {
        fprintf(stderr, "[rdma] reg_mr(%s) failed (errno=%d)\n", dev_name, errno);
        return -1;
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = 1;
    attr.pkey_index = 0;
    attr.qp_access_flags = access;
    int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (r->api.modify_qp(rail->qp, &attr, mask) != 0) {
        fprintf(stderr, "[rdma] modify_qp(INIT, %s) failed\n", dev_name);
        return -1;
    }
    return 0;
}

static int open_ctrl_qp(RdmaContext* r, const char* dev_name,
                        struct ibv_device** devs, int num_devs) {
    Rail* r0 = &r->rails[0];
    struct ibv_device* found = NULL;
    for (int i = 0; i < num_devs; i++) {
        if (strcmp(r->api.get_device_name(devs[i]), dev_name) == 0) {
            found = devs[i];
            break;
        }
    }
    if (!found) { fprintf(stderr, "[rdma] ctrl device '%s' not found\n", dev_name); return -1; }
    r->ctrl_ctx = r->api.open_device(found);
    if (!r->ctrl_ctx) { fprintf(stderr, "[rdma] open_device(ctrl) failed\n"); return -1; }
    r->ctrl_pd = r->api.alloc_pd(r->ctrl_ctx);
    if (!r->ctrl_pd) { fprintf(stderr, "[rdma] alloc_pd(ctrl) failed\n"); return -1; }
    r->ctrl_cq = r->api.create_cq(r->ctrl_ctx, CQ_ENTRIES, NULL, NULL, 0);
    if (!r->ctrl_cq) { fprintf(stderr, "[rdma] create_cq(ctrl) failed\n"); return -1; }

    struct ibv_qp_init_attr iattr;
    memset(&iattr, 0, sizeof(iattr));
    iattr.qp_context = r->ctrl_ctx;
    iattr.send_cq = r->ctrl_cq;
    iattr.recv_cq = r->ctrl_cq;
    iattr.cap.max_send_wr = MAX_WR;
    iattr.cap.max_recv_wr = MAX_WR;
    iattr.cap.max_send_sge = 1;
    iattr.cap.max_recv_sge = 1;
    iattr.qp_type = IBV_QPT_UC;

    r->ctrl_qp = r->api.create_qp(r->ctrl_pd, &iattr);
    if (!r->ctrl_qp) {
        fprintf(stderr, "[rdma] create_qp(ctrl) failed: errno=%d (%s)\n", errno, strerror(errno));
        return -1;
    }

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    size_t ctrl_sz = (size_t)sysconf(_SC_PAGESIZE);
    if (ctrl_sz < 4096) ctrl_sz = 4096;
    r->mr_ctrl_s = r->api.reg_mr(r->ctrl_pd, r->ctrl_send_buf, ctrl_sz, access);
    r->mr_ctrl_r = r->api.reg_mr(r->ctrl_pd, r->ctrl_recv_buf, ctrl_sz, access);
    if (!r->mr_ctrl_s || !r->mr_ctrl_r) {
        fprintf(stderr, "[rdma] reg_mr(ctrl) failed\n");
        return -1;
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = 1;
    attr.pkey_index = 0;
    attr.qp_access_flags = access;
    int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (r->api.modify_qp(r->ctrl_qp, &attr, mask) != 0) {
        fprintf(stderr, "[rdma] modify_qp(INIT, ctrl) failed\n");
        return -1;
    }

    r->ctrl_local = r0->local;
    r->ctrl_local.qpn = (int)r->ctrl_qp->qp_num;
    r->ctrl_local.psn = 19;
    return 0;
}

static int tcp_barrier(RdmaContext* ctx) {
    uint32_t tok = 0xCAFEBABEu;
    uint32_t peer = 0;
    if (ctx->rank == 0) {
        if (tcp_send_all(ctx->tcp_fd, &tok, sizeof(tok)) != 0) return -1;
        if (tcp_recv_all_timeout(ctx->tcp_fd, &peer, sizeof(peer), ctx->poll_timeout_ms) != 0) return -1;
    } else {
        if (tcp_recv_all_timeout(ctx->tcp_fd, &peer, sizeof(peer), ctx->poll_timeout_ms) != 0) return -1;
        if (tcp_send_all(ctx->tcp_fd, &tok, sizeof(tok)) != 0) return -1;
    }
    return (peer == tok) ? 0 : -1;
}

static uint32_t gid_ipv4_host_u32(const union ibv_gid* g) {
    if (!is_ipv4_mapped_gid(g, NULL, 0)) return 0;
    return ((uint32_t)g->raw[12] << 24) |
           ((uint32_t)g->raw[13] << 16) |
           ((uint32_t)g->raw[14] << 8)  |
           ((uint32_t)g->raw[15]);
}

static int parse_requested_rails(const char* dev0, const char* dev1,
                                 char out_names[MAX_RAILS][64]) {
    memset(out_names, 0, sizeof(char) * MAX_RAILS * 64);

    // 1. Comma-separated explicit list in dev0 (e.g. "rdma_en2,rdma_en13,rdma_en3,rdma_en4")
    if (dev0 && strchr(dev0, ',') != NULL) {
        int count = 0;
        const char* p = dev0;
        while (*p && count < MAX_RAILS) {
            while (*p == ' ' || *p == '\t' || *p == ',') p++;
            if (!*p) break;
            const char* start = p;
            while (*p && *p != ',' && *p != ' ' && *p != '\t') p++;
            size_t len = (size_t)(p - start);
            if (len > 0) {
                if (len >= 64) len = 63;
                int dup = 0;
                for (int k = 0; k < count; k++) {
                    if (strncmp(out_names[k], start, len) == 0 && out_names[k][len] == '\0') {
                        dup = 1;
                        break;
                    }
                }
                if (!dup) {
                    memcpy(out_names[count], start, len);
                    out_names[count][len] = '\0';
                    count++;
                }
            }
            while (*p && *p != ',') p++;
            if (*p == ',') p++;
        }
        return count;
    }

    // 2. Auto-discover active IPv4-GID RDMA devices (up to MAX_RAILS = 4, or 1 if dev1 == "none")
    if (!dev0 || !dev0[0] || strcmp(dev0, "auto") == 0) {
        RdmaDeviceInfo discovered[16];
        int nd = rdma_discover_devices(discovered, 16);
        int max_pick = MAX_RAILS;
        if (dev1 && strcmp(dev1, "none") == 0) {
            max_pick = 1;
        } else if (dev1 && dev1[0] && strcmp(dev1, "auto") != 0) {
            max_pick = 2;
        }
        int picked = 0;
        for (int i = 0; i < nd && picked < max_pick; i++) {
            if (discovered[i].is_active && discovered[i].has_ipv4_gid) {
                strncpy(out_names[picked], discovered[i].name, 63);
                picked++;
            }
        }
        if (picked == 0) {
            fprintf(stderr, "[rdma] Auto-discovery found 0 active RDMA devices with IPv4-mapped GIDs\n");
            return 0;
        }
        if (dev1 && dev1[0] && strcmp(dev1, "auto") != 0 && strcmp(dev1, "none") != 0) {
            if (strcmp(out_names[0], dev1) != 0) {
                strncpy(out_names[1], dev1, 63);
                return 2;
            }
            return 1;
        }
        return picked;
    }

    // 3. Explicit dev0 (+ optional dev1 or dev1=="auto")
    strncpy(out_names[0], dev0, 63);
    if (!dev1 || !dev1[0] || strcmp(dev1, "none") == 0) {
        return 1;
    }
    if (strcmp(dev1, "auto") == 0) {
        RdmaDeviceInfo discovered[16];
        int nd = rdma_discover_devices(discovered, 16);
        for (int i = 0; i < nd; i++) {
            if (discovered[i].is_active && discovered[i].has_ipv4_gid &&
                strcmp(discovered[i].name, dev0) != 0) {
                strncpy(out_names[1], discovered[i].name, 63);
                return 2;
            }
        }
        return 1;
    }
    if (strcmp(dev0, dev1) == 0) return 1;
    strncpy(out_names[1], dev1, 63);
    return 2;
}

RdmaContext* rdma_init(int rank, int world_size,
                       const char* bind_or_peer_ip, uint16_t port,
                       const char* dev0, const char* dev1) {
    if (world_size != 2 || (rank != 0 && rank != 1)) {
        fprintf(stderr, "[rdma] Invalid args (rank=%d world=%d)\n", rank, world_size);
        return NULL;
    }

    char req_names[MAX_RAILS][64];
    int n_req = parse_requested_rails(dev0, dev1, req_names);
    if (n_req <= 0 || n_req > MAX_RAILS) {
        return NULL;
    }

    RdmaContext* ctx = (RdmaContext*)calloc(1, sizeof(RdmaContext));
    if (!ctx) return NULL;
    ctx->rank = rank;
    ctx->world_size = world_size;
    ctx->tcp_fd = -1;
    ctx->watchdog_fd = -1;
    ctx->slot_bytes = RDMA_SLOT_BYTES;
    ctx->poll_timeout_ms = 30000; // 30s init/control default

    if (load_ibv_api(&ctx->api) != 0) { rdma_destroy(ctx); return NULL; }

    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t ctrl_sz = page >= 4096 ? page : 4096;
    if (posix_memalign(&ctx->send_buf, page, ctx->slot_bytes) != 0 ||
        posix_memalign(&ctx->recv_buf, page, ctx->slot_bytes) != 0 ||
        posix_memalign(&ctx->ctrl_send_buf, page, ctrl_sz) != 0 ||
        posix_memalign(&ctx->ctrl_recv_buf, page, ctrl_sz) != 0) {
        fprintf(stderr, "[rdma] posix_memalign failed\n");
        rdma_destroy(ctx);
        return NULL;
    }
    memset(ctx->send_buf, 0, ctx->slot_bytes);
    memset(ctx->recv_buf, 0, ctx->slot_bytes);
    memset(ctx->ctrl_send_buf, 0, ctrl_sz);
    memset(ctx->ctrl_recv_buf, 0, ctrl_sz);

    int num_devs = 0;
    struct ibv_device** devs = ctx->api.get_device_list(&num_devs);
    if (!devs || num_devs == 0) {
        fprintf(stderr, "[rdma] No RDMA devices found (is rdma_ctl enabled?)\n");
        rdma_destroy(ctx);
        return NULL;
    }

    for (int i = 0; i < n_req; i++) {
        if (open_rail(ctx, &ctx->rails[i], req_names[i], devs, num_devs) != 0) {
            ctx->api.free_device_list(devs);
            rdma_destroy(ctx);
            return NULL;
        }
        ctx->num_rails++;
    }
    ctx->api.free_device_list(devs);

    uint32_t bootstrap_timeout_ms = ctx->poll_timeout_ms;
    const char* env_to = getenv("RDMA_BOOTSTRAP_TIMEOUT_MS");
    if (env_to && env_to[0]) {
        char* endp = NULL;
        unsigned long parsed = strtoul(env_to, &endp, 10);
        if (endp != env_to && parsed > 0 && parsed <= 600000UL) {
            bootstrap_timeout_ms = (uint32_t)parsed;
        }
    }

    if (tcp_bootstrap(rank, bind_or_peer_ip, port, bootstrap_timeout_ms, &ctx->tcp_fd, &ctx->watchdog_fd) != 0) {
        rdma_destroy(ctx);
        return NULL;
    }

    // Exchange active rail count first so mismatched configurations fail cleanly without hanging.
    uint32_t local_nrails = (uint32_t)ctx->num_rails;
    uint32_t peer_nrails = 0;
    if (rank == 0) {
        if (tcp_send_all(ctx->tcp_fd, &local_nrails, sizeof(local_nrails)) != 0 ||
            tcp_recv_all_timeout(ctx->tcp_fd, &peer_nrails, sizeof(peer_nrails), bootstrap_timeout_ms) != 0) {
            fprintf(stderr, "[rdma] TCP rail-count exchange failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
    } else {
        if (tcp_recv_all_timeout(ctx->tcp_fd, &peer_nrails, sizeof(peer_nrails), bootstrap_timeout_ms) != 0 ||
            tcp_send_all(ctx->tcp_fd, &local_nrails, sizeof(local_nrails)) != 0) {
            fprintf(stderr, "[rdma] TCP rail-count exchange failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
    }
    if (local_nrails != peer_nrails) {
        fprintf(stderr, "[rdma] Rail count mismatch between Rank 0 and Rank 1 (%u vs %u)\n",
                local_nrails, peer_nrails);
        rdma_destroy(ctx);
        return NULL;
    }

    PeerDest local_dests[MAX_RAILS];
    PeerDest remote_dests[MAX_RAILS];
    for (int i = 0; i < ctx->num_rails; i++) local_dests[i] = ctx->rails[i].local;
    size_t rbytes = (size_t)ctx->num_rails * sizeof(PeerDest);
    if (rank == 0) {
        if (tcp_send_all(ctx->tcp_fd, local_dests, rbytes) != 0 ||
            tcp_recv_all_timeout(ctx->tcp_fd, remote_dests, rbytes, bootstrap_timeout_ms) != 0) {
            fprintf(stderr, "[rdma] TCP rail destination exchange failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
    } else {
        if (tcp_recv_all_timeout(ctx->tcp_fd, remote_dests, rbytes, bootstrap_timeout_ms) != 0 ||
            tcp_send_all(ctx->tcp_fd, local_dests, rbytes) != 0) {
            fprintf(stderr, "[rdma] TCP rail destination exchange failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
    }

    // Pair rails by /30 IPv4 subnet so Rank 0 rail[i] and Rank 1 rail[i] always share the same TB5 cable.
    if (rank == 0) {
        int used_remote[MAX_RAILS] = {0};
        for (int i = 0; i < ctx->num_rails; i++) {
            uint32_t lip = gid_ipv4_host_u32(&ctx->rails[i].local.gid);
            int matched = -1;
            if (lip != 0) {
                for (int j = 0; j < ctx->num_rails; j++) {
                    if (used_remote[j]) continue;
                    uint32_t rip = gid_ipv4_host_u32(&remote_dests[j].gid);
                    if (rip != 0 && ((lip & ~3u) == (rip & ~3u))) {
                        matched = j;
                        break;
                    }
                }
            }
            if (matched < 0) {
                for (int j = 0; j < ctx->num_rails; j++) {
                    if (!used_remote[j]) { matched = j; break; }
                }
            }
            used_remote[matched] = 1;
            ctx->rails[i].remote = remote_dests[matched];
        }
    } else {
        Rail orig_rails[MAX_RAILS];
        memcpy(orig_rails, ctx->rails, (size_t)ctx->num_rails * sizeof(Rail));
        int used_local[MAX_RAILS] = {0};
        for (int i = 0; i < ctx->num_rails; i++) {
            uint32_t rip = gid_ipv4_host_u32(&remote_dests[i].gid);
            int matched = -1;
            if (rip != 0) {
                for (int j = 0; j < ctx->num_rails; j++) {
                    if (used_local[j]) continue;
                    uint32_t lip = gid_ipv4_host_u32(&orig_rails[j].local.gid);
                    if (lip != 0 && ((lip & ~3u) == (rip & ~3u))) {
                        matched = j;
                        break;
                    }
                }
            }
            if (matched < 0) {
                for (int j = 0; j < ctx->num_rails; j++) {
                    if (!used_local[j]) { matched = j; break; }
                }
            }
            used_local[matched] = 1;
            ctx->rails[i] = orig_rails[matched];
            ctx->rails[i].remote = remote_dests[i];
        }
    }

    // Open ctrl_qp on rails[0] (now guaranteed to share the exact /30 subnet on both ranks) and exchange ctrl PeerDest.
    {
        int c_ndevs = 0;
        struct ibv_device** c_devs = ctx->api.get_device_list(&c_ndevs);
        if (!c_devs || c_ndevs == 0) {
            fprintf(stderr, "[rdma] get_device_list(ctrl) failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
        int ctrl_rc = open_ctrl_qp(ctx, ctx->rails[0].name, c_devs, c_ndevs);
        ctx->api.free_device_list(c_devs);
        if (ctrl_rc != 0) {
            rdma_destroy(ctx);
            return NULL;
        }
    }

    if (rank == 0) {
        if (tcp_send_all(ctx->tcp_fd, &ctx->ctrl_local, sizeof(PeerDest)) != 0 ||
            tcp_recv_all_timeout(ctx->tcp_fd, &ctx->ctrl_remote, sizeof(PeerDest), bootstrap_timeout_ms) != 0) {
            fprintf(stderr, "[rdma] TCP ctrl_qp destination exchange failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
    } else {
        if (tcp_recv_all_timeout(ctx->tcp_fd, &ctx->ctrl_remote, sizeof(PeerDest), bootstrap_timeout_ms) != 0 ||
            tcp_send_all(ctx->tcp_fd, &ctx->ctrl_local, sizeof(PeerDest)) != 0) {
            fprintf(stderr, "[rdma] TCP ctrl_qp destination exchange failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
    }

    for (int i = 0; i < ctx->num_rails; i++) {
        if (connect_qp_uc(ctx, ctx->rails[i].qp, &ctx->rails[i].local, &ctx->rails[i].remote, ctx->rails[i].name) != 0) {
            rdma_destroy(ctx);
            return NULL;
        }
    }
    if (connect_qp_uc(ctx, ctx->ctrl_qp, &ctx->ctrl_local, &ctx->ctrl_remote, "ctrl_qp") != 0) {
        rdma_destroy(ctx);
        return NULL;
    }

    for (uint32_t s = 0; s < CTRL_RX_SLOTS; s++) {
        if (ctrl_post_rx_slot(ctx, s) != 0) {
            fprintf(stderr, "[rdma] initial ctrl_post_rx_slot(%u) failed\n", s);
            rdma_destroy(ctx);
            return NULL;
        }
    }

    if (tcp_barrier(ctx) != 0 || tcp_barrier(ctx) != 0) {
        fprintf(stderr, "[rdma] Initial TCP barrier failed\n");
        rdma_destroy(ctx);
        return NULL;
    }

    if (rdma_barrier(ctx) != 0) {
        fprintf(stderr, "[rdma] Initial RDMA barrier failed\n");
        rdma_destroy(ctx);
        return NULL;
    }

    // Start Rank 0 / Rank 1 liveness watchdog after handshake succeeds
    if (ctx->watchdog_fd >= 0) {
        if (pthread_create(&ctx->watchdog_thread, NULL, watchdog_thread_fn, ctx) == 0) {
            ctx->watchdog_started = 1;
        }
    }
    ctx->poll_timeout_ms = 10000; // 10s inference step timeout
    return ctx;
}

static void reset_qp_quiet(RdmaContext* ctx, struct ibv_qp* qp) {
    if (!ctx || !qp || !ctx->api.modify_qp) return;
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RESET;
    ctx->api.modify_qp(qp, &attr, IBV_QP_STATE);
}

void rdma_destroy(RdmaContext* ctx) {
    if (!ctx) return;
    atomic_store_explicit(&ctx->stop_watchdog, 1, memory_order_release);
    if (ctx->watchdog_fd >= 0) {
        uint8_t bye = 'B';
        (void)send(ctx->watchdog_fd, &bye, 1, 0);
        shutdown(ctx->watchdog_fd, SHUT_RDWR);
    }
    if (ctx->watchdog_started) {
        pthread_join(ctx->watchdog_thread, NULL);
        ctx->watchdog_started = 0;
    }
    if (ctx->watchdog_fd >= 0) {
        close(ctx->watchdog_fd);
        ctx->watchdog_fd = -1;
    }
    if (ctx->tcp_fd >= 0) {
        close(ctx->tcp_fd);
        ctx->tcp_fd = -1;
    }

    // Strict libibverbs LIFO teardown: reset & destroy QPs & CQs BEFORE deregistering MRs.
    if (ctx->ctrl_qp) {
        reset_qp_quiet(ctx, ctx->ctrl_qp);
        ctx->api.destroy_qp(ctx->ctrl_qp);
    }
    if (ctx->ctrl_cq) ctx->api.destroy_cq(ctx->ctrl_cq);
    if (ctx->mr_ctrl_s) ctx->api.dereg_mr(ctx->mr_ctrl_s);
    if (ctx->mr_ctrl_r) ctx->api.dereg_mr(ctx->mr_ctrl_r);
    if (ctx->ctrl_pd) ctx->api.dealloc_pd(ctx->ctrl_pd);
    if (ctx->ctrl_ctx) ctx->api.close_device(ctx->ctrl_ctx);

    for (int i = 0; i < ctx->num_rails; i++) {
        Rail* rail = &ctx->rails[i];
        if (rail->qp) {
            reset_qp_quiet(ctx, rail->qp);
            ctx->api.destroy_qp(rail->qp);
        }
        if (rail->cq) ctx->api.destroy_cq(rail->cq);
        if (rail->mr_send) ctx->api.dereg_mr(rail->mr_send);
        if (rail->mr_recv) ctx->api.dereg_mr(rail->mr_recv);
        if (rail->pd) ctx->api.dealloc_pd(rail->pd);
        if (rail->ctx) ctx->api.close_device(rail->ctx);
    }

    free(ctx->send_buf);
    free(ctx->recv_buf);
    free(ctx->ctrl_send_buf);
    free(ctx->ctrl_recv_buf);
    free(ctx);
}

int rdma_rank(const RdmaContext* ctx) { return ctx ? ctx->rank : -1; }
int rdma_num_rails(const RdmaContext* ctx) { return ctx ? ctx->num_rails : 0; }
const char* rdma_rail_name(const RdmaContext* ctx, int rail_idx) {
    if (!ctx || rail_idx < 0 || rail_idx >= ctx->num_rails) return "";
    return ctx->rails[rail_idx].name;
}
void rdma_set_poll_timeout_ms(RdmaContext* ctx, uint32_t timeout_ms) {
    if (ctx) ctx->poll_timeout_ms = (timeout_ms == 0) ? 10000u : timeout_ms;
}
int rdma_is_peer_alive(const RdmaContext* ctx) {
    if (!ctx) return 0;
    return atomic_load_explicit(&ctx->peer_dead, memory_order_acquire) == 0 ? 1 : 0;
}
void rdma_set_peer_dead_cb(RdmaContext* ctx, RdmaPeerDeadCb cb, void* user_arg) {
    if (!ctx) return;
    ctx->peer_dead_cb = cb;
    ctx->peer_dead_arg = user_arg;
}

void rdma_get_stats(const RdmaContext* ctx, RdmaStats* out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx) return;
    for (int i = 0; i < MAX_RAILS; i++) {
        out_stats->per_rail_bytes_sent[i] = atomic_load_explicit(&ctx->per_rail_bytes_sent[i], memory_order_relaxed);
        out_stats->per_rail_bytes_recv[i] = atomic_load_explicit(&ctx->per_rail_bytes_recv[i], memory_order_relaxed);
    }
    out_stats->rdma_allreduce_ops = atomic_load_explicit(&ctx->rdma_allreduce_ops, memory_order_relaxed);
    out_stats->rdma_allreduce_ns_total = atomic_load_explicit(&ctx->rdma_allreduce_ns_total, memory_order_relaxed);
    out_stats->rdma_barrier_ops = atomic_load_explicit(&ctx->rdma_barrier_ops, memory_order_relaxed);
    out_stats->timeouts = atomic_load_explicit(&ctx->timeouts, memory_order_relaxed);
}

void rdma_reset_stats(RdmaContext* ctx) {
    if (!ctx) return;
    for (int i = 0; i < MAX_RAILS; i++) {
        atomic_store_explicit(&ctx->per_rail_bytes_sent[i], 0, memory_order_relaxed);
        atomic_store_explicit(&ctx->per_rail_bytes_recv[i], 0, memory_order_relaxed);
    }
    atomic_store_explicit(&ctx->rdma_allreduce_ops, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->rdma_allreduce_ns_total, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->rdma_barrier_ops, 0, memory_order_relaxed);
    atomic_store_explicit(&ctx->timeouts, 0, memory_order_relaxed);
}

void* rdma_send_buf(RdmaContext* ctx) { return ctx ? ctx->send_buf : NULL; }
void* rdma_recv_buf(RdmaContext* ctx) { return ctx ? ctx->recv_buf : NULL; }
size_t rdma_slot_bytes(const RdmaContext* ctx) { return ctx ? ctx->slot_bytes : 0; }
size_t rdma_stream_max_bytes(const RdmaContext* ctx) {
    if (!ctx || ctx->num_rails <= 0) return 0;
    size_t half = ctx->slot_bytes / 2u;
    size_t rail_cap = (1536u * 1024u) * (size_t)ctx->num_rails; // 1.5 MiB/rail/slot -> 3.0 MiB/rail <= 3.5 MiB/rail cap
    size_t cap = (half < RDMA_STREAM_MAX_BYTES) ? half : RDMA_STREAM_MAX_BYTES;
    return (rail_cap < cap) ? rail_cap : cap;
}

int rdma_barrier(RdmaContext* ctx) {
    if (!ctx || !ctx->ctrl_qp) return RDMA_ERR_INVALID;
    if (atomic_load_explicit(&ctx->peer_dead, memory_order_acquire)) return RDMA_ERR_PEER_DISCONNECTED;
    if (qp_post_send(ctx->ctrl_qp, ctx->ctrl_send_buf, CTRL_MSG_BYTES, ctx->mr_ctrl_s->lkey, WR_TAG_SEND | 1ULL) != 0)
        return RDMA_ERR_IO;
    int got_send = 0;
    struct ibv_wc wc;
    uint64_t t0 = monotonic_ns();
    uint32_t idle_spins = 0;
    while (!got_send || ctx->pending_ctrl_recvs == 0) {
        int n = ibv_poll_cq(ctx->ctrl_cq, 1, &wc);
        if (n < 0) return RDMA_ERR_WC;
        if (n > 0) {
            if (wc.status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[rdma] ctrl_qp WC error: status=%d wr_id=0x%llx opcode=%d\n",
                        wc.status, (unsigned long long)wc.wr_id, wc.opcode);
                return RDMA_ERR_WC;
            }
            if ((wc.wr_id & WR_TAG_MASK) == WR_TAG_SEND) {
                got_send = 1;
            } else if ((wc.wr_id & WR_TAG_MASK) == WR_TAG_RECV) {
                uint32_t rx_slot = (uint32_t)(wc.wr_id & 0xFFu);
                if (ctrl_post_rx_slot(ctx, rx_slot) != 0) return RDMA_ERR_IO;
                ctx->pending_ctrl_recvs++;
            }
            idle_spins = 0;
        } else {
            idle_spins++;
            if ((idle_spins & 1023u) == 0u) {
                int st = check_poll_deadline(ctx, t0, "rdma_barrier");
                if (st != RDMA_OK) return st;
            }
        }
    }
    ctx->pending_ctrl_recvs--;
    atomic_fetch_add_explicit(&ctx->rdma_barrier_ops, 1, memory_order_relaxed);
    return RDMA_OK;
}

static int ctrl_signal_ready(RdmaContext* ctx) {
    if (qp_post_send(ctx->ctrl_qp, ctx->ctrl_send_buf, CTRL_MSG_BYTES, ctx->mr_ctrl_s->lkey, WR_TAG_SEND | 2ULL) != 0)
        return RDMA_ERR_IO;
    struct ibv_wc wc;
    uint64_t t0 = monotonic_ns();
    uint32_t idle_spins = 0;
    while (1) {
        int n = ibv_poll_cq(ctx->ctrl_cq, 1, &wc);
        if (n < 0) return RDMA_ERR_WC;
        if (n > 0) {
            if (wc.status != IBV_WC_SUCCESS) return RDMA_ERR_WC;
            if ((wc.wr_id & WR_TAG_MASK) == WR_TAG_SEND) return RDMA_OK;
            if ((wc.wr_id & WR_TAG_MASK) == WR_TAG_RECV) {
                uint32_t slot = (uint32_t)(wc.wr_id & 0xFFu);
                if (ctrl_post_rx_slot(ctx, slot) != 0) return RDMA_ERR_IO;
                ctx->pending_ctrl_recvs++;
            }
            idle_spins = 0;
        } else {
            idle_spins++;
            if ((idle_spins & 1023u) == 0u) {
                int st = check_poll_deadline(ctx, t0, "ctrl_signal_ready");
                if (st != RDMA_OK) return st;
            }
        }
    }
}

static int ctrl_wait_ready(RdmaContext* ctx) {
    if (ctx->pending_ctrl_recvs > 0) {
        ctx->pending_ctrl_recvs--;
        return RDMA_OK;
    }
    struct ibv_wc wc;
    uint64_t t0 = monotonic_ns();
    uint32_t idle_spins = 0;
    while (ctx->pending_ctrl_recvs == 0) {
        int n = ibv_poll_cq(ctx->ctrl_cq, 1, &wc);
        if (n < 0) return RDMA_ERR_WC;
        if (n > 0) {
            if (wc.status != IBV_WC_SUCCESS) return RDMA_ERR_WC;
            if ((wc.wr_id & WR_TAG_MASK) == WR_TAG_RECV) {
                uint32_t slot = (uint32_t)(wc.wr_id & 0xFFu);
                if (ctrl_post_rx_slot(ctx, slot) != 0) return RDMA_ERR_IO;
                ctx->pending_ctrl_recvs++;
            }
            idle_spins = 0;
        } else {
            idle_spins++;
            if ((idle_spins & 1023u) == 0u) {
                int st = check_poll_deadline(ctx, t0, "ctrl_wait_ready");
                if (st != RDMA_OK) return st;
            }
        }
    }
    ctx->pending_ctrl_recvs--;
    return RDMA_OK;
}

static inline void record_rail_xfer(RdmaContext* ctx, int rail_idx, size_t bytes) {
    atomic_fetch_add_explicit(&ctx->per_rail_bytes_sent[rail_idx], bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->per_rail_bytes_recv[rail_idx], bytes, memory_order_relaxed);
}

static int exchange_slot(RdmaContext* ctx, size_t nbytes) {
    if (nbytes == 0) return RDMA_OK;
    const int R = ctx->num_rails;
    const int use_multi = (R > 1 && nbytes >= DUAL_RAIL_THRESHOLD);
    uint8_t* sb = (uint8_t*)ctx->send_buf;
    uint8_t* rb = (uint8_t*)ctx->recv_buf;

    // Single-rail (< 32 KiB or R==1): round-robin across all active rails so every rail stays exercised.
    if (!use_multi) {
        int r_idx = 0;
        if (R > 1) {
            r_idx = (int)(ctx->small_rail_cursor % (uint8_t)R);
            ctx->small_rail_cursor = (uint8_t)((r_idx + 1) % R);
        }
        Rail* r = &ctx->rails[r_idx];
        size_t offset = 0;
        while (offset < nbytes) {
            size_t chunk = nbytes - offset;
            if (chunk > WIRE_CHUNK_BYTES) chunk = WIRE_CHUNK_BYTES;
            if (qp_post_recv(r->qp, rb + offset, (uint32_t)chunk, r->mr_recv->lkey, 1) != 0) return RDMA_ERR_IO;
            int br = rdma_barrier(ctx);
            if (br != RDMA_OK) return br;
            if (qp_post_send(r->qp, sb + offset, (uint32_t)chunk, r->mr_send->lkey, 2) != 0) return RDMA_ERR_IO;
            int pr = poll_specific_rail(ctx, r_idx, 2);
            if (pr != RDMA_OK) return pr;
            record_rail_xfer(ctx, r_idx, chunk);
            offset += chunk;
        }
        return RDMA_OK;
    }

    // Multi-rail >= 32 KiB: partition evenly across all R rails, sub-chunking each rail's share by WIRE_CHUNK_BYTES.
    // Max slot_bytes is 12 MiB -> <= 12 WRs per rail (well inside MAX_WR = 32).
    size_t rem = nbytes;
    size_t off = 0;
    size_t offs[MAX_RAILS] = {0};
    size_t lens[MAX_RAILS] = {0};
    for (int i = 0; i < R; i++) {
        size_t share = (i == R - 1) ? rem : ((nbytes / (size_t)R) & ~((size_t)63u));
        if (share == 0 && rem > 0 && i == R - 1) share = rem;
        offs[i] = off;
        lens[i] = share;
        off += share;
        rem -= share;
    }

    int n_recvs = 0;
    for (int i = 0; i < R; i++) {
        size_t sub = 0;
        Rail* r = &ctx->rails[i];
        while (sub < lens[i]) {
            size_t c = lens[i] - sub;
            if (c > WIRE_CHUNK_BYTES) c = WIRE_CHUNK_BYTES;
            if (qp_post_recv(r->qp, rb + offs[i] + sub, (uint32_t)c, r->mr_recv->lkey, 1000 + (uint64_t)n_recvs) != 0)
                return RDMA_ERR_IO;
            sub += c;
            n_recvs++;
        }
    }

    int br = rdma_barrier(ctx);
    if (br != RDMA_OK) return br;

    int n_sends = 0;
    for (int i = 0; i < R; i++) {
        size_t sub = 0;
        Rail* r = &ctx->rails[i];
        while (sub < lens[i]) {
            size_t c = lens[i] - sub;
            if (c > WIRE_CHUNK_BYTES) c = WIRE_CHUNK_BYTES;
            if (qp_post_send(r->qp, sb + offs[i] + sub, (uint32_t)c, r->mr_send->lkey, 2000 + (uint64_t)n_sends) != 0)
                return RDMA_ERR_IO;
            sub += c;
            n_sends++;
        }
        if (lens[i] > 0) record_rail_xfer(ctx, i, lens[i]);
    }

    return poll_data_rails(ctx, R, n_recvs + n_sends);
}

static inline size_t max_exchange_wave_bytes(const RdmaContext* ctx) {
    // 1 WQE x 3 MiB per active rail (<= 3.5 MiB/rail posted-RECV cap; 12 MiB on 4 rails = 64+ GB/s wire saturation).
    const size_t r = (ctx && ctx->num_rails > 0) ? (size_t)ctx->num_rails : 1u;
    const size_t cap = r * WIRE_CHUNK_BYTES;
    return (ctx && cap < ctx->slot_bytes) ? cap : (ctx ? ctx->slot_bytes : cap);
}

int rdma_exchange(RdmaContext* ctx, const void* send_ptr, void* recv_ptr, size_t nbytes) {
    if (!ctx) return RDMA_ERR_INVALID;
    if (nbytes == 0) return RDMA_OK;
    const size_t wave_cap = max_exchange_wave_bytes(ctx);

    if (send_ptr == ctx->send_buf && recv_ptr == ctx->recv_buf && nbytes <= wave_cap) {
        return exchange_slot(ctx, nbytes);
    }

    const uint8_t* sp = (const uint8_t*)send_ptr;
    uint8_t* rp = (uint8_t*)recv_ptr;
    size_t off = 0;
    while (off < nbytes) {
        size_t chunk = nbytes - off;
        if (chunk > wave_cap) chunk = wave_cap;
        if (sp + off != (const uint8_t*)ctx->send_buf) {
            memcpy(ctx->send_buf, sp + off, chunk);
        }
        int rc = exchange_slot(ctx, chunk);
        if (rc != RDMA_OK) return rc;
        if (rp + off != (uint8_t*)ctx->recv_buf) {
            memcpy(rp + off, ctx->recv_buf, chunk);
        }
        off += chunk;
    }
    return RDMA_OK;
}

static inline void neon_add_bf16_range(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
    size_t i = 0;
    const uint32x4_t v_0x7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one = vdupq_n_u32(1u);
    for (; i + 16 <= n; i += 16) {
        uint16x8_t va0 = vld1q_u16(a + i);
        uint16x8_t vb0 = vld1q_u16(b + i);
        uint16x8_t va1 = vld1q_u16(a + i + 8);
        uint16x8_t vb1 = vld1q_u16(b + i + 8);

        float32x4_t fs0 = vaddq_f32(vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(va0)), 16)),
                                    vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(vb0)), 16)));
        float32x4_t fs1 = vaddq_f32(vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(va0)), 16)),
                                    vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(vb0)), 16)));
        float32x4_t fs2 = vaddq_f32(vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(va1)), 16)),
                                    vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(vb1)), 16)));
        float32x4_t fs3 = vaddq_f32(vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(va1)), 16)),
                                    vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(vb1)), 16)));

        uint32x4_t u0 = vreinterpretq_u32_f32(fs0);
        uint32x4_t u1 = vreinterpretq_u32_f32(fs1);
        uint32x4_t u2 = vreinterpretq_u32_f32(fs2);
        uint32x4_t u3 = vreinterpretq_u32_f32(fs3);

        u0 = vaddq_u32(u0, vaddq_u32(v_0x7fff, vandq_u32(vshrq_n_u32(u0, 16), v_one)));
        u1 = vaddq_u32(u1, vaddq_u32(v_0x7fff, vandq_u32(vshrq_n_u32(u1, 16), v_one)));
        u2 = vaddq_u32(u2, vaddq_u32(v_0x7fff, vandq_u32(vshrq_n_u32(u2, 16), v_one)));
        u3 = vaddq_u32(u3, vaddq_u32(v_0x7fff, vandq_u32(vshrq_n_u32(u3, 16), v_one)));

        vst1q_u16(out + i,     vcombine_u16(vmovn_u32(vshrq_n_u32(u0, 16)), vmovn_u32(vshrq_n_u32(u1, 16))));
        vst1q_u16(out + i + 8, vcombine_u16(vmovn_u32(vshrq_n_u32(u2, 16)), vmovn_u32(vshrq_n_u32(u3, 16))));
    }
    for (; i + 4 <= n; i += 4) {
        uint16x4_t va16 = vld1_u16(a + i);
        uint16x4_t vb16 = vld1_u16(b + i);
        uint32x4_t va32 = vshlq_n_u32(vmovl_u16(va16), 16);
        uint32x4_t vb32 = vshlq_n_u32(vmovl_u16(vb16), 16);
        float32x4_t fs = vaddq_f32(vreinterpretq_f32_u32(va32), vreinterpretq_f32_u32(vb32));
        uint32x4_t us = vreinterpretq_u32_f32(fs);
        uint32x4_t lsb = vandq_u32(vshrq_n_u32(us, 16), v_one);
        uint32x4_t rounded = vaddq_u32(us, vaddq_u32(v_0x7fff, lsb));
        vst1_u16(out + i, vmovn_u32(vshrq_n_u32(rounded, 16)));
    }
    for (; i < n; i++) {
        uint32_t ua = ((uint32_t)a[i]) << 16;
        uint32_t ub = ((uint32_t)b[i]) << 16;
        float fa, fb;
        memcpy(&fa, &ua, 4);
        memcpy(&fb, &ub, 4);
        float fs = fa + fb;
        uint32_t us;
        memcpy(&us, &fs, 4);
        us += 0x7FFFu + ((us >> 16) & 1u);
        out[i] = (uint16_t)(us >> 16);
    }
}

typedef struct {
    const uint16_t* a;
    const uint16_t* b;
    uint16_t* out;
    size_t n;
    size_t chunks;
} NeonBf16Ctx;

static void neon_add_bf16_worker(void* raw, size_t idx) {
    const NeonBf16Ctx* c = (const NeonBf16Ctx*)raw;
    size_t start = (c->n * idx) / c->chunks;
    size_t end   = (c->n * (idx + 1)) / c->chunks;
    if (end > start) {
        neon_add_bf16_range(c->a + start, c->b + start, c->out + start, end - start);
    }
}

static inline void neon_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
    if (n >= 2097152u) {
        NeonBf16Ctx c = { a, b, out, n, 8u };
        dispatch_apply_f(8u, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &c, neon_add_bf16_worker);
    } else {
        neon_add_bf16_range(a, b, out, n);
    }
}

static inline void neon_add_f32_range(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out + i,      vaddq_f32(vld1q_f32(a + i),      vld1q_f32(b + i)));
        vst1q_f32(out + i + 4,  vaddq_f32(vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4)));
        vst1q_f32(out + i + 8,  vaddq_f32(vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8)));
        vst1q_f32(out + i + 12, vaddq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

typedef struct {
    const float* a;
    const float* b;
    float* out;
    size_t n;
    size_t chunks;
} NeonF32Ctx;

static void neon_add_f32_worker(void* raw, size_t idx) {
    const NeonF32Ctx* c = (const NeonF32Ctx*)raw;
    size_t start = (c->n * idx) / c->chunks;
    size_t end   = (c->n * (idx + 1u)) / c->chunks;
    if (end > start) {
        neon_add_f32_range(c->a + start, c->b + start, c->out + start, end - start);
    }
}

static inline void neon_add_f32(const float* a, const float* b, float* out, size_t n) {
    if (n >= 262144u) {
        NeonF32Ctx c = { a, b, out, n, 8u };
        dispatch_apply_f(8u, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &c, neon_add_f32_worker);
    } else {
        neon_add_f32_range(a, b, out, n);
    }
}

static int post_slot_async_exchange(RdmaContext* ctx, size_t slot_off, size_t nbytes,
                                    int* out_use_rails, int* out_single_rail_idx, int* out_expected) {
    const int R = ctx->num_rails;
    const int use_multi = (R > 1 && nbytes >= DUAL_RAIL_THRESHOLD);
    const int use_rails = use_multi ? R : 1;
    uint8_t* sb = (uint8_t*)ctx->send_buf + slot_off;
    uint8_t* rb = (uint8_t*)ctx->recv_buf + slot_off;

    int n_recvs = 0;
    int n_sends = 0;
    int single_idx = 0;
    if (!use_multi) {
        if (R > 1) {
            single_idx = (int)(ctx->small_rail_cursor % (uint8_t)R);
            ctx->small_rail_cursor = (uint8_t)((single_idx + 1) % R);
        }
        Rail* r = &ctx->rails[single_idx];
        size_t sub = 0;
        while (sub < nbytes) {
            size_t c = nbytes - sub;
            if (c > WIRE_CHUNK_BYTES) c = WIRE_CHUNK_BYTES;
            if (qp_post_recv(r->qp, rb + sub, (uint32_t)c, r->mr_recv->lkey, 1000 + (uint64_t)n_recvs) != 0) return RDMA_ERR_IO;
            sub += c;
            n_recvs++;
        }
        int br = rdma_barrier(ctx);
        if (br != RDMA_OK) return br;
        sub = 0;
        while (sub < nbytes) {
            size_t c = nbytes - sub;
            if (c > WIRE_CHUNK_BYTES) c = WIRE_CHUNK_BYTES;
            if (qp_post_send(r->qp, sb + sub, (uint32_t)c, r->mr_send->lkey, 2000 + (uint64_t)n_sends) != 0) return RDMA_ERR_IO;
            sub += c;
            n_sends++;
        }
        record_rail_xfer(ctx, single_idx, nbytes);
    } else {
        size_t rem = nbytes;
        size_t off = 0;
        size_t offs[MAX_RAILS] = {0};
        size_t lens[MAX_RAILS] = {0};
        for (int i = 0; i < R; i++) {
            size_t share = (i == R - 1) ? rem : ((nbytes / (size_t)R) & ~((size_t)63u));
            if (share == 0 && rem > 0 && i == R - 1) share = rem;
            offs[i] = off;
            lens[i] = share;
            off += share;
            rem -= share;
        }
        for (int i = 0; i < R; i++) {
            size_t sub = 0;
            Rail* r = &ctx->rails[i];
            while (sub < lens[i]) {
                size_t c = lens[i] - sub;
                if (c > WIRE_CHUNK_BYTES) c = WIRE_CHUNK_BYTES;
                if (qp_post_recv(r->qp, rb + offs[i] + sub, (uint32_t)c, r->mr_recv->lkey, 1000 + (uint64_t)n_recvs) != 0)
                    return RDMA_ERR_IO;
                sub += c;
                n_recvs++;
            }
        }
        int br = rdma_barrier(ctx);
        if (br != RDMA_OK) return br;
        for (int i = 0; i < R; i++) {
            size_t sub = 0;
            Rail* r = &ctx->rails[i];
            while (sub < lens[i]) {
                size_t c = lens[i] - sub;
                if (c > WIRE_CHUNK_BYTES) c = WIRE_CHUNK_BYTES;
                if (qp_post_send(r->qp, sb + offs[i] + sub, (uint32_t)c, r->mr_send->lkey, 2000 + (uint64_t)n_sends) != 0)
                    return RDMA_ERR_IO;
                sub += c;
                n_sends++;
            }
            if (lens[i] > 0) record_rail_xfer(ctx, i, lens[i]);
        }
    }
    *out_use_rails = use_rails;
    *out_single_rail_idx = single_idx;
    *out_expected = n_recvs + n_sends;
    return RDMA_OK;
}

typedef struct {
    const uint16_t* add_a;
    const uint16_t* add_b;
    uint16_t* add_out;
    size_t add_n;
    const uint16_t* copy_src;
    uint16_t* copy_dst;
    size_t copy_n;
    size_t chunks;
} PipeCpuCtx;

static void pipe_cpu_worker(void* raw, size_t idx) {
    const PipeCpuCtx* c = (const PipeCpuCtx*)raw;
    if (c->add_n > 0) {
        size_t s0 = (c->add_n * idx) / c->chunks;
        size_t e0 = (c->add_n * (idx + 1u)) / c->chunks;
        if (e0 > s0) neon_add_bf16_range(c->add_a + s0, c->add_b + s0, c->add_out + s0, e0 - s0);
        // When both add and copy share sb0+o_off (add_a == copy_dst), slice copy on [s0, min(e0, copy_n))
        // so each worker only overwrites elements it already finished reading (0 cross-thread race!).
        if (c->copy_n > 0 && s0 < c->copy_n) {
            size_t ce = (e0 < c->copy_n) ? e0 : c->copy_n;
            memcpy(c->copy_dst + s0, c->copy_src + s0, (ce - s0) * sizeof(uint16_t));
        }
    } else if (c->copy_n > 0) {
        size_t s1 = (c->copy_n * idx) / c->chunks;
        size_t e1 = (c->copy_n * (idx + 1u)) / c->chunks;
        if (e1 > s1) memcpy(c->copy_dst + s1, c->copy_src + s1, (e1 - s1) * sizeof(uint16_t));
    }
}

int rdma_allreduce_sum_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr, size_t count) {
    if (!ctx) return RDMA_ERR_INVALID;
    if (count == 0) return RDMA_OK;

    uint64_t t_start = monotonic_ns();
    const size_t wave_cap = max_exchange_wave_bytes(ctx);
    const size_t half_slot = ctx->slot_bytes / 2u; // 6 MiB max ping-pong slot
    const size_t pipe_bytes = (wave_cap < half_slot) ? wave_cap : half_slot;
    const size_t pipe_elems = pipe_bytes / sizeof(uint16_t);
    if (count > pipe_elems && (const void*)in_ptr != ctx->send_buf && (const void*)out_ptr != ctx->send_buf) {
        const size_t num_chunks = (count + pipe_elems - 1u) / pipe_elems;
        uint8_t* sb0 = (uint8_t*)ctx->send_buf;
        uint8_t* rb0 = (uint8_t*)ctx->recv_buf;
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        const size_t c0_elems = (count < pipe_elems) ? count : pipe_elems;
        {
            PipeCpuCtx pc = { NULL, NULL, NULL, 0, in_ptr, (uint16_t*)sb0, c0_elems, 8u };
            dispatch_apply_f(8u, q, &pc, pipe_cpu_worker);
        }

        size_t prev_off = 0;
        size_t prev_elems = 0;
        for (size_t c = 0; c < num_chunks; c++) {
            const size_t cur_off = c * pipe_elems;
            size_t cur_elems = count - cur_off;
            if (cur_elems > pipe_elems) cur_elems = pipe_elems;
            const size_t cur_bytes = cur_elems * sizeof(uint16_t);
            const size_t s = c & 1u;
            const size_t o = 1u - s;
            const size_t s_off = s * pipe_bytes;
            const size_t o_off = o * pipe_bytes;

            int use_rails = 1;
            int single_idx = 0;
            int expected = 0;
            int rc = post_slot_async_exchange(ctx, s_off, cur_bytes, &use_rails, &single_idx, &expected);
            if (rc != RDMA_OK) return rc;

            PipeCpuCtx pc = { NULL, NULL, NULL, 0, NULL, NULL, 0, 8u };
            if (c > 0) {
                pc.add_a = (const uint16_t*)(sb0 + o_off);
                pc.add_b = (const uint16_t*)(rb0 + o_off);
                pc.add_out = out_ptr + prev_off;
                pc.add_n = prev_elems;
            }
            if (c + 1u < num_chunks) {
                const size_t next_off = (c + 1u) * pipe_elems;
                size_t next_elems = count - next_off;
                if (next_elems > pipe_elems) next_elems = pipe_elems;
                pc.copy_src = in_ptr + next_off;
                pc.copy_dst = (uint16_t*)(sb0 + o_off);
                pc.copy_n = next_elems;
            }
            if (pc.add_n > 0 || pc.copy_n > 0) {
                dispatch_apply_f(8u, q, &pc, pipe_cpu_worker);
            }

            rc = (use_rails > 1) ? poll_data_rails(ctx, use_rails, expected) : poll_specific_rail(ctx, single_idx, expected);
            if (rc != RDMA_OK) return rc;
            prev_off = cur_off;
            prev_elems = cur_elems;
        }

        const size_t last_off = ((num_chunks - 1u) & 1u) * pipe_bytes;
        {
            PipeCpuCtx pc = {
                (const uint16_t*)(sb0 + last_off), (const uint16_t*)(rb0 + last_off),
                out_ptr + prev_off, prev_elems, NULL, NULL, 0, 8u
            };
            dispatch_apply_f(8u, q, &pc, pipe_cpu_worker);
        }
        atomic_fetch_add_explicit(&ctx->rdma_allreduce_ops, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->rdma_allreduce_ns_total, monotonic_ns() - t_start, memory_order_relaxed);
        return RDMA_OK;
    }

    size_t max_elems = max_exchange_wave_bytes(ctx) / sizeof(uint16_t);
    size_t off = 0;
    while (off < count) {
        size_t chunk = count - off;
        if (chunk > max_elems) chunk = max_elems;
        size_t nbytes = chunk * sizeof(uint16_t);
        if ((const void*)(in_ptr + off) != ctx->send_buf) {
            memcpy(ctx->send_buf, in_ptr + off, nbytes);
        }
        int rc = exchange_slot(ctx, nbytes);
        if (rc != RDMA_OK) return rc;
        neon_add_bf16((const uint16_t*)ctx->send_buf, (const uint16_t*)ctx->recv_buf, out_ptr + off, chunk);
        off += chunk;
    }
    atomic_fetch_add_explicit(&ctx->rdma_allreduce_ops, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->rdma_allreduce_ns_total, monotonic_ns() - t_start, memory_order_relaxed);
    return RDMA_OK;
}

typedef struct {
    const float* add_a;
    const float* add_b;
    float* add_out;
    size_t add_n;
    const float* copy_src;
    float* copy_dst;
    size_t copy_n;
    size_t chunks;
} PipeCpuF32Ctx;

static void pipe_cpu_f32_worker(void* raw, size_t idx) {
    const PipeCpuF32Ctx* c = (const PipeCpuF32Ctx*)raw;
    if (c->add_n > 0) {
        size_t s0 = (c->add_n * idx) / c->chunks;
        size_t e0 = (c->add_n * (idx + 1u)) / c->chunks;
        if (e0 > s0) neon_add_f32_range(c->add_a + s0, c->add_b + s0, c->add_out + s0, e0 - s0);
        // Same-range ownership prevents add-vs-copy race on sb0+o_off when num_chunks >= 3 & tail < pipe_bytes.
        if (c->copy_n > 0 && s0 < c->copy_n) {
            size_t ce = (e0 < c->copy_n) ? e0 : c->copy_n;
            memcpy(c->copy_dst + s0, c->copy_src + s0, (ce - s0) * sizeof(float));
        }
    } else if (c->copy_n > 0) {
        size_t s1 = (c->copy_n * idx) / c->chunks;
        size_t e1 = (c->copy_n * (idx + 1u)) / c->chunks;
        if (e1 > s1) memcpy(c->copy_dst + s1, c->copy_src + s1, (e1 - s1) * sizeof(float));
    }
}

int rdma_allreduce_sum_f32(RdmaContext* ctx, const float* in_ptr, float* out_ptr, size_t count) {
    if (!ctx) return RDMA_ERR_INVALID;
    if (count == 0) return RDMA_OK;
    uint64_t t_start = monotonic_ns();

    const size_t wave_cap = max_exchange_wave_bytes(ctx);
    const size_t half_slot = ctx->slot_bytes / 2u; // 6 MiB ping-pong slot (1 WQE x 1.5 MiB/rail on 4 rails!)
    const size_t pipe_bytes = (wave_cap < half_slot) ? wave_cap : half_slot;
    const size_t pipe_elems = pipe_bytes / sizeof(float);
    if (count > pipe_elems && (const void*)in_ptr != ctx->send_buf && (const void*)out_ptr != ctx->send_buf) {
        const size_t num_chunks = (count + pipe_elems - 1u) / pipe_elems;
        uint8_t* sb0 = (uint8_t*)ctx->send_buf;
        uint8_t* rb0 = (uint8_t*)ctx->recv_buf;
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        const size_t c0_elems = (count < pipe_elems) ? count : pipe_elems;
        {
            PipeCpuF32Ctx pc = { NULL, NULL, NULL, 0, in_ptr, (float*)sb0, c0_elems, 8u };
            dispatch_apply_f(8u, q, &pc, pipe_cpu_f32_worker);
        }

        size_t prev_off = 0;
        size_t prev_elems = 0;
        for (size_t c = 0; c < num_chunks; c++) {
            const size_t cur_off = c * pipe_elems;
            size_t cur_elems = count - cur_off;
            if (cur_elems > pipe_elems) cur_elems = pipe_elems;
            const size_t cur_bytes = cur_elems * sizeof(float);
            const size_t s = c & 1u;
            const size_t o = 1u - s;
            const size_t s_off = s * pipe_bytes;
            const size_t o_off = o * pipe_bytes;

            int use_rails = 1;
            int single_idx = 0;
            int expected = 0;
            int rc = post_slot_async_exchange(ctx, s_off, cur_bytes, &use_rails, &single_idx, &expected);
            if (rc != RDMA_OK) return rc;

            PipeCpuF32Ctx pc = { NULL, NULL, NULL, 0, NULL, NULL, 0, 8u };
            if (c > 0) {
                pc.add_a = (const float*)(sb0 + o_off);
                pc.add_b = (const float*)(rb0 + o_off);
                pc.add_out = out_ptr + prev_off;
                pc.add_n = prev_elems;
            }
            if (c + 1u < num_chunks) {
                const size_t next_off = (c + 1u) * pipe_elems;
                size_t next_elems = count - next_off;
                if (next_elems > pipe_elems) next_elems = pipe_elems;
                pc.copy_src = in_ptr + next_off;
                pc.copy_dst = (float*)(sb0 + o_off);
                pc.copy_n = next_elems;
            }
            if (pc.add_n > 0 || pc.copy_n > 0) {
                dispatch_apply_f(8u, q, &pc, pipe_cpu_f32_worker);
            }

            rc = (use_rails > 1) ? poll_data_rails(ctx, use_rails, expected) : poll_specific_rail(ctx, single_idx, expected);
            if (rc != RDMA_OK) return rc;
            prev_off = cur_off;
            prev_elems = cur_elems;
        }

        const size_t last_off = ((num_chunks - 1u) & 1u) * pipe_bytes;
        {
            PipeCpuF32Ctx pc = {
                (const float*)(sb0 + last_off), (const float*)(rb0 + last_off),
                out_ptr + prev_off, prev_elems, NULL, NULL, 0, 8u
            };
            dispatch_apply_f(8u, q, &pc, pipe_cpu_f32_worker);
        }
        atomic_fetch_add_explicit(&ctx->rdma_allreduce_ops, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->rdma_allreduce_ns_total, monotonic_ns() - t_start, memory_order_relaxed);
        return RDMA_OK;
    }

    size_t max_elems = max_exchange_wave_bytes(ctx) / sizeof(float);
    size_t off = 0;
    while (off < count) {
        size_t chunk = count - off;
        if (chunk > max_elems) chunk = max_elems;
        size_t nbytes = chunk * sizeof(float);
        if ((const void*)(in_ptr + off) != ctx->send_buf) {
            memcpy(ctx->send_buf, in_ptr + off, nbytes);
        }
        int rc = exchange_slot(ctx, nbytes);
        if (rc != RDMA_OK) return rc;
        neon_add_f32((const float*)ctx->send_buf, (const float*)ctx->recv_buf, out_ptr + off, chunk);
        off += chunk;
    }
    atomic_fetch_add_explicit(&ctx->rdma_allreduce_ops, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->rdma_allreduce_ns_total, monotonic_ns() - t_start, memory_order_relaxed);
    return RDMA_OK;
}

// ============================================================================
// Dual-Size Zero-Barrier Ping-Pong Streamed RDMA (124 AllReduces -> 1 barrier!)
// Uses Slot 0 = offset 0, Slot 1 = offset slot_bytes/2 (6 MiB) of existing MR.
// ============================================================================
static inline size_t stream_slot_off(const RdmaContext* ctx, int slot) {
    return (slot & 1) ? (ctx->slot_bytes / 2u) : 0u;
}

static int stream_post_recv_slot(RdmaContext* ctx, int slot, size_t nbytes, int use_rails, int rail_base, int* out_n_recvs) {
    slot &= 1;
    uint8_t* rb = (uint8_t*)ctx->recv_buf + stream_slot_off(ctx, slot);
    uint64_t stag = ((uint64_t)slot) << 56;
    size_t pos = 0;
    int n_recvs = 0;
    for (int i = 0; i < use_rails; i++) {
        size_t len = (i + 1 == use_rails)
            ? (nbytes - pos)
            : (((nbytes - pos) / (size_t)(use_rails - i)) & ~((size_t)63u));
        if (len == 0 && i + 1 < use_rails) len = (nbytes - pos) / (size_t)(use_rails - i);
        if (len == 0) continue;
        Rail* r = &ctx->rails[(rail_base + i) % ctx->num_rails];
        if (qp_post_recv(r->qp, rb + pos, (uint32_t)len, r->mr_recv->lkey, stag | (100ULL + (uint64_t)i)) != 0)
            return RDMA_ERR_IO;
        pos += len;
        n_recvs++;
    }
    if (out_n_recvs) *out_n_recvs = n_recvs;
    return RDMA_OK;
}

static int stream_post_send_slot(RdmaContext* ctx, int slot, size_t nbytes, int use_rails, int rail_base) {
    slot &= 1;
    uint8_t* sb = (uint8_t*)ctx->send_buf + stream_slot_off(ctx, slot);
    uint64_t stag = ((uint64_t)slot) << 56;
    size_t pos = 0;
    for (int i = 0; i < use_rails; i++) {
        size_t len = (i + 1 == use_rails)
            ? (nbytes - pos)
            : (((nbytes - pos) / (size_t)(use_rails - i)) & ~((size_t)63u));
        if (len == 0 && i + 1 < use_rails) len = (nbytes - pos) / (size_t)(use_rails - i);
        if (len == 0) continue;
        int ridx = (rail_base + i) % ctx->num_rails;
        Rail* r = &ctx->rails[ridx];
        if (qp_post_send(r->qp, sb + pos, (uint32_t)len, r->mr_send->lkey, stag | (200ULL + (uint64_t)i)) != 0)
            return RDMA_ERR_IO;
        record_rail_xfer(ctx, ridx, len);
        pos += len;
    }
    return RDMA_OK;
}

static int stream_poll_slot(RdmaContext* ctx, int slot, uint64_t t_start) {
    slot &= 1;
    const int R = ctx->num_rails;
    struct ibv_wc wcs[16];
    uint32_t spins = 0;
    while (ctx->stream_done[slot] < ctx->stream_expected[slot]) {
        for (int i = 0; i < R; i++) {
            int n = ibv_poll_cq(ctx->rails[i].cq, 16, wcs);
            if (n < 0) {
                fprintf(stderr, "[rdma] stream ibv_poll_cq error on %s: %d\n", ctx->rails[i].name, n);
                return RDMA_ERR_WC;
            }
            for (int k = 0; k < n; k++) {
                if (wcs[k].status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[rdma] stream WC error on %s: status=%d wr_id=0x%llx opcode=%d\n",
                            ctx->rails[i].name, wcs[k].status,
                            (unsigned long long)wcs[k].wr_id, wcs[k].opcode);
                    return RDMA_ERR_WC;
                }
                int ws = (int)((wcs[k].wr_id >> 56) & 1ULL);
                ctx->stream_done[ws]++;
            }
        }
        if ((++spins & 4095u) == 0u) {
            int dl = check_poll_deadline(ctx, t_start, "stream_poll_slot");
            if (dl != RDMA_OK) return dl;
        }
    }
    ctx->stream_done[slot] -= ctx->stream_expected[slot];
    return RDMA_OK;
}

int rdma_stream_begin_dual(RdmaContext* ctx, size_t nbytes0, size_t nbytes1) {
    if (!ctx || nbytes0 == 0 || nbytes1 == 0) return RDMA_ERR_INVALID;
    size_t cap = rdma_stream_max_bytes(ctx);
    if (nbytes0 > cap || nbytes1 > cap) return RDMA_ERR_INVALID;
    const int R = ctx->num_rails;
    int r0 = (R > 1 && nbytes0 >= DUAL_RAIL_THRESHOLD) ? R : 1;
    int r1 = (R > 1 && nbytes1 >= DUAL_RAIL_THRESHOLD) ? R : 1;
    int b0 = 0;
    int b1 = (r1 == 1 && R > 1) ? 1 : 0;
    int nr0 = 0, nr1 = 0;
    int rc = stream_post_recv_slot(ctx, 0, nbytes0, r0, b0, &nr0);
    if (rc != RDMA_OK) return rc;
    rc = stream_post_recv_slot(ctx, 1, nbytes1, r1, b1, &nr1);
    if (rc != RDMA_OK) return rc;
    rc = rdma_barrier(ctx);
    if (rc != RDMA_OK) return rc;
    ctx->stream_nbytes[0] = nbytes0;
    ctx->stream_nbytes[1] = nbytes1;
    ctx->stream_rails[0] = r0;
    ctx->stream_rails[1] = r1;
    ctx->stream_rail_base[0] = b0;
    ctx->stream_rail_base[1] = b1;
    ctx->stream_expected[0] = nr0 * 2;
    ctx->stream_expected[1] = nr1 * 2;
    ctx->stream_done[0] = 0;
    ctx->stream_done[1] = 0;
    return RDMA_OK;
}

int rdma_stream_repost_recv(RdmaContext* ctx, int slot) {
    if (!ctx) return RDMA_ERR_INVALID;
    slot &= 1;
    if (ctx->stream_nbytes[slot] == 0) return RDMA_ERR_INVALID;
    return stream_post_recv_slot(ctx, slot, ctx->stream_nbytes[slot], ctx->stream_rails[slot], ctx->stream_rail_base[slot], NULL);
}

int rdma_stream_allreduce_sum_f32(RdmaContext* ctx, int slot, const float* in_ptr, float* out_ptr, size_t count) {
    if (!ctx || count == 0) return RDMA_ERR_INVALID;
    slot &= 1;
    size_t nbytes = count * sizeof(float);
    if (nbytes != ctx->stream_nbytes[slot]) return RDMA_ERR_INVALID;
    uint64_t t_start = monotonic_ns();
    size_t off = stream_slot_off(ctx, slot);
    uint8_t* sb = (uint8_t*)ctx->send_buf + off;
    uint8_t* rb = (uint8_t*)ctx->recv_buf + off;
    if ((const void*)in_ptr != (const void*)sb) {
        memcpy(sb, in_ptr, nbytes);
    }
    int rc = stream_post_send_slot(ctx, slot, nbytes, ctx->stream_rails[slot], ctx->stream_rail_base[slot]);
    if (rc != RDMA_OK) return rc;
    rc = stream_poll_slot(ctx, slot, t_start);
    if (rc != RDMA_OK) return rc;
    neon_add_f32((const float*)sb, (const float*)rb, out_ptr, count);
    atomic_fetch_add_explicit(&ctx->rdma_allreduce_ops, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->rdma_allreduce_ns_total, monotonic_ns() - t_start, memory_order_relaxed);
    return RDMA_OK;
}

int rdma_stream_allreduce_sum_bf16(RdmaContext* ctx, int slot, const uint16_t* in_ptr, uint16_t* out_ptr, size_t count) {
    if (!ctx || count == 0) return RDMA_ERR_INVALID;
    slot &= 1;
    size_t nbytes = count * sizeof(uint16_t);
    if (nbytes != ctx->stream_nbytes[slot]) return RDMA_ERR_INVALID;
    uint64_t t_start = monotonic_ns();
    size_t off = stream_slot_off(ctx, slot);
    uint8_t* sb = (uint8_t*)ctx->send_buf + off;
    uint8_t* rb = (uint8_t*)ctx->recv_buf + off;
    if ((const void*)in_ptr != (const void*)sb) {
        memcpy(sb, in_ptr, nbytes);
    }
    int rc = stream_post_send_slot(ctx, slot, nbytes, ctx->stream_rails[slot], ctx->stream_rail_base[slot]);
    if (rc != RDMA_OK) return rc;
    rc = stream_poll_slot(ctx, slot, t_start);
    if (rc != RDMA_OK) return rc;
    neon_add_bf16((const uint16_t*)sb, (const uint16_t*)rb, out_ptr, count);
    atomic_fetch_add_explicit(&ctx->rdma_allreduce_ops, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->rdma_allreduce_ns_total, monotonic_ns() - t_start, memory_order_relaxed);
    return RDMA_OK;
}

int rdma_allgather(RdmaContext* ctx, const void* in_ptr, void* out_ptr, size_t bytes_per_rank) {
    if (!ctx) return RDMA_ERR_INVALID;
    if (bytes_per_rank == 0) return RDMA_OK;
    uint8_t* dst_self = (uint8_t*)out_ptr + (size_t)ctx->rank * bytes_per_rank;
    uint8_t* dst_peer = (uint8_t*)out_ptr + (size_t)(1 - ctx->rank) * bytes_per_rank;
    if (dst_self != (const uint8_t*)in_ptr) {
        memmove(dst_self, in_ptr, bytes_per_rank);
    }
    return rdma_exchange(ctx, dst_self, dst_peer, bytes_per_rank);
}

int rdma_allgather_interleave_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr,
                                   size_t num_rows, size_t half_cols) {
    if (!ctx) return RDMA_ERR_INVALID;
    if (num_rows == 0 || half_cols == 0) return RDMA_OK;
    size_t row_bytes = half_cols * sizeof(uint16_t);
    size_t nbytes = num_rows * row_bytes;
    if (nbytes > max_exchange_wave_bytes(ctx)) {
        uint8_t* tmp = (uint8_t*)malloc(nbytes * 2u);
        if (!tmp) return RDMA_ERR_IO;
        int rc = rdma_allgather(ctx, in_ptr, tmp, nbytes);
        if (rc == RDMA_OK) {
            const uint8_t* r0 = tmp;
            const uint8_t* r1 = tmp + nbytes;
            uint8_t* dst = (uint8_t*)out_ptr;
            for (size_t b = 0; b < num_rows; b++) {
                memcpy(dst + (2u * b) * row_bytes, r0 + b * row_bytes, row_bytes);
                memcpy(dst + (2u * b + 1u) * row_bytes, r1 + b * row_bytes, row_bytes);
            }
        }
        free(tmp);
        return rc;
    }
    if ((const void*)in_ptr != ctx->send_buf) {
        memcpy(ctx->send_buf, in_ptr, nbytes);
    }
    int rc = exchange_slot(ctx, nbytes);
    if (rc != RDMA_OK) return rc;
    const uint8_t* r0 = (ctx->rank == 0) ? (const uint8_t*)ctx->send_buf : (const uint8_t*)ctx->recv_buf;
    const uint8_t* r1 = (ctx->rank == 0) ? (const uint8_t*)ctx->recv_buf : (const uint8_t*)ctx->send_buf;
    uint8_t* dst = (uint8_t*)out_ptr;
    if (num_rows == 1u) {
        memcpy(dst, r0, row_bytes);
        memcpy(dst + row_bytes, r1, row_bytes);
    } else {
        for (size_t b = 0; b < num_rows; b++) {
            memcpy(dst + (2u * b) * row_bytes, r0 + b * row_bytes, row_bytes);
            memcpy(dst + (2u * b + 1u) * row_bytes, r1 + b * row_bytes, row_bytes);
        }
    }
    return RDMA_OK;
}

int rdma_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes, int root_rank) {
    if (!ctx || (root_rank != 0 && root_rank != 1)) return RDMA_ERR_INVALID;
    if (nbytes == 0) return RDMA_OK;

    uint8_t* bp = (uint8_t*)buf_ptr;
    const int R = ctx->num_rails;
    const int use_multi = (R > 1 && nbytes >= DUAL_RAIL_THRESHOLD);
    const size_t wave_cap = WIRE_CHUNK_BYTES * (use_multi ? (size_t)R : 1u);
    size_t off = 0;

    while (off < nbytes) {
        size_t chunk = nbytes - off;
        if (chunk > wave_cap) chunk = wave_cap;

        if (!use_multi) {
            int r_idx = 0;
            if (R > 1) {
                r_idx = (int)(ctx->small_rail_cursor % (uint8_t)R);
                ctx->small_rail_cursor = (uint8_t)((r_idx + 1) % R);
            }
            Rail* r = &ctx->rails[r_idx];
            if (ctx->rank != root_rank) {
                if (qp_post_recv(r->qp, ctx->recv_buf, (uint32_t)chunk, r->mr_recv->lkey, 10) != 0) return RDMA_ERR_IO;
                int sr = ctrl_signal_ready(ctx);
                if (sr != RDMA_OK) return sr;
                int pr = poll_specific_rail(ctx, r_idx, 1);
                if (pr != RDMA_OK) return pr;
                atomic_fetch_add_explicit(&ctx->per_rail_bytes_recv[r_idx], chunk, memory_order_relaxed);
                memcpy(bp + off, ctx->recv_buf, chunk);
            } else {
                memcpy(ctx->send_buf, bp + off, chunk);
                int wr = ctrl_wait_ready(ctx);
                if (wr != RDMA_OK) return wr;
                if (qp_post_send(r->qp, ctx->send_buf, (uint32_t)chunk, r->mr_send->lkey, 11) != 0) return RDMA_ERR_IO;
                int pr = poll_specific_rail(ctx, r_idx, 1);
                if (pr != RDMA_OK) return pr;
                atomic_fetch_add_explicit(&ctx->per_rail_bytes_sent[r_idx], chunk, memory_order_relaxed);
            }
        } else {
            size_t rem = chunk;
            size_t sub_off = 0;
            size_t offs[MAX_RAILS] = {0};
            size_t lens[MAX_RAILS] = {0};
            for (int i = 0; i < R; i++) {
                size_t share = (i == R - 1) ? rem : ((chunk / (size_t)R) & ~((size_t)63u));
                if (share == 0 && rem > 0 && i == R - 1) share = rem;
                offs[i] = sub_off;
                lens[i] = share;
                sub_off += share;
                rem -= share;
            }
            uint8_t* sb = (uint8_t*)ctx->send_buf;
            uint8_t* rb = (uint8_t*)ctx->recv_buf;
            if (ctx->rank != root_rank) {
                int n_recvs = 0;
                for (int i = 0; i < R; i++) {
                    size_t sub = 0;
                    Rail* r = &ctx->rails[i];
                    while (sub < lens[i]) {
                        size_t c = lens[i] - sub;
                        if (c > WIRE_CHUNK_BYTES) c = WIRE_CHUNK_BYTES;
                        if (qp_post_recv(r->qp, rb + offs[i] + sub, (uint32_t)c, r->mr_recv->lkey, (uint64_t)(1000 + n_recvs)) != 0)
                            return RDMA_ERR_IO;
                        sub += c;
                        n_recvs++;
                    }
                }
                int sr = ctrl_signal_ready(ctx);
                if (sr != RDMA_OK) return sr;
                int pr = poll_data_rails(ctx, R, n_recvs);
                if (pr != RDMA_OK) return pr;
                for (int i = 0; i < R; i++) {
                    if (lens[i] > 0) atomic_fetch_add_explicit(&ctx->per_rail_bytes_recv[i], lens[i], memory_order_relaxed);
                }
                memcpy(bp + off, rb, chunk);
            } else {
                memcpy(sb, bp + off, chunk);
                int wr = ctrl_wait_ready(ctx);
                if (wr != RDMA_OK) return wr;
                int n_sends = 0;
                for (int i = 0; i < R; i++) {
                    size_t sub = 0;
                    Rail* r = &ctx->rails[i];
                    while (sub < lens[i]) {
                        size_t c = lens[i] - sub;
                        if (c > WIRE_CHUNK_BYTES) c = WIRE_CHUNK_BYTES;
                        if (qp_post_send(r->qp, sb + offs[i] + sub, (uint32_t)c, r->mr_send->lkey, (uint64_t)(2000 + n_sends)) != 0)
                            return RDMA_ERR_IO;
                        sub += c;
                        n_sends++;
                    }
                }
                int pr = poll_data_rails(ctx, R, n_sends);
                if (pr != RDMA_OK) return pr;
                for (int i = 0; i < R; i++) {
                    if (lens[i] > 0) atomic_fetch_add_explicit(&ctx->per_rail_bytes_sent[i], lens[i], memory_order_relaxed);
                }
            }
        }
        off += chunk;
    }
    return RDMA_OK;
}

int rdma_ctrl_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes) {
    if (!ctx || ctx->tcp_fd < 0) return RDMA_ERR_INVALID;
    if (nbytes == 0) return RDMA_OK;
    if (ctx->rank == 0) {
        return tcp_send_all(ctx->tcp_fd, buf_ptr, nbytes) == 0 ? RDMA_OK : RDMA_ERR_IO;
    } else {
        return tcp_recv_all_watchdog(ctx, ctx->tcp_fd, buf_ptr, nbytes);
    }
}
