#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RdmaContext RdmaContext;

// Structured return codes
#define RDMA_OK                    0
#define RDMA_ERR_INVALID          -1
#define RDMA_ERR_TIMEOUT          -2
#define RDMA_ERR_WC               -3
#define RDMA_ERR_PEER_DISCONNECTED -4
#define RDMA_ERR_IO               -5

// Default chunk buffer size per slot: 12 MiB (1 WQE x 3 MiB/rail across 4x TB5 rails -> 64 GB/s, within Apple's 15.625 MiB MR cap).
#define RDMA_SLOT_BYTES (12u * 1024u * 1024u)
// Max payload per slot when BOTH ping-pong slots are simultaneously armed in Zero-Barrier Streamed RDMA
// (2 x 1.5 MiB/rail = 3.0 MiB/rail <= 3.5 MiB/rail posted-RECV cap).
#define RDMA_STREAM_MAX_BYTES (6u * 1024u * 1024u)
#define RDMA_DUAL_RAIL_THRESHOLD (32u * 1024u)
#define RDMA_MAX_RAILS 4

typedef struct {
    char name[64];
    char ipv4[32];
    uint64_t node_guid;
    uint32_t port_state;   // 4 = IBV_PORT_ACTIVE
    uint32_t active_mtu;
    int32_t sgid_index;    // GID table index of IPv4-mapped GID (-1 if none)
    uint8_t has_ipv4_gid;
    uint8_t is_active;
} RdmaDeviceInfo;

typedef struct {
    uint64_t per_rail_bytes_sent[RDMA_MAX_RAILS];
    uint64_t per_rail_bytes_recv[RDMA_MAX_RAILS];
    uint64_t rdma_allreduce_ops;
    uint64_t rdma_allreduce_ns_total;
    uint64_t rdma_barrier_ops;
    uint64_t timeouts;
} RdmaStats;

// Discover RDMA devices via librdma.dylib (ibv_get_device_list + query_port + query_gid).
// Returns number of devices written to out_devs (up to max_devs), or negative on error.
int rdma_discover_devices(RdmaDeviceInfo* out_devs, int max_devs);

// Initialize 2-rank RDMA link over 1..4 Thunderbolt RDMA devices (e.g. "rdma_en2,rdma_en13,rdma_en3,rdma_en4").
// Pass dev0 == NULL or "auto" (with dev1 == NULL or "auto") to auto-discover up to 4 active devices with IPv4-mapped GIDs.
// Pass comma-separated names in dev0 (e.g. "rdma_en2,rdma_en13,rdma_en3,rdma_en4") for explicit multi-rail selection.
// Pass dev1 == "none" or "" with a single dev0 for single-rail fallback, or explicit (dev0, dev1) for 2-rail selection.
// Peer QPs are paired by /30 IPv4 subnet so physical cable ordering differences cannot cross-wire rails.
// For rank 0: bind_or_peer_ip is bind IP (e.g. "192.168.0.1" or "0.0.0.0").
// For rank 1: bind_or_peer_ip is rank 0 IP (e.g. "192.168.0.1").
RdmaContext* rdma_init(int rank, int world_size,
                       const char* bind_or_peer_ip, uint16_t port,
                       const char* dev0, const char* dev1);

void rdma_destroy(RdmaContext* ctx);

int rdma_rank(const RdmaContext* ctx);
int rdma_num_rails(const RdmaContext* ctx);
const char* rdma_rail_name(const RdmaContext* ctx, int rail_idx);

// Configure bounded poll timeout (default 10000 ms after init; 30000 ms during init).
void rdma_set_poll_timeout_ms(RdmaContext* ctx, uint32_t timeout_ms);

// Liveness watchdog query (returns 1 if peer is alive, 0 if disconnected/aborted).
int rdma_is_peer_alive(const RdmaContext* ctx);

// Register optional callback invoked from watchdog thread on Rank 0 disconnect.
typedef void (*RdmaPeerDeadCb)(void* user_arg);
void rdma_set_peer_dead_cb(RdmaContext* ctx, RdmaPeerDeadCb cb, void* user_arg);

// Telemetry counters
void rdma_get_stats(const RdmaContext* ctx, RdmaStats* out_stats);
void rdma_reset_stats(RdmaContext* ctx);

// Direct pointers to 16 KiB page-aligned send/recv staging buffers (RDMA_SLOT_BYTES each).
void* rdma_send_buf(RdmaContext* ctx);
void* rdma_recv_buf(RdmaContext* ctx);
size_t rdma_slot_bytes(const RdmaContext* ctx);
size_t rdma_stream_max_bytes(const RdmaContext* ctx);

// Dual-Size Zero-Barrier Ping-Pong Streamed RDMA (62 layers x 2 = 124 AllReduces -> 1 barrier!).
// Slot 0 (offset 0) carries o_proj FP32 (nbytes0), Slot 1 (offset 6 MiB) carries moe_combined BF16 (nbytes1).
// Strict lockstep order: Slot 0 -> repost(0) -> Slot 1 -> repost(1) -> ...; omit repost on final layer!
int rdma_stream_begin_dual(RdmaContext* ctx, size_t nbytes0, size_t nbytes1);
int rdma_stream_repost_recv(RdmaContext* ctx, int slot);
int rdma_stream_allreduce_sum_f32(RdmaContext* ctx, int slot, const float* in_ptr, float* out_ptr, size_t count);
int rdma_stream_allreduce_sum_bf16(RdmaContext* ctx, int slot, const uint16_t* in_ptr, uint16_t* out_ptr, size_t count);

// Synchronous barrier across both ranks (over dedicated ctrl_qp).
int rdma_barrier(RdmaContext* ctx);

// Raw bidirectional exchange across active rails.
int rdma_exchange(RdmaContext* ctx, const void* send_ptr, void* recv_ptr, size_t nbytes);

// All-Reduce Sum (BF16: uint16_t IEEE bfloat16, FP32-accurate NEON accumulate).
int rdma_allreduce_sum_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr, size_t count);

// All-Reduce Sum (FP32, NEON vectorized).
int rdma_allreduce_sum_f32(RdmaContext* ctx, const float* in_ptr, float* out_ptr, size_t count);

// All-Gather: [rank0_bytes, rank1_bytes].
int rdma_allgather(RdmaContext* ctx, const void* in_ptr, void* out_ptr, size_t bytes_per_rank);

// Row-interleaved BF16 All-Gather.
int rdma_allgather_interleave_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr,
                                   size_t num_rows, size_t half_cols);

// Broadcast `nbytes` from `root_rank` (0 or 1) to the other rank.
int rdma_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes, int root_rank);

// Reliable blocking control broadcast from rank 0 to rank 1 over the TCP side-channel
// with watchdog liveness checking (returns RDMA_ERR_PEER_DISCONNECTED if Rank 0 dies).
int rdma_ctrl_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes);

#ifdef __cplusplus
}
#endif
