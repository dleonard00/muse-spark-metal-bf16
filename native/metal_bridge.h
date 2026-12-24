#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MMContext MMContext;
typedef struct MMBuffer MMBuffer;
typedef struct MMPipeline MMPipeline;
typedef struct MMArgTable MMArgTable;

typedef struct {
    char device_name[128];
    uint64_t memory_size;
    uint64_t max_recommended_working_set_size;
    uint64_t max_buffer_length;
    uint32_t supports_metal4;
    uint32_t has_unified_memory;
} MMDeviceInfo;

typedef struct {
    uint64_t gpu_start_ns;
    uint64_t gpu_end_ns;
    uint64_t wall_ns;
    int status; // 0 = ok
} MMCommitTiming;

typedef struct {
    uint64_t phys_mem_bytes;
    uint64_t recommended_max_working_set_bytes;
    uint64_t metal_allocated_bytes;
    uint64_t agx_alloc_system_bytes;
    uint64_t agx_in_use_system_bytes;
    uint64_t task_rss_bytes;
    uint64_t vm_free_bytes;
    uint64_t vm_active_bytes;
    uint64_t vm_inactive_bytes;
    uint64_t vm_wired_bytes;
    uint64_t vm_compressed_bytes;
    uint64_t swap_used_bytes;
    uint64_t swap_total_bytes;
} MMMemoryTelemetry;

// Lifecycle
MMContext* mm_init(const char* metallib_path);
void mm_destroy(MMContext* ctx);
void mm_get_device_info(MMContext* ctx, MMDeviceInfo* out_info);

// Memory & GPU telemetry (IORegistry AGXAccelerator + Metal + vm_stat + task_info + swapusage)
void mm_get_memory_telemetry(MMContext* ctx, MMMemoryTelemetry* out_tel);

// Unified-memory MTLBuffer allocation (storageModeShared, auto-tracked in residency set)
MMBuffer* mm_buf_alloc(MMContext* ctx, size_t size);
// Wrap page-aligned (16 KiB) external memory with zero copy
MMBuffer* mm_buf_wrap_nocopy(MMContext* ctx, void* aligned_ptr, size_t size);
void mm_buf_free(MMContext* ctx, MMBuffer* buf);
void* mm_buf_contents(const MMBuffer* buf);
uint64_t mm_buf_gpu_addr(const MMBuffer* buf);
size_t mm_buf_size(const MMBuffer* buf);

// GPU-striped first-touch across M5 Ultra memory channels
int mm_gpu_first_touch_striped(MMContext* ctx, MMBuffer* buf, uint64_t seed);

// Commit all allocated buffers into the Metal 4 residency set
int mm_residency_commit(MMContext* ctx);
// Drain GPU and detach/end residency set BEFORE freeing MTLBuffers on shutdown
void mm_residency_release(MMContext* ctx);

// Compute pipeline from loaded metallib
MMPipeline* mm_pipeline_create(MMContext* ctx, const char* fn_name);
void mm_pipeline_destroy(MMPipeline* pipe);
uint32_t mm_pipeline_max_threads(const MMPipeline* pipe);
uint32_t mm_pipeline_simd_width(const MMPipeline* pipe);

// Metal 4 Argument Table
MMArgTable* mm_argtable_create(MMContext* ctx, uint32_t max_buffers);
void mm_argtable_destroy(MMArgTable* at);
void mm_argtable_set_addr(MMArgTable* at, uint32_t index, uint64_t gpu_addr);

// Ring buffer for small kernel parameter structs (reset on mm_cmd_begin)
uint64_t mm_push_constants(MMContext* ctx, const void* data, size_t size);

// Command buffer & compute encoder lifecycle (Metal 4 MTL4CommandBuffer)
int mm_cmd_begin(MMContext* ctx);
int mm_enc_begin(MMContext* ctx);
void mm_enc_set_pipeline(MMContext* ctx, MMPipeline* pipe);
void mm_enc_set_argtable(MMContext* ctx, MMArgTable* at);
void mm_enc_set_tg_mem(MMContext* ctx, size_t bytes, uint32_t index);
void mm_enc_barrier(MMContext* ctx);
void mm_enc_dispatch_tg(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz);
void mm_enc_dispatch_tg_indirect(MMContext* ctx, uint64_t indirect_gpu_addr,
                                 uint32_t tx, uint32_t ty, uint32_t tz);
void mm_enc_dispatch_threads(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t tx, uint32_t ty, uint32_t tz);
void mm_enc_copy_buf(MMContext* ctx, MMBuffer* src, size_t src_off,
                     MMBuffer* dst, size_t dst_off, size_t size);
void mm_enc_end(MMContext* ctx);

// Submit and wait
int mm_cmd_submit_and_wait(MMContext* ctx, MMCommitTiming* timing);

// Async submit + separate wait
uint64_t mm_cmd_submit_async(MMContext* ctx);
int mm_cmd_wait_ticket(MMContext* ctx, uint64_t ticket);

// Pin thread/process to Apple Silicon USER_INTERACTIVE QoS
void mm_set_qos_interactive(void);

#ifdef __cplusplus
}
#endif
