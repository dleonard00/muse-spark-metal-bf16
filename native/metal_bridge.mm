#import "metal_bridge.h"
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/mach_time.h>
#include <atomic>
#include <errno.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t monotonic_ns(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return mach_absolute_time() * tb.numer / tb.denom;
}

struct MMBuffer {
    id<MTLBuffer> buf;
    void* contents;
    uint64_t gpu_addr;
    size_t size;
};

struct MMPipeline {
    id<MTLComputePipelineState> pso;
    uint32_t max_threads;
    uint32_t simd_width;
};

struct MMArgTable {
    id<MTL4ArgumentTable> table;
};

static constexpr size_t CONST_RING_SIZE = 4 * 1024 * 1024;
static constexpr int CMD_RING = 4;
static constexpr size_t CONST_SLOT_SIZE = CONST_RING_SIZE / CMD_RING;

struct MMContext {
    id<MTLDevice> device;
    id<MTLLibrary> library;
    id<MTLLibrary> extra_libs[8];
    int num_extra_libs;
    id<NSObject> latency_activity;
    id<MTL4CommandQueue> queue;
    id<MTL4CommandAllocator> allocators[CMD_RING];
    id<MTL4CommandBuffer> cmdbufs[CMD_RING];
    id<MTL4CommandBuffer> cmdbuf;
    int ring_idx;
    id<MTL4ComputeCommandEncoder> encoder;
    id<MTLResidencySet> residency;
    id<MTLSharedEvent> event;
    MTLSharedEventListener* listener;
    dispatch_queue_t event_queue;
    uint64_t event_counter;

    MMBuffer* const_buf;
    size_t const_offset;
    bool residency_dirty;
    int residency_attach_countdown;

    MMPipeline* first_touch_pipe;
    MMArgTable* first_touch_at;

    // GPU residency keep-alive (prevents macOS AGX 280+ GiB residency context sleep during >1.5s RDMA/SSD/encode waits)
    pthread_mutex_t queue_mu;
    pthread_cond_t ka_cv;
    pthread_t ka_thread;
    bool ka_started;
    bool ka_stop;
    std::atomic<uint64_t> last_submit_ns;
    std::atomic<bool> main_busy;
    id<MTL4CommandAllocator> ka_alloc;
    id<MTL4CommandBuffer> ka_cmdbuf;
    id<MTLSharedEvent> ka_event;
    uint64_t ka_event_counter;
    MMBuffer* ka_buf;
    MMArgTable* ka_at;
};

static void* gpu_keepalive_thread_fn(void* raw) {
    MMContext* ctx = (MMContext*)raw;
    struct TouchParams {
        uint64_t num_vec;
        uint64_t seed;
    };
    while (true) {
        pthread_mutex_lock(&ctx->queue_mu);
        if (ctx->ka_stop) {
            pthread_mutex_unlock(&ctx->queue_mu);
            break;
        }
        struct timeval tv;
        gettimeofday(&tv, nullptr);
        struct timespec ts;
        ts.tv_sec = tv.tv_sec;
        ts.tv_nsec = (tv.tv_usec + 250000L) * 1000L;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&ctx->ka_cv, &ctx->queue_mu, &ts);
        if (ctx->ka_stop) {
            pthread_mutex_unlock(&ctx->queue_mu);
            break;
        }

        uint64_t now = monotonic_ns();
        uint64_t last = ctx->last_submit_ns.load(std::memory_order_acquire);
        bool busy = ctx->main_busy.load(std::memory_order_acquire);
        bool can_ping = (!busy && !ctx->residency_dirty && ctx->first_touch_pipe &&
                         ctx->ka_alloc && ctx->ka_cmdbuf && ctx->ka_event && ctx->ka_buf && ctx->ka_at &&
                         last > 0 && (now > last) && (now - last) >= 350000000ULL);
        uint64_t ticket = 0;
        if (can_ping) {
            @autoreleasepool {
                TouchParams* tp = (TouchParams*)((uint8_t*)ctx->ka_buf->contents + 64);
                tp->num_vec = 1;
                tp->seed = 0x12345678ULL;
                [ctx->ka_at->table setAddress:ctx->ka_buf->gpu_addr atIndex:0];
                [ctx->ka_at->table setAddress:(ctx->ka_buf->gpu_addr + 64) atIndex:1];

                [ctx->ka_alloc reset];
                [ctx->ka_cmdbuf beginCommandBufferWithAllocator:ctx->ka_alloc];
                id<MTL4ComputeCommandEncoder> enc = [ctx->ka_cmdbuf computeCommandEncoder];
                if (enc) {
                    [enc setComputePipelineState:ctx->first_touch_pipe->pso];
                    [enc setArgumentTable:ctx->ka_at->table];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                }
                [ctx->ka_cmdbuf endCommandBuffer];
                id<MTL4CommandBuffer> cbs[1] = { ctx->ka_cmdbuf };
                [ctx->queue commit:cbs count:1];
                ticket = ++ctx->ka_event_counter;
                [ctx->queue signalEvent:ctx->ka_event value:ticket];
                ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
            }
        }
        pthread_mutex_unlock(&ctx->queue_mu);

        if (ticket > 0) {
            [ctx->ka_event waitUntilSignaledValue:ticket timeoutMS:10000];
        }
    }
    return nullptr;
}

static void query_agx_memory(uint64_t* out_alloc, uint64_t* out_in_use) {
    *out_alloc = 0;
    *out_in_use = 0;
    CFMutableDictionaryRef matching = IOServiceMatching("AGXAccelerator");
    if (!matching) return;
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, matching);
    if (!service) return;
    CFTypeRef prop = IORegistryEntryCreateCFProperty(service, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
    if (prop && CFGetTypeID(prop) == CFDictionaryGetTypeID()) {
        NSDictionary* dict = (__bridge NSDictionary*)prop;
        NSNumber* allocNum = dict[@"Alloc system memory"];
        NSNumber* inUseNum = dict[@"In use system memory"];
        if ([allocNum isKindOfClass:[NSNumber class]]) *out_alloc = allocNum.unsignedLongLongValue;
        if ([inUseNum isKindOfClass:[NSNumber class]]) *out_in_use = inUseNum.unsignedLongLongValue;
    }
    if (prop) CFRelease(prop);
    IOObjectRelease(service);
}

extern "C" {

MMContext* mm_init(const char* metallib_path) {
    @autoreleasepool {
        // Prevent macOS App Nap / SSH background-session AGX GPU DVFS downclocking on Rank 0 & Rank 1!
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        id<NSObject> latency_act = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleSystemSleepDisabled)
                              reason:@"muse-spark-bf16 TP=2/EP=2 realtime Metal4 inference"];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[metal] MTLCreateSystemDefaultDevice() failed\n");
            [[NSProcessInfo processInfo] endActivity:latency_act];
            return nullptr;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        id<MTLLibrary> extra_libs[8] = { nil };
        int num_extra_libs = 0;
        const char* force_rt = getenv("MUSE_RUNTIME_METAL");
        bool want_runtime = (force_rt && force_rt[0] == '1');
        if (!want_runtime && metallib_path && metallib_path[0] != '\0') {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
            lib = [dev newLibraryWithURL:url error:&err];
            if (!lib) {
                fprintf(stderr, "[metal] Could not load metallib '%s' (%s); falling back to Zero-Xcode runtime Metal 4.1 compiler...\n",
                        metallib_path, err ? err.localizedDescription.UTF8String : "not found");
                want_runtime = true;
            }
        }
        if (want_runtime && !lib) {
            // Zero-Xcode runtime Metal 4.1 compilation fallback (searches ./metal, ../metal, ../../metal relative to metallib/cwd)
            NSFileManager* fm = [NSFileManager defaultManager];
            NSMutableArray<NSString*>* searchDirs = [NSMutableArray array];
            const char* env_dir = getenv("MUSE_METAL_DIR");
            if (env_dir && env_dir[0] != '\0') {
                [searchDirs addObject:[NSString stringWithUTF8String:env_dir]];
            }
            if (metallib_path && metallib_path[0] != '\0') {
                NSString* base = [[NSString stringWithUTF8String:metallib_path] stringByDeletingLastPathComponent];
                [searchDirs addObject:[base stringByAppendingPathComponent:@"metal"]];
                [searchDirs addObject:[[base stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"metal"]];
                [searchDirs addObject:[[[base stringByDeletingLastPathComponent] stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"metal"]];
            }
            [searchDirs addObject:@"metal"];
            NSString* metalDir = nil;
            for (NSString* cand in searchDirs) {
                if ([fm fileExistsAtPath:[cand stringByAppendingPathComponent:@"common.metal"]]) {
                    metalDir = cand;
                    break;
                }
            }
            if (metalDir) {
                NSString* commonSrc = [NSString stringWithContentsOfFile:[metalDir stringByAppendingPathComponent:@"common.metal"]
                                                                encoding:NSUTF8StringEncoding error:&err];
                static const char* kFiles[] = {
                    "kernels_bf16.metal",
                    "kernels_attention.metal",
                    "kernels_moe.metal",
                    "kernels_vision.metal",
                    "kernels_audio.metal",
                    "kernels_kimi.metal",
                    "kernels_draft.metal",
                };
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                opts.languageVersion = MTLLanguageVersion4_0;
                if (@available(macOS 26.0, *)) {
                    opts.languageVersion = (MTLLanguageVersion)0x40001; // Metal 4.1
                }
                opts.mathMode = MTLMathModeFast;
                for (size_t fi = 0; fi < sizeof(kFiles) / sizeof(kFiles[0]); fi++) {
                    NSString* fname = [NSString stringWithUTF8String:kFiles[fi]];
                    NSString* fpath = [metalDir stringByAppendingPathComponent:fname];
                    if (![fm fileExistsAtPath:fpath]) continue;
                    NSString* src = [NSString stringWithContentsOfFile:fpath encoding:NSUTF8StringEncoding error:&err];
                    if (!src) continue;
                    NSString* clean = [src stringByReplacingOccurrencesOfString:@"#include \"common.metal\"" withString:@""];
                    NSString* full = commonSrc ? [NSString stringWithFormat:@"%@\n%@\n", commonSrc, clean] : clean;
                    NSError* cerr = nil;
                    id<MTLLibrary> flib = [dev newLibraryWithSource:full options:opts error:&cerr];
                    if (!flib) {
                        fprintf(stderr, "[metal] Runtime Metal 4.1 compile failed for %s: %s\n",
                                kFiles[fi], cerr ? cerr.localizedDescription.UTF8String : "unknown");
                        [[NSProcessInfo processInfo] endActivity:latency_act];
                        return nullptr;
                    }
                    if (!lib) {
                        lib = flib;
                    } else if (num_extra_libs < 8) {
                        extra_libs[num_extra_libs++] = flib;
                    }
                }
                if (lib) {
                    fprintf(stderr, "[metal] Zero-Xcode runtime Metal 4.1 compiled %d shader libraries from '%s'\n",
                            1 + num_extra_libs, metalDir.UTF8String);
                }
            }
            if (!lib && metallib_path && metallib_path[0] != '\0') {
                fprintf(stderr, "[metal] Failed to load or runtime-compile Metal 4.1 library '%s'\n", metallib_path);
                [[NSProcessInfo processInfo] endActivity:latency_act];
                return nullptr;
            }
        }

        MTL4CommandQueueDescriptor* qdesc = [[MTL4CommandQueueDescriptor alloc] init];
        qdesc.label = @"muse-spark-bf16-q";
        id<MTL4CommandQueue> queue = [dev newMTL4CommandQueueWithDescriptor:qdesc error:&err];
        if (!queue) {
            fprintf(stderr, "[metal] newMTL4CommandQueueWithDescriptor failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }

        id<MTL4CommandAllocator> allocs[CMD_RING];
        id<MTL4CommandBuffer> cbs[CMD_RING];
        for (int i = 0; i < CMD_RING; i++) {
            allocs[i] = [dev newCommandAllocator];
            cbs[i] = [dev newCommandBuffer];
            if (!allocs[i] || !cbs[i]) {
                fprintf(stderr, "[metal] newCommandAllocator/newCommandBuffer(%d) failed\n", i);
                return nullptr;
            }
        }

        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.label = @"muse-spark-bf16-residency";
        rdesc.initialCapacity = 256;
        id<MTLResidencySet> res = [dev newResidencySetWithDescriptor:rdesc error:&err];
        if (!res) {
            fprintf(stderr, "[metal] newResidencySetWithDescriptor failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        [res commit];
        [queue addResidencySet:res];

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (!ev) {
            fprintf(stderr, "[metal] newSharedEvent failed\n");
            return nullptr;
        }
        dispatch_queue_t eq = dispatch_queue_create("com.muse-spark-bf16.event", DISPATCH_QUEUE_SERIAL);
        MTLSharedEventListener* listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:eq];

        MMContext* ctx = new MMContext();
        ctx->device = dev;
        ctx->library = lib;
        for (int i = 0; i < 8; i++) ctx->extra_libs[i] = extra_libs[i];
        ctx->num_extra_libs = num_extra_libs;
        ctx->latency_activity = latency_act;
        ctx->queue = queue;
        for (int i = 0; i < CMD_RING; i++) {
            ctx->allocators[i] = allocs[i];
            ctx->cmdbufs[i] = cbs[i];
        }
        ctx->cmdbuf = cbs[0];
        ctx->ring_idx = 0;
        ctx->encoder = nil;
        ctx->residency = res;
        ctx->event = ev;
        ctx->listener = listener;
        ctx->event_queue = eq;
        ctx->event_counter = 0;
        ctx->const_buf = nullptr;
        ctx->const_offset = 0;
        ctx->residency_dirty = false;
        ctx->residency_attach_countdown = 1;
        ctx->first_touch_pipe = nullptr;
        ctx->first_touch_at = nullptr;
        pthread_mutex_init(&ctx->queue_mu, nullptr);
        pthread_cond_init(&ctx->ka_cv, nullptr);
        ctx->ka_started = false;
        ctx->ka_stop = false;
        ctx->last_submit_ns.store(0, std::memory_order_relaxed);
        ctx->main_busy.store(false, std::memory_order_relaxed);
        ctx->ka_alloc = nil;
        ctx->ka_cmdbuf = nil;
        ctx->ka_event = nil;
        ctx->ka_event_counter = 0;
        ctx->ka_buf = nullptr;
        ctx->ka_at = nullptr;

        ctx->const_buf = mm_buf_alloc(ctx, CONST_RING_SIZE);
        if (!ctx->const_buf) {
            mm_destroy(ctx);
            return nullptr;
        }
        if (ctx->library) {
            ctx->first_touch_pipe = mm_pipeline_create(ctx, "mm_first_touch_striped");
            if (ctx->first_touch_pipe) {
                ctx->first_touch_at = mm_argtable_create(ctx, 4);
                ctx->ka_alloc = [dev newCommandAllocator];
                ctx->ka_cmdbuf = [dev newCommandBuffer];
                ctx->ka_event = [dev newSharedEvent];
                ctx->ka_buf = mm_buf_alloc(ctx, 256);
                ctx->ka_at = mm_argtable_create(ctx, 4);
            }
        }
        mm_residency_commit(ctx);
        if (ctx->first_touch_pipe && ctx->ka_alloc && ctx->ka_cmdbuf && ctx->ka_event && ctx->ka_buf && ctx->ka_at) {
            if (pthread_create(&ctx->ka_thread, nullptr, gpu_keepalive_thread_fn, ctx) == 0) {
                ctx->ka_started = true;
            }
        }
        return ctx;
    }
}

void mm_residency_release(MMContext* ctx) {
    if (!ctx) return;
    if (ctx->ka_started) {
        pthread_mutex_lock(&ctx->queue_mu);
        ctx->ka_stop = true;
        pthread_cond_broadcast(&ctx->ka_cv);
        pthread_mutex_unlock(&ctx->queue_mu);
        pthread_join(ctx->ka_thread, nullptr);
        ctx->ka_started = false;
    }
    @autoreleasepool {
        if (ctx->ka_event && ctx->ka_event_counter > 0 && ctx->ka_event.signaledValue < ctx->ka_event_counter) {
            [ctx->ka_event waitUntilSignaledValue:ctx->ka_event_counter timeoutMS:5000];
        }
        if (ctx->event && ctx->event_counter > 0 && ctx->event.signaledValue < ctx->event_counter) {
            [ctx->event waitUntilSignaledValue:ctx->event_counter timeoutMS:10000];
        }
        ctx->encoder = nil;
        ctx->cmdbuf = nil;
        ctx->ka_cmdbuf = nil;
        ctx->ka_alloc = nil;
        ctx->ka_event = nil;
        for (int i = 0; i < CMD_RING; i++) {
            ctx->cmdbufs[i] = nil;
            ctx->allocators[i] = nil;
        }
        if (ctx->queue && ctx->residency) {
            [ctx->queue removeResidencySet:ctx->residency];
        }
        if (ctx->residency) {
            [ctx->residency removeAllAllocations];
            [ctx->residency commit];
            [ctx->residency endResidency];
            ctx->residency_dirty = false;
            ctx->residency = nil;
        }
        if (ctx->latency_activity) {
            [[NSProcessInfo processInfo] endActivity:ctx->latency_activity];
            ctx->latency_activity = nil;
        }
    }
}

void mm_destroy(MMContext* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        mm_residency_release(ctx);
        if (ctx->ka_at) {
            mm_argtable_destroy(ctx->ka_at);
            ctx->ka_at = nullptr;
        }
        if (ctx->ka_buf) {
            ctx->ka_buf->buf = nil;
            delete ctx->ka_buf;
            ctx->ka_buf = nullptr;
        }
        if (ctx->first_touch_at) {
            mm_argtable_destroy(ctx->first_touch_at);
            ctx->first_touch_at = nullptr;
        }
        if (ctx->first_touch_pipe) {
            mm_pipeline_destroy(ctx->first_touch_pipe);
            ctx->first_touch_pipe = nullptr;
        }
        if (ctx->const_buf) {
            ctx->const_buf->buf = nil;
            delete ctx->const_buf;
            ctx->const_buf = nullptr;
        }
        ctx->queue = nil;
        ctx->residency = nil;
        for (int i = 0; i < 8; i++) ctx->extra_libs[i] = nil;
        ctx->num_extra_libs = 0;
        ctx->listener = nil;
        ctx->event = nil;
        ctx->library = nil;
        ctx->device = nil;
        pthread_cond_destroy(&ctx->ka_cv);
        pthread_mutex_destroy(&ctx->queue_mu);
        delete ctx;
    }
}

void mm_get_device_info(MMContext* ctx, MMDeviceInfo* out_info) {
    if (!out_info) return;
    @autoreleasepool {
        memset(out_info, 0, sizeof(*out_info));
        out_info->memory_size = [[NSProcessInfo processInfo] physicalMemory];
        if (!ctx || !ctx->device) return;
        const char* name = ctx->device.name.UTF8String;
        if (name) {
            strncpy(out_info->device_name, name, sizeof(out_info->device_name) - 1);
        }
        out_info->max_recommended_working_set_size = ctx->device.recommendedMaxWorkingSetSize;
        out_info->max_buffer_length = ctx->device.maxBufferLength;
        out_info->supports_metal4 = 1;
        out_info->has_unified_memory = ctx->device.hasUnifiedMemory ? 1 : 0;
    }
}

void mm_get_memory_telemetry(MMContext* ctx, MMMemoryTelemetry* out_tel) {
    if (!out_tel) return;
    @autoreleasepool {
        memset(out_tel, 0, sizeof(*out_tel));
        out_tel->phys_mem_bytes = [[NSProcessInfo processInfo] physicalMemory];

        if (ctx && ctx->device) {
            out_tel->recommended_max_working_set_bytes = ctx->device.recommendedMaxWorkingSetSize;
            out_tel->metal_allocated_bytes = ctx->device.currentAllocatedSize;
        }

        query_agx_memory(&out_tel->agx_alloc_system_bytes, &out_tel->agx_in_use_system_bytes);

        mach_task_basic_info_data_t task_info_data;
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&task_info_data, &count) == KERN_SUCCESS) {
            out_tel->task_rss_bytes = (uint64_t)task_info_data.resident_size;
        }

        vm_size_t page_size = 16384;
        host_page_size(mach_host_self(), &page_size);
        vm_statistics64_data_t vm_stats;
        mach_msg_type_number_t vm_count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm_stats, &vm_count) == KERN_SUCCESS) {
            out_tel->vm_free_bytes = (uint64_t)vm_stats.free_count * (uint64_t)page_size;
            out_tel->vm_active_bytes = (uint64_t)vm_stats.active_count * (uint64_t)page_size;
            out_tel->vm_inactive_bytes = (uint64_t)vm_stats.inactive_count * (uint64_t)page_size;
            out_tel->vm_wired_bytes = (uint64_t)vm_stats.wire_count * (uint64_t)page_size;
            out_tel->vm_compressed_bytes = (uint64_t)vm_stats.compressor_page_count * (uint64_t)page_size;
        }

        struct xsw_usage xsw;
        size_t xsw_len = sizeof(xsw);
        if (sysctlbyname("vm.swapusage", &xsw, &xsw_len, nullptr, 0) == 0) {
            out_tel->swap_used_bytes = (uint64_t)xsw.xsu_used;
            out_tel->swap_total_bytes = (uint64_t)xsw.xsu_total;
        }
    }
}

MMBuffer* mm_buf_alloc(MMContext* ctx, size_t size) {
    if (!ctx || size == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithLength(%zu) failed\n", size);
            return nullptr;
        }
        pthread_mutex_lock(&ctx->queue_mu);
        [ctx->residency addAllocation:b];
        ctx->residency_dirty = true;
        pthread_mutex_unlock(&ctx->queue_mu);

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

MMBuffer* mm_buf_wrap_nocopy(MMContext* ctx, void* aligned_ptr, size_t size) {
    if (!ctx || !aligned_ptr || size == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithBytesNoCopy:aligned_ptr
                                                         length:size
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithBytesNoCopy(%p, %zu) failed\n", aligned_ptr, size);
            return nullptr;
        }
        pthread_mutex_lock(&ctx->queue_mu);
        [ctx->residency addAllocation:b];
        ctx->residency_dirty = true;
        pthread_mutex_unlock(&ctx->queue_mu);

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

void mm_buf_free(MMContext* ctx, MMBuffer* buf) {
    if (!buf) return;
    @autoreleasepool {
        if (ctx && ctx->residency && buf->buf) {
            pthread_mutex_lock(&ctx->queue_mu);
            [ctx->residency removeAllocation:buf->buf];
            ctx->residency_dirty = true;
            pthread_mutex_unlock(&ctx->queue_mu);
        }
        buf->buf = nil;
        delete buf;
    }
}

void* mm_buf_contents(const MMBuffer* buf) {
    return buf ? buf->contents : nullptr;
}

uint64_t mm_buf_gpu_addr(const MMBuffer* buf) {
    return buf ? buf->gpu_addr : 0;
}

size_t mm_buf_size(const MMBuffer* buf) {
    return buf ? buf->size : 0;
}

int mm_gpu_first_touch_striped(MMContext* ctx, MMBuffer* buf, uint64_t seed) {
    if (!ctx || !buf || !buf->contents || buf->size == 0) return -1;
    if (mm_residency_commit(ctx) != 0) return -1;

    if (!ctx->first_touch_pipe && ctx->library) {
        ctx->first_touch_pipe = mm_pipeline_create(ctx, "mm_first_touch_striped");
        if (!ctx->first_touch_pipe) {
            ctx->first_touch_pipe = mm_pipeline_create(ctx, "bench_fill_bw");
        }
        if (ctx->first_touch_pipe && !ctx->first_touch_at) {
            ctx->first_touch_at = mm_argtable_create(ctx, 4);
        }
    }

    if (ctx->first_touch_pipe && ctx->first_touch_at && buf->size >= 16) {
        struct TouchParams {
            uint64_t num_vec;
            uint64_t seed;
        } params = {
            .num_vec = buf->size / 16,
            .seed = seed ? seed : 0x3F803F803F803F80ULL,
        };
        if (mm_cmd_begin(ctx) == 0) {
            uint64_t pa = mm_push_constants(ctx, &params, sizeof(params));
            if (mm_enc_begin(ctx) == 0) {
                mm_enc_set_pipeline(ctx, ctx->first_touch_pipe);
                mm_argtable_set_addr(ctx->first_touch_at, 0, buf->gpu_addr);
                mm_argtable_set_addr(ctx->first_touch_at, 1, pa);
                mm_enc_set_argtable(ctx, ctx->first_touch_at);
                mm_enc_dispatch_tg(ctx, 1024, 1, 1, 256, 1, 1);
                mm_enc_end(ctx);
                if (mm_cmd_submit_and_wait(ctx, nullptr) == 0) {
                    return 0;
                }
            }
        }
    }

    // Fallback: touch 16 KiB pages across memory channels via GCD
    volatile uint8_t* ptr = (volatile uint8_t*)buf->contents;
    size_t sz = buf->size;
    size_t page = 16384;
    size_t n_pages = (sz + page - 1) / page;
    dispatch_apply(n_pages, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
        size_t off = idx * page;
        if (off < sz) ptr[off] = (uint8_t)(seed ^ idx);
    });
    return 0;
}

int mm_residency_commit(MMContext* ctx) {
    if (!ctx) return -1;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->queue_mu);
        if (ctx->residency_dirty) {
            [ctx->residency commit];
            [ctx->residency requestResidency];
            ctx->residency_dirty = false;
            ctx->residency_attach_countdown = 0;
        }
        pthread_mutex_unlock(&ctx->queue_mu);
        return 0;
    }
}

MMPipeline* mm_pipeline_create(MMContext* ctx, const char* fn_name) {
    if (!ctx || !ctx->library || !fn_name) return nullptr;
    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [ctx->library newFunctionWithName:name];
        for (int i = 0; !fn && i < ctx->num_extra_libs; i++) {
            if (ctx->extra_libs[i]) fn = [ctx->extra_libs[i] newFunctionWithName:name];
        }
        if (!fn) {
            fprintf(stderr, "[metal] Function '%s' not found in metallib\n", fn_name);
            return nullptr;
        }
        NSError* err = nil;
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithDescriptor:desc
                                                                                     options:MTLPipelineOptionNone
                                                                                  reflection:nil
                                                                                       error:&err];
        if (!pso) {
            fprintf(stderr, "[metal] Pipeline '%s' build failed: %s\n",
                    fn_name, err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        MMPipeline* out = new MMPipeline();
        out->pso = pso;
        out->max_threads = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        out->simd_width = (uint32_t)pso.threadExecutionWidth;
        return out;
    }
}

void mm_pipeline_destroy(MMPipeline* pipe) {
    if (!pipe) return;
    @autoreleasepool {
        pipe->pso = nil;
        delete pipe;
    }
}

uint32_t mm_pipeline_max_threads(const MMPipeline* pipe) {
    return pipe ? pipe->max_threads : 0;
}

uint32_t mm_pipeline_simd_width(const MMPipeline* pipe) {
    return pipe ? pipe->simd_width : 0;
}

MMArgTable* mm_argtable_create(MMContext* ctx, uint32_t max_buffers) {
    if (!ctx) return nullptr;
    @autoreleasepool {
        MTL4ArgumentTableDescriptor* desc = [[MTL4ArgumentTableDescriptor alloc] init];
        desc.maxBufferBindCount = max_buffers;
        desc.maxTextureBindCount = 0;
        desc.maxSamplerStateBindCount = 0;
        desc.initializeBindings = YES;
        NSError* err = nil;
        id<MTL4ArgumentTable> at = [ctx->device newArgumentTableWithDescriptor:desc error:&err];
        if (!at) {
            fprintf(stderr, "[metal] newArgumentTableWithDescriptor failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        MMArgTable* out = new MMArgTable();
        out->table = at;
        return out;
    }
}

void mm_argtable_destroy(MMArgTable* at) {
    if (!at) return;
    @autoreleasepool {
        at->table = nil;
        delete at;
    }
}

void mm_argtable_set_addr(MMArgTable* at, uint32_t index, uint64_t gpu_addr) {
    if (!at || !at->table) return;
    [at->table setAddress:gpu_addr atIndex:index];
}

uint64_t mm_push_constants(MMContext* ctx, const void* data, size_t size) {
    if (!ctx || !ctx->const_buf || !data || size == 0) return 0;
    size_t aligned = (size + 255u) & ~((size_t)255u);
    size_t slot_base = (size_t)ctx->ring_idx * CONST_SLOT_SIZE;
    size_t slot_end  = slot_base + CONST_SLOT_SIZE;
    if (ctx->const_offset + aligned > slot_end) {
        fprintf(stderr, "[metal] FATAL: const ring slot %d overflow (%zu + %zu > %zu)\n",
                ctx->ring_idx, ctx->const_offset, aligned, slot_end);
        abort();
    }
    uint8_t* dst = (uint8_t*)ctx->const_buf->contents + ctx->const_offset;
    memcpy(dst, data, size);
    uint64_t addr = ctx->const_buf->gpu_addr + ctx->const_offset;
    ctx->const_offset += aligned;
    return addr;
}

int mm_cmd_begin(MMContext* ctx) {
    if (!ctx) return -1;
    @autoreleasepool {
        ctx->main_busy.store(true, std::memory_order_release);
        if (ctx->residency_dirty) {
            pthread_mutex_lock(&ctx->queue_mu);
            if (ctx->residency_dirty) {
                [ctx->residency commit];
                [ctx->residency requestResidency];
                ctx->residency_dirty = false;
                ctx->residency_attach_countdown = 0;
            }
            pthread_mutex_unlock(&ctx->queue_mu);
        }
        ctx->ring_idx = (ctx->ring_idx + 1) % CMD_RING;
        id<MTL4CommandAllocator> alloc = ctx->allocators[ctx->ring_idx];
        ctx->cmdbuf = ctx->cmdbufs[ctx->ring_idx];
        [alloc reset];
        [ctx->cmdbuf beginCommandBufferWithAllocator:alloc];
        ctx->const_offset = (size_t)ctx->ring_idx * CONST_SLOT_SIZE;
        return 0;
    }
}

int mm_enc_begin(MMContext* ctx) {
    if (!ctx) return -1;
    ctx->encoder = [ctx->cmdbuf computeCommandEncoder];
    return ctx->encoder ? 0 : -1;
}

void mm_enc_set_pipeline(MMContext* ctx, MMPipeline* pipe) {
    if (!ctx || !ctx->encoder || !pipe) return;
    [ctx->encoder setComputePipelineState:pipe->pso];
}

void mm_enc_set_argtable(MMContext* ctx, MMArgTable* at) {
    if (!ctx || !ctx->encoder || !at) return;
    [ctx->encoder setArgumentTable:at->table];
}

void mm_enc_set_tg_mem(MMContext* ctx, size_t bytes, uint32_t index) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder setThreadgroupMemoryLength:bytes atIndex:index];
}

void mm_enc_barrier(MMContext* ctx) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
}

void mm_enc_dispatch_tg(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                 threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_dispatch_tg_indirect(MMContext* ctx, uint64_t indirect_gpu_addr,
                                 uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder || indirect_gpu_addr == 0) return;
    [ctx->encoder dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirect_gpu_addr
                                   threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_dispatch_threads(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder dispatchThreads:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_copy_buf(MMContext* ctx, MMBuffer* src, size_t src_off,
                     MMBuffer* dst, size_t dst_off, size_t size) {
    if (!ctx || !ctx->encoder || !src || !dst) return;
    [ctx->encoder copyFromBuffer:src->buf
                    sourceOffset:src_off
                        toBuffer:dst->buf
               destinationOffset:dst_off
                            size:size];
}

void mm_enc_end(MMContext* ctx) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder endEncoding];
    ctx->encoder = nil;
}

uint64_t mm_cmd_submit_async(MMContext* ctx) {
    if (!ctx) return 0;
    @autoreleasepool {
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };
        pthread_mutex_lock(&ctx->queue_mu);
        [ctx->queue commit:cbs count:1];
        uint64_t ticket = ++ctx->event_counter;
        [ctx->queue signalEvent:ctx->event value:ticket];
        ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
        pthread_mutex_unlock(&ctx->queue_mu);
        return ticket;
    }
}

static uint64_t spin_wait_ns(void) {
    static int64_t cached = -1;
    if (cached < 0) {
        const char* env = getenv("MUSE_SPIN_WAIT_MS");
        int ms = env ? atoi(env) : 0;
        if (ms < 0) ms = 0;
        if (ms > 20) ms = 20;
        cached = (int64_t)ms * 1000000LL;
    }
    return (uint64_t)cached;
}

int mm_cmd_wait_ticket(MMContext* ctx, uint64_t ticket) {
    if (!ctx || ticket == 0) return -1;
    if (ctx->event.signaledValue >= ticket) {
        ctx->main_busy.store(false, std::memory_order_release);
        return 0;
    }
    const uint64_t budget = spin_wait_ns();
    if (budget > 0ULL) {
        const uint64_t t0 = monotonic_ns();
        while (ctx->event.signaledValue < ticket) {
            if ((monotonic_ns() - t0) >= budget) break;
            #if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
            #endif
        }
        if (ctx->event.signaledValue >= ticket) {
            ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
            ctx->main_busy.store(false, std::memory_order_release);
            return 0;
        }
    }
    BOOL ok = [ctx->event waitUntilSignaledValue:ticket timeoutMS:60000];
    ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
    ctx->main_busy.store(false, std::memory_order_release);
    if (!ok) {
        fprintf(stderr, "[metal] FATAL: GPU wait timeout (60s) waiting for ticket=%llu (signaled=%llu)\n",
                (unsigned long long)ticket, (unsigned long long)ctx->event.signaledValue);
        return -1;
    }
    return 0;
}

void mm_set_qos_interactive(void) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    setpriority(PRIO_DARWIN_PROCESS, 0, 0);
}

int mm_cmd_submit_and_wait(MMContext* ctx, MMCommitTiming* timing) {
    if (!ctx) return -1;
    if (!timing) {
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };
        pthread_mutex_lock(&ctx->queue_mu);
        uint64_t ticket = ++ctx->event_counter;
        [ctx->queue commit:cbs count:1];
        [ctx->queue signalEvent:ctx->event value:ticket];
        ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
        pthread_mutex_unlock(&ctx->queue_mu);
        return mm_cmd_wait_ticket(ctx, ticket);
    }
    @autoreleasepool {
        uint64_t t0 = monotonic_ns();
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };

        __block uint64_t gpu_start = 0;
        __block uint64_t gpu_end = 0;
        __block int commit_status = 0;

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error != nil) {
                fprintf(stderr, "[metal] Commit error: %s\n", fb.error.localizedDescription.UTF8String);
                commit_status = -1;
            }
            gpu_start = (uint64_t)(fb.GPUStartTime * 1e9);
            gpu_end = (uint64_t)(fb.GPUEndTime * 1e9);
            dispatch_semaphore_signal(sem);
        }];
        pthread_mutex_lock(&ctx->queue_mu);
        [ctx->queue commit:cbs count:1 options:opts];
        ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
        pthread_mutex_unlock(&ctx->queue_mu);
        if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC)) != 0) {
            ctx->main_busy.store(false, std::memory_order_release);
            fprintf(stderr, "[metal] FATAL: Timed commit wait timeout (15s)\n");
            return -1;
        }
        ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
        ctx->main_busy.store(false, std::memory_order_release);
        timing->gpu_start_ns = gpu_start;
        timing->gpu_end_ns = gpu_end;
        timing->wall_ns = monotonic_ns() - t0;
        timing->status = commit_status;
        return commit_status;
    }
}

} // extern "C"
