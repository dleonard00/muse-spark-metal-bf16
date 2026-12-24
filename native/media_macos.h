#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Decode an image (local path, file://, data:<mime>;base64,..., or http(s)://...)
// into tightly-packed RGB888 uint8 pixels (out_w * out_h * 3 bytes).
// Caller must free *out_rgb_u8 using media_free().
int media_decode_image_rgb(
    const char* src,
    uint8_t** out_rgb_u8,
    int32_t* out_w,
    int32_t* out_h
);

// Decode an image into straight (unpremultiplied) RGBA8888 uint8 pixels (out_w * out_h * 4 bytes)
// so post-resize transparent background compositing (e.g. Kimi chessboard alpha fill) is exact.
// Caller must free *out_rgba_u8 using media_free().
int media_decode_image_rgba(
    const char* src,
    uint8_t** out_rgba_u8,
    int32_t* out_w,
    int32_t* out_h,
    int32_t* out_has_alpha
);

// High-quality Lanczos resize of tightly-packed RGB888 images via Accelerate/vImage.
int media_resize_lanczos_rgb(
    const uint8_t* src_rgb,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    uint8_t* dst_rgb
);

// Decode uniformly sampled video frames (target_fps=2.0, max_frames=600 defaults).
// Primary path: AVFoundation (hardware VideoToolbox). Fallback: /opt/homebrew/bin/ffmpeg.
// Caller must free both *out_frames_rgb and *out_timestamps_f64 with media_free().
int media_decode_video_frames(
    const char* src,
    double target_fps,
    int32_t max_frames,
    uint8_t** out_frames_rgb,
    int32_t* out_num_frames,
    int32_t* out_w,
    int32_t* out_h,
    double** out_timestamps_f64
);

// Decode audio into 24,000 Hz mono Float32 linear PCM.
// Primary path: AudioToolbox ExtAudioFile. Fallback: /opt/homebrew/bin/ffmpeg.
int media_decode_audio_24k_mono(
    const char* src,
    float** out_pcm_f32,
    size_t* out_num_samples
);

void media_free(void* ptr);

#ifdef __cplusplus
}
#endif
