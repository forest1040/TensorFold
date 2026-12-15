#pragma once

#include "common.hpp"

// The gated attention's o input and the cache writes.

namespace {

// out[r, h * d + j] = att * sigmoid(gate) rounded to kind; att is (heads, len, d), or (len, heads, d) with rows_major.
extern "C" __global__ void tf_attn_gate(const float* att, const void* qg, void* out, int kind, int len, int heads, int d,
                                 int rows_major) {
    long long i = gid();
    if (i >= static_cast<long long>(len) * heads * d) return;
    int j = static_cast<int>(i % d);
    int h = static_cast<int>((i / d) % heads);
    int r = static_cast<int>(i / (static_cast<long long>(d) * heads));
    float a = rows_major ? att[i] : att[(static_cast<long long>(h) * len + r) * d + j];
    float g = load(qg, kind, (static_cast<long long>(r) * heads + h) * 2 * d + d + j);
    store(out, kind, i, a * sigmoid(g));
}

// out[r, h * d + j] = att[h, r, j] rounded once to kind: the causal kernel's head-major rows, row-major for o_proj.
extern "C" __global__ void tf_heads_rows(const float* att, void* out, int kind, int len, int heads, int d) {
    long long i = gid();
    if (i >= static_cast<long long>(len) * heads * d) return;
    int j = static_cast<int>(i % d);
    int h = static_cast<int>((i / d) % heads);
    int r = static_cast<int>(i / (static_cast<long long>(d) * heads));
    store(out, kind, i, att[(static_cast<long long>(h) * len + r) * d + j]);
}

// keys or values (len, kv_heads, d) of kind into the cache (kv_heads, total, d) at slot pos0.
extern "C" __global__ void tf_kv_write(const void* src, void* cache, int kind, int len, int kv_heads, int d, int total,
                                int pos0) {
    long long i = gid();
    if (i >= static_cast<long long>(len) * kv_heads * d) return;
    int j = static_cast<int>(i % d);
    int h = static_cast<int>((i / d) % kv_heads);
    int r = static_cast<int>(i / (static_cast<long long>(d) * kv_heads));
    long long to = (static_cast<long long>(h) * total + pos0 + r) * d + j;
    if (kind == 0) static_cast<float*>(cache)[to] = static_cast<const float*>(src)[i];
    else static_cast<uint16_t*>(cache)[to] = static_cast<const uint16_t*>(src)[i];
}

// kv_write with the first slot read from the device (`pos`, one int32), so a captured graph replays at any position.
extern "C" __global__ void tf_kv_write_at(const void* src, void* cache, int kind, int len, int kv_heads, int d, int total,
                                   const int* pos) {
    long long i = gid();
    if (i >= static_cast<long long>(len) * kv_heads * d) return;
    int j = static_cast<int>(i % d);
    int h = static_cast<int>((i / d) % kv_heads);
    int r = static_cast<int>(i / (static_cast<long long>(d) * kv_heads));
    long long to = (static_cast<long long>(h) * total + *pos + r) * d + j;
    if (kind == 0) static_cast<float*>(cache)[to] = static_cast<const float*>(src)[i];
    else static_cast<uint16_t*>(cache)[to] = static_cast<const uint16_t*>(src)[i];
}

// Q8_g32 value cache write (host pos0): 1 wave per (row, kv_head), quantizing each 32-elem group to int8 + f16 scale.
extern "C" __global__ void __launch_bounds__(256) tf_kv_write_q8(const void* src, int8_t* cache_q8, uint16_t* cache_s,
                                                                 int kind, int len, int kv_heads, int d, int total,
                                                                 int pos0) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int g = blockIdx.x * 8 + wave;
    if (g >= len * kv_heads) return;
    const int r = g / kv_heads;
    const int h = g % kv_heads;
    const int p = pos0 + r;
    const int groups = d >> 5;
    const long long src_base = static_cast<long long>(g) * d;
    const long long dst_base = (static_cast<long long>(h) * total + p) * d;
    const long long sc_base = (static_cast<long long>(h) * total + p) * groups;
    for (int grp = 0; grp < groups; ++grp) {
        const float val = load(src, kind, src_base + grp * 32 + lane);
        float amax = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
        const float sc = amax * (1.0f / 127.0f);
        const float inv_sc = amax > 1e-12f ? (127.0f / amax) : 0.f;
        int iv = __float2int_rn(val * inv_sc);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        cache_q8[dst_base + grp * 32 + lane] = static_cast<int8_t>(iv);
        if (lane == 0) cache_s[sc_base + grp] = __half_as_ushort(__float2half_rn(sc));
    }
}

// Graph-safe Q8_g32 value cache write reading the first slot from device `pos`.
extern "C" __global__ void __launch_bounds__(256) tf_kv_write_at_q8(const void* src, int8_t* cache_q8,
                                                                    uint16_t* cache_s, int kind, int len, int kv_heads,
                                                                    int d, int total, const int* pos) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int g = blockIdx.x * 8 + wave;
    if (g >= len * kv_heads) return;
    const int r = g / kv_heads;
    const int h = g % kv_heads;
    const int p = *pos + r;
    const int groups = d >> 5;
    const long long src_base = static_cast<long long>(g) * d;
    const long long dst_base = (static_cast<long long>(h) * total + p) * d;
    const long long sc_base = (static_cast<long long>(h) * total + p) * groups;
    for (int grp = 0; grp < groups; ++grp) {
        const float val = load(src, kind, src_base + grp * 32 + lane);
        float amax = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
        const float sc = amax * (1.0f / 127.0f);
        const float inv_sc = amax > 1e-12f ? (127.0f / amax) : 0.f;
        int iv = __float2int_rn(val * inv_sc);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        cache_q8[dst_base + grp * 32 + lane] = static_cast<int8_t>(iv);
        if (lane == 0) cache_s[sc_base + grp] = __half_as_ushort(__float2half_rn(sc));
    }
}

}  // namespace
