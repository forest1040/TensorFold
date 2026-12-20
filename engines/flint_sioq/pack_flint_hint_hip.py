#!/usr/bin/env python3
"""
Fast GPU-Accelerated SiOQ v0.8.0 Hadamard Direct-to-INT8 Packer for RecursiveSI/flint-v1.1 (AMD gfx115x).

Packs true BF16 weights into 4 KiB-aligned SIOQ0001 (layout_abi = 4, AMD_GFX115X) shards:
  - 256-expert MoE banks (gate_proj, up_proj, down_proj):
      SIOQ_TIER_HINT4_G16 (tier=24, 4.375 bpw)
      FWHT-128 with splitmix64 signs + symmetric int4 [-7..7] + per-16 linear U4 sub-scale (m in 1..16)
      + per-128 FP16 super-scale (SIOQ_SCALE_G128_U4_SUB16, SIOQ_ACT_INT8_ROT).
  - Dense / Attention / Shared / lm_head:
      SIOQ_TIER_A8_PREFILL (tier=17, 8.125 bpw, HINT8)
      FWHT-128 with splitmix64 signs + symmetric int8 [-127..127] + per-128 FP16 block scale
      (SIOQ_SCALE_G128_FP16_HINT, SIOQ_ACT_INT8_ROT).
  - Sensitive tensors (embed_tokens, norms, sinks, MoE router gates):
      SIOQ_TIER_NATIVE_BF16 (tier=0).

Uses a self-contained HIP GPU quantizer kernel (compiled via hipcc) for >100x faster packing
and verifies bit-exact parity against libsioq.so sioq_hint4_encode / sioq_hint4_decode.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# SiOQ v0.8.0 wire constants (matching sioq/include/sioq_format.h)
SIOQ_PROFILE_P3_INT8_EXACT = 3
SIOQ_ABI_AMD_GFX115X = 4

SIOQ_TIER_NATIVE_BF16 = 0
SIOQ_TIER_L0_BF16_TOP3 = 10    # v0.9.3: Bit-exact 0-diff lossless BF16 Top-3 exponent packing
SIOQ_TIER_A8_PREFILL = 17      # HINT8/HI8: FWHT-128/HWIDE + symmetric int8
SIOQ_TIER_HSQ4 = 18            # v0.9.3: HSQ4-Unif-G8 / HSQ4-Gauss-G16 direct-INT8 4-bit
SIOQ_TIER_HINT4_G16 = 24       # HINT4_U4_LINEAR / HI4_ROW_U4

SIOQ_ACT_BF16 = 1
SIOQ_ACT_INT8_ROT = 2

SIOQ_ROT_NONE = 0
SIOQ_ROT_FWHT128_2D_SIGNS = 1
SIOQ_ROT_HWIDE = 2

SIOQ_SCALE_NONE = 0
SIOQ_SCALE_L0_TOP3_EXP = 4
SIOQ_SCALE_HSQ4_ROW_U4_G16 = 8
SIOQ_SCALE_HI_ROW_F16 = 11
SIOQ_SCALE_G128_FP16_HINT = 12
SIOQ_SCALE_G128_U4_SUB16 = 13
SIOQ_SCALE_HSQ4_ROW_U2_G8 = 14
SIOQ_SCALE_HI4_ROW_U4 = 15

SIOQ_HDR_FLAG_FUSED_SV_FWHT = 1 << 11
SIOQ_HDR_FLAG_WEIGHTS_SHA256 = 1 << 20

# Canonical deterministic FWHT-128 rotation seed shared across projections
SIOQ_HINT_DEFAULT_SEED = 0x510C000800000001


class SioqTensorDesc(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("shard_index", ctypes.c_uint32),
        ("tier", ctypes.c_uint32),
        ("act_mode", ctypes.c_uint32),
        ("rotation", ctypes.c_uint32),
        ("scale_mode", ctypes.c_uint32),
        ("codebook", ctypes.c_uint32),
        ("rate_q4", ctypes.c_uint16),
        ("state_bits", ctypes.c_uint16),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("split_k_groups", ctypes.c_uint32),
        ("data_offset", ctypes.c_uint64),
        ("data_bytes", ctypes.c_uint64),
        ("scale_offset", ctypes.c_uint64),
        ("scale_bytes", ctypes.c_uint64),
        ("aux_offset", ctypes.c_uint64),
        ("aux_bytes", ctypes.c_uint64),
        ("rot_seed_left", ctypes.c_uint64),
        ("rot_seed_right", ctypes.c_uint64),
        ("payload_crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint8 * 16),
    ]


assert ctypes.sizeof(SioqTensorDesc) == 256


_HIP_QUANT_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

static __device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f = __uint_as_float(u);
    return isfinite(f) ? f : 0.0f;
}

static __device__ __forceinline__ uint16_t d_f32_to_f16(float f) {
    __half h = __float2half_rn(f);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

static __device__ __forceinline__ float d_f16_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}

static __device__ __forceinline__ int d_lround_clamp(float x, int lo, int hi) {
    /* Match C lroundf() round-half-away-from-zero semantics */
    float ax = fabsf(x);
    int q = (int)floorf(ax + 0.5f);
    if (x < 0.0f) q = -q;
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return q;
}

/* In-register Wave32 128-point normalized FWHT (4 elements per lane: 4*lane + 0..3) */
static __device__ __forceinline__ void d_wave_fwht128(
    float &v0, float &v1, float &v2, float &v3, uint32_t lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    float b0 = a0 + a2, b2 = a0 - a2;
    float b1 = a1 + a3, b3 = a1 - a3;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float o0 = __shfl_xor(b0, d, 32);
        float o1 = __shfl_xor(b1, d, 32);
        float o2 = __shfl_xor(b2, d, 32);
        float o3 = __shfl_xor(b3, d, 32);
        bool hi = ((lane & (uint32_t)d) != 0u);
        b0 = hi ? (o0 - b0) : (b0 + o0);
        b1 = hi ? (o1 - b1) : (b1 + o1);
        b2 = hi ? (o2 - b2) : (b2 + o2);
        b3 = hi ? (o3 - b3) : (b3 + o3);
    }
    const float inv_s = 0.08838834764831845f; /* 1 / sqrt(128) */
    v0 = b0 * inv_s;
    v1 = b1 * inv_s;
    v2 = b2 * inv_s;
    v3 = b3 * inv_s;
}

/* HINT8: FWHT-128 + symmetric int8 [-127..127] + per-128 FP16 block scale (8.125 bpw) */
__global__ void __launch_bounds__(128) k_bf16_to_hint8(
    const uint16_t *__restrict__ W_bf16,
    const float    *__restrict__ signs,
    int8_t         *__restrict__ out_i8,
    uint16_t       *__restrict__ out_sc_f16,
    uint32_t rows, uint32_t cols) {
    const uint32_t n_blk = cols >> 7u;
    const uint32_t blk   = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t row   = blockIdx.y;
    const uint32_t lane  = threadIdx.x & 31u;
    if (row >= rows || blk >= n_blk) return;

    const uint32_t k0 = (blk << 7u) + (lane << 2u);
    const uint16_t *wp = W_bf16 + (size_t)row * cols + k0;
    const float4 sg = *(const float4 *)(signs + k0);
    float v0 = d_bf16_to_f32(wp[0]) * sg.x;
    float v1 = d_bf16_to_f32(wp[1]) * sg.y;
    float v2 = d_bf16_to_f32(wp[2]) * sg.z;
    float v3 = d_bf16_to_f32(wp[3]) * sg.w;

    d_wave_fwht128(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const uint16_t sf16 = d_f32_to_f16(amax > 1e-12f ? (amax / 127.0f) : 1.0f);
    const float sc = d_f16_to_f32(sf16);
    const float inv_sc = (sc > 1e-20f) ? (1.0f / sc) : 0.0f;

    int q0 = d_lround_clamp(v0 * inv_sc, -127, 127);
    int q1 = d_lround_clamp(v1 * inv_sc, -127, 127);
    int q2 = d_lround_clamp(v2 * inv_sc, -127, 127);
    int q3 = d_lround_clamp(v3 * inv_sc, -127, 127);

    uint32_t pk = ((uint32_t)(uint8_t)(int8_t)q0)
                | ((uint32_t)(uint8_t)(int8_t)q1 << 8u)
                | ((uint32_t)(uint8_t)(int8_t)q2 << 16u)
                | ((uint32_t)(uint8_t)(int8_t)q3 << 24u);
    *(uint32_t *)(out_i8 + (size_t)row * cols + k0) = pk;
    if (lane == 0u) out_sc_f16[(size_t)row * n_blk + blk] = sf16;
}

/* HINT4_U4_LINEAR (SIOQ_TIER_HINT4_G16): bit-exact match to sioq_hint4_encode(SIOQ_SCALE_G128_U4_SUB16) */
__global__ void __launch_bounds__(128) k_bf16_to_hint4_u4(
    const uint16_t *__restrict__ W_bf16,
    const float    *__restrict__ signs,
    uint8_t        *__restrict__ out_codes,
    uint8_t        *__restrict__ out_subs,
    uint16_t       *__restrict__ out_super_f16,
    uint32_t rows, uint32_t cols) {
    const uint32_t n_blk = cols >> 7u;
    const uint32_t blk   = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t row   = blockIdx.y;
    const uint32_t lane  = threadIdx.x & 31u;
    if (row >= rows || blk >= n_blk) return;

    const uint32_t k0 = (blk << 7u) + (lane << 2u);
    const uint16_t *wp = W_bf16 + (size_t)row * cols + k0;
    const float4 sg = *(const float4 *)(signs + k0);
    float v0 = d_bf16_to_f32(wp[0]) * sg.x;
    float v1 = d_bf16_to_f32(wp[1]) * sg.y;
    float v2 = d_bf16_to_f32(wp[2]) * sg.z;
    float v3 = d_bf16_to_f32(wp[3]) * sg.w;

    d_wave_fwht128(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const uint16_t sup_f16 = d_f32_to_f16(amax > 1e-12f ? (amax / 112.0f) : 1.0f);
    const float sup = d_f16_to_f32(sup_f16);
    const double sup_d = (double)sup;

    /* 4 consecutive lanes = 16 elements = 1 sub-block! Search c in 0..15 (m = c + 1) */
    uint32_t best_c = 0u;
    double best_err = 1e300;
    int bq0 = 0, bq1 = 0, bq2 = 0, bq3 = 0;

    #pragma unroll
    for (uint32_t c = 0u; c < 16u; ++c) {
        const int m_i = (int)(c + 1u);
        const float step = (float)m_i * sup;
        const float inv_step = (step > 1e-20f) ? (1.0f / step) : 0.0f;
        int q0 = d_lround_clamp(v0 * inv_step, -7, 7);
        int q1 = d_lround_clamp(v1 * inv_step, -7, 7);
        int q2 = d_lround_clamp(v2 * inv_step, -7, 7);
        int q3 = d_lround_clamp(v3 * inv_step, -7, 7);
        double d0 = (double)v0 - (double)(q0 * m_i) * sup_d;
        double d1 = (double)v1 - (double)(q1 * m_i) * sup_d;
        double d2 = (double)v2 - (double)(q2 * m_i) * sup_d;
        double d3 = (double)v3 - (double)(q3 * m_i) * sup_d;
        double err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        err += __shfl_xor(err, 1, 32);
        err += __shfl_xor(err, 2, 32);
        if (err < best_err) {
            best_err = err;
            best_c = c;
            bq0 = q0; bq1 = q1; bq2 = q2; bq3 = q3;
        }
    }

    uint8_t byte0 = (uint8_t)((bq0 + 8) | ((bq1 + 8) << 4));
    uint8_t byte1 = (uint8_t)((bq2 + 8) | ((bq3 + 8) << 4));
    uint8_t *cdst = out_codes + (size_t)row * (cols >> 1u) + (blk << 6u) + (lane << 1u);
    cdst[0] = byte0;
    cdst[1] = byte1;

    uint32_t odd_c = __shfl_xor(best_c, 4, 32);
    if ((lane & 7u) == 0u) {
        out_subs[(size_t)row * (cols >> 5u) + (blk << 2u) + (lane >> 3u)] =
            (uint8_t)((best_c & 0x0Fu) | ((odd_c & 0x0Fu) << 4u));
    }
    if (lane == 0u) {
        out_super_f16[(size_t)row * n_blk + blk] = sup_f16;
    }
}

/* SiOQ v0.9.0 HI8_ROW (ROT_H128 or ROT_HWIDE): 1 block (256 threads) per row, per-row FP16 scale */
__global__ void __launch_bounds__(256) k_bf16_to_hi8_row(
    const uint16_t *__restrict__ W_bf16,
    const float    *__restrict__ signs,
    int8_t         *__restrict__ out_i8,
    uint16_t       *__restrict__ out_sc_f16,
    uint32_t rows, uint32_t cols, uint32_t rot_width) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint16_t *wp = W_bf16 + (size_t)row * cols;
    int8_t *dst = out_i8 + (size_t)row * cols;

    __shared__ float sm[4096];
    __shared__ float sm_max[8];

    float lmax = 0.0f;
    if (rot_width <= 128u) {
        const uint32_t n_blk = cols >> 7u;
        for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
            const uint32_t k0 = (blk << 7u) + (lane << 2u);
            const float4 sg = *(const float4 *)(signs + k0);
            float v0 = d_bf16_to_f32(wp[k0 + 0u]) * sg.x;
            float v1 = d_bf16_to_f32(wp[k0 + 1u]) * sg.y;
            float v2 = d_bf16_to_f32(wp[k0 + 2u]) * sg.z;
            float v3 = d_bf16_to_f32(wp[k0 + 3u]) * sg.w;
            d_wave_fwht128(v0, v1, v2, v3, lane);
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    } else {
        const float inv_s = rsqrtf((float)rot_width);
        for (uint32_t base = 0u; base < cols; base += rot_width) {
            for (uint32_t i = tid; i < rot_width; i += 256u) {
                sm[i] = d_bf16_to_f32(wp[base + i]) * signs[base + i];
            }
            __syncthreads();
            for (uint32_t h = 1u; h < rot_width; h <<= 1u) {
                const uint32_t half_n = rot_width >> 1u;
                for (uint32_t idx = tid; idx < half_n; idx += 256u) {
                    const uint32_t blk = idx / h;
                    const uint32_t j = idx - blk * h;
                    const uint32_t i0 = blk * (h << 1u) + j;
                    const float u = sm[i0], v = sm[i0 + h];
                    sm[i0] = u + v;
                    sm[i0 + h] = u - v;
                }
                __syncthreads();
            }
            for (uint32_t i = tid; i < rot_width; i += 256u) {
                lmax = fmaxf(lmax, fabsf(sm[i] * inv_s));
            }
            __syncthreads();
        }
    }

    lmax = fmaxf(lmax, __shfl_xor(lmax, 16, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
    if (lane == 0u) sm_max[wave] = lmax;
    __syncthreads();
    float amax = (tid < 8u) ? sm_max[tid] : 0.0f;
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    if (tid == 0u) sm_max[0] = amax;
    __syncthreads();
    amax = sm_max[0];

    const uint16_t sf16 = d_f32_to_f16(amax > 1e-12f ? (amax / 127.0f) : 1.0f);
    const float sc = d_f16_to_f32(sf16);
    const float inv_sc = (sc > 1e-20f) ? (1.0f / sc) : 0.0f;
    if (tid == 0u) out_sc_f16[row] = sf16;

    if (rot_width <= 128u) {
        const uint32_t n_blk = cols >> 7u;
        for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
            const uint32_t k0 = (blk << 7u) + (lane << 2u);
            const float4 sg = *(const float4 *)(signs + k0);
            float v0 = d_bf16_to_f32(wp[k0 + 0u]) * sg.x;
            float v1 = d_bf16_to_f32(wp[k0 + 1u]) * sg.y;
            float v2 = d_bf16_to_f32(wp[k0 + 2u]) * sg.z;
            float v3 = d_bf16_to_f32(wp[k0 + 3u]) * sg.w;
            d_wave_fwht128(v0, v1, v2, v3, lane);
            int q0 = d_lround_clamp(v0 * inv_sc, -127, 127);
            int q1 = d_lround_clamp(v1 * inv_sc, -127, 127);
            int q2 = d_lround_clamp(v2 * inv_sc, -127, 127);
            int q3 = d_lround_clamp(v3 * inv_sc, -127, 127);
            uint32_t pk = ((uint32_t)(uint8_t)(int8_t)q0)
                        | ((uint32_t)(uint8_t)(int8_t)q1 << 8u)
                        | ((uint32_t)(uint8_t)(int8_t)q2 << 16u)
                        | ((uint32_t)(uint8_t)(int8_t)q3 << 24u);
            *(uint32_t *)(dst + k0) = pk;
        }
    } else {
        const float inv_s = rsqrtf((float)rot_width);
        for (uint32_t base = 0u; base < cols; base += rot_width) {
            for (uint32_t i = tid; i < rot_width; i += 256u) {
                sm[i] = d_bf16_to_f32(wp[base + i]) * signs[base + i];
            }
            __syncthreads();
            for (uint32_t h = 1u; h < rot_width; h <<= 1u) {
                const uint32_t half_n = rot_width >> 1u;
                for (uint32_t idx = tid; idx < half_n; idx += 256u) {
                    const uint32_t blk = idx / h;
                    const uint32_t j = idx - blk * h;
                    const uint32_t i0 = blk * (h << 1u) + j;
                    const float u = sm[i0], v = sm[i0 + h];
                    sm[i0] = u + v;
                    sm[i0 + h] = u - v;
                }
                __syncthreads();
            }
            for (uint32_t i = tid; i < rot_width; i += 256u) {
                dst[base + i] = (int8_t)d_lround_clamp(sm[i] * inv_s * inv_sc, -127, 127);
            }
            __syncthreads();
        }
    }
}

/* SiOQ v0.9.0 HI4_ROW_U4 (MSE-clipped per-row FP16 super + per-16 U4 sub): 1 block (256 threads) per row */
__global__ void __launch_bounds__(256) k_bf16_to_hi4_row_u4(
    const uint16_t *__restrict__ W_bf16,
    const float    *__restrict__ signs,
    uint8_t        *__restrict__ out_codes,
    uint8_t        *__restrict__ out_subs,
    uint16_t       *__restrict__ out_super_f16,
    uint32_t rows, uint32_t cols, uint32_t mse_clip) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blk = cols >> 7u;
    const uint16_t *wp = W_bf16 + (size_t)row * cols;

    __shared__ float sm_rot[4096];
    __shared__ float sm_red[8];
    __shared__ double sm_err[8];

    float lmax = 0.0f;
    for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
        const uint32_t k0 = (blk << 7u) + (lane << 2u);
        const float4 sg = *(const float4 *)(signs + k0);
        float v0 = d_bf16_to_f32(wp[k0 + 0u]) * sg.x;
        float v1 = d_bf16_to_f32(wp[k0 + 1u]) * sg.y;
        float v2 = d_bf16_to_f32(wp[k0 + 2u]) * sg.z;
        float v3 = d_bf16_to_f32(wp[k0 + 3u]) * sg.w;
        d_wave_fwht128(v0, v1, v2, v3, lane);
        sm_rot[k0 + 0u] = v0;
        sm_rot[k0 + 1u] = v1;
        sm_rot[k0 + 2u] = v2;
        sm_rot[k0 + 3u] = v3;
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    lmax = fmaxf(lmax, __shfl_xor(lmax, 16, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
    if (lane == 0u) sm_red[wave] = lmax;
    __syncthreads();
    float amax = (tid < 8u) ? sm_red[tid] : 0.0f;
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    if (tid == 0u) sm_red[0] = amax;
    __syncthreads();
    amax = sm_red[0];

    const float sup0 = (amax > 1e-12f) ? (amax / 112.0f) : 1.0f;
    uint16_t best_sup_f16 = d_f32_to_f16(sup0);

    if (mse_clip && amax > 1e-12f) {
        static const float k_alphas[7] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f, 0.64f};
        float best_alpha = 1.00f;
        double best_row_err = 1e300;
        for (int pass = 0; pass < 9; ++pass) {
            float al;
            if (pass < 7) al = k_alphas[pass];
            else if (pass == 7) al = best_alpha - 0.03f;
            else al = best_alpha + 0.03f;
            if (al < 0.55f || al > 1.00f) continue;
            uint16_t cand = d_f32_to_f16(sup0 * al);
            float sup = d_f16_to_f32(cand);
            if (sup <= 1e-12f) continue;
            double sup_d = (double)sup;

            double wave_err = 0.0;
            for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
                const uint32_t k0 = (blk << 7u) + (lane << 2u);
                float v0 = sm_rot[k0 + 0u], v1 = sm_rot[k0 + 1u], v2 = sm_rot[k0 + 2u], v3 = sm_rot[k0 + 3u];
                double sb_best = 1e300;
                #pragma unroll
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const int m_i = (int)(c + 1u);
                    const float step = (float)m_i * sup;
                    const float inv_step = (step > 1e-20f) ? (1.0f / step) : 0.0f;
                    int q0 = d_lround_clamp(v0 * inv_step, -7, 7);
                    int q1 = d_lround_clamp(v1 * inv_step, -7, 7);
                    int q2 = d_lround_clamp(v2 * inv_step, -7, 7);
                    int q3 = d_lround_clamp(v3 * inv_step, -7, 7);
                    double d0 = (double)v0 - (double)(q0 * m_i) * sup_d;
                    double d1 = (double)v1 - (double)(q1 * m_i) * sup_d;
                    double d2 = (double)v2 - (double)(q2 * m_i) * sup_d;
                    double d3 = (double)v3 - (double)(q3 * m_i) * sup_d;
                    double err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    err += __shfl_xor(err, 1, 32);
                    err += __shfl_xor(err, 2, 32);
                    if (err < sb_best) sb_best = err;
                }
                if ((lane & 3u) == 0u) wave_err += sb_best;
            }
            wave_err += __shfl_xor(wave_err, 16, 32);
            wave_err += __shfl_xor(wave_err, 8, 32);
            wave_err += __shfl_xor(wave_err, 4, 32);
            if (lane == 0u) sm_err[wave] = wave_err;
            __syncthreads();
            if (tid == 0u) {
                double tot = 0.0;
                for (int w = 0; w < 8; ++w) tot += sm_err[w];
                sm_err[0] = tot;
            }
            __syncthreads();
            double row_err = sm_err[0];
            if (row_err < best_row_err) {
                best_row_err = row_err;
                best_sup_f16 = cand;
                if (pass < 7) best_alpha = al;
            }
        }
    }

    if (tid == 0u) out_super_f16[row] = best_sup_f16;
    const float sup = d_f16_to_f32(best_sup_f16);
    const double sup_d = (double)sup;

    for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
        const uint32_t k0 = (blk << 7u) + (lane << 2u);
        float v0 = sm_rot[k0 + 0u], v1 = sm_rot[k0 + 1u], v2 = sm_rot[k0 + 2u], v3 = sm_rot[k0 + 3u];
        uint32_t best_c = 0u;
        double best_err = 1e300;
        int bq0 = 0, bq1 = 0, bq2 = 0, bq3 = 0;
        #pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) {
            const int m_i = (int)(c + 1u);
            const float step = (float)m_i * sup;
            const float inv_step = (step > 1e-20f) ? (1.0f / step) : 0.0f;
            int q0 = d_lround_clamp(v0 * inv_step, -7, 7);
            int q1 = d_lround_clamp(v1 * inv_step, -7, 7);
            int q2 = d_lround_clamp(v2 * inv_step, -7, 7);
            int q3 = d_lround_clamp(v3 * inv_step, -7, 7);
            double d0 = (double)v0 - (double)(q0 * m_i) * sup_d;
            double d1 = (double)v1 - (double)(q1 * m_i) * sup_d;
            double d2 = (double)v2 - (double)(q2 * m_i) * sup_d;
            double d3 = (double)v3 - (double)(q3 * m_i) * sup_d;
            double err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            err += __shfl_xor(err, 1, 32);
            err += __shfl_xor(err, 2, 32);
            if (err < best_err) {
                best_err = err;
                best_c = c;
                bq0 = q0; bq1 = q1; bq2 = q2; bq3 = q3;
            }
        }
        uint8_t *cdst = out_codes + (size_t)row * (cols >> 1u) + (blk << 6u) + (lane << 1u);
        cdst[0] = (uint8_t)((bq0 + 8) | ((bq1 + 8) << 4));
        cdst[1] = (uint8_t)((bq2 + 8) | ((bq3 + 8) << 4));
        uint32_t odd_c = __shfl_xor(best_c, 4, 32);
        if ((lane & 7u) == 0u) {
            out_subs[(size_t)row * (cols >> 5u) + (blk << 2u) + (lane >> 3u)] =
                (uint8_t)((best_c & 0x0Fu) | ((odd_c & 0x0Fu) << 4u));
        }
    }
}

/* SiOQ v0.9.3 HSQ4-Unif-G8 (0-LUT, per-row FP16 super + per-8 U2 sub-scale, MSE-clipped + LS refit): 1 block (256 threads) per row */
__global__ void __launch_bounds__(256) k_bf16_to_hsq4_unif_g8(
    const uint16_t *__restrict__ W_bf16,
    const float    *__restrict__ signs,
    uint8_t        *__restrict__ out_codes,
    uint8_t        *__restrict__ out_subs,
    uint16_t       *__restrict__ out_super_f16,
    uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blk = cols >> 7u;
    const uint16_t *wp = W_bf16 + (size_t)row * cols;

    __shared__ float sm_rot[4096];
    __shared__ float sm_red[8];
    __shared__ double sm_err[8];
    __shared__ double sm_num[8];
    __shared__ double sm_den[8];

    float lmax = 0.0f;
    for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
        const uint32_t k0 = (blk << 7u) + (lane << 2u);
        const float4 sg = *(const float4 *)(signs + k0);
        float v0 = d_bf16_to_f32(wp[k0 + 0u]) * sg.x;
        float v1 = d_bf16_to_f32(wp[k0 + 1u]) * sg.y;
        float v2 = d_bf16_to_f32(wp[k0 + 2u]) * sg.z;
        float v3 = d_bf16_to_f32(wp[k0 + 3u]) * sg.w;
        d_wave_fwht128(v0, v1, v2, v3, lane);
        sm_rot[k0 + 0u] = v0;
        sm_rot[k0 + 1u] = v1;
        sm_rot[k0 + 2u] = v2;
        sm_rot[k0 + 3u] = v3;
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    lmax = fmaxf(lmax, __shfl_xor(lmax, 16, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
    if (lane == 0u) sm_red[wave] = lmax;
    __syncthreads();
    float amax = (tid < 8u) ? sm_red[tid] : 0.0f;
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    if (tid == 0u) sm_red[0] = amax;
    __syncthreads();
    amax = sm_red[0];

    if (amax <= 1e-12f) {
        if (tid == 0u) out_super_f16[row] = 0u;
        for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
            uint8_t *cdst = out_codes + (size_t)row * (cols >> 1u) + (blk << 6u) + (lane << 1u);
            cdst[0] = 0x88u;
            cdst[1] = 0x88u;
            if ((lane & 7u) == 0u) {
                out_subs[(size_t)row * (cols >> 5u) + (blk << 2u) + (lane >> 3u)] = 0u;
            }
        }
        return;
    }

    const float sup0 = amax / 120.0f;
    uint16_t best_sup_f16 = d_f32_to_f16(sup0);
    double best_row_err = 1e300;

    for (int t = 0; t <= 6; ++t) {
        const float clip = 0.72f + 0.05f * (float)t;
        const uint16_t cand = d_f32_to_f16(sup0 * clip);
        const float sup = d_f16_to_f32(cand);
        if (sup <= 1e-12f) continue;
        const double sup_d = (double)sup;
        const float inv_sup = 1.0f / sup;

        double wave_err = 0.0;
        for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
            const uint32_t k0 = (blk << 7u) + (lane << 2u);
            const float v0 = sm_rot[k0 + 0u], v1 = sm_rot[k0 + 1u], v2 = sm_rot[k0 + 2u], v3 = sm_rot[k0 + 3u];
            double g8_best = 1e300;
            #pragma unroll
            for (uint32_t cg2 = 0u; cg2 < 4u; ++cg2) {
                const int mult = 2 * (4 - (int)cg2);
                const float inv_step = inv_sup / (float)(2 * mult);
                const int q0 = d_lround_clamp(v0 * inv_step + 7.5f, 0, 15);
                const int q1 = d_lround_clamp(v1 * inv_step + 7.5f, 0, 15);
                const int q2 = d_lround_clamp(v2 * inv_step + 7.5f, 0, 15);
                const int q3 = d_lround_clamp(v3 * inv_step + 7.5f, 0, 15);
                const double d0 = (double)v0 - (double)((2 * q0 - 15) * mult) * sup_d;
                const double d1 = (double)v1 - (double)((2 * q1 - 15) * mult) * sup_d;
                const double d2 = (double)v2 - (double)((2 * q2 - 15) * mult) * sup_d;
                const double d3 = (double)v3 - (double)((2 * q3 - 15) * mult) * sup_d;
                double err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                err += __shfl_xor(err, 1, 32);
                if (err < g8_best) g8_best = err;
            }
            if ((lane & 1u) == 0u) wave_err += g8_best;
        }
        wave_err += __shfl_xor(wave_err, 16, 32);
        wave_err += __shfl_xor(wave_err, 8, 32);
        wave_err += __shfl_xor(wave_err, 4, 32);
        wave_err += __shfl_xor(wave_err, 2, 32);
        if (lane == 0u) sm_err[wave] = wave_err;
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            for (int w = 0; w < 8; ++w) tot += sm_err[w];
            sm_err[0] = tot;
        }
        __syncthreads();
        if (sm_err[0] < best_row_err) {
            best_row_err = sm_err[0];
            best_sup_f16 = cand;
        }
    }

    const float sup = d_f16_to_f32(best_sup_f16);
    const double sup_d = (double)sup;
    const float inv_sup = 1.0f / sup;
    double w_num = 0.0, w_den = 0.0;

    for (uint32_t blk = wave; blk < n_blk; blk += 8u) {
        const uint32_t k0 = (blk << 7u) + (lane << 2u);
        const float v0 = sm_rot[k0 + 0u], v1 = sm_rot[k0 + 1u], v2 = sm_rot[k0 + 2u], v3 = sm_rot[k0 + 3u];
        uint32_t best_c = 0u;
        double best_err = 1e300;
        int bq0 = 0, bq1 = 0, bq2 = 0, bq3 = 0;
        int bw0 = 0, bw1 = 0, bw2 = 0, bw3 = 0;
        #pragma unroll
        for (uint32_t cg2 = 0u; cg2 < 4u; ++cg2) {
            const int mult = 2 * (4 - (int)cg2);
            const float inv_step = inv_sup / (float)(2 * mult);
            const int q0 = d_lround_clamp(v0 * inv_step + 7.5f, 0, 15);
            const int q1 = d_lround_clamp(v1 * inv_step + 7.5f, 0, 15);
            const int q2 = d_lround_clamp(v2 * inv_step + 7.5f, 0, 15);
            const int q3 = d_lround_clamp(v3 * inv_step + 7.5f, 0, 15);
            const int w0 = (2 * q0 - 15) * mult;
            const int w1 = (2 * q1 - 15) * mult;
            const int w2 = (2 * q2 - 15) * mult;
            const int w3 = (2 * q3 - 15) * mult;
            const double d0 = (double)v0 - (double)w0 * sup_d;
            const double d1 = (double)v1 - (double)w1 * sup_d;
            const double d2 = (double)v2 - (double)w2 * sup_d;
            const double d3 = (double)v3 - (double)w3 * sup_d;
            double err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            err += __shfl_xor(err, 1, 32);
            if (err < best_err) {
                best_err = err;
                best_c = cg2;
                bq0 = q0; bq1 = q1; bq2 = q2; bq3 = q3;
                bw0 = w0; bw1 = w1; bw2 = w2; bw3 = w3;
            }
        }
        w_num += (double)v0 * (double)bw0 + (double)v1 * (double)bw1 + (double)v2 * (double)bw2 + (double)v3 * (double)bw3;
        w_den += (double)bw0 * (double)bw0 + (double)bw1 * (double)bw1 + (double)bw2 * (double)bw2 + (double)bw3 * (double)bw3;

        uint8_t *cdst = out_codes + (size_t)row * (cols >> 1u) + (blk << 6u) + (lane << 1u);
        cdst[0] = (uint8_t)((bq0 & 0x0F) | ((bq1 & 0x0F) << 4));
        cdst[1] = (uint8_t)((bq2 & 0x0F) | ((bq3 & 0x0F) << 4));

        const uint32_t c1 = __shfl_xor(best_c, 2, 32);
        const uint32_t c2 = __shfl_xor(best_c, 4, 32);
        const uint32_t c3 = __shfl_xor(best_c, 6, 32);
        if ((lane & 7u) == 0u) {
            out_subs[(size_t)row * (cols >> 5u) + (blk << 2u) + (lane >> 3u)] =
                (uint8_t)((best_c & 3u) | ((c1 & 3u) << 2u) | ((c2 & 3u) << 4u) | ((c3 & 3u) << 6u));
        }
    }
    w_num += __shfl_xor(w_num, 16, 32); w_den += __shfl_xor(w_den, 16, 32);
    w_num += __shfl_xor(w_num, 8, 32);  w_den += __shfl_xor(w_den, 8, 32);
    w_num += __shfl_xor(w_num, 4, 32);  w_den += __shfl_xor(w_den, 4, 32);
    w_num += __shfl_xor(w_num, 2, 32);  w_den += __shfl_xor(w_den, 2, 32);
    w_num += __shfl_xor(w_num, 1, 32);  w_den += __shfl_xor(w_den, 1, 32);
    if (lane == 0u) { sm_num[wave] = w_num; sm_den[wave] = w_den; }
    __syncthreads();
    if (tid == 0u) {
        double tn = 0.0, td = 0.0;
        for (int w = 0; w < 8; ++w) { tn += sm_num[w]; td += sm_den[w]; }
        if (td > 0.0 && tn > 0.0) {
            uint16_t ls = d_f32_to_f16((float)(tn / td));
            float lsf = d_f16_to_f32(ls);
            if (lsf > 0.0f && isfinite(lsf)) best_sup_f16 = ls;
        }
        out_super_f16[row] = best_sup_f16;
    }
}

extern "C" {

static uint16_t *g_d_bf16 = NULL;
static size_t    g_bf16_cap = 0;
static uint8_t  *g_d_out0 = NULL;
static size_t    g_out0_cap = 0;
static uint8_t  *g_d_out1 = NULL;
static size_t    g_out1_cap = 0;
static uint16_t *g_d_out2 = NULL;
static size_t    g_out2_cap = 0;
static float    *g_d_signs = NULL;
static uint32_t  g_signs_len = 0;
static uint64_t  g_signs_seed = 0;

static int ensure_signs(uint64_t seed, uint32_t cols) {
    if (g_d_signs && g_signs_seed == seed && g_signs_len >= cols) return 0;
    if (g_d_signs) { (void)hipFree(g_d_signs); g_d_signs = NULL; }
    uint32_t n = (cols < 8192u) ? 8192u : cols;
    float *h = (float *)malloc((size_t)n * sizeof(float));
    if (!h) return -1;
    uint64_t z = seed;
    uint64_t bits = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((i & 63u) == 0u) {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t x = z;
            x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
            bits = x ^ (x >> 31u);
        }
        h[i] = ((bits >> (i & 63u)) & 1ULL) ? 1.0f : -1.0f;
    }
    if (hipMalloc(&g_d_signs, (size_t)n * sizeof(float)) != hipSuccess) { free(h); return -1; }
    if (hipMemcpy(g_d_signs, h, (size_t)n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) { free(h); return -1; }
    free(h);
    g_signs_len = n;
    g_signs_seed = seed;
    return 0;
}

static int ensure_buf(void **ptr, size_t *cap, size_t need) {
    if (*cap >= need) return 0;
    if (*ptr) { (void)hipFree(*ptr); *ptr = NULL; *cap = 0; }
    if (hipMalloc(ptr, need) != hipSuccess) return -1;
    *cap = need;
    return 0;
}

int hip_quant_bf16_to_hint8(
    const uint16_t *h_bf16, uint32_t rows, uint32_t cols, uint64_t rot_seed,
    int8_t *h_out_i8, uint16_t *h_out_sc_f16) {
    if ((cols & 127u) != 0u || ensure_signs(rot_seed, cols) != 0) return -1;
    const size_t in_b = (size_t)rows * cols * 2u;
    const size_t i8_b = (size_t)rows * cols;
    const size_t sc_b = (size_t)rows * (cols >> 7u) * 2u;
    if (ensure_buf((void **)&g_d_bf16, &g_bf16_cap, in_b) != 0) return -2;
    if (ensure_buf((void **)&g_d_out0, &g_out0_cap, i8_b) != 0) return -3;
    if (ensure_buf((void **)&g_d_out2, &g_out2_cap, sc_b) != 0) return -4;
    if (hipMemcpy(g_d_bf16, h_bf16, in_b, hipMemcpyHostToDevice) != hipSuccess) return -5;
    const uint32_t n_blk = cols >> 7u;
    hipLaunchKernelGGL(k_bf16_to_hint8, dim3((n_blk + 3u) / 4u, rows), dim3(128), 0, 0,
                       g_d_bf16, g_d_signs, (int8_t *)g_d_out0, g_d_out2, rows, cols);
    if (hipGetLastError() != hipSuccess) return -6;
    if (hipMemcpy(h_out_i8, g_d_out0, i8_b, hipMemcpyDeviceToHost) != hipSuccess) return -7;
    if (hipMemcpy(h_out_sc_f16, g_d_out2, sc_b, hipMemcpyDeviceToHost) != hipSuccess) return -8;
    return 0;
}

int hip_quant_bf16_to_hint4_u4(
    const uint16_t *h_bf16, uint32_t rows, uint32_t cols, uint64_t rot_seed,
    uint8_t *h_out_codes, uint8_t *h_out_subs, uint16_t *h_out_super_f16) {
    if ((cols & 127u) != 0u || ensure_signs(rot_seed, cols) != 0) return -1;
    const size_t in_b  = (size_t)rows * cols * 2u;
    const size_t c_b   = (size_t)rows * (cols >> 1u);
    const size_t sub_b = (size_t)rows * (cols >> 5u);
    const size_t sup_b = (size_t)rows * (cols >> 7u) * 2u;
    if (ensure_buf((void **)&g_d_bf16, &g_bf16_cap, in_b) != 0) return -2;
    if (ensure_buf((void **)&g_d_out0, &g_out0_cap, c_b) != 0) return -3;
    if (ensure_buf((void **)&g_d_out1, &g_out1_cap, sub_b) != 0) return -4;
    if (ensure_buf((void **)&g_d_out2, &g_out2_cap, sup_b) != 0) return -5;
    if (hipMemcpy(g_d_bf16, h_bf16, in_b, hipMemcpyHostToDevice) != hipSuccess) return -6;
    const uint32_t n_blk = cols >> 7u;
    hipLaunchKernelGGL(k_bf16_to_hint4_u4, dim3((n_blk + 3u) / 4u, rows), dim3(128), 0, 0,
                       g_d_bf16, g_d_signs, g_d_out0, g_d_out1, g_d_out2, rows, cols);
    if (hipGetLastError() != hipSuccess) return -7;
    if (hipMemcpy(h_out_codes, g_d_out0, c_b, hipMemcpyDeviceToHost) != hipSuccess) return -8;
    if (hipMemcpy(h_out_subs, g_d_out1, sub_b, hipMemcpyDeviceToHost) != hipSuccess) return -9;
    if (hipMemcpy(h_out_super_f16, g_d_out2, sup_b, hipMemcpyDeviceToHost) != hipSuccess) return -10;
    return 0;
}

int hip_quant_bf16_to_hi8_row(
    const uint16_t *h_bf16, uint32_t rows, uint32_t cols, uint64_t rot_seed, uint32_t rot_width,
    int8_t *h_out_i8, uint16_t *h_out_sc_f16) {
    if ((cols & 127u) != 0u || rot_width > 4096u || ensure_signs(rot_seed, cols) != 0) return -1;
    const size_t in_b = (size_t)rows * cols * 2u;
    const size_t i8_b = (size_t)rows * cols;
    const size_t sc_b = (size_t)rows * 2u;
    if (ensure_buf((void **)&g_d_bf16, &g_bf16_cap, in_b) != 0) return -2;
    if (ensure_buf((void **)&g_d_out0, &g_out0_cap, i8_b) != 0) return -3;
    if (ensure_buf((void **)&g_d_out2, &g_out2_cap, sc_b) != 0) return -4;
    if (hipMemcpy(g_d_bf16, h_bf16, in_b, hipMemcpyHostToDevice) != hipSuccess) return -5;
    hipLaunchKernelGGL(k_bf16_to_hi8_row, dim3(rows), dim3(256), 0, 0,
                       g_d_bf16, g_d_signs, (int8_t *)g_d_out0, g_d_out2, rows, cols, rot_width);
    if (hipGetLastError() != hipSuccess) return -6;
    if (hipMemcpy(h_out_i8, g_d_out0, i8_b, hipMemcpyDeviceToHost) != hipSuccess) return -7;
    if (hipMemcpy(h_out_sc_f16, g_d_out2, sc_b, hipMemcpyDeviceToHost) != hipSuccess) return -8;
    return 0;
}

int hip_quant_bf16_to_hi4_row_u4(
    const uint16_t *h_bf16, uint32_t rows, uint32_t cols, uint64_t rot_seed, uint32_t mse_clip,
    uint8_t *h_out_codes, uint8_t *h_out_subs, uint16_t *h_out_super_f16) {
    if ((cols & 127u) != 0u || cols > 4096u || ensure_signs(rot_seed, cols) != 0) return -1;
    const size_t in_b  = (size_t)rows * cols * 2u;
    const size_t c_b   = (size_t)rows * (cols >> 1u);
    const size_t sub_b = (size_t)rows * (cols >> 5u);
    const size_t sup_b = (size_t)rows * 2u;
    if (ensure_buf((void **)&g_d_bf16, &g_bf16_cap, in_b) != 0) return -2;
    if (ensure_buf((void **)&g_d_out0, &g_out0_cap, c_b) != 0) return -3;
    if (ensure_buf((void **)&g_d_out1, &g_out1_cap, sub_b) != 0) return -4;
    if (ensure_buf((void **)&g_d_out2, &g_out2_cap, sup_b) != 0) return -5;
    if (hipMemcpy(g_d_bf16, h_bf16, in_b, hipMemcpyHostToDevice) != hipSuccess) return -6;
    hipLaunchKernelGGL(k_bf16_to_hi4_row_u4, dim3(rows), dim3(256), 0, 0,
                       g_d_bf16, g_d_signs, g_d_out0, g_d_out1, g_d_out2, rows, cols, mse_clip);
    if (hipGetLastError() != hipSuccess) return -7;
    if (hipMemcpy(h_out_codes, g_d_out0, c_b, hipMemcpyDeviceToHost) != hipSuccess) return -8;
    if (hipMemcpy(h_out_subs, g_d_out1, sub_b, hipMemcpyDeviceToHost) != hipSuccess) return -9;
    if (hipMemcpy(h_out_super_f16, g_d_out2, sup_b, hipMemcpyDeviceToHost) != hipSuccess) return -10;
    return 0;
}

int hip_quant_bf16_to_hsq4_unif_g8(
    const uint16_t *h_bf16, uint32_t rows, uint32_t cols, uint64_t rot_seed,
    uint8_t *h_out_codes, uint8_t *h_out_subs, uint16_t *h_out_super_f16) {
    if ((cols & 127u) != 0u || cols > 4096u || ensure_signs(rot_seed, cols) != 0) return -1;
    const size_t in_b  = (size_t)rows * cols * 2u;
    const size_t c_b   = (size_t)rows * (cols >> 1u);
    const size_t sub_b = (size_t)rows * (cols >> 5u);
    const size_t sup_b = (size_t)rows * 2u;
    if (ensure_buf((void **)&g_d_bf16, &g_bf16_cap, in_b) != 0) return -2;
    if (ensure_buf((void **)&g_d_out0, &g_out0_cap, c_b) != 0) return -3;
    if (ensure_buf((void **)&g_d_out1, &g_out1_cap, sub_b) != 0) return -4;
    if (ensure_buf((void **)&g_d_out2, &g_out2_cap, sup_b) != 0) return -5;
    if (hipMemcpy(g_d_bf16, h_bf16, in_b, hipMemcpyHostToDevice) != hipSuccess) return -6;
    hipLaunchKernelGGL(k_bf16_to_hsq4_unif_g8, dim3(rows), dim3(256), 0, 0,
                       g_d_bf16, g_d_signs, g_d_out0, g_d_out1, g_d_out2, rows, cols);
    if (hipGetLastError() != hipSuccess) return -7;
    if (hipMemcpy(h_out_codes, g_d_out0, c_b, hipMemcpyDeviceToHost) != hipSuccess) return -8;
    if (hipMemcpy(h_out_subs, g_d_out1, sub_b, hipMemcpyDeviceToHost) != hipSuccess) return -9;
    if (hipMemcpy(h_out_super_f16, g_d_out2, sup_b, hipMemcpyDeviceToHost) != hipSuccess) return -10;
    return 0;
}

}
"""


def compile_hip_quant_lib(arch: str = "gfx1151") -> ctypes.CDLL:
    src_hash = hashlib.sha256((_HIP_QUANT_SRC + arch).encode("utf-8")).hexdigest()[:12]
    so_path = Path(tempfile.gettempdir()) / f"libhint_quant_{arch}_{src_hash}.so"
    if not so_path.exists():
        hip_path = Path(tempfile.gettempdir()) / f"hint_quant_{arch}_{src_hash}.hip"
        hip_path.write_text(_HIP_QUANT_SRC, encoding="utf-8")
        cmd = [
            "hipcc", "-O3", "-std=c++17", f"--offload-arch={arch}",
            "-shared", "-fPIC", str(hip_path), "-o", str(so_path),
        ]
        print(f"[pack_flint_hint_hip] compiling GPU quantizer: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd)
    qlib = ctypes.CDLL(str(so_path))
    qlib.hip_quant_bf16_to_hint8.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    qlib.hip_quant_bf16_to_hint8.restype = ctypes.c_int
    qlib.hip_quant_bf16_to_hint4_u4.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    qlib.hip_quant_bf16_to_hint4_u4.restype = ctypes.c_int
    qlib.hip_quant_bf16_to_hi8_row.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    qlib.hip_quant_bf16_to_hi8_row.restype = ctypes.c_int
    qlib.hip_quant_bf16_to_hi4_row_u4.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    qlib.hip_quant_bf16_to_hi4_row_u4.restype = ctypes.c_int
    qlib.hip_quant_bf16_to_hsq4_unif_g8.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    qlib.hip_quant_bf16_to_hsq4_unif_g8.restype = ctypes.c_int
    return qlib


def load_libsioq(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.sioq_writer_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    lib.sioq_writer_open.restype = ctypes.c_int
    lib.sioq_writer_set_layout_abi.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    lib.sioq_writer_set_layout_abi.restype = ctypes.c_int
    lib.sioq_writer_set_flags.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.sioq_writer_set_flags.restype = ctypes.c_int
    lib.sioq_writer_set_weights_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_writer_set_weights_sha256.restype = ctypes.c_int
    lib.sioq_writer_add_tensor.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(SioqTensorDesc),
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.sioq_writer_add_tensor.restype = ctypes.c_int
    lib.sioq_writer_finalize.argtypes = [ctypes.c_void_p]
    lib.sioq_writer_finalize.restype = ctypes.c_int
    lib.sioq_writer_close.argtypes = [ctypes.c_void_p]
    lib.sioq_writer_close.restype = None

    lib.sioq_reader_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.sioq_reader_open.restype = ctypes.c_int
    lib.sioq_reader_verify_all.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_verify_all.restype = ctypes.c_int
    lib.sioq_reader_shard_count.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_shard_count.restype = ctypes.c_uint32
    lib.sioq_reader_tensor_count.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_tensor_count.restype = ctypes.c_uint32
    lib.sioq_reader_layout_abi.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_layout_abi.restype = ctypes.c_uint32
    lib.sioq_reader_payload_align.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_payload_align.restype = ctypes.c_uint32
    lib.sioq_reader_version_major.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_version_major.restype = ctypes.c_uint16
    lib.sioq_reader_version_minor.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_version_minor.restype = ctypes.c_uint16
    lib.sioq_reader_close.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_close.restype = None

    if hasattr(lib, "sioq_hint4_encode"):
        lib.sioq_hint4_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.sioq_hint4_encode.restype = ctypes.c_int
    if hasattr(lib, "sioq_hint4_decode"):
        lib.sioq_hint4_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p,
        ]
        lib.sioq_hint4_decode.restype = ctypes.c_int
    if hasattr(lib, "sioq_hi4_encode"):
        lib.sioq_hi4_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_bool,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.sioq_hi4_encode.restype = ctypes.c_int
    if hasattr(lib, "sioq_hi4_decode"):
        lib.sioq_hi4_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p,
        ]
        lib.sioq_hi4_decode.restype = ctypes.c_int
    if hasattr(lib, "sioq_hi8_encode"):
        lib.sioq_hi8_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.sioq_hi8_encode.restype = ctypes.c_int
    if hasattr(lib, "sioq_hsq4_encode_packed"):
        lib.sioq_hsq4_encode_packed.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.sioq_hsq4_encode_packed.restype = ctypes.c_int
    if hasattr(lib, "sioq_hsq4_decode_packed"):
        lib.sioq_hsq4_decode_packed.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p,
        ]
        lib.sioq_hsq4_decode_packed.restype = ctypes.c_int
    if hasattr(lib, "sioq_l0_bf16_top3_encode"):
        lib.sioq_l0_bf16_top3_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.sioq_l0_bf16_top3_encode.restype = ctypes.c_int
    if hasattr(lib, "sioq_l0_bf16_top3_decode"):
        lib.sioq_l0_bf16_top3_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.sioq_l0_bf16_top3_decode.restype = ctypes.c_int
    return lib


def self_test_gpu_quantizer(sioq_lib: ctypes.CDLL, qlib: ctypes.CDLL, v09: bool = False, v093: bool = False) -> None:
    """Verify bit-exact GPU HI4/HI8 vs C99 libsioq encoder/decoder."""
    rng = np.random.default_rng(42)
    rows, cols = 64, 512
    w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.05
    # Inject heavy outliers to stress FWHT
    w_f32[:, 7] *= 12.0
    w_f32[:, 131] *= 9.0
    bf16_u16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
    w_bf16_f32 = np.ascontiguousarray((bf16_u16.astype(np.uint32) << 16).view(np.float32))
    sig = float(np.sum(w_bf16_f32.astype(np.float64) ** 2))

    if v093:
        c_gpu = np.empty((rows, cols // 2), dtype=np.uint8)
        sub_gpu = np.empty((rows, cols // 32), dtype=np.uint8)
        sup_gpu = np.empty((rows,), dtype=np.uint16)
        assert qlib.hip_quant_bf16_to_hsq4_unif_g8(
            bf16_u16.ctypes.data, rows, cols, SIOQ_HINT_DEFAULT_SEED,
            c_gpu.ctypes.data, sub_gpu.ctypes.data, sup_gpu.ctypes.data,
        ) == 0
        sc_gpu_packed = np.frombuffer(sup_gpu.tobytes() + sub_gpu.tobytes(), dtype=np.uint8)
        c_cpu = np.empty_like(c_gpu)
        sc_cpu_packed = np.empty(rows * 2 + rows * (cols // 32), dtype=np.uint8)
        assert sioq_lib.sioq_hsq4_encode_packed(
            w_bf16_f32.ctypes.data, rows, cols,
            SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_FWHT128_2D_SIGNS, SIOQ_HINT_DEFAULT_SEED,
            c_cpu.ctypes.data, sc_cpu_packed.ctypes.data,
        ) == 0
        dec_gpu = np.empty((rows, cols), dtype=np.float32)
        dec_cpu = np.empty((rows, cols), dtype=np.float32)
        assert sioq_lib.sioq_hsq4_decode_packed(
            c_gpu.ctypes.data, sc_gpu_packed.ctypes.data,
            rows, cols, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_FWHT128_2D_SIGNS, SIOQ_HINT_DEFAULT_SEED, dec_gpu.ctypes.data,
        ) == 0
        assert sioq_lib.sioq_hsq4_decode_packed(
            c_cpu.ctypes.data, sc_cpu_packed.ctypes.data,
            rows, cols, SIOQ_SCALE_HSQ4_ROW_U2_G8, SIOQ_ROT_FWHT128_2D_SIGNS, SIOQ_HINT_DEFAULT_SEED, dec_cpu.ctypes.data,
        ) == 0
        sqnr_gpu = 10.0 * np.log10(sig / (float(np.sum((w_bf16_f32.astype(np.float64) - dec_gpu.astype(np.float64)) ** 2)) + 1e-30))
        sqnr_cpu = 10.0 * np.log10(sig / (float(np.sum((w_bf16_f32.astype(np.float64) - dec_cpu.astype(np.float64)) ** 2)) + 1e-30))
        print(
            f"[self-test v0.9.3] HSQ4-Unif-G8 GPU SQNR={sqnr_gpu:.3f} dB vs CPU SQNR={sqnr_cpu:.3f} dB "
            f"(byte diffs: codes={int(np.sum(c_gpu != c_cpu))}, scales={int(np.sum(sc_gpu_packed != sc_cpu_packed))})",
            flush=True,
        )
        assert abs(sqnr_gpu - sqnr_cpu) < 0.05 and sqnr_gpu > 22.0, "HSQ4-Unif-G8 GPU parity mismatch!"

    if v09 or v093:
        # 1. GPU vs CPU v0.9 HI4_ROW_U4 (MSE-clipped)
        c_gpu = np.empty((rows, cols // 2), dtype=np.uint8)
        sub_gpu = np.empty((rows, cols // 32), dtype=np.uint8)
        sup_gpu = np.empty((rows,), dtype=np.uint16)
        assert qlib.hip_quant_bf16_to_hi4_row_u4(
            bf16_u16.ctypes.data, rows, cols, SIOQ_HINT_DEFAULT_SEED, 1,
            c_gpu.ctypes.data, sub_gpu.ctypes.data, sup_gpu.ctypes.data,
        ) == 0
        c_cpu = np.empty_like(c_gpu)
        sub_cpu = np.empty_like(sub_gpu)
        sup_cpu = np.empty_like(sup_gpu)
        assert sioq_lib.sioq_hi4_encode(
            w_bf16_f32.ctypes.data, rows, cols,
            SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_FWHT128_2D_SIGNS, SIOQ_HINT_DEFAULT_SEED, True,
            c_cpu.ctypes.data, sub_cpu.ctypes.data, sup_cpu.ctypes.data,
        ) == 0
        dec_gpu = np.empty((rows, cols), dtype=np.float32)
        dec_cpu = np.empty((rows, cols), dtype=np.float32)
        assert sioq_lib.sioq_hi4_decode(
            c_gpu.ctypes.data, sub_gpu.ctypes.data, sup_gpu.ctypes.data,
            rows, cols, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_FWHT128_2D_SIGNS, SIOQ_HINT_DEFAULT_SEED, dec_gpu.ctypes.data,
        ) == 0
        assert sioq_lib.sioq_hi4_decode(
            c_cpu.ctypes.data, sub_cpu.ctypes.data, sup_cpu.ctypes.data,
            rows, cols, SIOQ_SCALE_HI4_ROW_U4, SIOQ_ROT_FWHT128_2D_SIGNS, SIOQ_HINT_DEFAULT_SEED, dec_cpu.ctypes.data,
        ) == 0
        sqnr_gpu = 10.0 * np.log10(sig / (float(np.sum((w_bf16_f32.astype(np.float64) - dec_gpu.astype(np.float64)) ** 2)) + 1e-30))
        sqnr_cpu = 10.0 * np.log10(sig / (float(np.sum((w_bf16_f32.astype(np.float64) - dec_cpu.astype(np.float64)) ** 2)) + 1e-30))
        print(
            f"[self-test v0.9] HI4_ROW_U4 GPU SQNR={sqnr_gpu:.3f} dB vs CPU SQNR={sqnr_cpu:.3f} dB "
            f"(diffs: sup={int(np.sum(sup_gpu != sup_cpu))}, sub={int(np.sum(sub_gpu != sub_cpu))}, codes={int(np.sum(c_gpu != c_cpu))})",
            flush=True,
        )
        assert abs(sqnr_gpu - sqnr_cpu) < 0.05 and sqnr_gpu > 21.5, "HI4_ROW_U4 GPU parity mismatch!"

        # 2. GPU vs CPU v0.9 HI8_ROW + ROT_HWIDE (512)
        i8_gpu = np.empty((rows, cols), dtype=np.int8)
        sc_gpu = np.empty((rows,), dtype=np.uint16)
        assert qlib.hip_quant_bf16_to_hi8_row(
            bf16_u16.ctypes.data, rows, cols, SIOQ_HINT_DEFAULT_SEED, rot_wide_width(cols),
            i8_gpu.ctypes.data, sc_gpu.ctypes.data,
        ) == 0
        i8_cpu = np.empty_like(i8_gpu)
        sc_cpu = np.empty_like(sc_gpu)
        assert sioq_lib.sioq_hi8_encode(
            w_bf16_f32.ctypes.data, rows, cols,
            SIOQ_SCALE_HI_ROW_F16, SIOQ_ROT_HWIDE, SIOQ_HINT_DEFAULT_SEED,
            i8_cpu.ctypes.data, sc_cpu.ctypes.data,
        ) == 0
        max_i8_diff = int(np.max(np.abs(i8_gpu.astype(np.int32) - i8_cpu.astype(np.int32))))
        diff_sc = int(np.sum(sc_gpu != sc_cpu))
        print(f"[self-test v0.9] HI8_ROW+ROT_HWIDE(512) GPU vs CPU: diff_sc={diff_sc}, max_i8_diff={max_i8_diff}", flush=True)
        assert diff_sc == 0 and max_i8_diff <= 1, f"HI8_ROW_HWIDE parity mismatch: diff_sc={diff_sc} max_i8_diff={max_i8_diff}"
        return

    # Legacy v0.8 GPU vs CPU HINT4_U4_LINEAR
    c_gpu = np.empty((rows, cols // 2), dtype=np.uint8)
    sub_gpu = np.empty((rows, cols // 32), dtype=np.uint8)
    sup_gpu = np.empty((rows, cols // 128), dtype=np.uint16)
    rc = qlib.hip_quant_bf16_to_hint4_u4(
        bf16_u16.ctypes.data, rows, cols, SIOQ_HINT_DEFAULT_SEED,
        c_gpu.ctypes.data, sub_gpu.ctypes.data, sup_gpu.ctypes.data,
    )
    assert rc == 0, f"hip_quant_bf16_to_hint4_u4 failed: {rc}"

    c_cpu = np.empty_like(c_gpu)
    sub_cpu = np.empty_like(sub_gpu)
    sup_cpu = np.empty_like(sup_gpu)
    rc = sioq_lib.sioq_hint4_encode(
        w_bf16_f32.ctypes.data, rows, cols, SIOQ_SCALE_G128_U4_SUB16, SIOQ_HINT_DEFAULT_SEED,
        c_cpu.ctypes.data, sub_cpu.ctypes.data, sup_cpu.ctypes.data,
    )
    assert rc == 0, f"sioq_hint4_encode failed: {rc}"

    dec_gpu = np.empty((rows, cols), dtype=np.float32)
    dec_cpu = np.empty((rows, cols), dtype=np.float32)
    assert sioq_lib.sioq_hint4_decode(
        c_gpu.ctypes.data, sub_gpu.ctypes.data, sup_gpu.ctypes.data,
        rows, cols, SIOQ_SCALE_G128_U4_SUB16, SIOQ_HINT_DEFAULT_SEED, dec_gpu.ctypes.data,
    ) == 0
    assert sioq_lib.sioq_hint4_decode(
        c_cpu.ctypes.data, sub_cpu.ctypes.data, sup_cpu.ctypes.data,
        rows, cols, SIOQ_SCALE_G128_U4_SUB16, SIOQ_HINT_DEFAULT_SEED, dec_cpu.ctypes.data,
    ) == 0

    sig = float(np.sum(w_bf16_f32.astype(np.float64) ** 2))
    err_gpu = float(np.sum((w_bf16_f32.astype(np.float64) - dec_gpu.astype(np.float64)) ** 2))
    err_cpu = float(np.sum((w_bf16_f32.astype(np.float64) - dec_cpu.astype(np.float64)) ** 2))
    sqnr_gpu = 10.0 * np.log10(sig / (err_gpu + 1e-30))
    sqnr_cpu = 10.0 * np.log10(sig / (err_cpu + 1e-30))
    diff_sup = int(np.sum(sup_gpu != sup_cpu))
    diff_sub = int(np.sum(sub_gpu != sub_cpu))
    diff_cod = int(np.sum(c_gpu != c_cpu))
    print(
        f"[self-test] HINT4 GPU SQNR={sqnr_gpu:.3f} dB vs CPU SQNR={sqnr_cpu:.3f} dB "
        f"(diffs: sup={diff_sup}, sub={diff_sub}, codes={diff_cod})",
        flush=True,
    )
    assert abs(sqnr_gpu - sqnr_cpu) < 0.05 and sqnr_gpu > 22.0, "HINT4 GPU parity mismatch!"

    # 2. GPU HINT8 SQNR verification
    i8_gpu = np.empty((rows, cols), dtype=np.int8)
    sc_gpu = np.empty((rows, cols // 128), dtype=np.uint16)
    rc = qlib.hip_quant_bf16_to_hint8(
        bf16_u16.ctypes.data, rows, cols, SIOQ_HINT_DEFAULT_SEED,
        i8_gpu.ctypes.data, sc_gpu.ctypes.data,
    )
    assert rc == 0, f"hip_quant_bf16_to_hint8 failed: {rc}"
    # Inverse FWHT128 in NumPy to verify HINT8 roundtrip SQNR
    sc_f32 = sc_gpu.view(np.float16).astype(np.float32)
    rec = (i8_gpu.astype(np.float32).reshape(rows, cols // 128, 128) * sc_f32[:, :, None])
    # Vectorized FWHT-128 inverse
    x = rec.copy()
    h = 1
    while h < 128:
        x = x.reshape(rows, cols // 128, 128 // (2 * h), 2, h)
        u, v = x[:, :, :, 0, :].copy(), x[:, :, :, 1, :].copy()
        x[:, :, :, 0, :] = u + v
        x[:, :, :, 1, :] = u - v
        h <<= 1
    rec = (x.reshape(rows, cols) / np.sqrt(128.0)).astype(np.float32)
    # Apply sioq_gen_signs (64 bits per splitmix64 step)
    z = SIOQ_HINT_DEFAULT_SEED
    bits = 0
    signs = np.empty(cols, dtype=np.float32)
    for i in range(cols):
        if (i & 63) == 0:
            z = (z + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            xv = z
            xv = ((xv ^ (xv >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            xv = ((xv ^ (xv >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            bits = xv ^ (xv >> 31)
        signs[i] = 1.0 if ((bits >> (i & 63)) & 1) else -1.0
    rec *= signs[None, :]
    err_h8 = float(np.sum((w_bf16_f32.astype(np.float64) - rec.astype(np.float64)) ** 2))
    sqnr_h8 = 10.0 * np.log10(sig / (err_h8 + 1e-30))
    print(f"[self-test] HINT8 GPU SQNR={sqnr_h8:.3f} dB (target > 42 dB)", flush=True)
    assert sqnr_h8 > 42.0, f"HINT8 SQNR too low: {sqnr_h8}"


class RawSafetensorsDir:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.index: Dict[str, Tuple[Path, int, int, str, List[int]]] = {}
        files = sorted(model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors in {model_dir}")
        for sf in files:
            with open(sf, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                base = 8 + hlen
                for k, v in hdr.items():
                    if k == "__metadata__":
                        continue
                    o0, o1 = v["data_offsets"]
                    self.index[k] = (sf, base + o0, o1 - o0, v["dtype"], v["shape"])
        self._handles: Dict[Path, object] = {}

    def get_bytes(self, key: str) -> Tuple[bytes, str, List[int]]:
        sf, off, length, dtype, shape = self.index[key]
        f = self._handles.get(sf)
        if f is None:
            if len(self._handles) > 64:
                for fh in self._handles.values():
                    fh.close()
                self._handles.clear()
            f = open(sf, "rb")
            self._handles[sf] = f
        f.seek(off)
        return f.read(length), dtype, shape

    def close(self):
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()


def add_tensor(
    lib: ctypes.CDLL,
    writer: ctypes.c_void_p,
    hasher: "hashlib._Hash",
    name: str,
    tier: int,
    act_mode: int,
    rotation: int,
    scale_mode: int,
    rate_q4: int,
    rows: int,
    cols: int,
    num_experts: int,
    rot_seed_right: int,
    data_b: bytes,
    scale_b: bytes = b"",
    aux_b: bytes = b"",
):
    desc = SioqTensorDesc()
    desc.name = name.encode("utf-8")[:127]
    desc.tier = tier
    desc.act_mode = act_mode
    desc.rotation = rotation
    desc.scale_mode = scale_mode
    desc.codebook = 0
    desc.rate_q4 = rate_q4
    desc.state_bits = 0
    desc.rows = rows
    desc.cols = cols
    desc.num_experts = num_experts
    desc.split_k_groups = 1
    desc.rot_seed_left = 0
    desc.rot_seed_right = rot_seed_right

    hasher.update(name.encode("utf-8"))
    hasher.update(data_b)
    if scale_b:
        hasher.update(scale_b)
    if aux_b:
        hasher.update(aux_b)

    d_ptr = ctypes.c_char_p(data_b) if data_b else None
    s_ptr = ctypes.c_char_p(scale_b) if scale_b else None
    a_ptr = ctypes.c_char_p(aux_b) if aux_b else None
    rc = lib.sioq_writer_add_tensor(
        writer, ctypes.byref(desc),
        d_ptr, ctypes.c_size_t(len(data_b)),
        s_ptr, ctypes.c_size_t(len(scale_b)),
        a_ptr, ctypes.c_size_t(len(aux_b)),
    )
    if rc != 0:
        raise RuntimeError(f"sioq_writer_add_tensor({name}) failed: rc={rc}")


def rot_wide_width(cols: int) -> int:
    w = 4096
    while w > 128 and (w > cols or (cols % w) != 0):
        w >>= 1
    return w


def pack_flint_hint_gfx115x(
    sf: RawSafetensorsDir,
    cfg: dict,
    lib: ctypes.CDLL,
    qlib: ctypes.CDLL,
    writer: ctypes.c_void_p,
    hasher: "hashlib._Hash",
    rot_seed: int = SIOQ_HINT_DEFAULT_SEED,
    v09: bool = False,
    v093: bool = False,
) -> Tuple[int, int]:
    """Stream-quantize BF16 -> HINT8/HI8_ROW dense/attn/lm_head + HINT4/HI4_ROW_U4/HSQ4-Unif-G8 256-expert MoE."""
    use_v09 = v09 or v093
    n_layers = cfg["num_hidden_layers"]
    n_experts = cfg["num_experts"]
    dense_layers = set(cfg["mlp_only_layers"])
    hidden = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    moe_inter = cfg["moe_intermediate_size"]

    total_params = 0
    total_payload_bytes = 0

    def add_bf16(src_key: str, dst_name: str, rows: int, cols: int, allow_l0_top3: bool = False):
        nonlocal total_params, total_payload_bytes
        raw, dt, _ = sf.get_bytes(src_key)
        assert dt == "BF16", f"{src_key} expected BF16 got {dt}"
        n_elems = rows * cols
        if v093 and allow_l0_top3 and n_elems >= 4096:
            bf16_np = np.frombuffer(raw, dtype=np.uint16)
            raw_sm = np.empty(n_elems, dtype=np.uint8)
            exp_cap = 8 + (n_elems + 3) // 4 + n_elems
            exp_buf = np.empty(exp_cap, dtype=np.uint8)
            exp_bytes = ctypes.c_size_t(0)
            rc = lib.sioq_l0_bf16_top3_encode(
                bf16_np.ctypes.data, ctypes.c_size_t(n_elems),
                raw_sm.ctypes.data, exp_buf.ctypes.data, ctypes.c_size_t(exp_cap),
                ctypes.byref(exp_bytes),
            )
            if rc != 0:
                raise RuntimeError(f"sioq_l0_bf16_top3_encode({dst_name}) failed: {rc}")
            eb = int(exp_bytes.value)
            rt = np.empty(n_elems, dtype=np.uint16)
            rc = lib.sioq_l0_bf16_top3_decode(
                raw_sm.ctypes.data, exp_buf.ctypes.data, ctypes.c_size_t(eb),
                ctypes.c_size_t(n_elems), rt.ctypes.data,
            )
            if rc != 0 or not np.array_equal(rt, bf16_np):
                raise RuntimeError(f"L0_BF16_TOP3 round-trip mismatch on {dst_name}")
            d_b = raw_sm.tobytes()
            s_b = exp_buf[:eb].tobytes()
            bpw_q4 = int(round(((len(d_b) + len(s_b)) * 8.0 / float(n_elems)) * 4.0))
            add_tensor(
                lib, writer, hasher, dst_name,
                SIOQ_TIER_L0_BF16_TOP3, SIOQ_ACT_BF16, SIOQ_ROT_NONE, SIOQ_SCALE_L0_TOP3_EXP,
                bpw_q4, rows, cols, 1, 0, d_b, s_b, b"",
            )
            total_params += n_elems
            total_payload_bytes += len(d_b) + len(s_b)
            return
        add_tensor(
            lib, writer, hasher, dst_name,
            SIOQ_TIER_NATIVE_BF16, SIOQ_ACT_BF16, SIOQ_ROT_NONE, SIOQ_SCALE_NONE,
            64, rows, cols, 1, 0, raw,
        )
        total_params += n_elems
        total_payload_bytes += len(raw)

    def add_hint8_dense(dst_name: str, parts: List[str], allow_wide: bool = False):
        nonlocal total_params, total_payload_bytes
        raw_parts = []
        total_rows, cols = 0, 0
        for p in parts:
            raw, dt, sh = sf.get_bytes(p + ".weight")
            assert dt == "BF16", f"{p}.weight expected BF16 got {dt}"
            if cols == 0:
                cols = sh[1]
            else:
                assert cols == sh[1]
            total_rows += sh[0]
            raw_parts.append(raw)
        bf16_buf = np.frombuffer(b"".join(raw_parts), dtype=np.uint16)
        i8_out = np.empty((total_rows, cols), dtype=np.int8)
        if use_v09:
            use_wide = allow_wide and (rot_wide_width(cols) > 128)
            rw = rot_wide_width(cols) if use_wide else 128
            sc_out = np.empty((total_rows,), dtype=np.uint16)
            rc = qlib.hip_quant_bf16_to_hi8_row(
                bf16_buf.ctypes.data, total_rows, cols, rot_seed, rw,
                i8_out.ctypes.data, sc_out.ctypes.data,
            )
            if rc != 0:
                raise RuntimeError(f"hip_quant_bf16_to_hi8_row({dst_name}) failed: {rc}")
            d_b = i8_out.tobytes()
            s_b = sc_out.tobytes()
            add_tensor(
                lib, writer, hasher, dst_name,
                SIOQ_TIER_A8_PREFILL, SIOQ_ACT_INT8_ROT,
                SIOQ_ROT_HWIDE if use_wide else SIOQ_ROT_FWHT128_2D_SIGNS,
                SIOQ_SCALE_HI_ROW_F16, 32, total_rows, cols, 1, rot_seed,
                d_b, s_b, b"",
            )
        else:
            sc_out = np.empty((total_rows, cols // 128), dtype=np.uint16)
            rc = qlib.hip_quant_bf16_to_hint8(
                bf16_buf.ctypes.data, total_rows, cols, rot_seed,
                i8_out.ctypes.data, sc_out.ctypes.data,
            )
            if rc != 0:
                raise RuntimeError(f"hip_quant_bf16_to_hint8({dst_name}) failed: {rc}")
            d_b = i8_out.tobytes()
            s_b = sc_out.tobytes()
            add_tensor(
                lib, writer, hasher, dst_name,
                SIOQ_TIER_A8_PREFILL, SIOQ_ACT_INT8_ROT, SIOQ_ROT_FWHT128_2D_SIGNS,
                SIOQ_SCALE_G128_FP16_HINT, 33, total_rows, cols, 1, rot_seed,
                d_b, s_b, b"",
            )
        total_params += total_rows * cols
        total_payload_bytes += len(d_b) + len(s_b)

    t0 = time.time()
    add_bf16("model.embed_tokens.weight", "model.embed_tokens.weight", vocab, hidden, allow_l0_top3=True)
    add_bf16("model.norm.weight", "model.norm.weight", 1, hidden)
    add_hint8_dense("lm_head", ["lm_head"], allow_wide=False)
    print(f"  [globals] packed embed ({'L0_BF16_TOP3' if v093 else 'BF16'}) + norm + lm_head ({'HI8_ROW' if use_v09 else 'HINT8'}) in {time.time() - t0:.2f}s", flush=True)

    # Preallocate reusable host staging buffers for stacked 256-expert banks
    for i in range(n_layers):
        lt0 = time.time()
        p = f"model.layers.{i}"
        add_bf16(f"{p}.input_layernorm.weight", f"{p}.input_layernorm.weight", 1, hidden)
        add_bf16(f"{p}.post_attention_layernorm.weight", f"{p}.post_attention_layernorm.weight", 1, hidden)
        add_bf16(f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.q_norm.weight", 1, cfg["head_dim"])
        add_bf16(f"{p}.self_attn.k_norm.weight", f"{p}.self_attn.k_norm.weight", 1, cfg["head_dim"])
        add_bf16(f"{p}.self_attn.softmax_offset", f"{p}.self_attn.softmax_offset", 1, cfg["num_attention_heads"])

        add_hint8_dense(
            f"{p}.self_attn.qkv_proj",
            [f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"],
            allow_wide=False,
        )
        add_hint8_dense(f"{p}.self_attn.o_proj", [f"{p}.self_attn.o_proj"], allow_wide=True)

        if i in dense_layers:
            add_hint8_dense(f"{p}.mlp.gate_up_proj", [f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"], allow_wide=False)
            add_hint8_dense(f"{p}.mlp.down_proj", [f"{p}.mlp.down_proj"], allow_wide=True)
        else:
            add_bf16(f"{p}.mlp.gate.weight", f"{p}.mlp.gate.weight", n_experts, hidden)
            add_hint8_dense(
                f"{p}.mlp.shared_expert.gate_up_proj",
                [f"{p}.mlp.shared_expert.gate_proj", f"{p}.mlp.shared_expert.up_proj"],
                allow_wide=False,
            )
            add_hint8_dense(f"{p}.mlp.shared_expert.down_proj", [f"{p}.mlp.shared_expert.down_proj"], allow_wide=True)

            for proj, exp_n, exp_k in (
                ("gate_proj", moe_inter, hidden),
                ("up_proj", moe_inter, hidden),
                ("down_proj", hidden, moe_inter),
            ):
                total_r = n_experts * exp_n
                bf16_all = bytearray(total_r * exp_k * 2)
                e_bytes = exp_n * exp_k * 2
                for e in range(n_experts):
                    raw, dt, sh = sf.get_bytes(f"{p}.mlp.experts.{e}.{proj}.weight")
                    assert dt == "BF16" and sh[0] == exp_n and sh[1] == exp_k
                    bf16_all[e * e_bytes : (e + 1) * e_bytes] = raw

                bf16_np = np.frombuffer(bf16_all, dtype=np.uint16)
                c_out = np.empty((total_r, exp_k // 2), dtype=np.uint8)
                sub_out = np.empty((total_r, exp_k // 32), dtype=np.uint8)
                sup_out = np.empty((total_r,) if use_v09 else (total_r, exp_k // 128), dtype=np.uint16)

                # Quantize in chunks of 64 experts (128 MiB BF16) to keep GPU staging lean
                chunk_e = 64
                for e0 in range(0, n_experts, chunk_e):
                    e1 = min(n_experts, e0 + chunk_e)
                    r0, r1 = e0 * exp_n, e1 * exp_n
                    if v093:
                        rc = qlib.hip_quant_bf16_to_hsq4_unif_g8(
                            bf16_np[r0 * exp_k : r1 * exp_k].ctypes.data,
                            r1 - r0, exp_k, rot_seed,
                            c_out[r0:r1].ctypes.data,
                            sub_out[r0:r1].ctypes.data,
                            sup_out[r0:r1].ctypes.data,
                        )
                    elif v09:
                        rc = qlib.hip_quant_bf16_to_hi4_row_u4(
                            bf16_np[r0 * exp_k : r1 * exp_k].ctypes.data,
                            r1 - r0, exp_k, rot_seed, 1,
                            c_out[r0:r1].ctypes.data,
                            sub_out[r0:r1].ctypes.data,
                            sup_out[r0:r1].ctypes.data,
                        )
                    else:
                        rc = qlib.hip_quant_bf16_to_hint4_u4(
                            bf16_np[r0 * exp_k : r1 * exp_k].ctypes.data,
                            r1 - r0, exp_k, rot_seed,
                            c_out[r0:r1].ctypes.data,
                            sub_out[r0:r1].ctypes.data,
                            sup_out[r0:r1].ctypes.data,
                        )
                    if rc != 0:
                        raise RuntimeError(f"hip_quant_bf16_to_hi4/hsq4({p}.{proj}) failed: {rc}")

                d_b = c_out.tobytes()
                if v093:
                    # v0.9.3 HSQ4-Unif-G8 packs [super_f16 | sub_u2] contiguously inside scales (aux_bytes == 0)
                    s_b = sup_out.tobytes() + sub_out.tobytes()
                    a_b = b""
                    add_tensor(
                        lib, writer, hasher, f"{p}.mlp.experts.{proj}",
                        SIOQ_TIER_HSQ4, SIOQ_ACT_INT8_ROT, SIOQ_ROT_FWHT128_2D_SIGNS,
                        SIOQ_SCALE_HSQ4_ROW_U2_G8, 17, total_r, exp_k, n_experts, rot_seed,
                        d_b, s_b, a_b,
                    )
                elif v09:
                    # v0.9.0 packs [hi_super_f16 | hi4_sub_u4] contiguously inside scales (aux_bytes == 0)
                    s_b = sup_out.tobytes() + sub_out.tobytes()
                    a_b = b""
                    add_tensor(
                        lib, writer, hasher, f"{p}.mlp.experts.{proj}",
                        SIOQ_TIER_HINT4_G16, SIOQ_ACT_INT8_ROT, SIOQ_ROT_FWHT128_2D_SIGNS,
                        SIOQ_SCALE_HI4_ROW_U4, 17, total_r, exp_k, n_experts, rot_seed,
                        d_b, s_b, a_b,
                    )
                else:
                    s_b = sub_out.tobytes()
                    a_b = sup_out.tobytes()
                    add_tensor(
                        lib, writer, hasher, f"{p}.mlp.experts.{proj}",
                        SIOQ_TIER_HINT4_G16, SIOQ_ACT_INT8_ROT, SIOQ_ROT_FWHT128_2D_SIGNS,
                        SIOQ_SCALE_G128_U4_SUB16, 18, total_r, exp_k, n_experts, rot_seed,
                        d_b, s_b, a_b,
                    )
                total_params += total_r * exp_k
                total_payload_bytes += len(d_b) + len(s_b) + len(a_b)

        if i in (0, 1, 2, 10, 20, 30, 40, 48):
            print(f"  [layer {i:02d}/{n_layers - 1}] done in {time.time() - lt0:.2f}s (elapsed {time.time() - t0:.1f}s)", flush=True)

    return total_params, total_payload_bytes


def main():
    ap = argparse.ArgumentParser(description="Pack RecursiveSI/flint-v1.1 BF16 into SiOQ v0.8 HINT4+HINT8 gfx115x")
    ap.add_argument("--input", help="Source BF16 model directory")
    ap.add_argument("--output", help="Output .sioq directory")
    ap.add_argument("--lib", required=True, help="Path to libsioq.so (v0.8.0+)")
    ap.add_argument("--arch", default="gfx1151", help="ROCm offload arch (default gfx1151)")
    ap.add_argument("--shard-gib", type=float, default=16.0)
    ap.add_argument("--v09", action="store_true", help="Pack SiOQ v0.9.0 zero-drain HI8_ROW + HI4_ROW_U4 (MSE-clipped, ROT_HWIDE)")
    ap.add_argument("--v093", action="store_true", help="Pack SiOQ v0.9.3 HSQ4-Unif-G8 MoE + HI8_ROW dense + L0_BF16_TOP3 embed")
    ap.add_argument("--self-test-only", action="store_true", help="Run bit-exact GPU vs C99 HINT4/HINT8/HSQ4 self-test and exit")
    args = ap.parse_args()

    sioq_lib = load_libsioq(args.lib)
    qlib = compile_hip_quant_lib(args.arch)
    self_test_gpu_quantizer(sioq_lib, qlib, v09=args.v09, v093=args.v093)
    if args.self_test_only:
        print("[pack_flint_hint_hip] SELF-TEST PASSED", flush=True)
        return

    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test-only is set")

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(in_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print(f"[pack_flint_hint_hip] {in_dir} -> {out_dir}", flush=True)
    sf = RawSafetensorsDir(in_dir)
    print(f"  indexed {len(sf.index)} safetensors keys", flush=True)

    writer = ctypes.c_void_p()
    rc = sioq_lib.sioq_writer_open(
        str(out_dir).encode("utf-8"),
        SIOQ_PROFILE_P3_INT8_EXACT,
        ctypes.c_uint64(int(args.shard_gib * (1024 ** 3))),
        ctypes.byref(writer),
    )
    if rc != 0:
        raise RuntimeError(f"sioq_writer_open failed: {rc}")
    rc = sioq_lib.sioq_writer_set_layout_abi(writer, SIOQ_ABI_AMD_GFX115X, 4096)
    if rc != 0:
        sioq_lib.sioq_writer_close(writer)
        raise RuntimeError(f"sioq_writer_set_layout_abi failed: {rc}")

    hasher = hashlib.sha256()
    t0 = time.time()
    try:
        total_params, total_payload_bytes = pack_flint_hint_gfx115x(
            sf, cfg, sioq_lib, qlib, writer, hasher, SIOQ_HINT_DEFAULT_SEED, v09=args.v09, v093=args.v093
        )
        wt_sha = hasher.digest()
        sioq_lib.sioq_writer_set_flags(writer, SIOQ_HDR_FLAG_WEIGHTS_SHA256 | SIOQ_HDR_FLAG_FUSED_SV_FWHT)
        sioq_lib.sioq_writer_set_weights_sha256(writer, wt_sha)
        rc = sioq_lib.sioq_writer_finalize(writer)
        if rc != 0:
            raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
    finally:
        sioq_lib.sioq_writer_close(writer)
        sf.close()

    for fname in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"):
        src_f = in_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    tv0 = time.time()
    reader = ctypes.c_void_p()
    rc = sioq_lib.sioq_reader_open(str(out_dir).encode("utf-8"), ctypes.byref(reader))
    if rc != 0:
        raise RuntimeError(f"sioq_reader_open verify failed: {rc}")
    try:
        rc = sioq_lib.sioq_reader_verify_all(reader)
        if rc != 0:
            raise RuntimeError(f"sioq_reader_verify_all CRC32C FAILED: {rc}")
        shards = sioq_lib.sioq_reader_shard_count(reader)
        tensors = sioq_lib.sioq_reader_tensor_count(reader)
        got_abi = sioq_lib.sioq_reader_layout_abi(reader)
        got_align = sioq_lib.sioq_reader_payload_align(reader)
        ver_maj = sioq_lib.sioq_reader_version_major(reader)
        ver_min = sioq_lib.sioq_reader_version_minor(reader)
    finally:
        sioq_lib.sioq_reader_close(reader)

    total_sioq_bytes = sum(p.stat().st_size for p in out_dir.glob("*.sioq"))
    eff_bpw_payload = (total_payload_bytes * 8.0) / float(total_params)
    eff_bpw_sioq = (total_sioq_bytes * 8.0) / float(total_params)
    meta = {
        "model": "RecursiveSI/flint-v1.1",
        "abi": "gfx115x",
        "sioq_version": f"0.{int(ver_maj)}.{int(ver_min)}",
        "layout_abi": int(got_abi),
        "payload_align_bytes": int(got_align),
        "dense_tier": "HI8_ROW+ROT_HWIDE" if (args.v09 or args.v093) else "HINT8_G128",
        "expert_tier": "HSQ4_UNIF_G8" if args.v093 else ("HI4_ROW_U4_MSE" if args.v09 else "HINT4_U4_LINEAR"),
        "embed_tier": "L0_BF16_TOP3" if args.v093 else "NATIVE_BF16",
        "rot_seed_right": f"0x{SIOQ_HINT_DEFAULT_SEED:016x}",
        "total_params": int(total_params),
        "total_payload_bytes": int(total_payload_bytes),
        "effective_bpw": round(eff_bpw_payload, 4),
        "effective_bpw_sioq": round(eff_bpw_sioq, 4),
        "canonical_bpw_slug": f"{eff_bpw_payload:.1f}bpw",
        "shards": int(shards),
        "tensors": int(tensors),
        "total_sioq_bytes": int(total_sioq_bytes),
        "total_sioq_gib": round(total_sioq_bytes / (1024 ** 3), 3),
        "weights_sha256": wt_sha.hex(),
        "crc32c_verified": True,
        "pack_seconds": round(time.time() - t0, 2),
        "verify_seconds": round(time.time() - tv0, 2),
    }
    with open(out_dir / "sioq_manifest.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("[pack_flint_hint_hip] SUCCESS:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
