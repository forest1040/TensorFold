// The small device steps of Flash Next's batched prompt pass (cuda_batch.zig), built without FMA contraction.

#include <cuda_bf16.h>
#include "flashnext_pdl.cuh"
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/act.cuh"
#include "flashnext_shape.cuh"

// out[i] = the sum of the sk slices' part[s][i] in order, rounded once (qmm.cu's reduce_kernel): bf16 if out_bf16.
extern "C" __global__ void fn_sum_slices(const float* part, void* out, int out_bf16,
                                         long long n, int sk) { flashnext_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = part[i];
    if (sk == 0) acc = __fadd_rn(acc, 0.0f);  // one reduced slice: the old zero slice's add, in a register
    for (int s = 1; s < sk; ++s) acc = acc + part[static_cast<long long>(s) * n + i];
    if (out_bf16) reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(acc);
    else reinterpret_cast<float*>(out)[i] = acc;
}

// Shifts the last-`taps`-rows window [taps, c] in place past `rows`, n rows `stride` apart (conv history, n-gram tail).
static __device__ __forceinline__ void shift_window(__nv_bfloat16* win, const __nv_bfloat16* rows,
                                                   long long stride, int n, int taps, int c) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    __nv_bfloat16 next[16];
    for (int j = 0; j < taps; ++j) {
        const int src = j + n;                       // row src of [window (taps rows); new rows]
        next[j] = src < taps ? win[static_cast<long long>(src) * c + ch]
                             : rows[static_cast<long long>(src - taps) * stride + ch];
    }
    for (int j = 0; j < taps; ++j) win[static_cast<long long>(j) * c + ch] = next[j];
}

extern "C" __global__ void fn_shift_window(__nv_bfloat16* win, const __nv_bfloat16* rows,
                                           long long stride, int n, int taps, int c) { flashnext_pdl::enter();
    shift_window(win, rows, stride, n, taps, c);
}

// ---- the DeltaNet chain over a chunk: flashnext_gdn.cu's chain cut into front, rows and norm, with its bits ----

namespace fn_gdn {
constexpr int DK = FLASHNEXT_DK, DV = FLASHNEXT_DV, TAPS = FLASHNEXT_TAPS;
// A layer's key and value heads (all of them, or one rank's half): its conv channels and projection row width.
template <int NK, int NV> struct G {
    static constexpr int C = 2 * NK * DK + NV * DV;
    static constexpr int PW = C + NV * DV + 2 * NV;
};

// The whole layer's heads, for the pending-row kernels that have no _h8 twin (a template's own NK, NV hide these).
constexpr int NK = FLASHNEXT_NK, NV = FLASHNEXT_NV;

static __device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

using tf_common::warp_sum;

using tf_common::sigmoidf_;

using tf_common::softplusf_;

template <int NK, int NV>
static __device__ __forceinline__ float conv_act(const __nv_bfloat16* P, const __nv_bfloat16* cs,
                                                 const __nv_bfloat16* cw, int r, int c) {
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float x = at < TAPS - 1 ? __bfloat162float(cs[at * C + c])
                                      : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * PW + c]);
        acc = acc + __bfloat162float(cw[c * TAPS + tap]) * x;
    }
    return bf(acc / (1.0f + expf(-acc)));
}
}  // namespace fn_gdn

// A layer's pending-row log: log_rows rows of k [NK, DK], v [NV, DV], decay and beta [NV, 2], fp32; ctl first | n << 16
namespace fn_late {
using namespace fn_gdn;
static __device__ __forceinline__ const float* vs(const float* log, int log_rows) { return log + (size_t)log_rows * NK * DK; }
static __device__ __forceinline__ const float* gbs(const float* log, int log_rows) { return vs(log, log_rows) + (size_t)log_rows * NV * DV; }
}  // namespace fn_late

// Program (row, unit), 256 threads: key head u's normed q and k (u < NK), else a value head's v, decay g and beta.
template <int NK, int NV, bool LOG>  // LOG: k, v and the gates go into the log's row after the pending ones
static __device__ __forceinline__ void gdn_front(
        const __nv_bfloat16* P, const __nv_bfloat16* cs, const __nv_bfloat16* cw,
        const float* a_log, const float* dt_bias, float* qn,
        float* kn, float* v, float* gb, const unsigned* ctl, int log_rows) {
    using namespace fn_gdn;
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    const int r = blockIdx.x, u = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kr = LOG ? (int)(((*ctl & 0xffffu) + (*ctl >> 16) + (unsigned)r) % (unsigned)log_rows) : r;
    if (u < NK) {
        __shared__ float x[2][DK];
        const int hk = u;
        x[t / DK][t % DK] = conv_act<NK, NV>(P, cs, cw, r, t < DK ? hk * DK + t : NK * DK + hk * DK + (t - DK));
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[warp][lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            float* dst = warp == 0 ? qn + ((size_t)r * NK + hk) * DK : kn + ((size_t)kr * NK + hk) * DK;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = v4[i] * inv;
        }
    } else {
        const int hv = u - NK;
        if (t < DV) v[(size_t)kr * NV * DV + hv * DV + t] = conv_act<NK, NV>(P, cs, cw, r, 2 * NK * DK + hv * DV + t);
        else if (t == DV) {
            const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
            const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
            gb[((size_t)kr * NV + hv) * 2] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
            gb[((size_t)kr * NV + hv) * 2 + 1] = bf(sigmoidf_(b));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front(
        const __nv_bfloat16* P, const __nv_bfloat16* cs, const __nv_bfloat16* cw,
        const float* a_log, const float* dt_bias, float* qn,
        float* kn, float* v, float* gb) { flashnext_pdl::enter();
    gdn_front<FLASHNEXT_NK, FLASHNEXT_NV, false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, nullptr, 1);
}

// fn_gdn_front (whole heads) with the window's k, v and gates into the log after its pending rows (q as there).
extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log(
        const __nv_bfloat16* P, const __nv_bfloat16* cs, const __nv_bfloat16* cw,
        const float* a_log, const float* dt_bias, float* qn,
        float* log, const unsigned* ctl, int log_rows) { flashnext_pdl::enter();
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * NK * DK;
    gdn_front<NK, NV, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * NV * DV, ctl, log_rows);
}

// fn_gdn_front on one rank's half of the key and value heads.
extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_h8(
        const __nv_bfloat16* P, const __nv_bfloat16* cs, const __nv_bfloat16* cw,
        const float* a_log, const float* dt_bias, float* qn,
        float* kn, float* v, float* gb) { flashnext_pdl::enter();
    gdn_front<FLASHNEXT_NK / 2, FLASHNEXT_NV / 2, false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, nullptr, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log_h8(
        const __nv_bfloat16* P, const __nv_bfloat16* cs, const __nv_bfloat16* cw,
        const float* a_log, const float* dt_bias, float* qn,
        float* log, const unsigned* ctl, int log_rows) { flashnext_pdl::enter();
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * (NK / 2) * DK;
    gdn_front<NK / 2, NV / 2, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * (NV / 2) * DV, ctl, log_rows);
}

// The chain through the chunk from state_in to state_out (in place, or apart for a rollback): a warp 4 state rows.
template <int NK, int NV>
static __device__ __forceinline__ void gdn_rows(
        const float* qn, const float* kn, const float* v,
        const float* gb, const float* state_in, float* state_out, int rows, float* ys_out) {
    using namespace fn_gdn;
    const int hv = blockIdx.x, hk = hv / (NV / NK), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 16 + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;
    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + (size_t)(row0 + j) * DK + lane * 4 + i];
    float kk[4], qq[4], vv[4], g = 0.0f, beta = 0.0f;
    auto load = [&](int r, float (&k_)[4], float (&q_)[4], float (&v_)[4], float& g_, float& b_) {
        const float4 k4 = *reinterpret_cast<const float4*>(kn + ((size_t)r * NK + hk) * DK + lane * 4);
        const float4 q4 = *reinterpret_cast<const float4*>(qn + ((size_t)r * NK + hk) * DK + lane * 4);
        const float4 v4 = *reinterpret_cast<const float4*>(v + (size_t)r * NV * DV + hv * DV + row0);
        k_[0] = k4.x; k_[1] = k4.y; k_[2] = k4.z; k_[3] = k4.w;
        q_[0] = q4.x; q_[1] = q4.y; q_[2] = q4.z; q_[3] = q4.w;
        v_[0] = v4.x; v_[1] = v4.y; v_[2] = v4.z; v_[3] = v4.w;
        g_ = gb[((size_t)r * NV + hv) * 2];
        b_ = gb[((size_t)r * NV + hv) * 2 + 1];
    };
    if (rows > 0) load(0, kk, qq, vv, g, beta);
    for (int r = 0; r < rows; ++r) {
        float nk[4], nq[4], nv[4], ng = 0.0f, nb = 0.0f;
        if (r + 1 < rows) load(r + 1, nk, nq, nv, ng, nb);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] * g;
                kv = kv + s[j][i] * kk[i];
            }
            kv = warp_sum(kv);
            const float delta = (vv[j] - kv) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
        }
        float o4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o4[j] = bf(warp_sum(o));
        }
        if (lane == 0) *reinterpret_cast<float4*>(ys_out + ((size_t)r * NV + hv) * DV + row0) = make_float4(o4[0], o4[1], o4[2], o4[3]);
        if (r + 1 < rows) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kk[i] = nk[i];
                qq[i] = nq[i];
                vv[i] = nv[i];
            }
            g = ng;
            beta = nb;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) state_out[sbase + (size_t)(row0 + j) * DK + lane * 4 + i] = s[j][i];
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows(
        const float* qn, const float* kn, const float* v,
        const float* gb, float* state, int rows, float* ys_out) { flashnext_pdl::enter();
    gdn_rows<FLASHNEXT_NK, FLASHNEXT_NV>(qn, kn, v, gb, state, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_to(
        const float* qn, const float* kn, const float* v,
        const float* gb, const float* state_in, float* state_out, int rows, float* ys_out) { flashnext_pdl::enter();
    gdn_rows<FLASHNEXT_NK, FLASHNEXT_NV>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

// A window's chain after its stream's pending rows: those first (state only), then its rows read out; fn_gdn_rows' sums
template <int HNK = fn_gdn::NK, int HNV = fn_gdn::NV>
static __device__ __forceinline__ void gdn_rows_late(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* ys_out) {
    using namespace fn_gdn;
    const int hv = blockIdx.x, hk = hv / (HNV / HNK), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 16 + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;
    const float* vl = log + (size_t)log_rows * HNK * DK;
    const float* gl = vl + (size_t)log_rows * HNV * DV;
    const unsigned first = *ctl & 0xffffu, np = *ctl >> 16;
    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + (size_t)(row0 + j) * DK + lane * 4 + i];
    const unsigned total = np + (unsigned)rows;
    for (unsigned p = 0; p < total; ++p) {
        if (p == np && (int)np > store_above) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) state_in[sbase + (size_t)(row0 + j) * DK + lane * 4 + i] = s[j][i];
        }
        const size_t lr = (first + p) % (unsigned)log_rows;
        const float4 k4 = *reinterpret_cast<const float4*>(log + (lr * HNK + hk) * DK + lane * 4);
        const float4 v4 = *reinterpret_cast<const float4*>(vl + lr * HNV * DV + hv * DV + row0);
        const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, vv[4] = {v4.x, v4.y, v4.z, v4.w};
        const float g = gl[(lr * HNV + hv) * 2], beta = gl[(lr * HNV + hv) * 2 + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] * g;
                kv = kv + s[j][i] * kk[i];
            }
            kv = warp_sum(kv);
            const float delta = (vv[j] - kv) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
        }
        if (p < np) continue;
        const int r = (int)(p - np);
        const float4 q4 = *reinterpret_cast<const float4*>(qn + ((size_t)r * HNK + hk) * DK + lane * 4);
        const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
        float o4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o4[j] = bf(warp_sum(o));
        }
        if (lane == 0) *reinterpret_cast<float4*>(ys_out + ((size_t)r * HNV + hv) * DV + row0) = make_float4(o4[0], o4[1], o4[2], o4[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) state_out[sbase + (size_t)(row0 + j) * DK + lane * 4 + i] = s[j][i];
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_late(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* ys_out) { flashnext_pdl::enter();
    gdn_rows_late<fn_gdn::NK, fn_gdn::NV>(qn, log, ctl, log_rows, store_above, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_late_h8(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* ys_out) { flashnext_pdl::enter();
    gdn_rows_late<fn_gdn::NK / 2, fn_gdn::NV / 2>(qn, log, ctl, log_rows, store_above, state_in, state_out, rows, ys_out);
}

// A rolled-back lane's conv windows and n-gram tail in one launch: each window is its copy moved on by `keep` rows.
namespace fn_roll {
constexpr int MAXJ = 40;
struct Job {
    __nv_bfloat16* win;
    const __nv_bfloat16* hist;
    const __nv_bfloat16* rows;
    long long stride;
    int taps, c;
};
struct Jobs {
    Job j[MAXJ];
    int n;
};
}  // namespace fn_roll

extern "C" __global__ void fn_late_roll(const fn_roll::Jobs t, int keep) { flashnext_pdl::enter();
    const fn_roll::Job& j = t.j[blockIdx.y];
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= j.c) return;
    for (int r = 0; r < j.taps; ++r) {
        const int src = r + keep;  // row src of [window (taps rows); the pass's rows]
        j.win[(long long)r * j.c + ch] = src < j.taps ? j.hist[(long long)src * j.c + ch] : j.rows[(long long)(src - j.taps) * j.stride + ch];
    }
}

// A shared pass's lanes, one launch a DeltaNet step: fn_gdn_lanes_keep / front / chain / shift.
#include "flashnext_gdn_lanes.cuh"

// fn_gdn_rows and fn_gdn_rows_to on one rank's half of the key and value heads.
extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_h8(
        const float* qn, const float* kn, const float* v,
        const float* gb, float* state, int rows, float* ys_out) { flashnext_pdl::enter();
    gdn_rows<FLASHNEXT_NK / 2, FLASHNEXT_NV / 2>(qn, kn, v, gb, state, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_to_h8(
        const float* qn, const float* kn, const float* v,
        const float* gb, const float* state_in, float* state_out, int rows, float* ys_out) { flashnext_pdl::enter();
    gdn_rows<FLASHNEXT_NK / 2, FLASHNEXT_NV / 2>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

template <int NK, int NV>
static __device__ __forceinline__ void gdn_norm(
        const float* ys_in, const __nv_bfloat16* P, const __nv_bfloat16* norm_w,
        float eps, __nv_bfloat16* out, float* xs) {
    using namespace fn_gdn;
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    const int r = blockIdx.x, hv = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float ys[DV];
    __shared__ float rinv;
    ys[t] = ys_in[((size_t)r * NV + hv) * DV + t];
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();
    const float yn = bf(bf(ys[t] * rinv) * __bfloat162float(norm_w[t]));
    const float z = __bfloat162float(P[(size_t)r * PW + C + hv * DV + t]);
    const float o = bf(yn * sigmoidf_(z));
    out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);
    const float gs = warp_sum(o);
    if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm(
        const float* ys_in, const __nv_bfloat16* P, const __nv_bfloat16* norm_w,
        float eps, __nv_bfloat16* out, float* xs) { flashnext_pdl::enter();
    gdn_norm<FLASHNEXT_NK, FLASHNEXT_NV>(ys_in, P, norm_w, eps, out, xs);
}

// fn_gdn_norm on one rank's half of the value heads (z read from its half-width projection rows).
extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_h8(
        const float* ys_in, const __nv_bfloat16* P, const __nv_bfloat16* norm_w,
        float eps, __nv_bfloat16* out, float* xs) { flashnext_pdl::enter();
    gdn_norm<FLASHNEXT_NK / 2, FLASHNEXT_NV / 2>(ys_in, P, norm_w, eps, out, xs);
}

// ---- sparse attention (QSA): each row's blocks ----------------------------------------------------------------------

// attention._select's order-preserving key of a block score: negative floats flipped, positive ones topped.
__device__ __forceinline__ uint32_t fn_qsa_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// An inclusive block-wide sum of one int a thread (blockDim.x a multiple of 32, at most 1024); *total gets the sum.
__device__ __forceinline__ int fn_block_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = lane < warps ? warp_sums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += n;
        }
        if (lane < warps) warp_sums[lane] = w;
    }
    __syncthreads();
    if (warp > 0) v += warp_sums[warp - 1];
    *total = warp_sums[warps - 1];
    __syncthreads();
    return v;
}

// A radix pass's cut by one warp (8 bins a lane): the highest bin whose suffix sum reaches need, and how many it gives.
__device__ __forceinline__ void fn_qsa_bin_cut(const int* hist, int need, uint32_t cut, int shift, uint32_t* cut_s, int* need_s) {
    const int lane = threadIdx.x & 31;
    int c[8], local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = hist[lane * 8 + j];
        local += c[j];
    }
    int above = local;  // the bins of this lane and every lane above it
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += v;
    }
    above -= local;
    int best = -1, rest = 0, s = above;  // s = S[d + 1] as d walks down the lane's bins
#pragma unroll
    for (int j = 7; j >= 0; --j) {
        const int d = lane * 8 + j;
        if (best < 0 && d >= 1 && s + c[j] >= need) {
            best = d;
            rest = need - s;
        }
        s += c[j];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    int top_d = best;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int u = __shfl_xor_sync(0xffffffffu, top_d, o);
        if (u > top_d) top_d = u;
    }
#else
    const int top_d = __reduce_max_sync(0xffffffffu, best);
#endif
    if (top_d < 0) {  // no bin from 1 up reaches it: bin 0, need - S[1]
        const int s1 = __shfl_sync(0xffffffffu, s - c[0], 0);
        if (lane == 0) {
            *need_s = need - s1;
            *cut_s = cut;
        }
    } else if (best == top_d) {
        *need_s = rest;
        *cut_s = cut | (static_cast<uint32_t>(top_d) << shift);
    }
}

// attention._select and _select_tiles, a row a block: a row past `top` complete blocks lists the best, then its tail.
__device__ __forceinline__ void fn_qsa_select_body(const float* sc, const int* pos0,
                                                   int* ids, int* nkr, int* spr,
                                                   int nb, int idw, int top, int ratio) {
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ uint32_t cut_s;
    __shared__ int need_s;
    const int r = blockIdx.x;
    const int end = *pos0 + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {
        if (threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }
    const float* row = sc + static_cast<long long>(r) * nb;
    int* out = ids + static_cast<long long>(r) * idw;
    uint32_t cut = 0;
    int need = top;
    const int lane = threadIdx.x & 31;
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - 8 * p;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        constexpr int U = 8;  // a thread's keys in flight before their adds (one L2 wait a key was the pass's time)
        for (int b0 = 0; b0 < complete; b0 += U * blockDim.x) {
            float v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int b = b0 + u * blockDim.x + threadIdx.x;
                v[u] = b < complete ? row[b] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int b = b0 + u * blockDim.x + threadIdx.x;
                const uint32_t k = fn_qsa_key(v[u]);
                if (b < complete && (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8)))) atomicAdd(&hist[(k >> shift) & 0xFF], 1);
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) fn_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s;
        need = need_s;
        __syncthreads();
    }
    // keys above the cut, then the first `need` equal ones in block order: a warp a run, ballots and two block scans
    const int warps = static_cast<int>(blockDim.x) >> 5, warp = threadIdx.x >> 5;
    const int steps = (complete + 32 * warps - 1) / (32 * warps);
    const int w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;
    int na = 0, ne = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? fn_qsa_key(row[b]) : 0u;
        na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
        ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
    }
    int total = 0;
    const int eq_before = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? ne : 0, warp_sums, &total), 0) - ne;
    const int take = max(0, min(ne, need - eq_before));
    const int mine = na + take;
    int place = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? fn_qsa_key(row[b]) : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
        const bool chosen = b < complete && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
        const unsigned ch = __ballot_sync(0xffffffffu, chosen);
        if (chosen) {
            const int at = place + __popc(ch & below);
            for (int j = 0; j < ratio; ++j) out[at * ratio + j] = b * ratio + j;
        }
        place += __popc(ch);
        eq_seen += __popc(eq);
    }
    if (threadIdx.x < ratio) {
        const int tail = ratio * complete + threadIdx.x;
        if (tail < end) out[top * ratio + threadIdx.x] = tail;
    }
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + end - ratio * complete;
        spr[r] = 1;
    }
}

extern "C" __global__ void __launch_bounds__(1024) fn_qsa_select(const float* sc,
                                                                 const int* pos0, int* ids,
                                                                 int* nkr, int* spr, int nb,
                                                                 int idw, int top, int ratio) { flashnext_pdl::enter();
    fn_qsa_select_body(sc, pos0, ids, nkr, spr, nb, idw, top, ratio);
}

// fn_qsa_select over a shared round's rows in one launch: each row reads its lane's position from LI.
extern "C" __global__ void __launch_bounds__(1024) fn_qsa_select_lanes(const float* sc,
                                                                       const int* LI, int* ids,
                                                                       int* nkr, int* spr, int nb,
                                                                       int idw, int top, int ratio) { flashnext_pdl::enter();
    constexpr int MAX = 32;
    fn_qsa_select_body(sc, LI + LI[4 * MAX + blockIdx.x], ids, nkr, spr, nb, idw, top, ratio);
}

// Training or a live pocket requests the ordered FP32 expert sum.
extern "C" __global__ void fn_moe_sum(const float* y, const float* wts, float* out,
                                      int d, int slots) { flashnext_pdl::enter();
    const int r = blockIdx.x, col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= d) return;
    float acc = 0.0f;
    for (int k = 0; k < slots; ++k)
        acc = __fmaf_rn(y[(static_cast<long long>(r) * slots + k) * d + col], wts[r * slots + k], acc);
    out[static_cast<long long>(r) * d + col] = acc;
}

// dst [rows, width] (rows dst_pitch apart) = the columns src [rows, width] (src_pitch apart), 16-bit values.
extern "C" __global__ void fn_copy_cols(const uint16_t* src, long long src_pitch, uint16_t* dst,
                                        long long dst_pitch, int width) { flashnext_pdl::enter();
    const int col = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (col < width) dst[r * dst_pitch + col] = src[r * src_pitch + col];
}

// A rank's picks as its experts' ids: first..first+local-1 become 0..local-1, any other id (the shared slot too) local.
extern "C" __global__ void fn_ep_picks(const int* picks, int* out, int n, int first, int local) { flashnext_pdl::enter();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int p = picks[i];
    out[i] = p >= first && p < first + local ? p - first : local;
}

#include "flashnext_qsa_select_cl.cuh"

#include "flashnext_gdn_tpr.cuh"

// Two-rank mapped-host zero-copy deterministic FP32 all-reduce over /dev/shm (Volta non-P2P PCIe).
// Header (first 4096 bytes of shm_base):
//   uint64_t flag[4][32][2] (indices 0..255: 4 ping-pong slots x up to 32 blocks x 2 ranks)
//   uint64_t abort_flag (index 256)
extern "C" __global__ void __launch_bounds__(512) fn_shm_sum_f32(
        float* vals, unsigned char* shm_base,
        int count, int rank, unsigned long long epoch, int slot_bytes) { flashnext_pdl::enter();
    const int slot = (int)(epoch & 3ull);
    const int peer = 1 - rank;
    const int bid = blockIdx.x;
    const int nblk = gridDim.x;
    const int tid = threadIdx.x;
    const int n4 = count >> 2;
    const int per4 = (n4 + nblk - 1) / nblk;
    const int lo4 = bid * per4;
    const int hi4 = (lo4 + per4 < n4) ? (lo4 + per4) : n4;
    const size_t base_off = 4096ull + (size_t)slot * 2ull * (size_t)slot_bytes;
    float* my_buf   = reinterpret_cast<float*>(shm_base + base_off + (size_t)rank * (size_t)slot_bytes);
    float* peer_buf = reinterpret_cast<float*>(shm_base + base_off + (size_t)peer * (size_t)slot_bytes);
    const float4* src4 = reinterpret_cast<const float4*>(vals);
    float4* dst4 = reinterpret_cast<float4*>(my_buf);
    for (int i = lo4 + tid; i < hi4; i += blockDim.x) dst4[i] = src4[i];
    if (bid == 0) {
        for (int i = (n4 << 2) + tid; i < count; i += blockDim.x) my_buf[i] = vals[i];
    }
    // Every thread fences its own PCIe writes to system memory BEFORE the CTA barrier.
    __threadfence_system();
    __syncthreads();
    volatile unsigned long long* hdr = reinterpret_cast<volatile unsigned long long*>(shm_base);
    const int fidx = (slot * 32 + bid) * 2;
    if (tid == 0) {
        hdr[fidx + rank] = epoch;
        while (hdr[fidx + peer] < epoch) {
            if (hdr[256] != 0ull) break;
        }
    }
    __syncthreads();
    __threadfence_system();
    const float4* p4 = reinterpret_cast<const float4*>(peer_buf);
    float4* out4 = reinterpret_cast<float4*>(vals);
    if (rank == 0) {
        for (int i = lo4 + tid; i < hi4; i += blockDim.x) {
            float4 a = out4[i], b = p4[i];
            out4[i] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
        if (bid == 0) {
            for (int i = (n4 << 2) + tid; i < count; i += blockDim.x) vals[i] = __fadd_rn(vals[i], peer_buf[i]);
        }
    } else {
        for (int i = lo4 + tid; i < hi4; i += blockDim.x) {
            float4 b = out4[i], a = p4[i];
            out4[i] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
        if (bid == 0) {
            for (int i = (n4 << 2) + tid; i < count; i += blockDim.x) vals[i] = __fadd_rn(peer_buf[i], vals[i]);
        }
    }
}

// The prompt GDN block in one kernel a value head (front, chain, gated norm; their bits), no fp32 rows through memory.
#include "flashnext_gdn_fused.cuh"

// SiOQ v0.9 online orthonormal 1D FWHT-128 with deterministic SplitMix64 +-1 signs (matches sioq_math.c:sioq_gen_signs).
// Grid: (rows, cols / 128, 1), Block: (32, 1, 1) — 1 warp per 128-element block; safe for in-place (x_out == x_in).
extern "C" __global__ void tf_sioq_fwht128_bf16(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ x_out,
    int rows,
    int cols,
    int stride_in,
    int stride_out,
    unsigned long long seed) {
  const int row = blockIdx.x;
  const int blk = blockIdx.y;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const int k0 = blk * 128 + lane * 4;
  // O(1) SplitMix64 sign lookup matching sioq_gen_signs(seed, cols): chunk = k0 >> 6 = blk*2 + (lane >> 4)
  const unsigned long long chunk = static_cast<unsigned long long>(k0 >> 6);
  unsigned long long z = seed + (chunk + 1ull) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  const unsigned long long bits = z ^ (z >> 31);
  const int sh = k0 & 63;

  const __nv_bfloat16* src = x_in + static_cast<size_t>(row) * stride_in + k0;
  const uint2 raw = *reinterpret_cast<const uint2*>(src);
  const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  float v0 = __bfloat162float(h0.x) * (((bits >> (sh + 0)) & 1ull) ? 1.0f : -1.0f);
  float v1 = __bfloat162float(h0.y) * (((bits >> (sh + 1)) & 1ull) ? 1.0f : -1.0f);
  float v2 = __bfloat162float(h1.x) * (((bits >> (sh + 2)) & 1ull) ? 1.0f : -1.0f);
  float v3 = __bfloat162float(h1.y) * (((bits >> (sh + 3)) & 1ull) ? 1.0f : -1.0f);

  // Stage 1 (stride 1) & Stage 2 (stride 2) in registers
  {
    const float a0 = v0 + v1, b0 = v0 - v1;
    const float a1 = v2 + v3, b1 = v2 - v3;
    v0 = a0 + a1; v1 = b0 + b1; v2 = a0 - a1; v3 = b0 - b1;
  }
  // Stages 3..7 (strides 4, 8, 16, 32, 64 across 32 warp lanes)
#pragma unroll
  for (int d = 1; d <= 16; d <<= 1) {
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, d);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, d);
    const float o2 = __shfl_xor_sync(0xffffffffu, v2, d);
    const float o3 = __shfl_xor_sync(0xffffffffu, v3, d);
    if ((lane & d) == 0) {
      v0 += o0; v1 += o1; v2 += o2; v3 += o3;
    } else {
      v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
    }
  }
  constexpr float inv_sqrt128 = 0.08838834764831845f;
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0 * inv_sqrt128, v1 * inv_sqrt128);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2 * inv_sqrt128, v3 * inv_sqrt128);
  uint2 out_raw;
  out_raw.x = *reinterpret_cast<const uint32_t*>(&o0);
  out_raw.y = *reinterpret_cast<const uint32_t*>(&o1);
  *reinterpret_cast<uint2*>(x_out + static_cast<size_t>(row) * stride_out + k0) = out_raw;
}

// Exact rank-2 post-branch orthogonal projection: y[r, j] -= scale * (d0 * b0[j] + d1 * b1[j])
// Active iff row_active[(r / row_div) % row_mod] != 0; inactive rows exit immediately (0-byte base parity, CUDA-Graph safe).
extern "C" __global__ void fn_rank2_project_f32(
    float* __restrict__ y,
    const float* __restrict__ b0,
    const float* __restrict__ b1,
    const unsigned char* __restrict__ row_active,
    float scale,
    int total_rows,
    int dims,
    int row_div,
    int row_mod) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= total_rows) return;
  const int seq_row = (r / row_div) % row_mod;
  if (row_active[seq_row] == 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float* row = y + static_cast<size_t>(r) * dims;

  float s0 = 0.0f;
  float s1 = 0.0f;
  for (int j = tid; j < dims; j += 256) {
    const float v = row[j];
    s0 += v * b0[j];
    s1 += v * b1[j];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s0 += __shfl_down_sync(0xffffffffu, s0, off);
    s1 += __shfl_down_sync(0xffffffffu, s1, off);
  }
  __shared__ float sm0[8];
  __shared__ float sm1[8];
  if (lane == 0) {
    sm0[warp] = s0;
    sm1[warp] = s1;
  }
  __syncthreads();
  if (warp == 0) {
    float v0 = (lane < 8) ? sm0[lane] : 0.0f;
    float v1 = (lane < 8) ? sm1[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v0 += __shfl_down_sync(0xffffffffu, v0, off);
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
    }
    if (lane == 0) {
      sm0[0] = v0 * scale;
      sm1[0] = v1 * scale;
    }
  }
  __syncthreads();
  const float c0 = sm0[0];
  const float c1 = sm1[0];
  for (int j = tid; j < dims; j += 256) {
    row[j] -= c0 * b0[j] + c1 * b1[j];
  }
}

struct Rank2BankSlot {
  const float* b0;
  const float* b1;
  float scale;
  unsigned int _pad;
};

// R3 W1: Static-graph K<=16 indirect rank-2 post-branch orthogonal projection.
// `slots` is a fixed-address device array of 17 Rank2BankSlot entries for this (layer, site).
// `row_adapter_id[seq_row]` in 0..16 selects the slot; 0 exits immediately (0-byte base parity, 0 graph recaptures).
extern "C" __global__ void fn_rank2_bank_project_f32(
    float* __restrict__ y,
    const Rank2BankSlot* __restrict__ slots,
    const unsigned char* __restrict__ row_adapter_id,
    int total_rows,
    int dims,
    int row_div,
    int row_mod) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= total_rows) return;
  const int seq_row = (r / row_div) % row_mod;
  const unsigned char aid = row_adapter_id[seq_row];
  if (aid == 0 || aid > 16) return;
  const Rank2BankSlot slot = slots[aid];
  if (slot.b0 == nullptr || slot.b1 == nullptr || slot.scale == 0.0f) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float* row = y + static_cast<size_t>(r) * dims;
  const float* b0 = slot.b0;
  const float* b1 = slot.b1;

  float s0 = 0.0f;
  float s1 = 0.0f;
  for (int j = tid; j < dims; j += 256) {
    const float v = row[j];
    s0 += v * b0[j];
    s1 += v * b1[j];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s0 += __shfl_down_sync(0xffffffffu, s0, off);
    s1 += __shfl_down_sync(0xffffffffu, s1, off);
  }
  __shared__ float sm0[8];
  __shared__ float sm1[8];
  if (lane == 0) {
    sm0[warp] = s0;
    sm1[warp] = s1;
  }
  __syncthreads();
  if (warp == 0) {
    float v0 = (lane < 8) ? sm0[lane] : 0.0f;
    float v1 = (lane < 8) ? sm1[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v0 += __shfl_down_sync(0xffffffffu, v0, off);
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
    }
    if (lane == 0) {
      sm0[0] = v0 * slot.scale;
      sm1[0] = v1 * slot.scale;
    }
  }
  __syncthreads();
  const float c0 = sm0[0];
  const float c1 = sm1[0];
  for (int j = tid; j < dims; j += 256) {
    row[j] -= c0 * b0[j] + c1 * b1[j];
  }
}

struct PeftBankSlot {
  const float* a; // [rank, in_dims]
  const float* b; // [rank, out_dims]
  float scale;
  int rank; // <= 32
};

// R3 W1: Static-graph K<=16 1-block-per-row fused indexed PEFT LoRA: y[r] += scale * B^T (A x[r]) for rank <= 32.
// Fixed reduction order per row guarantees 100% row-independence parity across batch compositions!
extern "C" __global__ void fn_peft_bank_project_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const PeftBankSlot* __restrict__ slots,
    const unsigned char* __restrict__ row_adapter_id,
    int total_rows,
    int in_dims,
    int out_dims,
    int row_div,
    int row_mod) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= total_rows) return;
  const int seq_row = (r / row_div) % row_mod;
  const unsigned char aid = row_adapter_id[seq_row];
  if (aid == 0 || aid > 16) return;
  const PeftBankSlot slot = slots[aid];
  if (slot.a == nullptr || slot.b == nullptr || slot.rank <= 0 || slot.rank > 32 || slot.scale == 0.0f) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* xrow = x + static_cast<size_t>(r) * in_dims;
  float* yrow = y + static_cast<size_t>(r) * out_dims;
  __shared__ float sm_h[32];
  __shared__ float sm_part[8];

  for (int k = 0; k < slot.rank; k++) {
    const float* ak = slot.a + static_cast<size_t>(k) * in_dims;
    float acc = 0.0f;
    for (int j = tid; j < in_dims; j += 256) acc += xrow[j] * ak[j];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) sm_part[warp] = acc;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? sm_part[lane] : 0.0f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sm_h[k] = v * slot.scale;
    }
    __syncthreads();
  }
  for (int j = tid; j < out_dims; j += 256) {
    float add = 0.0f;
    for (int k = 0; k < slot.rank; k++) {
      add += sm_h[k] * slot.b[static_cast<size_t>(k) * out_dims + j];
    }
    yrow[j] += add;
  }
}
