// Full GLM-5.3's sparse MLA for prompt chunks on the tensor units: glm_sparse_nax.metal (GLM-5.3-Flash's, 512-wide
// keys) with the 64-wide rope part added. Keys are the cache's 576-wide rows (512 latent, then 64 roped dims) and the
// queries [rows, 64 heads, 576] the same; a simdgroup takes 128 latent dims and 16 of the rope's, values the latent.
// Exact bf16 products, fp32 sums, probabilities as 3 bf16 parts (exact).
#include <metal_stdlib>
using namespace metal;
#include "../nax.h"
using namespace tfp;

#ifndef GLM_HEADS // TP2 builds one Mac's 32 heads
#define GLM_HEADS 64
#endif
constant constexpr int HEADS = GLM_HEADS, RANK = 512, KS = 576, GROUP = 16, BLOCK = 32, SLICE = RANK / 4;
constant constexpr float NO_SCORE = -3.4028234663852886e38f;
#ifdef GX_K8I
typedef uchar gx_it;
constant constexpr size_t GX_IROW = 136;
#else
typedef bfloat gx_it;
constant constexpr size_t GX_IROW = 128;
#endif

// A transposed right operand's element e: the row it comes from (here a key) and its column (a latent dim).
#ifndef TF_SIMD_FRAGS
inline short t_key(short e, short2 home) { return home.y + (e >> 2) * 8; }
inline short t_dim(short e, short2 home) { return home.x + (e & 3); }
#else
inline short t_key(short e, short2 home) { return home.x + TF_COL(e); }
inline short t_dim(short e, short2 home) { return home.y + (e >> 2) * 8; }
#endif
// A plain operand's or an accumulator's element e: its row (a head, or a key for the values) and column.
inline short p_row(short e, short2 home) { return home.y + (e >> 2) * 8; }
inline short p_col(short e, short2 home) { return home.x + TF_COL(e); }

// The max (or sum) of a head's values across the four lanes that hold its other keys.
inline float row_max(float v) {
  v = max(v, simd_shuffle_xor(v, ushort(1)));
  return max(v, simd_shuffle_xor(v, ushort(8)));
}
inline float row_sum(float v) {
  v += simd_shuffle_xor(v, ushort(1));
  return v + simd_shuffle_xor(v, ushort(8));
}

// This simdgroup's 128 latent dims of 16 heads' queries as eight 16-dim fragments, and its 16 rope dims as a ninth.
inline void sparse_queries(thread frag<bfloat> (&q)[9], const device bfloat* qrow, int d0, uint s, short2 home) {
  TF_UNROLL
  for (short t = 0; t < 8; t++) frag_get(q[t], qrow + d0, KS, 0, 16 * t, home);
  frag_get(q[8], qrow + RANK + 16 * int(s), KS, 0, 0, home);
}

// One row's entries [lo, hi) (an entry outside [0, key_length) is no key): scores, online softmax, values into `acc`.
#ifndef GLM_SPLIT_PROB_PARTS
#define GLM_SPLIT_PROB_PARTS 3
#endif
template<int LOCAL>
inline int gx_sparse_key(threadgroup const int* shared, int own, int first, ushort which) {
    if (LOCAL & 4) return first + which;
    return (LOCAL & 1) ? simd_shuffle(own, which) : shared[which];
}

// One quarter of the latent dot product including its 16 rotary dimensions.
template<int LOCAL>
inline void gx_qk_slice(thread frag<float>& lo_s, thread frag<float>& hi_s,
        thread const frag<bfloat> (&q)[9], const device bfloat* keys,
        threadgroup int (&keyrow)[BLOCK], int own_key, int j0, uint s, short2 home,
        int d0, thread frag<bfloat> (&saved)[2][8]) {
#ifndef TF_SIMD_FRAGS
    // a lane's four dims of each of its four keys, 8 bytes a load
    const device bfloat* kr[4];
    TF_UNROLL
    for (short i = 0; i < 4; i++) kr[i] = keys + long((LOCAL & 128) ? gx_sparse_key<LOCAL>(keyrow,own_key,j0,8 * i + home.y) : max(gx_sparse_key<LOCAL>(keyrow,own_key,j0,8 * i + home.y),0)) * KS + d0 + home.x;
    TF_UNROLL
    for (short t = 0; t < 8; t++) {
      const frag<bfloat> b0 = frag<bfloat>(*(const device bfloat4*)(kr[0] + 16 * t), *(const device bfloat4*)(kr[1] + 16 * t));
      const frag<bfloat> b1 = frag<bfloat>(*(const device bfloat4*)(kr[2] + 16 * t), *(const device bfloat4*)(kr[3] + 16 * t));
      if (LOCAL & 2) { saved[0][t] = b0; saved[1][t] = b1; }
      mma_16x32<false, true>(lo_s, hi_s, q[t], b0, b1);
    }
    {
      // the rope part: this simdgroup's 16 of the 64 roped dims
      const int r = RANK + 16 * int(s) - d0;
      const frag<bfloat> b0 = frag<bfloat>(*(const device bfloat4*)(kr[0] + r), *(const device bfloat4*)(kr[1] + r));
      const frag<bfloat> b1 = frag<bfloat>(*(const device bfloat4*)(kr[2] + r), *(const device bfloat4*)(kr[3] + r));
      mma_16x32<false, true>(lo_s, hi_s, q[8], b0, b1);
    }
#else
    TF_UNROLL
    for (short t = 0; t < 8; t++) {
      frag<bfloat> b0, b1;
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        const int k0 = gx_sparse_key<LOCAL>(keyrow,own_key,j0,t_key(e, home)), k1 = gx_sparse_key<LOCAL>(keyrow,own_key,j0,16 + t_key(e, home));
        const int d = d0 + 16 * t + t_dim(e, home);
        b0[e] = keys[long(max(k0, 0)) * KS + d];
        b1[e] = keys[long(max(k1, 0)) * KS + d];
      }
      mma_16x32<false, true>(lo_s, hi_s, q[t], b0, b1);
    }
    {
      frag<bfloat> b0, b1;
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        const int k0 = gx_sparse_key<LOCAL>(keyrow,own_key,j0,t_key(e, home)), k1 = gx_sparse_key<LOCAL>(keyrow,own_key,j0,16 + t_key(e, home));
        const int d = RANK + 16 * int(s) + t_dim(e, home);
        b0[e] = keys[long(max(k0, 0)) * KS + d];
        b1[e] = keys[long(max(k1, 0)) * KS + d];
      }
      mma_16x32<false, true>(lo_s, hi_s, q[8], b0, b1);
    }
#endif
}

#ifndef TF_SIMD_FRAGS
// Compare cooperative MPP layouts while retaining the order of all three
// probability terms. The isolated fixture checks every final bfloat16 element.
template<int PANELS,int DEPTH>
inline void gx_mpp_value(thread frag<float> (&acc)[2][2], short first,
    thread const frag<bfloat> (&p)[3], thread const frag<bfloat> (&v)[2][2]) {
    using namespace mpp::tensor_ops;
    constexpr auto shape=matmul2d_descriptor(16,PANELS*32,16*DEPTH,false,false,true,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape,execution_simdgroup> op;
    auto lhs=op.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto rhs=op.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto dst=op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lhs)>,metal::remove_addrspace_t<decltype(rhs)>,float>();
    TF_UNROLL
    for(short i=0;i<16*PANELS*DEPTH;++i) {
        const auto coord=rhs.get_multidimensional_index(i);
        const short c=coord[0], r=coord[1];
        rhs[i]=v[first+c/32][(c/16)%2][((r%16)/8)*4+c%4];
    }
    TF_UNROLL
    for(short i=0;i<16*PANELS;++i) {
        const auto coord=dst.get_multidimensional_index(i);
        const short c=coord[0], r=coord[1];
        dst[i]=acc[first+c/32][(c/16)%2][(r/8)*4+c%4];
    }
    TF_UNROLL
    for(short it=0;it<(DEPTH==1 ? 3:1);++it) {
        TF_UNROLL
        for(short i=0;i<8*DEPTH;++i) {
            const auto coord=lhs.get_multidimensional_index(i);
            const short c=coord[0], r=coord[1], part=it+c/16;
            lhs[i]=part<3 ? p[part][(r/8)*4+c%4] : bfloat(0);
        }
        op.run(lhs,rhs,dst);
    }
    TF_UNROLL
    for(short i=0;i<16*PANELS;++i) {
        const auto coord=dst.get_multidimensional_index(i);
        const short c=coord[0], r=coord[1];
        acc[first+c/32][(c/16)%2][(r/8)*4+c%4]=dst[i];
    }
    if (DEPTH==2) {
        TF_UNROLL
        for (short c=0;c<PANELS;++c) {
            mma_16x32<false,false>(acc[first+c][0],acc[first+c][1],p[2],v[first+c][0],v[first+c][1]);
        }
    }
}

#endif
template<int PARTS = 3, int LOCAL = 0, int C = 4, bool MPP = false>
inline void sparse_pass(thread frag<float> (&acc)[C][2], thread float (&m)[2], thread float (&l)[2], thread const frag<bfloat> (&q)[9],
                        const device bfloat* keys, const device int32_t* list, int lo, int hi, int key_length, float scale,
                        threadgroup float (*partial)[32][16], threadgroup int (&keyrow)[BLOCK], uint s, uint lane, short2 home, int d0, const device float* scores = nullptr) {
  for (int j0 = lo; j0 < hi; j0 += BLOCK) {
    int own_key = -1;
    if (!(LOCAL & 4) && ((LOCAL & 1) || s == 0)) {
      const int j = j0 + int(lane);
      const int k = j < hi ? list[j] : -1;
      own_key = (LOCAL & 128) ? k : (k >= 0 && k < key_length ? k : -1);
      if (!(LOCAL & 1)) keyrow[lane] = own_key;
    }
    if (!(LOCAL & 5)) threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc[16];
    frag<bfloat> saved[2][8];
    if constexpr ((LOCAL & 8) && !(LOCAL & 16)) {
      const device float* src = scores + (j0 / BLOCK * 32 + lane) * 16;
      TF_UNROLL
      for (short i = 0; i < 16; ++i)
        sc[i] = (LOCAL & 64) ? scores[(j0 / BLOCK * 16 + i)*32 + lane] : src[i];
    } else if constexpr (!(LOCAL & 16)) {
    frag<float> lo_s = frag<float>(0), hi_s = frag<float>(0);
    gx_qk_slice<LOCAL>(lo_s, hi_s, q, keys, keyrow, own_key, j0, s, home, d0, saved);
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
      partial[s][lane][e] = lo_s[e];
      partial[s][lane][8 + e] = hi_s[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (short i = 0; i < 16; i++) {
      const float v = ((partial[0][lane][i] + partial[1][lane][i]) + partial[2][lane][i]) + partial[3][lane][i];
      const short e = i & 7;
      const int key = (i < 8 ? 0 : 16) + p_col(e, home);
      sc[i] = gx_sparse_key<LOCAL>(keyrow,own_key,j0,key) >= 0 ? v * scale : NO_SCORE;
    }
    }
    float factor[2];
#ifdef GLM_FP16_PV
    frag<half> p1[2], p2[2];
#else
    frag<bfloat> p1[2], p2[2], p3[2];
#endif
    if (LOCAL & 16) {
      const device float* record = scores + (j0 / BLOCK * 32 + lane) * 22;
      TF_UNROLL
      for (short i = 0; i < 16; ++i) {
        const bfloat2 pair = as_type<bfloat2>(((const device uint*)record)[i]);
#ifdef GLM_FP16_PV
        p1[i >> 3][i & 7] = half(pair[0]);
        p2[i >> 3][i & 7] = half(pair[1]);
#else
        p1[i >> 3][i & 7] = pair[0];
        p2[i >> 3][i & 7] = pair[1];
#endif
      }
      TF_UNROLL
      for (short h = 0; h < 2; ++h) {
        factor[h] = record[16 + h];
        l[h] = l[h] * factor[h] + record[18 + h];
        m[h] = record[20 + h];
      }
    } else {
    // the online softmax, a head at a time (elements 0-3 and 8-11 are this lane's first head, 4-7 and 12-15 its second)
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      float bmax = NO_SCORE;
      TF_UNROLL
      for (short i = 0; i < 4; i++) bmax = max(bmax, max(sc[4 * h + i], sc[8 + 4 * h + i]));
      const float new_max = max(m[h], row_max(bmax));
      factor[h] = fast::exp(m[h] - new_max);
      m[h] = new_max;
    }
    float bsum[2] = {0.0f, 0.0f};
    TF_UNROLL
    for (short i = 0; i < 16; i++) {
      const short e = i & 7, h = e >> 2, kb = i < 8 ? 0 : 1;
      const float p = (sc[i] > NO_SCORE || isnan(sc[i])) ? fast::exp(sc[i] - m[h]) : 0.0f;
      bsum[h] += p;
#ifdef GLM_FP16_PV
      const half a = half(p);
      p1[kb][e] = a;
      p2[kb][e] = half(p - float(a));
#else
      const bfloat a = bfloat(p);
      const float r1 = p - float(a);
      const bfloat b = bfloat(r1);
      p1[kb][e] = a;
      p2[kb][e] = b;
      p3[kb][e] = bfloat(r1 - float(b));
#endif
    }
    TF_UNROLL
    for (short h = 0; h < 2; h++) l[h] = l[h] * factor[h] + row_sum(bsum[h]);
    }
    if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) // a factor of 1 leaves every value as it is
    TF_UNROLL
    for (short c = 0; c < C; c++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        acc[c][0][e] *= factor[e >> 2];
        acc[c][1][e] *= factor[e >> 2];
      }
    }
    // values: keys 0-15 then 16-31, each part in turn, into this simdgroup's 128 dims
#if !defined(TF_SIMD_FRAGS) && !defined(GLM_FP16_PV)
    if constexpr (MPP) {
    TF_UNROLL
    for(short kb=0;kb<2;++kb) {
        const int ra=gx_sparse_key<LOCAL>(keyrow,own_key,j0,16*kb+home.y);
        const int rb=gx_sparse_key<LOCAL>(keyrow,own_key,j0,16*kb+home.y+8);
        const device bfloat* va=keys+long((LOCAL & 128) ? ra : max(ra,0))*KS+d0+home.x;
        const device bfloat* vb=keys+long((LOCAL & 128) ? rb : max(rb,0))*KS+d0+home.x;
        frag<bfloat> values[2][2], parts[3]={p1[kb],p2[kb],p3[kb]};
        TF_UNROLL
        for(short c=0;c<2;++c) {
            TF_UNROLL
            for(short t=0;t<2;++t) {
                const int d=32*c+16*t;
                values[c][t]=frag<bfloat>(!(LOCAL & 128) && ra<0 ? bfloat4(0):*(const device bfloat4*)(va+d),!(LOCAL & 128) && rb<0 ? bfloat4(0):*(const device bfloat4*)(vb+d));
            }
        }
        TF_UNROLL
        for(short c=0;c<2;c+=1) gx_mpp_value<1,1>(acc,c,parts,values);
    }
    } else
#endif
    {
    TF_UNROLL
    for (short kb = 0; kb < 2; kb++) {
#ifndef TF_SIMD_FRAGS
      const device bfloat* va = keys + long((LOCAL & 128) ? gx_sparse_key<LOCAL>(keyrow,own_key,j0,16 * kb + home.y) : max(gx_sparse_key<LOCAL>(keyrow,own_key,j0,16 * kb + home.y),0)) * KS + d0 + home.x;
      const device bfloat* vb = keys + long((LOCAL & 128) ? gx_sparse_key<LOCAL>(keyrow,own_key,j0,16 * kb + home.y + 8) : max(gx_sparse_key<LOCAL>(keyrow,own_key,j0,16 * kb + home.y + 8),0)) * KS + d0 + home.x;
#endif
      TF_UNROLL
      for (short c = 0; c < C; c++) {
        frag<bfloat> v0, v1;
#ifndef TF_SIMD_FRAGS
        if (LOCAL & 2) {
          v0 = saved[kb][2*c];
          v1 = saved[kb][2*c+1];
        } else {
          v0 = frag<bfloat>(*(const device bfloat4*)(va + 32 * c), *(const device bfloat4*)(vb + 32 * c));
          v1 = frag<bfloat>(*(const device bfloat4*)(va + 32 * c + 16), *(const device bfloat4*)(vb + 32 * c + 16));
        }
#else
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const int k = max(gx_sparse_key<LOCAL>(keyrow,own_key,j0,16 * kb + p_row(e, home)), 0);
          const int d = d0 + 32 * c + p_col(e, home);
          v0[e] = keys[long(k) * KS + d];
          v1[e] = keys[long(k) * KS + d + 16];
        }
#endif
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          if (!(LOCAL & 128) && gx_sparse_key<LOCAL>(keyrow,own_key,j0,16 * kb + p_row(e, home)) < 0) v0[e] = v1[e] = bfloat(0);
        }
        mma_16x32<false, false>(acc[c][0], acc[c][1], p1[kb], v0, v1);
#ifdef GLM_FP16_PV
        mma_16x32<false, false>(acc[c][0], acc[c][1], p2[kb], v0, v1);
#else
        if (PARTS >= 2) mma_16x32<false, false>(acc[c][0], acc[c][1], p2[kb], v0, v1);
        if (PARTS >= 3) mma_16x32<false, false>(acc[c][0], acc[c][1], p3[kb], v0, v1);
#endif
      }
    }
    }
    if (!(LOCAL & 8)) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template<int C>
inline void sparse_clear(thread frag<float> (&acc)[C][2], thread float (&m)[2], thread float (&l)[2]) {
  TF_UNROLL
  for (short c = 0; c < C; c++) {
    acc[c][0] = frag<float>(0);
    acc[c][1] = frag<float>(0);
  }
  m[0] = m[1] = NO_SCORE;
  l[0] = l[1] = 0.0f;
}

// out [rows, 64, 512] over rows' `width` keys (an entry outside [0, key_length) is no key); grid (4 head groups, rows).
// meta: (width, key_length, position of row 0, -); ql [rows, 64, 576].
[[kernel]] void gx_sparse_nax(const device bfloat* ql [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
                               const device int32_t* indices [[buffer(2)]], constant float& scale [[buffer(3)]],
                               constant int4& meta [[buffer(4)]], device bfloat* out [[buffer(5)]],
                               uint s [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float partial[4][32][16]; // each simdgroup's scores, by lane (every simdgroup's lanes hold the same cells)
  threadgroup int keyrow[BLOCK];
  const int width = meta.x, key_length = meta.y, pos = meta.z;
  const int row = int(tg.y), h0 = int(tg.x) * GROUP, d0 = int(s) * SLICE;
  const short2 home = frag_home(ushort(lane));
  frag<bfloat> q[9];
  sparse_queries(q, ql + (long(row) * HEADS + h0) * KS, d0, s, home);
  frag<float> acc[4][2];
  float m[2], l[2]; // the running max and sum of this lane's two heads
  sparse_clear(acc, m, l);
  // a row at position p lists its keys within its first p + 1 entries
  sparse_pass(acc, m, l, q, keys, indices + long(row) * width, 0, min(width, pos + row + 1), key_length, scale, partial, keyrow, s, lane, home, d0);
  device bfloat* obase = out + (long(row) * HEADS + h0) * RANK + d0;
  TF_UNROLL
  for (short c = 0; c < 4; c++) {
    TF_UNROLL
    for (short j = 0; j < 2; j++) {
      frag<float> o = acc[c][j];
      TF_UNROLL
      for (short e = 0; e < 8; e++) o[e] = l[e >> 2] == 0.0f ? 0.0f : o[e] / l[e >> 2];
      frag_put(o, obase, RANK, 0, 32 * c + 16 * j, home);
    }
  }
}

template<bool NARROW, bool MPP = false, bool CAUSAL = false, bool SUMS = false, bool NEIGHBOR = false>
[[kernel]] void gx_prompt_values_impl(const device bfloat* ql [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
                               const device int32_t* indices [[buffer(2)]], constant float& scale [[buffer(3)]],
                               constant int4& meta [[buffer(4)]], device bfloat* out [[buffer(5)]], const device float* scores [[buffer(6)]], device float* sums [[buffer(7)]],
                               const device bfloat* packed [[buffer(8)]], const device uint* counts [[buffer(9)]],
                               const device int* ranks [[buffer(10)]], uint s [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint3 tg [[threadgroup_position_in_grid]]) {
  if constexpr (NEIGHBOR) {
    const uint group = tg.y / 16;
    if (counts[group] <= 4096) {
      keys = packed + size_t(group) * 4096 * KS;
      indices = ranks;
    }
  }
  threadgroup int keyrow[BLOCK];
  const int width = meta.x, key_length = meta.y, pos = meta.z;
  constexpr uint C = NARROW ? 2 : 4;
  const uint unit = tg.x*(NARROW ? 8:4)+s, tile=unit/(16/C);
  const int row=int(tg.y), h0=tile*GROUP, d0=(unit%(16/C))*32*C;
  const short2 home = frag_home(ushort(lane));
  frag<bfloat> q[9];
  // QK was materialized by gx_prompt_scores.
  frag<float> acc[C][2];
  float m[2], l[2]; // the running max and sum of this lane's two heads
  sparse_clear(acc, m, l);
  // a row at position p lists its keys within its first p + 1 entries
  if constexpr (CAUSAL) {
    // The indexer emits 0..pos for the short prefix and exactly 2048 valid
    // positions after it. Only a partial final prefix block needs masking.
    const int visible = min(width, pos + row + 1), regular = (visible / BLOCK) * BLOCK;
    if (row < width) {
  sparse_pass<3,140,C,MPP>(acc, m, l, q, keys, indices + long(row) * width, 0, regular, key_length, scale, nullptr, keyrow, s, lane, home, d0, scores + (long(row) * 4 + tile) * width * 16);
      if (regular < visible)
  sparse_pass<3,9,C,MPP>(acc, m, l, q, keys, indices + long(row) * width, regular, visible, key_length, scale, nullptr, keyrow, s, lane, home, d0, scores + (long(row) * 4 + tile) * width * 16);
    } else {
  sparse_pass<3,137,C,MPP>(acc, m, l, q, keys, indices + long(row) * width, 0, min(width, pos + row + 1), key_length, scale, nullptr, keyrow, s, lane, home, d0, scores + (long(row) * 4 + tile) * width * 16);
    }
  } else {
  sparse_pass<3,9,C,MPP>(acc, m, l, q, keys, indices + long(row) * width, 0, min(width, pos + row + 1), key_length, scale, nullptr, keyrow, s, lane, home, d0, scores + (long(row) * 4 + tile) * width * 16);
  }
  device bfloat* obase = out + (long(row) * HEADS + h0) * RANK + d0;
  TF_UNROLL
  for (short c = 0; c < C; c++) {
    TF_UNROLL
    for (short j = 0; j < 2; j++) {
      frag<float> o = acc[c][j];
      TF_UNROLL
      for (short e = 0; e < 8; e++) o[e] = l[e >> 2] == 0.0f ? 0.0f : o[e] / l[e >> 2];
      frag_put(o, obase, RANK, 0, 32 * c + 16 * j, home);
    }
  }
  // This SIMD group owns all 64 consecutive bf16 values of each head below.
  // Read the rounded stores in the same order as tf_affine_row_sums.
  if constexpr (SUMS) {
    static_assert(NARROW);
    simdgroup_barrier(mem_flags::mem_device);
    if (lane < GROUP) {
      const device bfloat4* values=(const device bfloat4*)(obase+lane*RANK);
      float sum=0.0f;
      for (short i=0;i<16;++i) {
        const bfloat4 v=values[i];
        sum+=float(v.x); sum+=float(v.y); sum+=float(v.z); sum+=float(v.w);
      }
      sums[((long(row)*HEADS+h0+lane)*RANK+d0)/64]=sum;
    }
  }
}
#ifndef TF_SIMD_FRAGS
// Fused single-kernel NAX sparse MLA for prompt prefill: zero DRAM score spill,
// contiguous 576-dim QK, 2-pass fp16 hi+lo PV exact to 2^-24, and fused unembed sums.
// Grid: (n rows, HEADS / 32, 1), threadgroup: (256, 1, 1) = 8 simdgroups.
[[kernel]] void gx_prompt_fused_fp16_mla(
    const device bfloat* ql [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
    const device int32_t* indices [[buffer(2)]], constant float& scale [[buffer(3)]],
    constant int4& meta [[buffer(4)]], device bfloat* out [[buffer(5)]],
    device float* sums [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  constexpr int BK = 128;
  const int width = meta.x, key_length = meta.y, pos = meta.z;
  const int qi = int(tg.x);
  const int hh = int(tg.y);
  const uint tid = sg * 32 + lane;
  const int hg = int(sg) / 4;
  const int j4 = int(sg) % 4;
  const int q_abs = pos + qi;
  const int visible = min(width, q_abs + 1);
  const int head0 = hh * 32 + hg * 16;
  const float scale_log2 = scale * 1.44269504088896341f;

  const short2 home = frag_home(ushort(lane));
  const short fm = home.y, fn = home.x;
  const bool row_writer = (lane & 9u) == 0u;

  threadgroup int sel[2][BK];
  threadgroup int live[2][4];
  threadgroup float red_max[2][4][16];
  threadgroup float red_sum[2][4][16];
  threadgroup half p_hi[2][BK / 16][32 * 8];
  threadgroup half p_lo[2][BK / 16][32 * 8];

  constexpr auto qk_desc = matmul2d_descriptor(
      16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroup> qk_op;
  constexpr auto pv_desc = matmul2d_descriptor(
      16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroup> pv_op;

  auto pa = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto pm = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto pb = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
  auto o0 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
  auto o1 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
  auto o2 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
  auto o3 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

  float m_run[2] = {NO_SCORE, NO_SCORE};
  float l_run[2] = {0.0f, 0.0f};

  const device bfloat* qr0 = ql + (long(qi) * HEADS + head0 + fm) * KS + fn;
  const device bfloat* qr1 = ql + (long(qi) * HEADS + head0 + fm + 8) * KS + fn;
  const device int32_t* idx_row = indices + long(qi) * width;

  auto stage = [&](int t, int b) {
    if (tid < uint(BK)) {
      const int slot = t * BK + int(tid);
      int kp = slot < visible ? int(idx_row[slot]) : -1;
      if (kp < 0 || kp >= key_length) kp = -1;
      sel[b][tid] = kp;
      const bool any_live = simd_any(kp >= 0);
      if (lane == 0) live[b][sg] = any_live ? 1 : 0;
    }
  };

  const int n_tiles = (visible + BK - 1) / BK;
  if (n_tiles > 0) stage(0, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int t = 0; t < n_tiles; ++t) {
    const int buf = t & 1;
    const int tile_keys = min(BK, visible - t * BK);
    if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sc = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
    TF_UNROLL
    for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

    if (j4 * 32 < tile_keys) {
      const device bfloat* kr[2][2];
      TF_UNROLL
      for (short tn = 0; tn < 2; ++tn) {
        TF_UNROLL
        for (short i = 0; i < 2; ++i) {
          const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
          kr[tn][i] = keys + long(max(kp, 0)) * KS + fn;
        }
      }
      _Pragma("clang loop unroll_count(4)")
      for (short kk = 0; kk < KS; kk += 16) {
        const bfloat4 q0v = *(const device bfloat4*)(qr0 + kk);
        const bfloat4 q1v = *(const device bfloat4*)(qr1 + kk);
        TF_UNROLL
        for (short j = 0; j < 4; ++j) { qa[j] = q0v[j]; qa[4 + j] = q1v[j]; }
        TF_UNROLL
        for (short tn = 0; tn < 2; ++tn) {
          TF_UNROLL
          for (short i = 0; i < 2; ++i) {
            const bfloat4 kv = *(const device bfloat4*)(kr[tn][i] + kk);
            TF_UNROLL
            for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv[j];
          }
        }
        qk_op.run(qa, kb, sc);
      }
    }

    bool ok[2][4];
    TF_UNROLL
    for (short tn = 0; tn < 2; ++tn) {
      TF_UNROLL
      for (short j = 0; j < 4; ++j) {
        ok[tn][j] = sel[buf][j4 * 32 + tn * 16 + fn + j] >= 0;
      }
    }

    float pmx[2];
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      float m = NO_SCORE;
      TF_UNROLL
      for (short tn = 0; tn < 2; ++tn) {
        TF_UNROLL
        for (short j = 0; j < 4; ++j) {
          m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
        }
      }
      m = max(m, simd_shuffle_xor(m, ushort(1)));
      m = max(m, simd_shuffle_xor(m, ushort(8)));
      pmx[i] = m;
    }
    if (row_writer) {
      red_max[hg][j4][fm] = pmx[0];
      red_max[hg][j4][fm + 8] = pmx[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

    float factor[2], mnew[2];
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      const int r = fm + i * 8;
      const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                          max(red_max[hg][2][r], red_max[hg][3][r]));
      const float cand = m == NO_SCORE ? NO_SCORE : m * scale_log2;
      mnew[i] = max(m_run[i], cand);
      factor[i] = fast::exp2(m_run[i] - mnew[i]);
      m_run[i] = mnew[i];
    }

    float rs[2] = {0.0f, 0.0f};
    TF_UNROLL
    for (short tn = 0; tn < 2; ++tn) {
      vec<half, 8> h, lo;
      TF_UNROLL
      for (short i = 0; i < 2; ++i) {
        TF_UNROLL
        for (short j = 0; j < 4; ++j) {
          const float e = ok[tn][j]
              ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i])
              : 0.0f;
          const half hi = half(e);
          h[i * 4 + j] = hi;
          lo[i * 4 + j] = half(e - float(hi));
          rs[i] += e;
        }
      }
      const int ks = j4 * 2 + tn;
      *(threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]) = h;
      *(threadgroup vec<half, 8>*)(&p_lo[hg][ks][lane * 8]) = lo;
    }
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      rs[i] += simd_shuffle_xor(rs[i], ushort(1));
      rs[i] += simd_shuffle_xor(rs[i], ushort(8));
    }
    if (row_writer) {
      red_sum[hg][j4][fm] = rs[0];
      red_sum[hg][j4][fm + 8] = rs[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
      TF_UNROLL
      for (short e = 0; e < 16; ++e) {
        const float f = factor[(e >> 2) & 1];
        o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
      }
    }
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      const int r = fm + i * 8;
      const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
      l_run[i] = l_run[i] * factor[i] + tsum;
    }

    const int n_ks = (tile_keys + 15) / 16;
    for (short ks = 0; ks < n_ks; ++ks) {
      const vec<half, 8> h = *(const threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]);
      const vec<half, 8> lo = *(const threadgroup vec<half, 8>*)(&p_lo[hg][ks][lane * 8]);
      TF_UNROLL
      for (short e = 0; e < 8; ++e) { pa[e] = h[e]; pm[e] = lo[e]; }
      const int kp0 = sel[buf][ks * 16 + fm];
      const int kp1 = sel[buf][ks * 16 + fm + 8];
      const device bfloat* v0 = keys + long(max(kp0, 0)) * KS + j4 * 128 + fn;
      const device bfloat* v1 = keys + long(max(kp1, 0)) * KS + j4 * 128 + fn;
      TF_UNROLL
      for (short np = 0; np < 4; ++np) {
        TF_UNROLL
        for (short tn = 0; tn < 2; ++tn) {
          const bfloat4 a0 = *(const device bfloat4*)(v0 + np * 32 + tn * 16);
          const bfloat4 a1 = *(const device bfloat4*)(v1 + np * 32 + tn * 16);
          TF_UNROLL
          for (short j = 0; j < 4; ++j) {
            pb[tn * 8 + j] = a0[j];
            pb[tn * 8 + 4 + j] = a1[j];
          }
        }
        if (np == 0) { pv_op.run(pa, pb, o0); pv_op.run(pm, pb, o0); }
        else if (np == 1) { pv_op.run(pa, pb, o1); pv_op.run(pm, pb, o1); }
        else if (np == 2) { pv_op.run(pa, pb, o2); pv_op.run(pm, pb, o2); }
        else { pv_op.run(pa, pb, o3); pv_op.run(pm, pb, o3); }
      }
    }
  }

  TF_UNROLL
  for (short i = 0; i < 2; ++i) {
    device bfloat* orow = out + (long(qi) * HEADS + head0 + fm + i * 8) * RANK + j4 * 128 + fn;
    const float inv_l = l_run[i] > 0.0f ? (1.0f / l_run[i]) : 0.0f;
    TF_UNROLL
    for (short tn = 0; tn < 2; ++tn) {
      bfloat4 r0, r1, r2, r3;
      TF_UNROLL
      for (short j = 0; j < 4; ++j) {
        const short e = tn * 8 + i * 4 + j;
        r0[j] = bfloat(o0[e] * inv_l);
        r1[j] = bfloat(o1[e] * inv_l);
        r2[j] = bfloat(o2[e] * inv_l);
        r3[j] = bfloat(o3[e] * inv_l);
      }
      *(device bfloat4*)(orow + tn * 16) = r0;
      *(device bfloat4*)(orow + 32 + tn * 16) = r1;
      *(device bfloat4*)(orow + 64 + tn * 16) = r2;
      *(device bfloat4*)(orow + 96 + tn * 16) = r3;
    }
  }

  // Fuse unembed group sums (two 64-element groups per j4) in exact tf_affine_row_sums order.
  simdgroup_barrier(mem_flags::mem_device);
  if (lane < GROUP) {
    const device bfloat4* vals = (const device bfloat4*)(out + (long(qi) * HEADS + head0 + lane) * RANK + j4 * 128);
    float sum0 = 0.0f, sum1 = 0.0f;
    TF_UNROLL
    for (short idx = 0; idx < 16; ++idx) {
      const bfloat4 v0 = vals[idx];
      sum0 += float(v0.x); sum0 += float(v0.y); sum0 += float(v0.z); sum0 += float(v0.w);
      const bfloat4 v1 = vals[16 + idx];
      sum1 += float(v1.x); sum1 += float(v1.y); sum1 += float(v1.z); sum1 += float(v1.w);
    }
    const long sbase = (long(qi) * HEADS + head0 + lane) * (RANK / 64) + j4 * 2;
    sums[sbase] = sum0;
    sums[sbase + 1] = sum1;
  }
}
#endif

template [[host_name("gx_prompt_values")]] [[kernel]] decltype(gx_prompt_values_impl<false>) gx_prompt_values_impl<false>;
template [[host_name("gx_prompt_value_tiles")]] [[kernel]] decltype(gx_prompt_values_impl<true>) gx_prompt_values_impl<true>;
#ifndef TF_SIMD_FRAGS
template [[host_name("gx_prompt_value_sums")]] [[kernel]] decltype(gx_prompt_values_impl<true,true,false,true>) gx_prompt_values_impl<true,true,false,true>;
template [[host_name("gx_prompt_value_mpp")]] [[kernel]] decltype(gx_prompt_values_impl<true,true>) gx_prompt_values_impl<true,true>;
template [[host_name("gx_prompt_value_causal")]] [[kernel]] decltype(gx_prompt_values_impl<true,false,true>) gx_prompt_values_impl<true,false,true>;
template [[host_name("gx_prompt_value_causal_mpp")]] [[kernel]] decltype(gx_prompt_values_impl<true,true,true>) gx_prompt_values_impl<true,true,true>;
#endif

[[kernel]] void gx_prompt_transposed_values(const device bfloat* ql [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
                               const device int32_t* indices [[buffer(2)]], constant float& scale [[buffer(3)]],
                               constant int4& meta [[buffer(4)]], device bfloat* out [[buffer(5)]], const device float* scores [[buffer(6)]],
                               uint s [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float partial[4][32][16]; // each simdgroup's scores, by lane (every simdgroup's lanes hold the same cells)
  threadgroup int keyrow[BLOCK];
  const int width = meta.x, key_length = meta.y, pos = meta.z;
  const int row = int(tg.y), h0 = int(tg.x) * GROUP, d0 = int(s) * SLICE;
  const short2 home = frag_home(ushort(lane));
  frag<bfloat> q[9];
  // QK was materialized by gx_prompt_scores.
  frag<float> acc[4][2];
  float m[2], l[2]; // the running max and sum of this lane's two heads
  sparse_clear(acc, m, l);
  // a row at position p lists its keys within its first p + 1 entries
  sparse_pass<3,73>(acc, m, l, q, keys, indices + long(row) * width, 0, min(width, pos + row + 1), key_length, scale, partial, keyrow, s, lane, home, d0, scores + (long(row) * 4 + tg.x) * width * 16);
  device bfloat* obase = out + (long(row) * HEADS + h0) * RANK + d0;
  TF_UNROLL
  for (short c = 0; c < 4; c++) {
    TF_UNROLL
    for (short j = 0; j < 2; j++) {
      frag<float> o = acc[c][j];
      TF_UNROLL
      for (short e = 0; e < 8; e++) o[e] = l[e >> 2] == 0.0f ? 0.0f : o[e] / l[e >> 2];
      frag_put(o, obase, RANK, 0, 32 * c + 16 * j, home);
    }
  }
}



// ---------------------------------------------------------------------------------------------------------------
// The DSA indexer's scores for a prompt block on the tensor units: glm_index_nax.metal's M5 kernel (GLM-5.3-Flash's,
// over pooled blocks of 4) with each token's own index key and the causal bound a row each.
// score[r][k] = sum_h (w_h * wscale) relu(q_h . key_k), heads in order, for k <= p0 + r; q roped (gx_index_qrope).
constant constexpr int IX_HEADS = 32, IX_DIM = 128, IX_PAD = IX_DIM + 8;

struct gx_score_args {
  uint p0, q_stride, w_stride, s_stride, rows;
  float wscale;
  uint pad0, pad1;
};

// A fragment of q at column c from a lane's two row starts (8-byte loads on M5, 4-byte before).
inline frag<bfloat> gx_ix_frag(const device bfloat* r0, const device bfloat* r1, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  return frag<bfloat>(*(const device bfloat4*)(r0 + c + home.x), *(const device bfloat4*)(r1 + c + home.x));
#else
  frag<bfloat> f;
  TF_UNROLL
  for (short e = 0; e < 8; e++) f[e] = (e < 4 ? r0 : r1)[c + home.x + TF_COL(e)];
  return f;
#endif
}

// Four specializations share the original FP32 score accumulation in head order.
// The sample threshold is a performance hint. Every row with an inconclusive
// candidate count is rescored and selected with the original full-key kernels.
struct gx_filter_plan {
  uint p0, rows, pitch, sample_pitch, cut, count, retry, pairs, slow_rows, fast_ids, audit;
};
inline uint gx_filter_order(float f) {
  const uint u = as_type<uint>(f);
  return u & 0x80000000u ? ~u : (u | 0x80000000u);
}

template<int STRIDE, int PASS>
inline void gx_index_nax_tile(const device bfloat* iq, const device bfloat* iw, const device gx_it* keys,
    device float* scores, constant gx_score_args& a, device uint* work, gx_filter_plan p,
    threadgroup bfloat* tile, uint sg, uint lane, uint3 tg, uint sgs) {
  const int tile_rows = 16 * int(sgs);
  const int b0 = int(tg.x) * 64, r0 = int(tg.y) * tile_rows;
  const int rows = min(tile_rows, int(a.rows) - r0);
  if (rows <= 0) return;
  const int last = int(a.p0) + r0 + rows - 1; // the tile's last row sees keys through its own position
  if (b0 * STRIDE > last) return;
  if constexpr (PASS == 3) { if (work[p.retry + tg.y] == 0) return; }
  const uint t = sg * 32 + lane;
  for (uint i = t; i < 64 * (IX_DIM / 8); i += 32 * sgs) { // the 64 keys, 16 bytes a load (past the last: the last)
    const uint rr = i / (IX_DIM / 8), cc = (i % (IX_DIM / 8)) * 8;
    const int b = min((b0 + int(rr)) * STRIDE, last);
#ifdef GX_K8I
    const device gx_it* krow = keys + size_t(b) * GX_IROW;
    const float ksc = float(((const device half*)(krow + IX_DIM))[cc >> 6]);
    const float4 lo4 = float4(*(const device char4*)(krow + cc)) * ksc;
    const float4 hi4 = float4(*(const device char4*)(krow + cc + 4)) * ksc;
    threadgroup bfloat* dst = tile + rr * IX_PAD + cc;
    *(threadgroup bfloat4*)(dst) = bfloat4(lo4);
    *(threadgroup bfloat4*)(dst + 4) = bfloat4(hi4);
#else
    *(threadgroup uint4*)(tile + rr * IX_PAD + cc) = *(const device uint4*)(keys + size_t(b) * IX_DIM + cc);
#endif
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const short2 home = frag_home(ushort(lane));
  const int tm = 16 * int(sg);
  const device bfloat* qr[2];
  const device bfloat* wr[2];
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const int r = tm + home.y + 8 * h;
    const long at = long(r0 + (r < rows ? r : 0)); // a dead row reads a live one; its scores are never stored
    qr[h] = iq + at * a.q_stride;
    wr[h] = iw + at * a.w_stride;
  }
  frag<float> total[4];
  TF_UNROLL
  for (short j = 0; j < 4; j++) total[j] = frag<float>(0);
  for (int hd = 0; hd < IX_HEADS; hd++) {
    frag<float> s[4];
    TF_UNROLL
    for (short j = 0; j < 4; j++) s[j] = frag<float>(0);
    TF_UNROLL
    for (short q = 0; q < IX_DIM / 16; q++) {
      const frag<bfloat> qa = gx_ix_frag(qr[0] + hd * IX_DIM, qr[1] + hd * IX_DIM, 16 * q, home);
      TF_UNROLL
      for (short n = 0; n < 2; n++) {
        frag<bfloat> k0, k1;
        frag_get_t(k0, (const threadgroup bfloat*)tile, IX_PAD, 32 * n, 16 * q, home);
        frag_get_t(k1, (const threadgroup bfloat*)tile, IX_PAD, 32 * n + 16, 16 * q, home);
        mma_16x32<false, true>(s[2 * n], s[2 * n + 1], qa, k0, k1);
      }
    }
    const float w0 = float(wr[0][hd]) * a.wscale, w1 = float(wr[1][hd]) * a.wscale;
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) total[j][e] = fma(e < 4 ? w0 : w1, metal::max(s[j][e], 0.0f), total[j][e]);
    }
  }
  // Reuse the key tile only after every SIMD group has finished its last MMA.
  threadgroup float* cells = (threadgroup float*)tile;
  if constexpr (PASS == 2) threadgroup_barrier(mem_flags::mem_threadgroup);
  TF_UNROLL
  for (short j = 0; j < 4; j++) {
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
      const int r = tm + home.y + (e >> 2) * 8;
      const int col = 16 * j + home.x + TF_COL(e);
      if constexpr (PASS == 2) {
        cells[r * 64 + col] = total[j][e];
      } else {
        const int k = b0 + col;
        if (r < rows && k * STRIDE <= int(a.p0) + r0 + r)
          scores[size_t(r0 + r) * a.s_stride + k] = total[j][e];
      }
    }
  }
  if constexpr (PASS == 2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < rows; r += int(sgs)) {
      const uint row = uint(r0 + r);
      const uint end = a.p0 + row;
      const uint k0 = uint(b0) + lane, k1 = k0 + 32;
      const uint lo = gx_filter_order(cells[r * 64 + lane]);
      const uint hi = gx_filter_order(cells[r * 64 + lane + 32]);
      const uint cut = work[p.cut + row];
      const uint take0 = uint(k0 <= end && lo >= cut);
      const uint take1 = uint(k1 <= end && hi >= cut);
      const uint take = take0 + take1;
      const uint total_hits = simd_sum(take);
      const uint offset = simd_prefix_exclusive_sum(take);
      uint base = 0;
      if (lane == 0 && total_hits)
        base = atomic_fetch_add_explicit((device atomic_uint*)(work + p.count + row), total_hits, memory_order_relaxed);
      const uint dest = simd_broadcast_first(base) + offset;
      device uint2* dst = (device uint2*)(work + p.pairs) + size_t(row) * 4096;
      if (take0 && dest < 4096) dst[dest] = uint2(lo, ~k0);
      if (take1 && dest + take0 < 4096) dst[dest + take0] = uint2(hi, ~k1);
    }
  }
}

[[kernel]] void gx_index_nax(const device bfloat* iq [[buffer(0)]], const device bfloat* iw [[buffer(1)]],
                             const device gx_it* keys [[buffer(2)]], device float* scores [[buffer(3)]],
                             constant gx_score_args& a [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]],
                             uint sgs [[simdgroups_per_threadgroup]]) {
  threadgroup bfloat tile[64 * IX_PAD];
  gx_index_nax_tile<1,0>(iq, iw, keys, scores, a, nullptr, {}, tile, sg, lane, tg, sgs);
}

template<int PASS>
[[kernel]] void gx_filter_score(const device bfloat* iq [[buffer(0)]], const device bfloat* iw [[buffer(1)]],
    const device gx_it* keys [[buffer(2)]], device float* scores [[buffer(3)]], constant gx_score_args& a [[buffer(4)]],
    device uint* work [[buffer(5)]], constant gx_filter_plan& p [[buffer(6)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]]) {
  threadgroup bfloat tile[64 * IX_PAD];
  gx_index_nax_tile<PASS == 1 ? 16 : 1, PASS>(iq, iw, keys, scores, a, work, p, tile, sg, lane, tg, sgs);
}
template [[host_name("gx_filter_sample")]] [[kernel]] decltype(gx_filter_score<1>) gx_filter_score<1>;
template [[host_name("gx_filter_compact")]] [[kernel]] decltype(gx_filter_score<2>) gx_filter_score<2>;
template [[host_name("gx_filter_retry")]] [[kernel]] decltype(gx_filter_score<3>) gx_filter_score<3>;

// Batched multi-row decode indexer for 1..8 verifier rows: 64 threads (2 SGs) cooperatively
// load 64 Q8/BF16 keys ONCE into TG memory (coalesced char4 loads) and each SG scores 32 keys
// across all 1..8 rows in exact head order 0..31. Supports direct scoring (PASS=0) and
// 2-pass filtered top-k (PASS=1 sample, PASS=2 compact, PASS=3 retry).
template<int STRIDE, int PASS>
inline void gx_decode_index_tile(const device bfloat* iq, const device bfloat* iw, const device gx_it* keys,
    device float* scores, constant gx_score_args& a, device uint* work, gx_filter_plan p,
    threadgroup bfloat* tile, uint sg, uint lane, uint3 tg) {
  const int rows = int(a.rows);
  const int b0 = int(tg.x) * 64;
  if (rows <= 0) return;
  const int last = int(a.p0) + rows - 1;
  if (b0 * STRIDE > last) return;
  if constexpr (PASS == 3) { if (work[p.retry] == 0) return; }
  const uint t = sg * 32 + lane;
  for (uint i = t; i < 64 * (IX_DIM / 8); i += 64) {
    const uint rr = i / (IX_DIM / 8), cc = (i % (IX_DIM / 8)) * 8;
    const int b = min((b0 + int(rr)) * STRIDE, last);
#ifdef GX_K8I
    const device gx_it* krow = keys + size_t(b) * GX_IROW;
    const float ksc = float(((const device half*)(krow + IX_DIM))[cc >> 6]);
    const float4 lo4 = float4(*(const device char4*)(krow + cc)) * ksc;
    const float4 hi4 = float4(*(const device char4*)(krow + cc + 4)) * ksc;
    threadgroup bfloat* dst = tile + rr * IX_PAD + cc;
    *(threadgroup bfloat4*)(dst) = bfloat4(lo4);
    *(threadgroup bfloat4*)(dst + 4) = bfloat4(hi4);
#else
    *(threadgroup uint4*)(tile + rr * IX_PAD + cc) = *(const device uint4*)(keys + size_t(b) * IX_DIM + cc);
#endif
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const short2 home = frag_home(ushort(lane));
  const int r_mine = int(home.y) < rows ? int(home.y) : 0;
  const device bfloat* qr0 = iq + long(r_mine) * a.q_stride;
  const device bfloat* wr0 = iw + long(r_mine) * a.w_stride;
  const int k_sg = int(sg) * 32;
  frag<float> total[2] = {frag<float>(0), frag<float>(0)};
  for (int hd = 0; hd < IX_HEADS; hd++) {
    frag<float> s[2] = {frag<float>(0), frag<float>(0)};
    TF_UNROLL
    for (short q = 0; q < IX_DIM / 16; q++) {
      const frag<bfloat> qa = gx_ix_frag(qr0 + hd * IX_DIM, qr0 + hd * IX_DIM, 16 * q, home);
      frag<bfloat> k0, k1;
      frag_get_t(k0, (const threadgroup bfloat*)tile, IX_PAD, k_sg, 16 * q, home);
      frag_get_t(k1, (const threadgroup bfloat*)tile, IX_PAD, k_sg + 16, 16 * q, home);
      mma_16x32<false, true>(s[0], s[1], qa, k0, k1);
    }
    const float w0 = float(wr0[hd]) * a.wscale;
    TF_UNROLL
    for (short j = 0; j < 2; j++) {
      TF_UNROLL
      for (short e = 0; e < 4; e++) total[j][e] = fma(w0, metal::max(s[j][e], 0.0f), total[j][e]);
    }
  }
  threadgroup float* cells = (threadgroup float*)tile;
  if constexpr (PASS == 2) threadgroup_barrier(mem_flags::mem_threadgroup);
  TF_UNROLL
  for (short j = 0; j < 2; j++) {
    TF_UNROLL
    for (short e = 0; e < 4; e++) {
      const int r = int(home.y);
      const int col = k_sg + 16 * j + int(home.x) + TF_COL(e);
      if constexpr (PASS == 2) {
        if (r < rows) cells[r * 64 + col] = total[j][e];
      } else {
        const int k = b0 + col;
        if (r < rows && k * STRIDE <= int(a.p0) + r)
          scores[size_t(r) * a.s_stride + k] = total[j][e];
      }
    }
  }
  if constexpr (PASS == 2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < rows; r += 2) {
      const uint end = a.p0 + uint(r);
      const uint k0 = uint(b0) + lane, k1 = k0 + 32;
      const uint lo = gx_filter_order(cells[r * 64 + lane]);
      const uint hi = gx_filter_order(cells[r * 64 + lane + 32]);
      const uint cut = work[p.cut + r];
      const uint take0 = uint(k0 <= end && lo >= cut);
      const uint take1 = uint(k1 <= end && hi >= cut);
      const uint take = take0 + take1;
      const uint total_hits = simd_sum(take);
      const uint offset = simd_prefix_exclusive_sum(take);
      uint base = 0;
      if (lane == 0 && total_hits)
        base = atomic_fetch_add_explicit((device atomic_uint*)(work + p.count + r), total_hits, memory_order_relaxed);
      const uint dest = simd_broadcast_first(base) + offset;
      device uint2* dst = (device uint2*)(work + p.pairs) + size_t(r) * 4096;
      if (take0 && dest < 4096) dst[dest] = uint2(lo, ~k0);
      if (take1 && dest + take0 < 4096) dst[dest + take0] = uint2(hi, ~k1);
    }
  }
}

template<int PASS>
[[kernel]] void gx_decode_filter_score(const device bfloat* iq [[buffer(0)]], const device bfloat* iw [[buffer(1)]],
    const device gx_it* keys [[buffer(2)]], device float* scores [[buffer(3)]], constant gx_score_args& a [[buffer(4)]],
    device uint* work [[buffer(5)]], constant gx_filter_plan& p [[buffer(6)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tile[64 * IX_PAD];
  gx_decode_index_tile<PASS == 1 ? 16 : 1, PASS>(iq, iw, keys, scores, a, work, p, tile, sg, lane, tg);
}
[[kernel]] void gx_decode_index_batch(const device bfloat* iq [[buffer(0)]], const device bfloat* iw [[buffer(1)]],
    const device gx_it* keys [[buffer(2)]], device float* scores [[buffer(3)]], constant gx_score_args& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tile[64 * IX_PAD];
  gx_decode_index_tile<1, 0>(iq, iw, keys, scores, a, nullptr, {}, tile, sg, lane, tg);
}
template [[host_name("gx_decode_filter_sample")]] [[kernel]] decltype(gx_decode_filter_score<1>) gx_decode_filter_score<1>;
template [[host_name("gx_decode_filter_compact")]] [[kernel]] decltype(gx_decode_filter_score<2>) gx_decode_filter_score<2>;
template [[host_name("gx_decode_filter_retry")]] [[kernel]] decltype(gx_decode_filter_score<3>) gx_decode_filter_score<3>;

// Batched 32-head NAX decode indexer: 128 threads (4 SGs) cooperatively load 64 Q8/BF16 keys
// ONCE in coalesced char4/uint4 transactions into TG memory, then score ALL 1..8 verifier rows
// with 32 heads packed into M=16x2 (100% NAX utilization, 16x fewer MMAs than row-major M=16).
// Each SG owns 16 keys (32 heads x 16 keys = 2 halves x 1 mma_16x16 per q-block) — 2x less
// TG memory than 4x32x32 dots and 1x DRAM read across all verifier rows and both head halves.
[[kernel]] void gx_index_head_tiles_v2(const device bfloat* iq [[buffer(0)]], const device bfloat* iw [[buffer(1)]],
                                      const device gx_it* keys [[buffer(2)]], device float* scores [[buffer(3)]],
                                      constant gx_score_args& a [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const int rows = int(a.rows);
  const int b0 = int(tg.x * 64);
  const int max_last = int(a.p0) + rows - 1;
  if (b0 > max_last) return;
  threadgroup bfloat kt[64 * IX_PAD];
  const uint tid = sg * 32 + lane;
  for (uint i = tid; i < 64 * (IX_DIM / 8); i += 128) {
    const uint rr = i / (IX_DIM / 8), cc = (i % (IX_DIM / 8)) * 8;
    const int k = min(b0 + int(rr), max_last);
#ifdef GX_K8I
    const device gx_it* krow = keys + size_t(k) * GX_IROW;
    const float ksc = float(((const device half*)(krow + IX_DIM))[cc >> 6]);
    const float4 lo4 = float4(*(const device char4*)(krow + cc)) * ksc;
    const float4 hi4 = float4(*(const device char4*)(krow + cc + 4)) * ksc;
    threadgroup bfloat* dst = kt + rr * IX_PAD + cc;
    *(threadgroup bfloat4*)(dst) = bfloat4(lo4);
    *(threadgroup bfloat4*)(dst + 4) = bfloat4(hi4);
#else
    *(threadgroup uint4*)(kt + rr * IX_PAD + cc) = *(const device uint4*)(keys + size_t(k) * IX_DIM + cc);
#endif
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // sg 0..1 own keys 0..31 (sg=0: heads 0..15, sg=1: heads 16..31);
  // sg 2..3 own keys 32..63 (sg=2: heads 0..15, sg=3: heads 16..31).
  const uint k_half = sg >> 1;      // 0 or 1 (32 keys each)
  const uint h_half = sg & 1u;      // 0 or 1 (16 heads each)
  const int base = b0 + int(k_half) * 32;
  const short2 home = frag_home(ushort(lane));
  threadgroup float dots[2][32][32]; // 2 key-halves x 32 heads x 32 keys = 8 KB
  for (int row = 0; row < rows; ++row) {
    const int last = int(a.p0) + row;
    if (base <= last) {
      const device bfloat* qr = iq + size_t(row) * a.q_stride + size_t(h_half) * 16 * IX_DIM;
      frag<float> s0(0), s1(0);
      TF_UNROLL
      for (short col = 0; col < IX_DIM; col += 16) {
        frag<bfloat> q, k0, k1;
        frag_get(q, qr, IX_DIM, 0, col, home);
        frag_get_t(k0, (const threadgroup bfloat*)kt, IX_PAD, int(k_half) * 32, col, home);
        frag_get_t(k1, (const threadgroup bfloat*)kt, IX_PAD, int(k_half) * 32 + 16, col, home);
        mma_16x32<false, true>(s0, s1, q, k0, k1);
      }
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        const uint head = h_half * 16 + p_row(e, home);
        const uint col = p_col(e, home);
        dots[k_half][head][col] = s0[e];
        dots[k_half][head][col + 16] = s1[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (h_half == 0 && base + int(lane) <= last) {
      const device bfloat* wr = iw + size_t(row) * a.w_stride;
      float score = 0;
      for (int h = 0; h < IX_HEADS; ++h)
        score = fma(float(wr[h]) * a.wscale, max(dots[k_half][h][lane], 0.0f), score);
      scores[size_t(row) * a.s_stride + base + lane] = score;
    }
    if (row + 1 < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// One SIMD group forms the 32 heads x 32 keys matrix for a single verifier row.
// Works for both BF16 and Q8 index caches (applies each key's two scales after 64-col dots).
[[kernel]] void gx_index_head_tiles(const device bfloat* iq [[buffer(0)]], const device bfloat* iw [[buffer(1)]],
                                   const device gx_it* keys [[buffer(2)]], device float* scores [[buffer(3)]],
                                   constant gx_score_args& a [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const int row = tg.y, last = int(a.p0) + row, base = int(tg.x * 128 + sg * 32);
  if (base > last) return;
  const short2 home = frag_home(ushort(lane));
  const device bfloat* qr = iq + size_t(row) * a.q_stride;
  const device bfloat* wr = iw + size_t(row) * a.w_stride;
  threadgroup float dots[4][32][32];
  TF_UNROLL
  for (short half_heads = 0; half_heads < 2; ++half_heads) {
    frag<float> total[2] = {frag<float>(0), frag<float>(0)};
    TF_UNROLL
    for (short half_dim = 0; half_dim < 2; ++half_dim) {
      frag<float> sums[2] = {frag<float>(0), frag<float>(0)};
      TF_UNROLL
      for (short block = 0; block < 4; ++block) {
        const short dim = 64 * half_dim + 16 * block;
        frag<bfloat> q, k[2];
        frag_get(q, qr, IX_DIM, 16 * half_heads, dim, home);
        TF_UNROLL
        for (short part = 0; part < 2; ++part) {
          TF_UNROLL
          for (short e = 0; e < 8; ++e) {
            const int key = min(base + 16 * part + int(t_key(e, home)), last);
            const device gx_it* kv = keys + size_t(key) * GX_IROW;
#ifdef GX_K8I
            k[part][e] = bfloat(as_type<char>(kv[dim + t_dim(e, home)]));
#else
            k[part][e] = kv[dim + t_dim(e, home)];
#endif
          }
        }
        mma_16x32<false, true>(sums[0], sums[1], q, k[0], k[1]);
      }
      TF_UNROLL
      for (short part = 0; part < 2; ++part) {
        TF_UNROLL
        for (short e = 0; e < 8; ++e) {
#ifdef GX_K8I
          const int key = min(base + 16 * part + int(p_col(e, home)), last);
          const float sc = float(((const device half*)(keys + size_t(key) * GX_IROW + IX_DIM))[half_dim]);
          total[part][e] = fma(sums[part][e], sc, total[part][e]);
#else
          total[part][e] += sums[part][e];
#endif
        }
      }
    }
    TF_UNROLL
    for (short part = 0; part < 2; ++part) {
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        dots[sg][16 * half_heads + p_row(e, home)][16 * part + p_col(e, home)] = total[part][e];
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (base + int(lane) <= last) {
    float score = 0;
    for (int h = 0; h < IX_HEADS; ++h)
      score = fma(float(wr[h]) * a.wscale, max(dots[sg][h][lane], 0.0f), score);
    scores[size_t(row) * a.s_stride + base + lane] = score;
  }
}

// One decode row per grid row. Tile the 32 index heads against 32 keys.
[[kernel]] void gx_index_heads(const device bfloat* iq [[buffer(0)]], const device bfloat* iw [[buffer(1)]],
                              const device bfloat* keys [[buffer(2)]], device float* scores [[buffer(3)]],
                              constant gx_score_args& a [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint first = tg.x * 32;
  const uint last = a.p0 + row;
  if (first > last) return;
  threadgroup bfloat kt[32 * IX_PAD];
  threadgroup float dots[IX_HEADS][32];
  const uint tid = sg * 32 + lane;
  for (uint i = tid; i < 32 * (IX_DIM / 8); i += 64) {
    const uint k = i / (IX_DIM / 8), col = i % (IX_DIM / 8) * 8;
    *(threadgroup uint4*)(kt + k * IX_PAD + col) =
        *(const device uint4*)(keys + size_t(min(first + k,last)) * IX_DIM + col);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const short2 home = frag_home(ushort(lane));
  const device bfloat* qs = iq + size_t(row) * a.q_stride + sg * 16 * IX_DIM;
  frag<float> lo(0), hi(0);
  TF_UNROLL
  for (short col = 0; col < IX_DIM; col += 16) {
    frag<bfloat> q, k0, k1;
    frag_get(q, qs, IX_DIM, 0, col, home);
    frag_get_t(k0, (const threadgroup bfloat*)kt, IX_PAD, 0, col, home);
    frag_get_t(k1, (const threadgroup bfloat*)kt, IX_PAD, 16, col, home);
    mma_16x32<false,true>(lo, hi, q, k0, k1);
  }
  if (a.q_stride > IX_HEADS * IX_DIM) {
    // The first 64 rotated dimensions retain their BF16 rounding residual.
    const device bfloat* residual = iq + size_t(row) * a.q_stride + IX_HEADS * IX_DIM + sg * 16 * 64;
    frag<float> low0(0), low1(0);
    TF_UNROLL
    for (short col = 0; col < 64; col += 16) {
      frag<bfloat> q, k0, k1;
      frag_get(q, residual, 64, 0, col, home);
      frag_get_t(k0, (const threadgroup bfloat*)kt, IX_PAD, 0, col, home);
      frag_get_t(k1, (const threadgroup bfloat*)kt, IX_PAD, 16, col, home);
      mma_16x32<false,true>(low0, low1, q, k0, k1);
    }
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
      lo[e] += low0[e];
      hi[e] += low1[e];
    }
  }
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const uint head = sg * 16 + p_row(e,home);
    const uint col = p_col(e,home);
    dots[head][col] = lo[e];
    dots[head][col+16] = hi[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && first + lane <= last) {
    float sum = 0;
    for (uint head = 0; head < IX_HEADS; head++) {
      const float weight = float(iw[size_t(row) * a.w_stride + head]) * a.wscale;
      sum = fma(weight, max(dots[head][lane],0.0f), sum);
    }
    scores[size_t(row)*a.s_stride + first + lane] = sum;
  }
}

// Decode rows on the tensor units (glm_sparse_nax.metal's split and combine, 576-wide keys and queries): block b's
// unnormalized `span` list entries: po [rows,blocks,64,512], max pm, sum pl [rows,blocks,64]; grid (4,blocks,rows).
// meta: (width, key_length, span, position of row 0); a row lists min(width, its position + 1) keys.
[[kernel]] void gx_sparse_split(const device bfloat* ql [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
                                 const device int32_t* indices [[buffer(2)]], constant float& scale [[buffer(3)]],
                                 constant int4& meta [[buffer(4)]], device float* po [[buffer(5)]], device float* pm [[buffer(6)]],
                                 device float* pl [[buffer(7)]], uint s [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint3 grid [[threadgroups_per_grid]]) {
  threadgroup float partial[4][32][16];
  threadgroup int keyrow[BLOCK];
  const int key_length = meta.y, span = meta.z;
  const int row = int(tg.z), b = int(tg.y), blocks = int(grid.y), h0 = int(tg.x) * GROUP, d0 = int(s) * SLICE;
  const int width = min(meta.x, meta.w + row + 1);
  const short2 home = frag_home(ushort(lane));
  frag<bfloat> q[9];
  sparse_queries(q, ql + (long(row) * HEADS + h0) * KS, d0, s, home);
  frag<float> acc[4][2];
  float m[2], l[2];
  sparse_clear(acc, m, l);
  const int lo = b * span;
  sparse_pass<GLM_SPLIT_PROB_PARTS>(acc, m, l, q, keys, indices + long(row) * meta.x, lo, min(width, lo + span), key_length, scale, partial, keyrow, s, lane, home, d0);
  const long at = (long(row) * blocks + b) * HEADS + h0; // this block's first head
  TF_UNROLL
  for (short c = 0; c < 4; c++) {
    TF_UNROLL
    for (short j = 0; j < 2; j++) frag_put(acc[c][j], po + at * RANK + d0, RANK, 0, 32 * c + 16 * j, home);
  }
  if (s == 0 && home.x == 0) {
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      pm[at + home.y + 8 * h] = m[h];
      pl[at + home.y + 8 * h] = l[h];
    }
  }
}

template<int LOCAL, int TILES = 1, bool TRANSPOSE = false>
[[kernel]] void gx_local_split(const device bfloat* ql [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
                                 const device int32_t* indices [[buffer(2)]], constant float& scale [[buffer(3)]],
                                 constant int4& meta [[buffer(4)]], device float* po [[buffer(5)]], device float* pm [[buffer(6)]],
                                 device float* pl [[buffer(7)]], uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint3 grid [[threadgroups_per_grid]]) {
  threadgroup float partial[TILES][4][32][16];
  const uint tile = simd / 4, s = simd % 4;
  threadgroup int keyrow[TILES][BLOCK];
  const int key_length = meta.y, span = meta.z;
  const int row = int(tg.z), b = int(TRANSPOSE ? tg.x : tg.y), blocks = int(TRANSPOSE ? grid.x : grid.y), h0 = (int(TRANSPOSE ? tg.y : tg.x) * TILES + int(tile)) * GROUP, d0 = int(s) * SLICE;
  const int width = min(meta.x, meta.w + row + 1);
  const short2 home = frag_home(ushort(lane));
  frag<bfloat> q[9];
  sparse_queries(q, ql + (long(row) * HEADS + h0) * KS, d0, s, home);
  frag<float> acc[4][2];
  float m[2], l[2];
  sparse_clear(acc, m, l);
  const int lo = b * span;
  if (LOCAL & 4) keys += long(row) * meta.x * KS;
  sparse_pass<GLM_SPLIT_PROB_PARTS,LOCAL>(acc, m, l, q, keys, indices + long(row) * meta.x, lo, min(width, lo + span), key_length, scale, partial[tile], keyrow[tile], s, lane, home, d0);
  const long at = (long(row) * blocks + b) * HEADS + h0; // this block's first head
  TF_UNROLL
  for (short c = 0; c < 4; c++) {
    TF_UNROLL
    for (short j = 0; j < 2; j++) frag_put(acc[c][j], po + at * RANK + d0, RANK, 0, 32 * c + 16 * j, home);
  }
  if (s == 0 && home.x == 0) {
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      pm[at + home.y + 8 * h] = m[h];
      pl[at + home.y + 8 * h] = l[h];
    }
  }
}

template [[host_name("gx_local_split_1")]] [[kernel]] decltype(gx_local_split<1>) gx_local_split<1>;
template [[host_name("gx_local_split_2")]] [[kernel]] decltype(gx_local_split<2>) gx_local_split<2>;
template [[host_name("gx_local_split_3")]] [[kernel]] decltype(gx_local_split<3>) gx_local_split<3>;


// All 64 heads of a row use the same selected positions. Materialize those KV
// rows once so the split kernel can consume contiguous 576-element records.
kernel void gx_gather_selected(const device bfloat4* keys [[buffer(0)]],
        const device int* selected [[buffer(1)]], device bfloat4* packed [[buffer(2)]],
        uint2 p [[thread_position_in_grid]]) {
    const uint width = 2048, vectors = 576 / 4;
    const uint pos = p.x / vectors, row = p.y;
    packed[row * width * vectors + p.x] = keys[uint(selected[row * width + pos]) * vectors + p.x % vectors];
}
template [[host_name("gx_head_bank_1")]] [[kernel]] decltype(gx_local_split<0,2,0>) gx_local_split<0,2,0>;
template [[host_name("gx_head_bank_2")]] [[kernel]] decltype(gx_local_split<4,1,0>) gx_local_split<4,1,0>;
template [[host_name("gx_head_bank_3")]] [[kernel]] decltype(gx_local_split<4,2,0>) gx_local_split<4,2,0>;
template [[host_name("gx_head_bank_4")]] [[kernel]] decltype(gx_local_split<0,1,1>) gx_local_split<0,1,1>;
template [[host_name("gx_head_bank_5")]] [[kernel]] decltype(gx_local_split<0,2,1>) gx_local_split<0,2,1>;
template [[host_name("gx_head_bank_6")]] [[kernel]] decltype(gx_local_split<4,1,1>) gx_local_split<4,1,1>;

// Decode rows: heads' blocks merged in order, out [rows,64,512] bf16; grid (64 heads, rows), 128 threads x 4 dims.
[[kernel]] void gx_sparse_combine(const device float* po [[buffer(0)]], const device float* pm [[buffer(1)]],
                                   const device float* pl [[buffer(2)]], constant int& blocks [[buffer(3)]],
                                   device bfloat* out [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                                   uint2 tg [[threadgroup_position_in_grid]]) {
  const int head = int(tg.x), row = int(tg.y);
  const long first = long(row) * blocks * HEADS + head; // block 0's (row, head) entry; block b's is HEADS * b further
  float most = NO_SCORE;
  for (int b = 0; b < blocks; b++) most = max(most, pm[first + long(b) * HEADS]);
  float total = 0.0f;
  float4 o = float4(0.0f);
  for (int b = 0; b < blocks; b++) {
    const long at = first + long(b) * HEADS;
    const float f = fast::exp(pm[at] - most);
    total += pl[at] * f;
    o += *(const device float4*)(po + at * RANK + 4 * t) * f;
  }
  const float4 v = total == 0.0f ? float4(0.0f) : o / total;
  *(device bfloat4*)(out + (long(row) * HEADS + head) * RANK + 4 * t) = bfloat4(v);
}

// gx_sparse_combine with the head's unembed (glm_ax.metal's gx_heads_gemv, 4-bit groups of 64) fused: the merged
// 512 latent dims, rounded to bf16 as the unfused path stores them, stay in threadgroup memory; out [rows, 64, N]
// bf16. Grid (64 heads, rows), 256 threads; W/S/B a [64 * N, 512] affine matrix; meta (blocks, N, -, -).
[[kernel]] void gx_combine_unembed(const device float* po [[buffer(0)]], const device float* pm [[buffer(1)]],
                                   const device float* pl [[buffer(2)]], constant int4& meta [[buffer(3)]],
                                   const device uint* W [[buffer(4)]], const device bfloat* S [[buffer(5)]],
                                   const device bfloat* B [[buffer(6)]], device bfloat* out [[buffer(7)]],
                                   uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float ol[RANK];
  const int head = int(tg.x), row = int(tg.y), blocks = meta.x, N = meta.y;
  if (t < 128) {
    const long first = long(row) * blocks * HEADS + head;
    float most = NO_SCORE;
    for (int b = 0; b < blocks; b++) most = max(most, pm[first + long(b) * HEADS]);
    float total = 0.0f;
    float4 o = float4(0.0f);
    for (int b = 0; b < blocks; b++) {
      const long at = first + long(b) * HEADS;
      const float f = fast::exp(pm[at] - most);
      total += pl[at] * f;
      o += *(const device float4*)(po + at * RANK + 4 * t) * f;
    }
    const float4 v = float4(bfloat4(total == 0.0f ? float4(0.0f) : o / total));
    ol[4 * t] = v.x;
    ol[4 * t + 1] = v.y;
    ol[4 * t + 2] = v.z;
    ol[4 * t + 3] = v.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // gx_heads_gemv's sums, an output a simdgroup at a time (K = 512: 64 words, two a lane)
  // Several independent output-channel tiles per head occupy more M5 Ultra cores.
  const int tile = meta.z > 0 ? meta.z : N;
  const int first = int(tg.z) * tile;
  for (int n = first + int(sg); n < min(first + tile, N); n += 8) {
    const ulong r = ulong(head) * N + n;
    const device uint* wr = W + r * (RANK / 8);
    const device bfloat* sr = S + r * (RANK / 64);
    const device bfloat* br = B + r * (RANK / 64);
    float acc = 0.0f;
    for (uint i = 0; i < 2; ++i) {
      const uint wi = lane + 32 * i;
      const uint wv = wr[wi];
      const float sc = float(sr[wi / 8]), bi = float(br[wi / 8]);
      float dot = 0.0f, xs = 0.0f;
      for (uint j = 0; j < 8; ++j) {
        const float xv = ol[wi * 8 + j];
        dot = fma(float((wv >> (4 * j)) & 15u), xv, dot);
        xs += xv;
      }
      acc = fma(sc, dot, fma(bi, xs, acc));
    }
    acc = simd_sum(acc);
    if (lane == 0) out[(long(row) * HEADS + head) * N + n] = bfloat(acc);
  }
}


// A SIMD group computes all four 144-dimension slices, using the same four
// accumulators and reduction order as the normal score-fragment exchange.
template<bool PROBS, bool PROMPT=false,bool TRANSPOSE=false, bool NEIGHBOR=false>
[[kernel]] void gx_scores_by_key(const device bfloat* queries [[buffer(0)]],
        const device bfloat* keys [[buffer(1)]], const device int* list [[buffer(2)]],
        constant float& scale [[buffer(3)]], device float* scores [[buffer(4)]], constant uint& chunks_per_span [[buffer(5)]],
        const device bfloat* packed [[buffer(6)]], const device uint* counts [[buffer(7)]],
        const device int* ranks [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint simd [[simdgroup_index_in_threadgroup]], uint3 grid [[threadgroups_per_grid]]) {
    if constexpr (NEIGHBOR) {
        const uint group = tg.z / 16;
        if (counts[group] <= 4096) {
            keys = packed + size_t(group) * 4096 * KS;
            list = ranks;
        }
    }
    const uint chunk = tg.x * 4 + simd;
    const uint row = tg.z, head_tile = tg.y;
    const short2 home = frag_home(ushort(lane));
    // Prompt groups index a local query row. Its causal key limit is absolute.
    const uint position = PROMPT ? chunks_per_span - grid.z + row : row;
    if (PROMPT && chunk * 32 > position) return;
    const uint j = chunk * 32 + lane;
    const int key = (!PROMPT || j <= position) ? list[row * 2048 + j] : -1;
    // In prompt mode buffer 5 supplies the cache length.
    const int own = (!PROMPT || (key >= 0 && uint(key) < chunks_per_span)) ? key : -1;
    threadgroup int unused[BLOCK];
    frag<bfloat> ignored[2][8];
    float values[16];
    for (uint slice = 0; slice < 4; ++slice) {
        frag<bfloat> q[9];
        sparse_queries(q, queries + (row * 64 + head_tile * 16) * KS, slice * SLICE, slice, home);
        frag<float> a = frag<float>(0), b = frag<float>(0);
        gx_qk_slice<1>(a, b, q, keys, unused, own, chunk * 32, slice, home, slice * SLICE, ignored);
        TF_UNROLL
        for (short i = 0; i < 16; ++i) {
            const float part = i < 8 ? a[i] : b[i - 8];
            values[i] = slice == 0 ? part : values[i] + part;
        }
    }
    const uint record_index = (((row * 4 + head_tile) * 64 + chunk) * 32 + lane);
    device float* dest = scores + record_index * (PROBS ? 22 : 16);
    TF_UNROLL
    for (short i = 0; i < 16; ++i) values[i] *= scale;
    if (!PROBS) {
        TF_UNROLL
        for (short i = 0; i < 16; ++i) {
            const ushort k = ushort((i < 8 ? 0 : 16) + p_col(i & 7,home));
            const float value = (!PROMPT || simd_shuffle(own,k) >= 0) ? values[i] : NO_SCORE;
            if (TRANSPOSE) scores[(record_index-lane)*16 + i*32+lane]=value; else dest[i]=value;
        }
        return;
    }
    // One workgroup covers four adjacent chunks. Each span has two or four.
    threadgroup float maxima[4][16];
    TF_UNROLL
    for (short h = 0; h < 2; ++h) {
        float v = NO_SCORE;
        TF_UNROLL
        for (short j = 0; j < 4; ++j) v = max(v, max(values[4*h+j], values[8+4*h+j]));
        const float local_max = row_max(v);
        if (home.x == 0) maxima[simd][home.y + 8*h] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = simd - simd % chunks_per_span;
    float running_max[2], sum[2] = {0, 0};
    TF_UNROLL
    for (short h = 0; h < 2; ++h) {
        const short head = home.y + 8*h;
        float prev = NO_SCORE;
        for (uint t = first; t < simd; ++t) prev = max(prev, maxima[t][head]);
        running_max[h] = max(prev, maxima[simd][head]);
        dest[16+h] = fast::exp(prev - running_max[h]);
        dest[20+h] = running_max[h];
    }
    TF_UNROLL
    for (short i = 0; i < 16; ++i) {
        const short h = (i & 7) >> 2;
        const float prob = fast::exp(values[i] - running_max[h]);
        sum[h] += prob;
        const bfloat high = bfloat(prob);
        ((device uint*)dest)[i] = as_type<uint>(bfloat2(high, bfloat(prob - float(high))));
    }
    TF_UNROLL
    for (short h = 0; h < 2; ++h) dest[18+h] = row_sum(sum[h]);
}
template [[host_name("gx_prompt_transposed_scores")]] [[kernel]] decltype(gx_scores_by_key<false,true,true>) gx_scores_by_key<false,true,true>;
template [[host_name("gx_prompt_scores")]] [[kernel]] decltype(gx_scores_by_key<false,true>) gx_scores_by_key<false,true>;
template [[host_name("gx_scores_by_key")]] [[kernel]] decltype(gx_scores_by_key<false>) gx_scores_by_key<false>;
template [[host_name("gx_probs_by_key")]] [[kernel]] decltype(gx_scores_by_key<true>) gx_scores_by_key<true>;
template<int SIMDS, bool PROBS=false>
[[kernel]] void gx_values_from_scores(const device bfloat* ql [[buffer(0)]], const device bfloat* keys [[buffer(1)]],
                                 const device int32_t* indices [[buffer(2)]], constant float& scale [[buffer(3)]],
                                 constant int4& meta [[buffer(4)]], device float* po [[buffer(5)]], device float* pm [[buffer(6)]],
                                 device float* pl [[buffer(7)]], const device float* scores [[buffer(8)]], uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint3 grid [[threadgroups_per_grid]]) {
  threadgroup float partial[4][32][16];
  threadgroup int keyrow[BLOCK];
  const uint sub = tg.x % (4 / SIMDS), s = sub * SIMDS + simd;
  const int row = tg.z, b = tg.y, blocks = grid.y, tile = tg.x / (4 / SIMDS);
  const int h0 = tile * GROUP, d0 = int(s) * SLICE;
  const int key_length = meta.y, span = meta.z;
  const int width = min(meta.x, meta.w + row + 1);
  const short2 home = frag_home(ushort(lane));
  frag<bfloat> q[9];

  frag<float> acc[4][2];
  float m[2], l[2];
  sparse_clear(acc, m, l);
  const int lo = b * span;
  const device float* block_scores = scores + (row * 4 + tile) * 64 * 32 * (PROBS ? 22 : 16);
  sparse_pass<PROBS ? 2 : GLM_SPLIT_PROB_PARTS,PROBS ? 25 : 9>(acc, m, l, q, keys, indices + long(row) * meta.x,
      lo, min(width, lo + span), key_length, scale, partial, keyrow, s, lane, home, d0, block_scores);
  const long at = (long(row) * blocks + b) * HEADS + h0; // this block's first head
  TF_UNROLL
  for (short c = 0; c < 4; c++) {
    TF_UNROLL
    for (short j = 0; j < 2; j++) frag_put(acc[c][j], po + at * RANK + d0, RANK, 0, 32 * c + 16 * j, home);
  }
  if (s == 0 && home.x == 0) {
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      pm[at + home.y + 8 * h] = m[h];
      pl[at + home.y + 8 * h] = l[h];
    }
  }
}

template [[host_name("gx_values_1")]] [[kernel]] decltype(gx_values_from_scores<1>) gx_values_from_scores<1>;
template [[host_name("gx_values_2")]] [[kernel]] decltype(gx_values_from_scores<2>) gx_values_from_scores<2>;
template [[host_name("gx_values_4")]] [[kernel]] decltype(gx_values_from_scores<4>) gx_values_from_scores<4>;

template [[host_name("gx_probs_values_1")]] [[kernel]] decltype(gx_values_from_scores<1,true>) gx_values_from_scores<1,true>;
template [[host_name("gx_probs_values_2")]] [[kernel]] decltype(gx_values_from_scores<2,true>) gx_values_from_scores<2,true>;
template [[host_name("gx_probs_values_4")]] [[kernel]] decltype(gx_values_from_scores<4,true>) gx_values_from_scores<4,true>;

template [[host_name("gx_neighbor_scores")]] [[kernel]] decltype(gx_scores_by_key<false,true,false,true>) gx_scores_by_key<false,true,false,true>;
template [[host_name("gx_neighbor_values")]] [[kernel]] decltype(gx_prompt_values_impl<true,true,false,true,true>) gx_prompt_values_impl<true,true,false,true,true>;

// Build one ordered union per 16 consecutive queries. Dense unions over the
// cap keep their original gather path. The rank map never changes row order.
kernel void gx_neighbor_map(const device int* lists [[buffer(0)]], device uint* counts [[buffer(1)]],
        device uint* unique [[buffer(2)]], device int* ranks [[buffer(3)]], constant uint2& shape [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint memberships[2048];
    threadgroup uint offsets[2048], waves[8];
    const uint first = 16 * group, end = min(first + 16, shape.x);
    const uint words = (shape.y + end + 31) / 32;
    for (uint w = tid; w < words; w += 256)
        atomic_store_explicit(&memberships[w], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = first; r < end; ++r) {
        const uint valid = min(2048u, shape.y + r + 1);
        for (uint j = tid; j < valid; j += 256) {
            const uint key = uint(lists[r * 2048 + j]);
            if (key <= shape.y + r)
                atomic_fetch_or_explicit(&memberships[key / 32], 1u << (key % 32), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0;
    for (uint base = 0; base < words; base += 256) {
        const uint w = base + tid;
        const uint n = w < words ? popcount(atomic_load_explicit(&memberships[w], memory_order_relaxed)) : 0;
        const uint prefix = simd_prefix_exclusive_sum(n);
        if (lane == 31) waves[sg] = prefix + n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint wave = lane < 8 ? waves[lane] : 0u;
        const uint wave_prefix = simd_prefix_exclusive_sum(wave);
        const uint before_wave = simd_shuffle(wave_prefix, ushort(sg));
        if (w < words) offsets[w] = total + before_wave + prefix;
        total += simd_sum(wave);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) counts[group] = total;
    if (total > 4096) return;
    for (uint w = tid; w < words; w += 256) {
        uint bits = atomic_load_explicit(&memberships[w], memory_order_relaxed);
        uint at = offsets[w];
        while (bits) {
            unique[group * 4096 + at++] = w * 32 + ctz(bits);
            bits &= bits - 1u;
        }
    }
    for (uint r = first; r < end; ++r) {
        for (uint j = tid; j < 2048; j += 256) {
            const uint key = uint(lists[r * 2048 + j]);
            int rank = -1;
            if (j <= shape.y + r && key <= shape.y + r) {
                const uint word = key / 32;
                const uint mask = (1u << (key % 32)) - 1u;
                rank = int(offsets[word] + popcount(atomic_load_explicit(&memberships[word], memory_order_relaxed) & mask));
            }
            ranks[r * 2048 + j] = rank;
        }
    }
}

kernel void gx_neighbor_gather(const device uint4* kv [[buffer(0)]], const device uint* counts [[buffer(1)]],
        const device uint* unique [[buffer(2)]], device uint4* packed [[buffer(3)]],
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = group.x * 4 + sg;
    const uint count = counts[group.y];
    if (count > 4096 || slot >= count) return;
    const uint dest = group.y * 4096 + slot;
    const uint key = unique[dest];
    for (uint j = lane; j < 72; j += 32) packed[dest * 72 + j] = kv[size_t(key) * 72 + j];
}

// Find a descending rank in an unsigned-byte histogram. The selected byte and
// remaining rank are shared by the row. The caller supplies the barriers.
inline void gx_filter_digit(threadgroup atomic_uint* hist, uint need, threadgroup uint* chosen,
                            uint sg, uint lane) {
  if (sg != 0) return;
  const uint first = 255 - 8*lane;
  uint counts[8], sum = 0;
  for (uint j = 0; j < 8; ++j) {
    counts[j] = atomic_load_explicit(hist + first - j, memory_order_relaxed);
    sum += counts[j];
  }
  uint prior = simd_prefix_exclusive_sum(sum);
  if (prior < need && need <= prior + sum) {
    for (uint j = 0; j < 8; ++j) {
      if (prior + counts[j] >= need) {
        chosen[0] = first - j;
        chosen[1] = need - prior;
        return;
      }
      prior += counts[j];
    }
  }
}

[[kernel]] void gx_filter_cutoff(const device float* samples [[buffer(0)]], device uint* work [[buffer(1)]],
    constant gx_filter_plan& p [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[256];
  threadgroup uint chosen[2];
  const uint n = (p.p0+r)/16+1;
  uint prefix = 0, mask = 0, need = min(n > 4096u ? 176u : 160u, n);
  for (int shift=24; shift>=0; shift-=8) {
    atomic_store_explicit(hist+t, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=t; i<n; i+=256) {
      const uint key = gx_filter_order(samples[size_t(r)*p.sample_pitch+i]);
      if ((key&mask)==prefix)
        atomic_fetch_add_explicit(hist+((key>>shift)&255), 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gx_filter_digit(hist, need, chosen, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= chosen[0]<<shift;
    mask |= 255u<<shift;
    need = chosen[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t==0) {
    // Exercise both complete rescore paths on each audited panel.
    work[p.cut+r] = p.audit && r<2 ? (r==0 ? 0u : 0xffffffffu) : prefix;
    work[p.count+r] = 0;
  }
}

inline uint gx_filter_group_prefix(uint value, threadgroup uint* sums, uint sg, uint lane) {
  const uint local = simd_prefix_exclusive_sum(value);
  if (lane==31) sums[sg]=local+value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint group_prefix=simd_prefix_exclusive_sum(sums[lane]);
  return simd_shuffle(group_prefix,ushort(sg))+local;
}

// Keep the lowest 'limit' set bits, implementing the original lower-ID tie rule.
inline uint gx_filter_first(uint value, uint limit) {
  if (popcount(value) <= limit) return value;
  uint rest=value;
  for (uint i=0; i<limit; ++i) rest &= rest-1;
  return value ^ rest;
}

[[kernel]] void gx_filter_rank(device uint* work [[buffer(0)]], const device uint4* rows [[buffer(1)]],
    device atomic_uint* stats [[buffer(2)]], constant gx_filter_plan& p [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n=work[p.count+r];
  const bool good=n>=2048 && n<=4096;
  if (t==0) {
    uint4 shadow=rows[r];
    if (good) shadow.y=0;
    ((device uint4*)(work+p.slow_rows))[r]=shadow;
    atomic_fetch_add_explicit(stats+(good?0:(n<2048?1:2)),1u,memory_order_relaxed);
  }
  if (!good) return;
  threadgroup atomic_uint hist[256];
  threadgroup uint keys_tg[2048];
  threadgroup uint chosen[2], group_counts[32];
  const device uint2* pairs=(const device uint2*)(work+p.pairs)+size_t(r)*4096;
  uint2 candidates[4];
  for (uint j=0; j<4; ++j) {
    const uint i=t+1024*j;
    candidates[j]=i<n ? pairs[i] : uint2(0);
  }
  uint prefix=0, mask=0, need=2048;
  for (int shift=24; shift>=0; shift-=8) {
    if (t<256) atomic_store_explicit(hist+t,0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=0; j<4; ++j) {
      const uint key=candidates[j].x;
      if (t+1024*j<n && (key&mask)==prefix)
        atomic_fetch_add_explicit(hist+((key>>shift)&255),1u,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gx_filter_digit(hist,need,chosen,sg,lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= chosen[0]<<shift;
    mask |= 255u<<shift;
    need=chosen[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Exact lower-ID tie-breaking for arbitrary context lengths (no 64K bitset limit):
  // candidates[j].y is ~key_id, so largest candidates[j].y == smallest key_id.
  uint mine_eq = 0;
  for (uint j=0; j<4; ++j) mine_eq += uint(t+1024*j<n && candidates[j].x==prefix);
  const uint prior_eq = gx_filter_group_prefix(mine_eq, group_counts, sg, lane);
  if (t == 1023) chosen[0] = prior_eq + mine_eq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total_eq = chosen[0];
  uint k_prefix = 0u;
  if (total_eq > need) {
    uint k_mask = 0u, k_need = need;
    for (int shift=24; shift>=0; shift-=8) {
      if (t<256) atomic_store_explicit(hist+t,0u,memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j=0; j<4; ++j) {
        if (t+1024*j<n && candidates[j].x==prefix && (candidates[j].y & k_mask)==k_prefix)
          atomic_fetch_add_explicit(hist+((candidates[j].y>>shift)&255),1u,memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gx_filter_digit(hist,k_need,chosen,sg,lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      k_prefix |= chosen[0]<<shift;
      k_mask |= 255u<<shift;
      k_need = chosen[1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  bool take[4];
  uint mine = 0;
  for (uint j=0; j<4; ++j) {
    const uint i = t+1024*j;
    take[j] = i<n && (candidates[j].x>prefix || (candidates[j].x==prefix && candidates[j].y>=k_prefix));
    mine += uint(take[j]);
  }
  uint dest = gx_filter_group_prefix(mine, group_counts, sg, lane);
  for (uint j=0; j<4; ++j) {
    if (take[j] && dest < 2048u) keys_tg[dest++] = ~candidates[j].y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint size = 2; size <= 2048; size <<= 1) {
    for (uint stride = size >> 1; stride > 0; stride >>= 1) {
      const uint pos = (t & ~(stride - 1u)) * 2u + (t & (stride - 1u));
      const uint partner = pos + stride;
      const uint a = keys_tg[pos], b = keys_tg[partner];
      const bool asc = (pos & size) == 0u;
      if ((a > b) == asc) { keys_tg[pos] = b; keys_tg[partner] = a; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  device uint* out=work+p.fast_ids+size_t(r)*2048;
  out[t] = keys_tg[t];
  out[t + 1024] = keys_tg[t + 1024];
}

[[kernel]] void gx_filter_retry_flags(device uint* work [[buffer(0)]], constant gx_filter_plan& p [[buffer(1)]],
    uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  bool retry=false;
  for (uint r=g*64+lane; r<min(p.rows,(g+1)*64); r+=32) {
    const uint n=work[p.count+r];
    retry |= n<2048 || n>4096;
  }
  const bool any_retry=simd_any(retry);
  if (lane==0) work[p.retry+g]=uint(any_retry);
}

template<bool CHECK>
[[kernel]] void gx_filter_publish_impl(device uint* work [[buffer(0)]], device uint4* rows [[buffer(1)]],
    device uint* lists [[buffer(2)]], device atomic_uint* stats [[buffer(3)]], constant gx_filter_plan& p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint n=work[p.count+r];
  const bool good=n>=2048 && n<=4096;
  device uint* expected=work+p.fast_ids+size_t(r)*2048;
  device uint* out=lists+rows[r].z;
  for (uint i=t; i<2048; i+=256) {
    if constexpr (CHECK) {
      if (out[i]!=expected[i]) atomic_fetch_add_explicit(stats+4,1u,memory_order_relaxed);
    } else if (good) out[i]=expected[i];
    else if (p.audit) expected[i]=out[i];
  }
  if (t==0) {
    if constexpr (CHECK) atomic_fetch_add_explicit(stats+3,1u,memory_order_relaxed);
    else rows[r].w=2048;
  }
}
template [[host_name("gx_filter_publish")]] [[kernel]] decltype(gx_filter_publish_impl<false>) gx_filter_publish_impl<false>;
template [[host_name("gx_filter_check")]] [[kernel]] decltype(gx_filter_publish_impl<true>) gx_filter_publish_impl<true>;
