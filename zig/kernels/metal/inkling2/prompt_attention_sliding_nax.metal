
struct InkSlidingPromptNaxArgs { uint heads, kv_heads, ring, window, chunk, c0, chunks; float scale; };

// Metal 4.1 NAX sliding-window prompt attention: 128 (row, head) pairs per 256-thread TG.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_attn_sliding_prompt_nax(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]],
    const device bfloat* proj [[buffer(4)]], const device InkPromptSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    constant InkSlidingPromptNaxArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint t [[thread_index_in_threadgroup]]) {
#ifdef TF_SIMD_FRAGS
  threadgroup bfloat ks[KEYS * D], vs[KEYS * D];
#endif
  const InkPromptSeg s = segs[0];
  const uint group = a.heads / a.kv_heads, total = uint(s.n) * group, m0 = tg.x * PAIRS;
  if (m0 >= total) return;
  const uint kvh = tg.y, c = a.c0 + tg.z, b_lo = c * a.chunk;
  const uint tile_first_pos = uint(s.p0) + m0 / group;
  const uint tile_hi = uint(s.p0) + min(m0 + PAIRS - 1, total - 1) / group;
  const uint tg_k_lo = (a.window && tile_first_pos + 1 > a.window) ? (tile_first_pos + 1 - a.window) : 0;
  if (b_lo > tile_hi || b_lo + a.chunk <= tg_k_lo) return;
  const uint k_hi = min(b_lo + a.chunk - 1, tile_hi), m = m0 + 16 * sg;
  const uint k_start = b_lo + ((max(b_lo, tg_k_lo) - b_lo) / KEYS) * KEYS;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint row_a = m + uint(home.y), row_b = row_a + 8;
  const uint pair_a = min(row_a, total - 1), pair_b = min(row_b, total - 1);
  const device bfloat* qb0 = q + ink_prompt_rh(s, a.heads, group, kvh, pair_a) * D;
  const device bfloat* qb1 = q + ink_prompt_rh(s, a.heads, group, kvh, pair_b) * D;
  const size_t hb = s.off + size_t(kvh) * a.ring * D;
  tfp::frag<float> acc[8];
  for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
  size_t slot[2];
  size_t ml_slot[2];
  bool stored[2];
  uint row_k_lo_arr[2], row_pos_arr[2];
  for (uint h = 0; h < 2; ++h) {
    const uint row = m + uint(home.y) + 8 * h;
    const uint clamped = min(row, total - 1);
    const uint pos = uint(s.p0) + clamped / group;
    const uint k_lo = (a.window && pos + 1 > a.window) ? (pos + 1 - a.window) : 0;
    const uint row_first = a.window ? k_lo / a.chunk : a.c0;
    row_k_lo_arr[h] = k_lo;
    row_pos_arr[h] = pos;
    stored[h] = row < total && c >= row_first && c <= pos / a.chunk;
    const size_t prow = ink_prompt_rh(s, a.heads, group, kvh, clamped);
    const size_t s_idx = prow * a.chunks + (stored[h] ? size_t(c - row_first) : 0);
    ml_slot[h] = s_idx;
    slot[h] = s_idx * D + uint(home.x);
  }
  const uint sg_pos_lo = uint(s.p0) + min(m, total - 1) / group;
  const uint sg_pos_hi = uint(s.p0) + min(m + 15, total - 1) / group;
  const uint sg_k_lo = (a.window && sg_pos_lo + 1 > a.window) ? (sg_pos_lo + 1 - a.window) : 0;
  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
  for (uint kt = k_start; kt <= k_hi; kt += KEYS) {
    const uint tile_end = min(kt + KEYS, k_hi + 1);
#ifdef TF_SIMD_FRAGS
    for (uint e = t; e < KEYS * D; e += 256) {
      const uint key = e / D, col = e % D, kp = kt + key;
      const bool live = kp < tile_end;
      const size_t at = hb + size_t((live ? kp : kt) % a.ring) * D + col;
      ks[e] = live ? kc[at] : bfloat(0);
      vs[e] = live ? vc[at] : bfloat(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    const device bfloat* tile_k = kc + hb + size_t(kt % a.ring) * D;
    const device bfloat* tile_v = vc + hb + size_t(kt % a.ring) * D;
    const int keys = int(tile_end - kt);
#endif
    if (m < total && kt <= sg_pos_hi && tile_end > sg_k_lo) {
      tfp::frag<float> score[4] = {tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0)};
      for (uint d = 0; d < 8; ++d) {
        tfp::frag<bfloat> qa, kb0, kb1, kb2, kb3;
#ifdef TF_SIMD_FRAGS
        tfp::frag_get_rows(qa, qb0, qb1, 16 * d, home, row_a < total, row_b < total);
        tfp::frag_get_t(kb0, ks, D, 0, 16 * d, home);
        tfp::frag_get_t(kb1, ks, D, 16, 16 * d, home);
        tfp::frag_get_t(kb2, ks, D, 32, 16 * d, home);
        tfp::frag_get_t(kb3, ks, D, 48, 16 * d, home);
#else
        ink_rows_get(qa, qb0, qb1, 16 * d + home.x, row_a < total, row_b < total);
        ink_tile_get(kb0, tile_k, 0, 16 * d, home, keys);
        ink_tile_get(kb1, tile_k, 16, 16 * d, home, keys);
        ink_tile_get(kb2, tile_k, 32, 16 * d, home, keys);
        ink_tile_get(kb3, tile_k, 48, 16 * d, home, keys);
#endif
        tfp::mma_16x32<false, true>(score[0], score[1], qa, kb0, kb1);
        tfp::mma_16x32<false, true>(score[2], score[3], qa, kb2, kb3);
      }
      float peak[2] = {top[0], top[1]};
      for (uint h = 0; h < 2; ++h) {
        const uint row = m + uint(home.y) + 8 * h;
        const bool row_live = stored[h];
        const uint pos = row_pos_arr[h];
        const uint k_lo = row_k_lo_arr[h];
        const uint rk_lo = max(kt, max(b_lo, k_lo));
        const uint rk_hi = min(kt + KEYS - 1, min(pos, b_lo + a.chunk - 1));
        const bool row_needs_rel = row_live && rk_lo <= rk_hi && (pos - rk_hi) < EXTENT;
        float r[REL];
        if (row_needs_rel) {
          const size_t prow = ink_prompt_rh(s, a.heads, group, kvh, row);
          TF_UNROLL
          for (uint j = 0; j < REL; ++j) r[j] = float(rel[prow * REL + j]);
        }
        for (uint f = 0; f < 4; ++f) for (uint ce = 0; ce < 4; ++ce) {
          const uint e = 4 * h + ce, col = uint(home.x) + TF_COL(e), kp = kt + 16 * f + col;
          const bool live = row_live && kp <= pos && kp >= k_lo && kp >= b_lo && kp < b_lo + a.chunk;
          float bias = 0.0f;
          if (live && (pos - kp) < EXTENT) {
            const uint distance = pos - kp;
            float acc_b = 0.0f;
            TF_UNROLL
            for (uint j = 0; j < REL; ++j) acc_b += r[j] * float(proj[j * EXTENT + distance]);
            bias = float(bfloat(acc_b));
          }
          score[f][e] = live ? (score[f][e] * a.scale + bias) * LOG2E : -INFINITY;
        }
      }
      ink_rows(score, peak, true);
      float keep[2];
      for (uint h = 0; h < 2; ++h) {
        const float mu = peak[h] == -INFINITY ? 0.0f : peak[h];
        keep[h] = precise::exp2(top[h] - mu);
        top[h] = peak[h]; mass[h] *= keep[h];
      }
      tfp::frag<bfloat> p[4];
      for (uint f = 0; f < 4; ++f) for (uint e = 0; e < 8; ++e) {
        const float mu = peak[e >> 2] == -INFINITY ? 0.0f : peak[e >> 2];
        p[f][e] = bfloat(precise::exp2(score[f][e] - mu));
      }
      tfp::frag<float> rounded[4];
      for (uint f = 0; f < 4; ++f) for (uint e = 0; e < 8; ++e) rounded[f][e] = float(p[f][e]);
      ink_rows(rounded, mass, false);
      for (uint d = 0; d < 8; ++d) for (uint e = 0; e < 8; ++e) acc[d][e] *= keep[e >> 2];
      for (uint f = 0; f < 4; ++f) for (uint d = 0; d < 8; d += 2) {
        tfp::frag<bfloat> v0, v1;
#ifdef TF_SIMD_FRAGS
        tfp::frag_get(v0, vs, D, 16 * f, 16 * d, home);
        tfp::frag_get(v1, vs, D, 16 * f, 16 * d + 16, home);
#else
        ink_tile_get(v0, tile_v, 16 * f, 16 * d, home, keys);
        ink_tile_get(v1, tile_v, 16 * f, 16 * d + 16, home, keys);
#endif
        tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
      }
    }
#ifdef TF_SIMD_FRAGS
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  }
  if (m >= total) return;
  for (uint h = 0; h < 2; ++h) {
    if (!stored[h]) continue;
    for (uint d = 0; d < 8; ++d) for (uint e = 4 * h; e < 4 * h + 4; ++e) {
      part_o[slot[h] + 16 * d + TF_COL(e)] = acc[d][e];
    }
    if (home.x == 0) part_ml[ml_slot[h]] = float2(top[h], mass[h]);
  }
}
