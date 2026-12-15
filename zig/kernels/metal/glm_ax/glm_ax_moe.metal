
// ---------------------------------------------------------------------------------------------------------------
// GLM-5.3's fused decode MoE on core/row_projection.metal's row reduction (tf_rp_rows, appended to that source):
// each simdgroup takes 4 output rows with the input read 16 values a lane, 512 at a time, exactly as the core's
// row kernels do, so every value is the unfused path's (bit for bit), in two launches for a row's nine experts
// (its eight picks, then the shared one) instead of seven. MLX affine 4-bit, groups of 64.
constant constexpr int GXH = 6144, GXI = 2048, GXGS = 64;

struct gx_moe_rows_args {
  uint rows, topk, slots, pad0; // slots = topk + 1 a row
};

// act[slot][n] = bf16(silu(bf16(gate . x)) * bf16(up . x)) as gx_swiglu rounds it; slot = row * slots + k, k = topk
// the shared expert (its gate rows then its up rows stacked in SW). Grid (GXI / 8, rows * slots), 2 simdgroups.
[[kernel]] void gx_moe_gu_rows(const device bfloat* X [[buffer(0)]], const device int* pick [[buffer(1)]],
                               const device uint32_t* GW [[buffer(2)]], const device bfloat* GSC [[buffer(3)]], const device bfloat* GBI [[buffer(4)]],
                               const device uint32_t* UW [[buffer(5)]], const device bfloat* USC [[buffer(6)]], const device bfloat* UBI [[buffer(7)]],
                               const device uint32_t* SW [[buffer(8)]], const device bfloat* SSC [[buffer(9)]], const device bfloat* SBI [[buffer(10)]],
                               constant gx_moe_rows_args& a [[buffer(11)]], device bfloat* act [[buffer(12)]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint3 tg [[threadgroup_position_in_grid]]) {
  const int row0 = (int(tg.x) * 2 + int(sg)) * 4;
  if (row0 >= GXI) return;
  const uint slot = tg.y, r = slot / a.slots, k = slot % a.slots;
  const device bfloat* x = X + size_t(r) * GXH;
  const size_t KB = GXH * 4 / 8, KG = GXH / GXGS;
  size_t ga, ua;
  const device uint32_t *gwb, *uwb;
  const device bfloat *gs, *gb, *us, *ub;
  if (k < a.topk) {
    ga = ua = size_t(pick[r * a.topk + k]) * GXI + size_t(row0);
    gwb = GW; gs = GSC; gb = GBI; uwb = UW; us = USC; ub = UBI;
  } else {
    ga = size_t(row0);
    ua = size_t(GXI + row0);
    gwb = uwb = SW; gs = us = SSC; gb = ub = SBI;
  }
  float g[1][4], u[1][4];
  tf_rp_rows<4, 1, 4, false>((const device uint8_t*)gwb + ga * KB, gs + ga * KG, gb + ga * KG, x, GXH, GXGS, lane, g);
  tf_rp_rows<4, 1, 4, false>((const device uint8_t*)uwb + ua * KB, us + ua * KG, ub + ua * KG, x, GXH, GXGS, lane, u);
  if (lane == 0)
    for (int j = 0; j < 4; j++) {
      const float gr = float(bfloat(g[0][j])), ur = float(bfloat(u[0][j]));
      act[size_t(slot) * GXI + row0 + j] = bfloat(precise::divide(gr, 1.0f + precise::exp(-gr)) * ur);
    }
}

// The nine experts' down: Y[row * topk + k] for the picks (the routed sum reads them in pick order), shared_y[row] for
// the shared one. Grid (GXH / 8, rows * slots), 2 simdgroups.
[[kernel]] void gx_moe_down_rows(const device bfloat* act [[buffer(0)]], const device int* pick [[buffer(1)]],
                                 const device uint32_t* DW [[buffer(2)]], const device bfloat* DSC [[buffer(3)]], const device bfloat* DBI [[buffer(4)]],
                                 const device uint32_t* SW [[buffer(5)]], const device bfloat* SSC [[buffer(6)]], const device bfloat* SBI [[buffer(7)]],
                                 constant gx_moe_rows_args& a [[buffer(8)]], device bfloat* Y [[buffer(9)]], device bfloat* shared_y [[buffer(10)]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint3 tg [[threadgroup_position_in_grid]]) {
  const int row0 = (int(tg.x) * 2 + int(sg)) * 4;
  if (row0 >= GXH) return;
  const uint slot = tg.y, r = slot / a.slots, k = slot % a.slots;
  const device bfloat* x = act + size_t(slot) * GXI;
  const size_t KB = GXI * 4 / 8, KG = GXI / GXGS;
  const bool routed = k < a.topk;
  const size_t at = routed ? size_t(pick[r * a.topk + k]) * GXH + size_t(row0) : size_t(row0);
  const device uint32_t* wb = routed ? DW : SW;
  const device bfloat* sc = routed ? DSC : SSC;
  const device bfloat* bi = routed ? DBI : SBI;
  float y[1][4];
  tf_rp_rows<4, 1, 4, false>((const device uint8_t*)wb + at * KB, sc + at * KG, bi + at * KG, x, GXI, GXGS, lane, y);
  if (lane == 0) {
    device bfloat* out = routed ? Y + (size_t(r) * a.topk + k) * GXH : shared_y + size_t(r) * GXH;
    for (int j = 0; j < 4; j++) out[row0 + j] = bfloat(y[0][j]);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// The same two launches by expert for verify windows (1-16 rows): one threadgroup row a distinct routed expert of
// the window (the route's list: ids ascending, each with its member picks), the last the shared expert (every row).
// A simdgroup reads its 4 weight rows once for two member rows at a time (tf_rp_rows_at with MB 2), so an expert two
// rows picked, and the shared expert, are read once for both. act and Y keep the per-pick layout (slot r * topk + k;
// the shared expert's rows after the picks in act, in shared_y).
constant constexpr int GXMAXR = 16; // the route's member stride (its TF_MAXR)

struct gx_moe_set_args {
  uint rows, topk, cap, pad0; // cap: the grid's routed rows (min(rows * topk, experts)); the shared one after them
};

// A distinct expert's (or the shared expert's) member rows: their pick slots (out) and x rows; the count.
inline int gx_members(uint u, constant gx_moe_set_args& a, const device int* lcount, const device int* lmem,
                      thread int* slot, thread int* xrow, thread bool* shared) {
  *shared = u == a.cap;
  if (*shared) {
    for (uint r = 0; r < a.rows; r++) slot[r] = int(a.rows * a.topk + r), xrow[r] = int(r);
    return int(a.rows);
  }
  if (int(u) >= lcount[0]) return 0;
  int n = 0;
  for (int j = 0; j < GXMAXR; j++) {
    const int m = lmem[int(u) * GXMAXR + j];
    if (m < 0) break;
    slot[n] = m;
    xrow[n] = m / int(a.topk);
    n++;
  }
  return n;
}

[[kernel]] void gx_moe_gu_set(const device bfloat* X [[buffer(0)]], const device int* lids [[buffer(1)]],
                              const device int* lmem [[buffer(2)]], const device int* lcount [[buffer(3)]],
                              const device uint32_t* GW [[buffer(4)]], const device bfloat* GSC [[buffer(5)]], const device bfloat* GBI [[buffer(6)]],
                              const device uint32_t* UW [[buffer(7)]], const device bfloat* USC [[buffer(8)]], const device bfloat* UBI [[buffer(9)]],
                              const device uint32_t* SW [[buffer(10)]], const device bfloat* SSC [[buffer(11)]], const device bfloat* SBI [[buffer(12)]],
                              constant gx_moe_set_args& a [[buffer(13)]], device bfloat* act [[buffer(14)]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint3 tg [[threadgroup_position_in_grid]]) {
  const int row0 = (int(tg.x) * 2 + int(sg)) * 4;
  if (row0 >= GXI) return;
  int slot[GXMAXR], xrow[GXMAXR];
  bool shared;
  const int n = gx_members(tg.y, a, lcount, lmem, slot, xrow, &shared);
  if (n == 0) return;
  const size_t KB = GXH * 4 / 8, KG = GXH / GXGS;
  const size_t ga = shared ? size_t(row0) : size_t(lids[tg.y]) * GXI + size_t(row0);
  const size_t ua = shared ? size_t(GXI + row0) : ga;
  const device uint8_t* gw = (const device uint8_t*)(shared ? SW : GW) + ga * KB;
  const device uint8_t* uw = (const device uint8_t*)(shared ? SW : UW) + ua * KB;
  const device bfloat* gs = (shared ? SSC : GSC) + ga * KG;
  const device bfloat* gb = (shared ? SBI : GBI) + ga * KG;
  const device bfloat* us = (shared ? SSC : USC) + ua * KG;
  const device bfloat* ub = (shared ? SBI : UBI) + ua * KG;
  int m = 0;
  for (; m + 2 <= n; m += 2) {
    TfRpRows<2> x;
    x.x[0] = X + size_t(xrow[m]) * GXH;
    x.x[1] = X + size_t(xrow[m + 1]) * GXH;
    float g[2][4], u[2][4];
    tf_rp_rows_at<4, 2, 4, false>(gw, gs, gb, x, GXH, GXGS, lane, g);
    tf_rp_rows_at<4, 2, 4, false>(uw, us, ub, x, GXH, GXGS, lane, u);
    if (lane == 0)
      for (int b = 0; b < 2; b++)
        for (int j = 0; j < 4; j++) {
          const float gr = float(bfloat(g[b][j])), ur = float(bfloat(u[b][j]));
          act[size_t(slot[m + b]) * GXI + row0 + j] = bfloat(precise::divide(gr, 1.0f + precise::exp(-gr)) * ur);
        }
  }
  if (m < n) {
    TfRpRows<1> x;
    x.x[0] = X + size_t(xrow[m]) * GXH;
    float g[1][4], u[1][4];
    tf_rp_rows_at<4, 1, 4, false>(gw, gs, gb, x, GXH, GXGS, lane, g);
    tf_rp_rows_at<4, 1, 4, false>(uw, us, ub, x, GXH, GXGS, lane, u);
    if (lane == 0)
      for (int j = 0; j < 4; j++) {
        const float gr = float(bfloat(g[0][j])), ur = float(bfloat(u[0][j]));
        act[size_t(slot[m]) * GXI + row0 + j] = bfloat(precise::divide(gr, 1.0f + precise::exp(-gr)) * ur);
      }
  }
}

[[kernel]] void gx_moe_down_set(const device bfloat* act [[buffer(0)]], const device int* lids [[buffer(1)]],
                                const device int* lmem [[buffer(2)]], const device int* lcount [[buffer(3)]],
                                const device uint32_t* DW [[buffer(4)]], const device bfloat* DSC [[buffer(5)]], const device bfloat* DBI [[buffer(6)]],
                                const device uint32_t* SW [[buffer(7)]], const device bfloat* SSC [[buffer(8)]], const device bfloat* SBI [[buffer(9)]],
                                constant gx_moe_set_args& a [[buffer(10)]], device bfloat* Y [[buffer(11)]], device bfloat* shared_y [[buffer(12)]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint3 tg [[threadgroup_position_in_grid]]) {
  const int row0 = (int(tg.x) * 2 + int(sg)) * 4;
  if (row0 >= GXH) return;
  int slot[GXMAXR], xrow[GXMAXR];
  bool shared;
  const int n = gx_members(tg.y, a, lcount, lmem, slot, xrow, &shared);
  if (n == 0) return;
  const size_t KB = GXI * 4 / 8, KG = GXI / GXGS;
  const size_t at = shared ? size_t(row0) : size_t(lids[tg.y]) * GXH + size_t(row0);
  const device uint8_t* w = (const device uint8_t*)(shared ? SW : DW) + at * KB;
  const device bfloat* sc = (shared ? SSC : DSC) + at * KG;
  const device bfloat* bi = (shared ? SBI : DBI) + at * KG;
  int m = 0;
  for (; m < n;) {
    const int take = m + 2 <= n ? 2 : 1;
    float y[2][4];
    if (take == 2) {
      TfRpRows<2> x;
      x.x[0] = act + size_t(slot[m]) * GXI;
      x.x[1] = act + size_t(slot[m + 1]) * GXI;
      tf_rp_rows_at<4, 2, 4, false>(w, sc, bi, x, GXI, GXGS, lane, y);
    } else {
      TfRpRows<1> x;
      x.x[0] = act + size_t(slot[m]) * GXI;
      float y1[1][4];
      tf_rp_rows_at<4, 1, 4, false>(w, sc, bi, x, GXI, GXGS, lane, y1);
      for (int j = 0; j < 4; j++) y[0][j] = y1[0][j];
    }
    if (lane == 0)
      for (int b = 0; b < take; b++) {
        device bfloat* out = shared ? shared_y + size_t(xrow[m + b]) * GXH : Y + size_t(slot[m + b]) * GXH;
        for (int j = 0; j < 4; j++) out[row0 + j] = bfloat(y[b][j]);
      }
    m += take;
  }
}


// Alternative 4-bit projection geometries for short verification windows.
// The original dot routine retains the same lane-wise reduction and BF16 rounding.
template [[host_name("gx_dense_three_rows")]] [[kernel]] decltype(tf_row_projection<2, 4, 3, false, 4, false>) tf_row_projection<2, 4, 3, false, 4, false>;
template [[host_name("gx_dense_r2_s4")]] [[kernel]] decltype(tf_row_projection<2, 4, 2, false, 4, false>) tf_row_projection<2, 4, 2, false, 4, false>;
template [[host_name("gx_indexed_r2_s4")]] [[kernel]] decltype(tf_row_projection_indexed<2, 4, false, 4, false>) tf_row_projection_indexed<2, 4, false, 4, false>;
template [[host_name("gx_indexed_r8_s2")]] [[kernel]] decltype(tf_row_projection_indexed<8, 2, false, 4, false>) tf_row_projection_indexed<8, 2, false, 4, false>;

template [[host_name("gx_expert_stripe_1")]] [[kernel]] decltype(tf_row_projection_indexed<2, 4, false, 4, false, 1>) tf_row_projection_indexed<2, 4, false, 4, false, 1>;

template [[host_name("gx_expert_stripe_8")]] [[kernel]] decltype(tf_row_projection_indexed<2, 4, false, 4, false, 8>) tf_row_projection_indexed<2, 4, false, 4, false, 8>;

template [[host_name("gx_expert_stripe_32")]] [[kernel]] decltype(tf_row_projection_indexed<2, 4, false, 4, false, 32>) tf_row_projection_indexed<2, 4, false, 4, false, 32>;

template [[host_name("gx_expert_stripe_128")]] [[kernel]] decltype(tf_row_projection_indexed<2, 4, false, 4, false, 128>) tf_row_projection_indexed<2, 4, false, 4, false, 128>;

// Short windows have at most one instance of an expert per token row.
// The first slot owning an expert loads that expert's tile for all its inputs.
// Each packed nibble position has a power-of-two activation factor. All the
// columns and experts for an input can reuse those exact products and sums.
kernel void gx_prepare_expert_input(const device bfloat* x [[buffer(0)]],
        device float* blocks [[buffer(1)]], uint block [[thread_position_in_grid]]) {
    float values[16];
    const float sum = tf_rp_load16<4,false>(x + size_t(block) * 16, values);
    device float* out = blocks + size_t(block) * 20;
    for (uint i = 0; i < 16; ++i) out[i] = values[i];
    out[16] = sum;
}

template<int MB>
inline void gx_prepared_members(const device float* prepared, const device uint* weights,
        const device bfloat* scales, const device bfloat* biases, device bfloat* output,
        uint expert, uint mask, uint col, uint K, uint N, uint repeat, uint lane) {
    uint slots[MB];
    for (uint b = 0; b < MB; ++b) {
        slots[b] = ctz(mask);
        mask &= mask - 1;
    }
    float accum[2][MB] = {};
    const size_t first = size_t(expert) * N + col;
    for (uint pos = lane * 16; pos < K; pos += 512) {
        float values[MB][16], sums[MB];
        for (uint b = 0; b < MB; ++b) {
            const size_t block = (size_t(slots[b] / repeat) * K + pos) / 16;
            const device float* in = prepared + block * 20;
            for (uint i = 0; i < 16; ++i) values[b][i] = in[i];
            sums[b] = in[16];
        }
        for (uint j = 0; j < 2; ++j) {
            const size_t base = (first + j) * K + pos;
            tf_rp_qdot16<MB,4>((const device uint8_t*)weights + base / 2, values,
                    float(scales[base / 64]), float(biases[base / 64]), sums, accum[j]);
        }
    }
    for (uint j = 0; j < 2; ++j) for (uint b = 0; b < MB; ++b) {
        const float v = simd_sum(accum[j][b]);
        if (lane == 0) output[size_t(slots[b]) * N + col + j] = bfloat(v);
    }
}

template<int MB, bool PREPARED, bool DICTIONARY, int COLS = 2>
inline void gx_project_members(const device bfloat* input, const device uint* weight,
        const device bfloat* scales, const device bfloat* bias, device bfloat* out,
        uint expert, uint mask, uint col, uint K, uint N, uint repeat, uint lane) {
    if (PREPARED) {
        gx_prepared_members<MB>((const device float*)input, weight, scales, bias, out,
                expert, mask, col, K, N, repeat, lane);
        return;
    }
    TfRpRows<MB> rows;
    uint slots[MB];
    for(uint i=0;i<MB;++i) {
        slots[i]=ctz(mask);
        rows.x[i]=input+size_t(slots[i]/repeat)*K;
        mask&=mask-1;
    }
    const size_t first=size_t(expert)*N+col;
    float accum[MB][COLS];
    tf_rp_rows_at<COLS,MB,4,false,true,DICTIONARY>((const device uint8_t*)weight+first*(K/2),
            scales+first*(K/64),DICTIONARY ? bias : bias+first*(K/64),rows,K,64,lane,accum);
    if(lane==0) for(uint i=0;i<MB;++i) for(uint j=0;j<COLS;++j)
        out[size_t(slots[i])*N+col+j]=bfloat(accum[i][j]);
}

template<int MAX_ROWS, bool PREPARED = false, int MIN_ROWS = 0, bool DICTIONARY = false, bool RECORDED = false, int COLS = 2, int K_FIXED = 0>
[[kernel]] void gx_indexed_members_impl(const device bfloat* x [[buffer(0)]],
        const device uint* weight [[buffer(1)]], const device bfloat* scales [[buffer(2)]],
        const device bfloat* bias [[buffer(3)]], constant int* dims [[buffer(4)]],
        device bfloat* out [[buffer(5)]], const device uint* ids [[buffer(6)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
        uint3 tg [[threadgroup_position_in_grid]]) {
    const uint slot = tg.y;
    uint expert, mask;
    if (RECORDED) {
        const uint2 record = ((const device uint2*)ids)[slot];
        expert = record.x;
        mask = record.y;
        if (mask == 0) return;
    } else {
        expert = ids[slot];
        mask = simd_sum(lane < uint(dims[3]) && ids[lane] == expert ? (1u << lane) : 0u);
        if (MIN_ROWS > 0) {
            // Partner dispatches cover the other multiplicities. Only this owner writes these slots.
            if (popcount(mask) < MIN_ROWS || popcount(mask) > MAX_ROWS) return;
        } else if ((MAX_ROWS < 4 && popcount(mask) > MAX_ROWS) ||
            (MAX_ROWS == 4 && dims[4] < 0 && popcount(mask) == 4)) {
            // Give the first two slots one owner and the remaining slots another.
            uint upper=mask&(mask-1u);
            upper&=upper-1u;
            mask=(upper&(1u<<slot)) ? upper : (mask^upper);
        }
        if(ctz(mask)!=slot) return;
    }
    const uint col = tg.x * 8 + sg * COLS;
    const uint K = K_FIXED ? K_FIXED : dims[0];
    const uint N = K_FIXED ? (K_FIXED == 6144 ? 2048 : 6144) : dims[1];
    const uint repeat = K_FIXED ? (K_FIXED == 6144 ? 8 : 1) : dims[5];
    switch(popcount(mask)) {
        case 1: if (MIN_ROWS <= 1 && MAX_ROWS >= 1) gx_project_members<1,PREPARED,DICTIONARY,COLS>(x,weight,scales,bias,out,expert,mask,col,K,N,repeat,lane); break;
        case 2: if (MIN_ROWS <= 2 && MAX_ROWS >= 2) gx_project_members<2,PREPARED,DICTIONARY,COLS>(x,weight,scales,bias,out,expert,mask,col,K,N,repeat,lane); break;
        case 3: if (MIN_ROWS <= 3 && MAX_ROWS >= 3) gx_project_members<3,PREPARED,DICTIONARY,COLS>(x,weight,scales,bias,out,expert,mask,col,K,N,repeat,lane); break;
        case 4: if (MIN_ROWS <= 4 && MAX_ROWS >= 4) gx_project_members<4,PREPARED,DICTIONARY,COLS>(x,weight,scales,bias,out,expert,mask,col,K,N,repeat,lane); break;
    }
}

// Directly write activated routed features for the rows sharing an expert.
// The shared expert keeps its independent dense projection and can overlap this dispatch.
template<int MB, int COLS>
inline void gx_matched_pair(const device bfloat* x, const device uint* gate,
        const device bfloat* gs, const device bfloat* gb, const device uint* up,
        const device bfloat* us, const device bfloat* ub, device bfloat* out,
        uint mask, uint expert, uint col, uint lane) {
    uint slots[MB];
    TfRpRows<MB> rows;
    for (uint i = 0; i < MB; ++i) {
        slots[i] = ctz(mask);
        mask &= mask - 1;
        rows.x[i] = x + size_t(slots[i] / 8) * GXH;
    }
    const size_t first = size_t(expert) * GXI + col;
    const size_t codes = first * (GXH / 2), groups = first * (GXH / GXGS);
    float g[MB][COLS], u[MB][COLS];
    tf_rp_rows_at<COLS,MB,4,false,true>((const device uint8_t*)gate + codes,
            gs + groups, gb + groups, rows, GXH, GXGS, lane, g);
    tf_rp_rows_at<COLS,MB,4,false,true>((const device uint8_t*)up + codes,
            us + groups, ub + groups, rows, GXH, GXGS, lane, u);
    if (lane == 0) for (uint i = 0; i < MB; ++i) for (uint j = 0; j < COLS; ++j) {
        const float a = float(bfloat(g[i][j])), b = float(bfloat(u[i][j]));
        out[size_t(slots[i]) * GXI + col + j] = bfloat(precise::divide(a, 1.0f + precise::exp(-a)) * b);
    }
}

template<int COLS>
[[kernel]] void gx_pair_members(const device bfloat* x [[buffer(0)]],
        const device uint* gate [[buffer(1)]], const device bfloat* gs [[buffer(2)]],
        const device bfloat* gb [[buffer(3)]], const device uint* up [[buffer(4)]],
        const device bfloat* us [[buffer(5)]], const device bfloat* ub [[buffer(6)]],
        const device uint* ids [[buffer(7)]], device bfloat* out [[buffer(8)]],
        constant uint& slots [[buffer(9)]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint expert = ids[tg.y];
    const uint mask = simd_sum(lane < slots && ids[lane] == expert ? 1u << lane : 0u);
    if (ctz(mask) != tg.y) return;
    const uint col = tg.x * 8 + sg * COLS;
    switch (popcount(mask)) {
        case 1: gx_matched_pair<1,COLS>(x,gate,gs,gb,up,us,ub,out,mask,expert,col,lane); break;
        case 2: gx_matched_pair<2,COLS>(x,gate,gs,gb,up,us,ub,out,mask,expert,col,lane); break;
        case 3: gx_matched_pair<3,COLS>(x,gate,gs,gb,up,us,ub,out,mask,expert,col,lane); break;
        case 4: gx_matched_pair<4,COLS>(x,gate,gs,gb,up,us,ub,out,mask,expert,col,lane); break;
    }
}
template [[host_name("gx_pair_members_1")]] [[kernel]] decltype(gx_pair_members<1>) gx_pair_members<1>;
template [[host_name("gx_pair_members_2")]] [[kernel]] decltype(gx_pair_members<2>) gx_pair_members<2>;
template [[host_name("gx_pair_members_4")]] [[kernel]] decltype(gx_pair_members<4>) gx_pair_members<4>;

// Single-pass dictionary-compressed gate+up+SwiGLU for decode routed experts.
// Reads x once per 512-element K tile, computes bit-exact gate and up dots with
// dictionary scale/bias lookup, and writes activated SwiGLU directly to s.ea.
template<int MB, int COLS>
inline void gx_pair_dict_rows(const device bfloat* x,
        const device uint* gate_w, const device bfloat* gs, const device bfloat* gb,
        const device uint* up_w, const device bfloat* us, const device bfloat* ub,
        device bfloat* out, thread const uint* slots, uint expert, uint col, uint lane) {
    typedef typename metal::conditional<(MB >= 3), bfloat, float>::type X;
    TfRpRows<MB> rows;
    for (uint i = 0; i < MB; ++i) rows.x[i] = x + size_t(slots[i] / 8) * GXH;
    const size_t first = size_t(expert) * GXI + col;
    const device uint8_t* gw = (const device uint8_t*)gate_w + first * (GXH / 2) + lane * 8;
    const device uint8_t* uw = (const device uint8_t*)up_w + first * (GXH / 2) + lane * 8;
    const device ushort* gsc = (const device ushort*)(gs + first * (GXH / GXGS)) + lane / 4;
    const device ushort* usc = (const device ushort*)(us + first * (GXH / GXGS)) + lane / 4;
    const device uint* gdict = (const device uint*)gb;
    const device uint* udict = (const device uint*)ub;
    float ag[MB][COLS], au[MB][COLS];
    for (int b = 0; b < MB; ++b) for (int j = 0; j < COLS; ++j) { ag[b][j] = 0.0f; au[b][j] = 0.0f; }
    const int KB = GXH / 2;
    const int KG = GXH / GXGS;
    const int xl = int(lane) * 16;
    #pragma clang loop unroll(disable)
    for (int k0 = 0; k0 < GXH; k0 += 512) {
        X xt[MB][16];
        float sum[MB];
        for (int b = 0; b < MB; ++b) sum[b] = tf_rp_load16<4, false>(rows.x[b] + xl + k0, xt[b]);
        float col_g[MB], col_u[MB];
        for (int j = 0; j < COLS; ++j) {
            for (int b = 0; b < MB; ++b) col_g[b] = ag[b][j];
            const bfloat2 gp = as_type<bfloat2>(gdict[gsc[j * KG]]);
            tf_rp_qdot16<MB, 4>(gw + j * KB, xt, float(gp.x), float(gp.y), sum, col_g);
            for (int b = 0; b < MB; ++b) ag[b][j] = col_g[b];
        }
        for (int j = 0; j < COLS; ++j) {
            for (int b = 0; b < MB; ++b) col_u[b] = au[b][j];
            const bfloat2 up = as_type<bfloat2>(udict[usc[j * KG]]);
            tf_rp_qdot16<MB, 4>(uw + j * KB, xt, float(up.x), float(up.y), sum, col_u);
            for (int b = 0; b < MB; ++b) au[b][j] = col_u[b];
        }
        gw += 256; uw += 256;
        gsc += 8; usc += 8;
    }
    for (int b = 0; b < MB; ++b) {
        for (int j = 0; j < COLS; ++j) {
            const float gv = simd_sum(ag[b][j]);
            const float uv = simd_sum(au[b][j]);
            if (lane == 0) {
                const float a = float(bfloat(gv)), bv = float(bfloat(uv));
                out[size_t(slots[b]) * GXI + col + j] = bfloat(precise::divide(a, 1.0f + precise::exp(-a)) * bv);
            }
        }
    }
}

template<int COLS>
[[kernel]] void gx_pair_dict_narrow(const device bfloat* x [[buffer(0)]],
        const device uint* gate [[buffer(1)]], const device bfloat* gs [[buffer(2)]],
        const device bfloat* gb [[buffer(3)]], const device uint* up [[buffer(4)]],
        const device bfloat* us [[buffer(5)]], const device bfloat* ub [[buffer(6)]],
        const device uint* ids [[buffer(7)]], device bfloat* out [[buffer(8)]],
        constant uint& slots [[buffer(9)]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint expert = ids[tg.y];
    uint mask = simd_sum(lane < slots && ids[lane] == expert ? 1u << lane : 0u);
    if (ctz(mask) != tg.y) return;
    uint picked[4];
    const uint count = popcount(mask);
    for (uint i = 0; i < count; ++i) { picked[i] = ctz(mask); mask &= mask - 1u; }
    const uint col = tg.x * 8 + sg * COLS;
    switch (count) {
        case 1: gx_pair_dict_rows<1, COLS>(x, gate, gs, gb, up, us, ub, out, picked, expert, col, lane); break;
        case 2: gx_pair_dict_rows<2, COLS>(x, gate, gs, gb, up, us, ub, out, picked, expert, col, lane); break;
        case 3: gx_pair_dict_rows<3, COLS>(x, gate, gs, gb, up, us, ub, out, picked, expert, col, lane); break;
        case 4: gx_pair_dict_rows<4, COLS>(x, gate, gs, gb, up, us, ub, out, picked, expert, col, lane); break;
    }
}

template<int CAP, int COLS>
[[kernel]] void gx_pair_dict_wide(const device bfloat* x [[buffer(0)]],
        const device uint* gate [[buffer(1)]], const device bfloat* gs [[buffer(2)]],
        const device bfloat* gb [[buffer(3)]], const device uint* up [[buffer(4)]],
        const device bfloat* us [[buffer(5)]], const device bfloat* ub [[buffer(6)]],
        const device uint* ids [[buffer(7)]], device bfloat* out [[buffer(8)]],
        constant uint& slots [[buffer(9)]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint slot = tg.y, expert = ids[slot], col = tg.x * 8 + sg * COLS;
    const uint bit = 1u << lane;
    const uint before = (1u << (slot % 32)) - 1u;
    uint2 mask;
    mask.x = simd_sum(ids[lane] == expert ? bit : 0u);
    mask.y = simd_sum(32 + lane < slots && ids[32 + lane] == expert ? bit : 0u);
    const uint rank = slot < 32 ? popcount(mask.x & before) : popcount(mask.x) + popcount(mask.y & before);
    if (rank % CAP != 0) return;
    if (slot < 32) mask.x &= ~before;
    else { mask.x = 0; mask.y &= ~before; }
    const uint count = min(uint(CAP), popcount(mask.x) + popcount(mask.y));
    uint picked[CAP];
    for (uint i = 0; i < count; ++i) {
        if (mask.x) { picked[i] = ctz(mask.x); mask.x &= mask.x - 1u; }
        else { picked[i] = 32u + ctz(mask.y); mask.y &= mask.y - 1u; }
    }
    switch (count) {
        case 1: gx_pair_dict_rows<1, COLS>(x, gate, gs, gb, up, us, ub, out, picked, expert, col, lane); break;
        case 2: gx_pair_dict_rows<2, COLS>(x, gate, gs, gb, up, us, ub, out, picked, expert, col, lane); break;
        case 3: gx_pair_dict_rows<3, COLS>(x, gate, gs, gb, up, us, ub, out, picked, expert, col, lane); break;
    }
}
template [[host_name("gx_pair_dict_n_2")]] [[kernel]] decltype(gx_pair_dict_narrow<2>) gx_pair_dict_narrow<2>;
template [[host_name("gx_pair_dict_w_2")]] [[kernel]] decltype(gx_pair_dict_wide<3, 2>) gx_pair_dict_wide<3, 2>;

// Each SIMD group covers two columns. Two ballots describe the top-eight
// routes of up to eight consecutive tokens on the M5 Ultra.
template<int MB, bool DICTIONARY, int COLS>
inline void gx_wide_rows(const device bfloat* x, const device uint* w,
        const device bfloat* scales, const device bfloat* biases, device bfloat* out,
        uint2 mask, uint expert, uint col, uint K, uint N, uint repeat, uint lane) {
    TfRpRows<MB> rows;
    uint slots[MB];
    for (uint i = 0; i < MB; ++i) {
        if (mask.x) {
            slots[i] = ctz(mask.x);
            mask.x &= mask.x - 1;
        } else {
            slots[i] = 32 + ctz(mask.y);
            mask.y &= mask.y - 1;
        }
        rows.x[i] = x + size_t(slots[i] / repeat) * K;
    }
    const size_t first = size_t(expert) * N + col;
    float accum[MB][COLS];
    tf_rp_rows_at<COLS,MB,4,false,true,DICTIONARY>((const device uint8_t*)w + first * (K / 2),
            scales + first * (K / 64), DICTIONARY ? biases : biases + first * (K / 64), rows, K, 64, lane, accum);
    if (lane == 0) for (uint i = 0; i < MB; ++i) for (uint j = 0; j < COLS; ++j)
        out[size_t(slots[i]) * N + col + j] = bfloat(accum[i][j]);
}

template<int CAP, bool DICTIONARY = false, int COLS = 2, int K_FIXED = 0>
[[kernel]] void gx_wide_members(const device bfloat* x [[buffer(0)]],
        const device uint* w [[buffer(1)]], const device bfloat* scales [[buffer(2)]],
        const device bfloat* biases [[buffer(3)]], constant int* dims [[buffer(4)]],
        device bfloat* out [[buffer(5)]], const device uint* ids [[buffer(6)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
        uint3 tg [[threadgroup_position_in_grid]]) {
    const uint slot = tg.y, expert = ids[slot], col = tg.x * 8 + sg * COLS;
    const uint K = K_FIXED ? K_FIXED : dims[0];
    const uint N = K_FIXED ? (K_FIXED == 6144 ? 2048 : 6144) : dims[1];
    const uint repeat = K_FIXED ? (K_FIXED == 6144 ? 8 : 1) : dims[5];
    const uint bit = 1u << lane;
    const uint before = (1u << (slot % 32)) - 1u;
    uint2 mask;
    if (CAP == 1) {
        const uint base = slot & ~31u;
        const uint hits = simd_sum(base + lane < uint(dims[3]) && ids[base + lane] == expert ? bit : 0u);
        if (hits & before) return;
        mask = base == 0 ? uint2(hits, 0) : uint2(0, hits);
    } else {
        mask.x = simd_sum(ids[lane] == expert ? bit : 0u);
        mask.y = simd_sum(32 + lane < uint(dims[3]) && ids[32 + lane] == expert ? bit : 0u);
        const uint rank = slot < 32 ? popcount(mask.x & before) : popcount(mask.x) + popcount(mask.y & before);
        if (rank % CAP != 0) return;
        if (slot < 32) mask.x &= ~before;
        else { mask.x = 0; mask.y &= ~before; }
    }
    const uint count = min(uint(CAP == 1 ? 4 : CAP), popcount(mask.x) + popcount(mask.y));
    switch (count) {
        case 1: gx_wide_rows<1,DICTIONARY,COLS>(x,w,scales,biases,out,mask,expert,col,K,N,repeat,lane); break;
        case 2: gx_wide_rows<2,DICTIONARY,COLS>(x,w,scales,biases,out,mask,expert,col,K,N,repeat,lane); break;
        case 3: gx_wide_rows<3,DICTIONARY,COLS>(x,w,scales,biases,out,mask,expert,col,K,N,repeat,lane); break;
        case 4: gx_wide_rows<4,DICTIONARY,COLS>(x,w,scales,biases,out,mask,expert,col,K,N,repeat,lane); break;
        case 5: gx_wide_rows<5,DICTIONARY,COLS>(x,w,scales,biases,out,mask,expert,col,K,N,repeat,lane); break;
        case 6: gx_wide_rows<6,DICTIONARY,COLS>(x,w,scales,biases,out,mask,expert,col,K,N,repeat,lane); break;
        case 7: gx_wide_rows<7,DICTIONARY,COLS>(x,w,scales,biases,out,mask,expert,col,K,N,repeat,lane); break;
        case 8: gx_wide_rows<8,DICTIONARY,COLS>(x,w,scales,biases,out,mask,expert,col,K,N,repeat,lane); break;
    }
}
// Each group owns eight output channels with a fixed input stride on the full GLM checkpoint.
#define GX_DICT_SHAPES(C,K) \
    template [[host_name("gx_dict_n_" #C "_" #K)]] [[kernel]] decltype(gx_indexed_members_impl<4,false,0,true,false,C,K>) gx_indexed_members_impl<4,false,0,true,false,C,K>; \
    template [[host_name("gx_dict_w_" #C "_" #K)]] [[kernel]] decltype(gx_wide_members<3,true,C,K>) gx_wide_members<3,true,C,K>;
GX_DICT_SHAPES(1,6144) GX_DICT_SHAPES(2,6144) GX_DICT_SHAPES(4,6144)
GX_DICT_SHAPES(1,2048) GX_DICT_SHAPES(2,2048) GX_DICT_SHAPES(4,2048)
#undef GX_DICT_SHAPES
template [[host_name("gx_dict_w8_2_6144")]] [[kernel]] decltype(gx_wide_members<8,true,2,6144>) gx_wide_members<8,true,2,6144>;
template [[host_name("gx_dict_w8_2_2048")]] [[kernel]] decltype(gx_wide_members<8,true,2,2048>) gx_wide_members<8,true,2,2048>;
template [[host_name("gx_wide_dictionary_8")]] [[kernel]] decltype(gx_wide_members<8,true>) gx_wide_members<8,true>;
template [[host_name("gx_wide_dictionary_3")]] [[kernel]] decltype(gx_wide_members<3,true>) gx_wide_members<3,true>;
template [[host_name("gx_wide_members_1")]] [[kernel]] decltype(gx_wide_members<1>) gx_wide_members<1>;
template [[host_name("gx_wide_members_2")]] [[kernel]] decltype(gx_wide_members<2>) gx_wide_members<2>;
template [[host_name("gx_wide_members_3")]] [[kernel]] decltype(gx_wide_members<3>) gx_wide_members<3>;
template [[host_name("gx_wide_members_4")]] [[kernel]] decltype(gx_wide_members<4>) gx_wide_members<4>;

#define GX_OWNER_RANGE(LO,HI) template [[host_name("gx_owner_" #LO "_" #HI)]] [[kernel]] decltype(gx_indexed_members_impl<HI,false,LO>) gx_indexed_members_impl<HI,false,LO>;
GX_OWNER_RANGE(1,1) GX_OWNER_RANGE(2,4) GX_OWNER_RANGE(1,2) GX_OWNER_RANGE(3,4) GX_OWNER_RANGE(2,2)
#undef GX_OWNER_RANGE

template [[host_name("gx_recorded_dictionary")]] [[kernel]] decltype(gx_indexed_members_impl<4,false,0,true,true>) gx_indexed_members_impl<4,false,0,true,true>;
template [[host_name("gx_indexed_dictionary")]] [[kernel]] decltype(gx_indexed_members_impl<4,false,0,true>) gx_indexed_members_impl<4,false,0,true>;
template [[host_name("gx_indexed_members")]] [[kernel]] decltype(gx_indexed_members_impl<4>) gx_indexed_members_impl<4>;
template [[host_name("gx_indexed_cap_three")]] [[kernel]] decltype(gx_indexed_members_impl<3>) gx_indexed_members_impl<3>;
template [[host_name("gx_indexed_prepared")]] [[kernel]] decltype(gx_indexed_members_impl<4,true>) gx_indexed_members_impl<4,true>;
template [[host_name("gx_indexed_cap_two")]] [[kernel]] decltype(gx_indexed_members_impl<2>) gx_indexed_members_impl<2>;

// GLM-5.3-753B on the M5 Ultra: the matrices fit an integral number of
// 512-input SIMD passes. The compiler sees the strides and exact trip count.
template<int K,int N,int REPEAT,int RP,int SG>
[[kernel]] void gx_fixed_expert(const device bfloat* X [[buffer(0)]],
        const device uint* W [[buffer(1)]],const device bfloat* S [[buffer(2)]],
        const device bfloat* B [[buffer(3)]],constant int* dims [[buffer(4)]],
        device bfloat* Y [[buffer(5)]],const device uint* ids [[buffer(6)]],
        uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
        uint3 tg [[threadgroup_position_in_grid]]) {
    const uint first=(tg.x*SG+sg)*RP;
    const size_t bank=size_t(ids[tg.y])*N+first;
    float accum[1][RP];
    tf_rp_rows<RP,1,4,false>((const device uint8_t*)W+bank*(K/2),
        S+bank*(K/64),B+bank*(K/64),X+size_t(tg.y/REPEAT)*K,K,64,lane,accum);
    if(lane==0)for(uint i=0;i<RP;++i)Y[size_t(tg.y)*N+first+i]=bfloat(accum[0][i]);
}
#define GX_FIXED(NAME,K,N,REP,RP,SG) template [[host_name(NAME)]] [[kernel]] decltype(gx_fixed_expert<K,N,REP,RP,SG>) gx_fixed_expert<K,N,REP,RP,SG>;
GX_FIXED("gx_fixed_gate_2",6144,2048,8,2,4)
GX_FIXED("gx_fixed_down_2",2048,6144,1,2,4)
GX_FIXED("gx_fixed_gate_4",6144,2048,8,4,2)
GX_FIXED("gx_fixed_down_4",2048,6144,1,4,2)
GX_FIXED("gx_fixed_gate_1",6144,2048,8,1,8)
GX_FIXED("gx_fixed_down_1",2048,6144,1,1,8)
#undef GX_FIXED

// Consume the router's existing compact expert list. All rows of a short
// window that picked one expert share a single traversal of its packed bank.
template<int MB,int K,int N,int REP,int RP>
inline void gx_compact_dot(const device bfloat* x,const device uint* w,const device bfloat* s,
        const device bfloat* b,device bfloat* y,const device int* members,uint expert,uint col,uint lane) {
    TfRpRows<MB> input;
    for(uint i=0;i<MB;++i) input.x[i]=x+size_t(members[i]/REP)*K;
    const size_t first=size_t(expert)*N+col;
    float sums[MB][RP];
    tf_rp_rows_at<RP,MB,4,false,true>((const device uint8_t*)w+first*(K/2),
        s+first*(K/64),b+first*(K/64),input,K,64,lane,sums);
    if(lane==0)for(uint i=0;i<MB;++i)for(uint j=0;j<RP;++j)
        y[size_t(members[i])*N+col+j]=bfloat(sums[i][j]);
}
template<int K,int N,int REP,int RP>
[[kernel]] void gx_compact_expert(const device bfloat* x [[buffer(0)]],const device uint* w [[buffer(1)]],
        const device bfloat* s [[buffer(2)]],const device bfloat* b [[buffer(3)]],constant int* dims [[buffer(4)]],
        device bfloat* y [[buffer(5)]],const device int* experts [[buffer(6)]],const device int* slots [[buffer(7)]],
        const device int* count [[buffer(8)]],uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],uint3 tg [[threadgroup_position_in_grid]]) {
    if(tg.y>=uint(count[0]))return;
    const device int* members=slots+tg.y*16;
    const uint col=(tg.x*(8/RP)+sg)*RP;
    const uint ex=experts[tg.y];
    if(members[1]<0)gx_compact_dot<1,K,N,REP,RP>(x,w,s,b,y,members,ex,col,lane);
    else if(members[2]<0)gx_compact_dot<2,K,N,REP,RP>(x,w,s,b,y,members,ex,col,lane);
    else if(members[3]<0)gx_compact_dot<3,K,N,REP,RP>(x,w,s,b,y,members,ex,col,lane);
    else gx_compact_dot<4,K,N,REP,RP>(x,w,s,b,y,members,ex,col,lane);
}
#define GX_COMPACT(NAME,K,N,REP,RP) template [[host_name(NAME)]] [[kernel]] decltype(gx_compact_expert<K,N,REP,RP>) gx_compact_expert<K,N,REP,RP>;
GX_COMPACT("gx_compact_gate_1",6144,2048,8,1)
GX_COMPACT("gx_compact_down_1",2048,6144,1,1)
GX_COMPACT("gx_compact_gate_2",6144,2048,8,2)
GX_COMPACT("gx_compact_down_2",2048,6144,1,2)
GX_COMPACT("gx_compact_gate_4",6144,2048,8,4)
GX_COMPACT("gx_compact_down_4",2048,6144,1,4)
#undef GX_COMPACT

// Retain the original nibble, sum and reduction order. Fetch each pair of affine
// coefficients from either an interleaved uint or an exact per-bank dictionary.
template<bool LOOKUP>
[[kernel]] void gx_affine_pairs(const device bfloat* input [[buffer(0)]], const device uint* weight [[buffer(1)]],
        const device ushort* indices [[buffer(2)]], const device uint* pairs [[buffer(3)]], constant int* dims [[buffer(4)]],
        device bfloat* output [[buffer(5)]], const device uint* ids [[buffer(6)]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint K = dims[0], N = dims[1], slot = tg.y, col = (tg.x * 2 + sg) * 4;
    const size_t first = size_t(ids[slot]) * N + col;
    const device bfloat* x = input + size_t(slot / uint(dims[5])) * K;
    float accum[4] = {};
    for (uint pos = lane * 16; pos < K; pos += 512) {
        float values[1][16];
        float sum[1] = {tf_rp_load16<4,false>(x + pos, values[0])};
        for (int j = 0; j < 4; ++j) {
            const size_t at = (first + j) * K + pos;
            const size_t group = at / 64;
            const uint word = pairs[LOOKUP ? size_t(indices[group]) : group];
            const bfloat2 affine = as_type<bfloat2>(word);
            tf_rp_qdot16<1,4>((const device uint8_t*)weight + at / 2, values,
                              float(affine.x), float(affine.y), sum, accum+j);
        }
    }
    for (uint j = 0; j < 4; ++j) {
        const float y = simd_sum(accum[j]);
        if (lane == 0) output[size_t(slot) * N + col + j] = bfloat(y);
    }
}
template [[host_name("gx_pairs_direct")]] [[kernel]] decltype(gx_affine_pairs<false>) gx_affine_pairs<false>;
template [[host_name("gx_pairs_dictionary")]] [[kernel]] decltype(gx_affine_pairs<true>) gx_affine_pairs<true>;

// Reduce a BF16 draft head on the GPU. Each SIMD group owns 512 adjacent logits.
// Keeping a separate peak per block stabilizes normalization for arbitrary finite logits.
struct gx_draft_block { float peak; uint id; float mass; };
[[kernel]] void gx_draft_blocks(const device bfloat* logits [[buffer(0)]],
        device gx_draft_block* blocks [[buffer(1)]], constant uint& n [[buffer(2)]],
        uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint first = tg.x * 512 + lane;
    float best = -INFINITY;
    uint winner = 0xffffffffu;
    for (uint i = first; i < min(n, (tg.x + 1) * 512); i += 32) {
        const float v = float(logits[i]);
        if (v > best) { best = v; winner = i; }
    }
    const float peak = simd_max(best);
    winner = simd_min(best == peak ? winner : 0xffffffffu);
    float mass = 0;
    for (uint i = first; i < min(n, (tg.x + 1) * 512); i += 32) {
        const float delta = float(logits[i]) - peak;
        if (delta > -24.0f) mass += precise::exp(delta);
    }
    mass = simd_sum(mass);
    if (lane == 0) blocks[tg.x] = {peak, winner, mass};
}
[[kernel]] void gx_draft_pick(const device gx_draft_block* blocks [[buffer(0)]],
        device uint2& result [[buffer(1)]], device uint& next [[buffer(2)]],
        constant uint& n [[buffer(3)]], const device uint* original_ids [[buffer(4)]],
        constant uint& mapped [[buffer(5)]], uint lane [[thread_index_in_simdgroup]]) {
    float best = -INFINITY;
    uint winner = 0xffffffffu;
    for (uint i = lane; i < n; i += 32) {
        const gx_draft_block b = blocks[i];
        if (b.peak > best || (b.peak == best && b.id < winner)) {
            best = b.peak;
            winner = b.id;
        }
    }
    const float peak = simd_max(best);
    winner = simd_min(peak == best ? winner : 0xffffffffu);
    float mass = 0;
    for (uint i = lane; i < n; i += 32) mass += blocks[i].mass * precise::exp(blocks[i].peak - peak);
    mass = simd_sum(mass);
    if (lane == 0) {
        result = uint2(winner, as_type<uint>(1.0f / mass));
        next = mapped ? original_ids[winner] : winner;
    }
}

// The target's greedy sampler orders finite BF16 words exactly, including signed
// zero, and chooses the lowest vocabulary ID at a tie. The high invalid key
// propagates any nonfinite input across both levels of the reduction.
[[kernel]] void gx_verify_max_blocks(const device ushort* logits [[buffer(0)]],
        device uint2* blocks [[buffer(1)]], constant uint& vocab [[buffer(2)]],
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint best = 0, id = 0xffffffffu;
    for (uint i = group.x * 512 + lane; i < min(vocab, (group.x + 1) * 512); i += 32) {
        const ushort w = logits[group.y * vocab + i];
        const uint key = (w & 0x7f80u) == 0x7f80u ? 65536u :
            uint((w & 0x8000u) ? ushort(0u - w) : ushort(w ^ 0x8000u));
        if (key > best) { best = key; id = i; }
    }
    const uint top = simd_max(best);
    const uint winner = simd_min(best == top ? id : 0xffffffffu);
    if (lane == 0) blocks[group.y * ((vocab + 511) / 512) + group.x] = uint2(top, winner);
}

[[kernel]] void gx_verify_max_rows(const device uint2* blocks [[buffer(0)]],
        device uint* ids [[buffer(1)]], constant uint& count [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint best = 0, id = 0xffffffffu;
    for (uint i = lane; i < count; i += 32) {
        const uint2 b = blocks[row * count + i];
        if (b.x > best || (b.x == best && b.y < id)) { best = b.x; id = b.y; }
    }
    const uint top = simd_max(best);
    const uint winner = simd_min(best == top ? id : 0xffffffffu);
    if (lane == 0) ids[row] = top < 65536u ? winner : 0xffffffffu;
}
