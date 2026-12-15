// Split short GLM query/output projections along K inside one threadgroup.
template<int K, int N, int MB, int SPLITS, int RP>
[[kernel]] void gx_split_k(const device bfloat* x [[buffer(0)]],
                           const device uint* weight [[buffer(1)]],
                           const device bfloat* sc [[buffer(2)]],
                           const device bfloat* bias [[buffer(3)]],
                           device bfloat* out [[buffer(4)]],
                           uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                           uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                           uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
// BEGIN SPLIT BODY
// One threadgroup produces RP output columns for a block of short query rows.
// Each SIMD group accumulates different 512-element pieces of the dot product.
const uint lane=thread_index_in_simdgroup;
const uint sg=simdgroup_index_in_threadgroup;
const uint col=threadgroup_position_in_grid.x*RP;
const uint first_row=threadgroup_position_in_grid.y*MB;
threadgroup float partial[SPLITS][MB][RP];
float accum[MB][RP]={};
for (uint base=sg*512; base<K; base+=SPLITS*512) {
    uint offset=base+16*lane;
    float xt[MB][16], xs[MB];
    for (uint r=0;r<MB;++r)
        xs[r]=tf_rp_load16<4,false>(x+(first_row+r)*K+offset,xt[r]);
    for (uint c=0;c<RP;++c) {
        size_t row=col+c;
        float value[MB];
        for (uint r=0;r<MB;++r) value[r]=accum[r][c];
        tf_rp_qdot16<MB,4>((const device uint8_t*)weight+(row*K+offset)/2,xt,
                            float(sc[row*(K/64)+offset/64]),float(bias[row*(K/64)+offset/64]),xs,value);
        for (uint r=0;r<MB;++r) accum[r][c]=value[r];
    }
}
for (uint r=0;r<MB;++r) for (uint c=0;c<RP;++c) {
    float sum=simd_sum(accum[r][c]);
    if(lane==0) partial[sg][r][c]=sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg==0 && lane<RP*MB) {
    uint r=lane/RP,c=lane%RP;
    float result=partial[0][r][c];
    for(uint i=1;i<SPLITS;++i) result+=partial[i][r][c];
    out[(first_row+r)*N+col+c]=bfloat(result);
}
// END SPLIT BODY
}

template [[host_name("gx_split_query_two")]] [[kernel]] decltype(gx_split_k<2048,16384,2,4,4>) gx_split_k<2048,16384,2,4,4>;
template [[host_name("gx_split_query_one")]] [[kernel]] decltype(gx_split_k<2048,16384,1,4,4>) gx_split_k<2048,16384,1,4,4>;
template [[host_name("gx_split_output")]] [[kernel]] decltype(gx_split_k<16384,6144,1,2,4>) gx_split_k<16384,6144,1,2,4>;

// Lossless tiled copy of GLM-5.3's 6144 x 16384 attention output matrix.
// Each group of eight output channels stores one 512-input stripe together.
kernel void gx_pack_output(const device uint* weights [[buffer(0)]],
        const device ushort* scales [[buffer(1)]], const device ushort* biases [[buffer(2)]],
        device uint* packed [[buffer(3)]], uint word [[thread_position_in_grid]]) {
    const uint col = word / 2048;
    const uint chunk = word % 2048 / 64;
    const uint local_word = word % 64;
    const uint dest = ((col / 8 * 32 + chunk) * 8 + col % 8) * 72;
    packed[dest + local_word] = weights[word];
    if (local_word < 8) {
        const uint group = col * 256 + chunk * 8 + local_word;
        packed[dest + 64 + local_word] = uint(scales[group]) | (uint(biases[group]) << 16);
    }
}

template<int ROWS, int COLS>
[[kernel]] void gx_tiled_output(const device bfloat* x [[buffer(0)]],
        const device uint* packed [[buffer(1)]], device bfloat* out [[buffer(2)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
        uint tg [[threadgroup_position_in_grid]]) {
    const uint col = tg * 8 + sg * COLS;
    float acc[COLS][ROWS] = {};
    for (uint chunk = 0; chunk < 32; ++chunk) {
        float inputs[ROWS][16], sums[ROWS];
        for (uint r = 0; r < ROWS; ++r)
            sums[r] = tf_rp_load16<4,false>(x + r * 16384 + chunk * 512 + lane * 16, inputs[r]);
        for (uint c = 0; c < COLS; ++c) {
            const device uint* tile = packed + ((tg * 32 + chunk) * 8 + sg * COLS + c) * 72;
            const uint meta = tile[64 + lane / 4];
            const float scale = float(as_type<bfloat>(ushort(meta)));
            const float bias = float(as_type<bfloat>(ushort(meta >> 16)));
            tf_rp_qdot16<ROWS,4>((const device uint8_t*)(tile + lane * 2), inputs, scale, bias, sums, acc[c]);
        }
    }
    for (uint c = 0; c < COLS; ++c) for (uint r = 0; r < ROWS; ++r) {
        const float v = simd_sum(acc[c][r]);
        if (lane == 0) out[r * 6144 + col + c] = bfloat(v);
    }
}
#define GX_OUTPUT(R,C) template [[host_name("gx_ot_" #R "_" #C)]] [[kernel]] decltype(gx_tiled_output<R,C>) gx_tiled_output<R,C>;
GX_OUTPUT(2,1) GX_OUTPUT(2,2) GX_OUTPUT(2,4)
GX_OUTPUT(3,1) GX_OUTPUT(3,2) GX_OUTPUT(3,4)
GX_OUTPUT(4,1) GX_OUTPUT(4,2) GX_OUTPUT(4,4)
#undef GX_OUTPUT

// Schedule adjacent verification rows together against the original quantized bank.
template<int ROW_BLOCK, int COLS, bool SAME_GROUP, int K=16384, bool FIXED_OUTPUT=true>
[[kernel]] void gx_output_rows(const device bfloat* x [[buffer(0)]],
        const device uint* weight [[buffer(1)]], const device bfloat* scales [[buffer(2)]],
        const device bfloat* biases [[buffer(3)]], device bfloat* out [[buffer(4)]],
        constant uint2& shape [[buffer(5)]], uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint rows = shape.x;
    const uint output_width = FIXED_OUTPUT ? 6144 : shape.y;
    const uint blocks = (rows + ROW_BLOCK - 1) / ROW_BLOCK;
    const uint first = ROW_BLOCK * (SAME_GROUP ? sg / (8 / COLS) : tg % blocks);
    const uint col = (SAME_GROUP ? tg : tg / blocks) * 8 + (sg % (8 / COLS)) * COLS;
    const uint8_t device* codes = (const device uint8_t*)weight + size_t(col) * (K / 2);
    const device bfloat* scale = scales + size_t(col) * (K / 64);
    const device bfloat* bias = biases + size_t(col) * (K / 64);
    if (ROW_BLOCK == 2 && first + 2 <= rows) {
        float a[2][COLS];
        tf_rp_rows<COLS,2,4,false,true>(codes, scale, bias, x + first * K, K, 64, lane, a);
        if (lane == 0) for (uint r = 0; r < 2; ++r) for (uint c = 0; c < COLS; ++c)
            out[(first + r) * output_width + col + c] = bfloat(a[r][c]);
    } else {
        float a[1][COLS];
        tf_rp_rows<COLS,1,4,false,true>(codes, scale, bias, x + first * K, K, 64, lane, a);
        if (lane == 0) for (uint c = 0; c < COLS; ++c) out[first * output_width + col + c] = bfloat(a[0][c]);
    }
}
#define GX_ROWPLAN(B,C,S) template [[host_name("gx_op_" #B "_" #C "_" #S)]] [[kernel]] decltype(gx_output_rows<B,C,S>) gx_output_rows<B,C,S>;
GX_ROWPLAN(1,1,0) GX_ROWPLAN(1,2,0) GX_ROWPLAN(1,4,0)
GX_ROWPLAN(2,1,0) GX_ROWPLAN(2,2,0) GX_ROWPLAN(2,4,0)
GX_ROWPLAN(2,1,1) GX_ROWPLAN(2,2,1) GX_ROWPLAN(2,4,1)
#undef GX_ROWPLAN

// Other dominant full-GLM projections have K=2048 or 6144. Their output
// widths vary between index-bearing layers and layers sharing an index.
#define GX_DENSE_PLAN(K,B,C,S) template [[host_name("gx_dp_" #K "_" #B "_" #C "_" #S)]] [[kernel]] decltype(gx_output_rows<B,C,S,K,false>) gx_output_rows<B,C,S,K,false>;
#define GX_DENSE_SHAPE(K) GX_DENSE_PLAN(K,1,1,0) GX_DENSE_PLAN(K,1,2,0) GX_DENSE_PLAN(K,1,4,0) \
    GX_DENSE_PLAN(K,2,1,0) GX_DENSE_PLAN(K,2,2,0) GX_DENSE_PLAN(K,2,4,0) \
    GX_DENSE_PLAN(K,2,1,1) GX_DENSE_PLAN(K,2,2,1) GX_DENSE_PLAN(K,2,4,1)
GX_DENSE_SHAPE(2048)
GX_DENSE_SHAPE(6144)
#undef GX_DENSE_SHAPE
#undef GX_DENSE_PLAN

// A SIMD group reuses each unpacked affine group across the entire short verifier window.
template<int K, int COLS, int ROWS>
inline void gx_window_dot(const device bfloat* x, const device uint* weights, const device bfloat* scales,
                          const device bfloat* biases, device bfloat* out, uint width, uint col, uint lane) {
    const size_t offset = size_t(col) * (K / 64);
    const device uint8_t* codes = (const device uint8_t*)weights + size_t(col) * (K / 2);
    float acc[ROWS][COLS];
    tf_rp_rows<COLS, ROWS, 4, false, true>(codes, scales + offset, biases + offset, x, K, 64, lane, acc);
    if (lane == 0) for (int r = 0; r < ROWS; ++r) for (int j = 0; j < COLS; ++j)
        out[r * width + col + j] = bfloat(acc[r][j]);
}

template<int K, int COLS>
[[kernel]] void gx_window_project(const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
        const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
        device bfloat* out [[buffer(4)]], constant uint2& shape [[buffer(5)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
        uint groups [[simdgroups_per_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint col = (tg * groups + sg) * COLS;
    switch (shape.x) {
        case 2: gx_window_dot<K,COLS,2>(x,w,scales,biases,out,shape.y,col,lane); break;
        case 3: gx_window_dot<K,COLS,3>(x,w,scales,biases,out,shape.y,col,lane); break;
        case 4: gx_window_dot<K,COLS,4>(x,w,scales,biases,out,shape.y,col,lane); break;
    }
}

#define GX_WINDOW(K,C) template [[host_name("gx_window_" #K "_" #C)]] [[kernel]] decltype(gx_window_project<K,C>) gx_window_project<K,C>;
GX_WINDOW(2048,1) GX_WINDOW(2048,2) GX_WINDOW(2048,4)
GX_WINDOW(6144,1) GX_WINDOW(6144,2) GX_WINDOW(6144,4)
GX_WINDOW(16384,1) GX_WINDOW(16384,2) GX_WINDOW(16384,4)
#undef GX_WINDOW

// Each SIMD group reads the four-bit codes and affine coefficients once for
// all live verifier rows. Keep the same dot-product and reduction as gx_op.
template<int K>
[[kernel]] void gx_verify_wide(const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
        const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
        device bfloat* out [[buffer(4)]], constant uint2& shape [[buffer(5)]],
        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
        uint tg [[threadgroup_position_in_grid]]) {
    const uint col = tg * 8 + sg * 2;
    switch (shape.x) {
        case 4: gx_window_dot<K,2,4>(x,w,scales,biases,out,shape.y,col,lane); break;
        case 5: gx_window_dot<K,2,5>(x,w,scales,biases,out,shape.y,col,lane); break;
        case 6: gx_window_dot<K,2,6>(x,w,scales,biases,out,shape.y,col,lane); break;
        case 7: gx_window_dot<K,2,7>(x,w,scales,biases,out,shape.y,col,lane); break;
        case 8: gx_window_dot<K,2,8>(x,w,scales,biases,out,shape.y,col,lane); break;
    }
}
#define GX_VERIFY_WIDE(K) template [[host_name("gx_verify_wide_" #K)]] [[kernel]] decltype(gx_verify_wide<K>) gx_verify_wide<K>;
GX_VERIFY_WIDE(2048)
GX_VERIFY_WIDE(6144)
GX_VERIFY_WIDE(16384)
#undef GX_VERIFY_WIDE

// Specialize the four-expert GLM router for the exact number of live rows.
template<int ROWS>
[[kernel]] void gx_short_router(const device bfloat* X [[buffer(0)]], const device uint4* RP [[buffer(1)]],
                                constant int& rows [[buffer(2)]], device float* OUT [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint2 tpos [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint s [[simdgroup_index_in_threadgroup]]) {
  constexpr int ITERS = 192, PERL = 6;
  threadgroup float part[8][4 * ROWS];
  const int q = int(tg.x), r0 = 0;
  const device uint4* w = RP + ((size_t(q) * 8 + s) * ITERS + PERL * lane) * 2;
  float acc[ROWS][4]; // [row][expert]
  for (int c = 0; c < ROWS; c++)
    for (int tn = 0; tn < 4; tn++) acc[c][tn] = 0.0f;
  for (int ii = 0; ii < PERL; ii++) {
    float inter[4][4];
    for (int h = 0; h < 2; h++) {
      const uint4 v = w[ii * 2 + h];
      const uint words[4] = {v.x, v.y, v.z, v.w};
      for (int j = 0; j < 4; j++) {
        const int e = h * 8 + j * 2;
        inter[e / 4][e % 4] = as_type<float>(words[j] << 16);
        inter[(e + 1) / 4][(e + 1) % 4] = as_type<float>(words[j] & 0xffff0000u);
      }
    }
    const int k = 32 * (PERL * int(lane) + ii) + 4 * int(s);
    for (int c = 0; c < ROWS; c++) {
      const device bfloat* x = X + size_t(r0 + c) * 6144 + k;
      for (int tm = 0; tm < 4; tm++) {
        const float xv = float(x[tm]);
        for (int tn = 0; tn < 4; tn++) acc[c][tn] += xv * inter[tm][tn];
      }
    }
  }
  for (int c = 0; c < ROWS; c++)
    for (int tn = 0; tn < 4; tn++) {
      const float v = simd_sum(acc[c][tn]);
      if (lane == 0) part[s][c * 4 + tn] = v;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int o = int(tpos.x);
  if (o < 4 * ROWS) {
    float v = part[0][o];
    for (int k = 1; k < 8; k++) v += part[k][o];
    v = float(bfloat(v));
    OUT[size_t(r0 + o / 4) * 256 + 4 * q + o % 4] = v;
  }
}


template [[host_name("gx_short_router_1")]] [[kernel]] decltype(gx_short_router<1>) gx_short_router<1>;
template [[host_name("gx_short_router_2")]] [[kernel]] decltype(gx_short_router<2>) gx_short_router<2>;
template [[host_name("gx_short_router_3")]] [[kernel]] decltype(gx_short_router<3>) gx_short_router<3>;
