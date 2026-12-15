// Losslessly pack the native 4-bit output weights in 64x64 tiles.
kernel void gx_pack_prompt_output(const device uint* w [[buffer(0)]], const device bfloat* s [[buffer(1)]],
    const device bfloat* b [[buffer(2)]], device uint* packed [[buffer(3)]], constant uint& K [[buffer(4)]],
    uint at [[thread_position_in_grid]]) {
    const uint out=at/(K/8), g=(at%(K/8))/8, row=out%64, word=at%8;
    const uint tile=(out/64)*(K/64)+g, size=640;
    device uint* dst=packed+tile*size;
    const uint raw=w[at];
#if GX_PAIR_OUTPUT_CODES
    uint encoded=0;
    for (ushort i=0;i<4;++i)
        encoded |= ((raw>>(8*i))&15u)<<(4*i) | ((raw>>(8*i+4))&15u)<<(16+4*i);
    dst[row*8+word]=encoded;
#else
    dst[row*8+word]=raw;
#endif
    if(word==0) {
        device float* sb=(device float*)(dst+512);
        const float scale=float(s[out*(K/64)+g]);
        sb[row]=scale;
        sb[64+row]=float(b[out*(K/64)+g])-OFF*scale;
    }
}


[[max_total_threads_per_threadgroup(128)]] [[kernel]] void gx_prompt_packed_output(const device bfloat* x [[buffer(0)]],
    const device uint* packed [[buffer(1)]], const device float* xs [[buffer(4)]], constant MmArgs& shape [[buffer(5)]],
    device bfloat* y [[buffer(6)]], uint l [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int BM=32,GROUP=32;
    threadgroup bfloat tile[64*PAD + (GX_PAIR_OUTPUT_CODES ? 3072 : 0)];
    const int rowTiles=(shape.rows+BM-1)/BM, cols=shape.n/64;
    const int group=l/(rowTiles*GROUP), span=min(GROUP,cols-group*GROUP), rem=l-group*rowTiles*GROUP;
    const int col=group*GROUP+rem%span, row=(rem/span)*BM;
    constexpr int SM=BM/2, TM=SM/16;
    const int tm=SM*int(sg/2), tn=32*int(sg%2), t=32*sg+lane;
    const int live=clamp(shape.rows-row-tm,0,SM), groups=shape.k/64;
    const short2 home=frag_home(ushort(lane));
    const AmRows<TM> starts=am_rows<TM>(x,shape.k,xs,groups,row,min(BM,shape.rows-row),tm,home,nullptr,1);
    frag<float> acc[TM][2];
    TF_UNROLL
    for(short m=0;m<TM;++m) {acc[m][0]=frag<float>(0);acc[m][1]=frag<float>(0);}
    for(int g=0;g<groups;++g) {
        const device uint* record=packed+long(col*groups+g)*640;
        const device float* sb=(const device float*)(record+512);
        {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const Codes codes=am_load((const device uchar*)record+16*t);
            threadgroup bfloat* mine=tile+(t/2)*PAD+32*(t%2);
#if GX_PAIR_OUTPUT_CODES
            TF_UNROLL
            for (short i=0;i<4;++i) {
                const uint w=codes.v[0][i];
                ((threadgroup uint4*)mine)[i]=(uint4(w,w>>4,w>>8,w>>12)&0x000f000fu)|0x43004300u;
            }
#else
            am_codes(codes,mine);
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if(live>16*(TM-1)) am_step<TM,TM>(acc,starts,64*g,tile,sb,tn,home);
        else if(TM>1 && live>0) am_step<TM,1>(acc,starts,64*g,tile,sb,tn,home);
    }
    am_store<TM>(acc,y+long(row+tm)*shape.n+col*64+tn,shape.n,live,home);
}

// Produce both indirect dispatch sizes and one descriptor for each real routed tile.
kernel void gx_prompt_route_tiles(const device uint* offsets [[buffer(0)]], device int4* jobs [[buffer(1)]],
    device uint* dispatch [[buffer(2)]], constant uint& slots [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint counts[8];
    const uint start=offsets[t], end=t==255 ? slots:offsets[t+1], count=(end-start+63)/64;
    const uint local=simd_prefix_exclusive_sum(count);
    if(lane==31) counts[sg]=local+count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint waves=lane<8 ? counts[lane]:0, before=simd_prefix_exclusive_sum(waves);
    const uint base=simd_shuffle(before,ushort(sg))+local, total=simd_shuffle(before+waves,31);
    if(t==0) {
        jobs[0]=int4(total,0,0,0);
        dispatch[0]=total*64;dispatch[1]=1;dispatch[2]=1;
        dispatch[3]=total*96;dispatch[4]=1;dispatch[5]=1;
    }
    for(uint j=0;j<count;++j) jobs[1+base+j]=int4(t,start+64*j,min(64u,end-start-64*j),0);
}
template <int BM, int EXTRA_BF16 = 0>
[[kernel]] void gx_scheduled_glu(const device bfloat* X [[buffer(0)]], const device uint32_t* WG [[buffer(1)]],
                               const device bfloat* SG [[buffer(2)]], const device bfloat* BG [[buffer(3)]],
                               const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                               device bfloat* Y [[buffer(6)]], const device int32_t* OFFS [[buffer(7)]],
                               const device int32_t* ORDER [[buffer(8)]], const device uint32_t* WU [[buffer(9)]],
                               const device bfloat* SU [[buffer(10)]], const device bfloat* BU [[buffer(11)]],
                               constant float2& glu [[buffer(12)]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int SM = BM / 2, TM = SM / 16;
  threadgroup bfloat tile[64 * PAD + EXTRA_BF16];
  threadgroup float sb[NG * 128];
  int expert, row, rows, ct;
  const device int4* jobs=(const device int4*)OFFS;
  const int total=jobs[0].x, panel=int(tg.x)/(total*GT_GROUP), local=int(tg.x)-panel*total*GT_GROUP;
  ct=panel*GT_GROUP+local%GT_GROUP;
  const int4 job=jobs[1+local/GT_GROUP];
  expert=job.x;row=job.y;rows=job.z;
  const int c0 = ct * 32, t = int(sg) * 32 + int(lane), tr = t / 2;
  const bool up = ((tr >> 4) & 1) != 0;
  const long wrow = long(expert) * a.n + c0 + (tr >> 5) * 16 + (tr & 15);
  const int tm = SM * int(sg / 2), tn = 32 * int(sg % 2), live = clamp(rows - tm, 0, SM);
  const short2 home = frag_home(ushort(lane));
  const AmRows<TM> starts = am_rows<TM>(X, a.k, XS, a.k / TF_GROUP, row, rows, tm, home, ORDER, int(glu.x));
  frag<float> acc[TM][2];
  gt_k_loop<TM>(acc, starts, a.k, live, (const device uchar*)(up ? WU : WG) + wrow * (a.k * TF_BITS / 8) + HALF_BYTES * (t % 2),
                (up ? SU : SG) + wrow * (a.k / TF_GROUP), (up ? BU : BG) + wrow * (a.k / TF_GROUP), tile, sb, tn, uint(t), home);
  am_store_glu<TM>(acc, Y + long(row + tm) * a.n + c0 + tn / 2, a.n, live, home, glu.y);
}

// tf_affine_gather_scatter_BM at the launch's row and column tiles: sorted row i's outputs to row DST[i] of Y.
template <int BM, int EXTRA_BF16 = 0,bool PAIRS=false>
[[kernel]] void gx_scheduled_down(const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
                                   const device bfloat* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
                                   const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                                   device TF_OUT_T* Y [[buffer(6)]], const device int32_t* OFFS [[buffer(7)]],
                                   const device int32_t* DST [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tile[64 * PAD + EXTRA_BF16];
  threadgroup float sb[NG * 128];
  int expert, row, rows, ct;
  const device int4* jobs=(const device int4*)OFFS;
  const int total=jobs[0].x, panel=int(tg.x)/(total*GT_GROUP), local=int(tg.x)-panel*total*GT_GROUP;
  ct=panel*GT_GROUP+local%GT_GROUP;
  const int4 job=jobs[1+local/GT_GROUP];
  expert=job.x;row=job.y;rows=job.z;
  const int col = ct * 64;
  gt_block<BM,PAIRS>(X, a.k, XS, a.k / TF_GROUP, row, rows, a.k, a.n, col, long(expert) * a.n + col, W, S, B, Y, tile, sb, sg,
               lane, DST);
}

template [[host_name("gx_scheduled_glu_64")]] [[kernel]] decltype(gx_scheduled_glu<64>) gx_scheduled_glu<64>;
template [[host_name("gx_scheduled_glu_resident_64")]] [[kernel]] decltype(gx_scheduled_glu<64,6144>) gx_scheduled_glu<64,6144>;
template [[host_name("gx_scheduled_down_64")]] [[kernel]] decltype(gx_scheduled_down<64>) gx_scheduled_down<64>;
template [[host_name("gx_scheduled_down_resident_64")]] [[kernel]] decltype(gx_scheduled_down<64,6144>) gx_scheduled_down<64,6144>;

template [[host_name("gx_scheduled_down_pairs")]] [[kernel]] decltype(gx_scheduled_down<64,6144,true>) gx_scheduled_down<64,6144,true>;

// Group tiles from four neighboring heads while preserving the original affine product.
template<bool SUMS>
[[kernel]] void gx_group_heads(const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
                             const device bfloat* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
                             const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                             device TF_OUT_T* Y [[buffer(6)]], constant MmStrides& st [[buffer(7)]], device float* output_sums [[buffer(8)]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat tile[64 * PAD];
  threadgroup float sb[NG * 128];
  constexpr int BM = 64;
  constexpr uint span = 4;
  const uint id = tg.x, cols = a.n / 64, row_tiles = (a.rows + BM - 1) / BM;
  const uint per_group = span * cols * row_tiles, group = id / per_group, local = id % per_group;
  const int b = int(group * span + (local / cols) % span);
  const int row = int(local / (span * cols)) * BM, col = int(local % cols) * 64;
  am_block<BM>(X + long(b) * st.x_batch, st.x_row, XS + long(b) * st.sums_batch * (a.k / TF_GROUP),
               st.sums_row * (a.k / TF_GROUP), row, min(BM, a.rows - row), a.k, st.y_row, col,
               long(b) * st.w_batch + col, W, S, B, Y + long(b) * st.y_batch, tile, sb, sg, lane);
  if constexpr (SUMS) {
    // All four SIMD groups have completed the original rounded 64-column tile.
    threadgroup_barrier(mem_flags::mem_device);
    const int r=row+int(sg*32+lane);
    if (sg<2 && r<a.rows) {
      const long start=long(r)*st.y_row+long(b)*st.y_batch+col;
      float sum=0.0f;
      for (short i=0;i<64;++i) sum+=float(Y[start+i]);
      output_sums[start/64]=sum;
    }
  }
}
template [[host_name("gx_prompt_heads_group4")]] [[kernel]] decltype(gx_group_heads<false>) gx_group_heads<false>;
template [[host_name("gx_prompt_heads_output_sums")]] [[kernel]] decltype(gx_group_heads<true>) gx_group_heads<true>;

// Each weight word holds exactly the eight 4-bit operands consumed by one
// tensor-unit lane. The group epilogue uses the original scale and bias.
template<bool LANE_MAJOR>
kernel void gx_pack_fragments(const device uint* w [[buffer(0)]], const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]], device uint* dest [[buffer(3)]], constant uint& K [[buffer(4)]],
    uint at [[thread_position_in_grid]]) {
    const uint tile=at/512, local=at%512, groups=K/64, group=tile%groups, output_tile=tile/groups;
    const uint col_pair=local/256, half_tile=local%2;
    const uint lane=LANE_MAJOR ? (local/8)%32 : (local/2)%32;
    const uint q=LANE_MAJOR ? (local/2)%4 : (local/64)%4;
    const short2 home=frag_home(ushort(lane));
    const uint row=output_tile*64+col_pair*32+half_tile*16+home.y;
    const uint k=64*group+16*q+home.x;
    const device ushort* words=(const device ushort*)w;
    const uint a=words[(long(row)*K+k)/4], b=words[(long(row+8)*K+k)/4];
    // Each 16-bit half of a uint is expanded into four adjacent bf16 codes.
    const uint even=(a&0x000fu)|((a&0x0f00u)>>4)|((b&0x000fu)<<8)|((b&0x0f00u)<<4);
    const uint odd=((a&0x00f0u)>>4)|((a&0xf000u)>>8)|((b&0x00f0u)<<4)|(b&0xf000u);
    device uint* record=dest+long(tile)*640;
    record[local]=even|(odd<<16);
    if(local<64) {
        const long param=long(output_tile*64+local)*groups+group;
        const float scale=float(scales[param]);
        device float* sb=(device float*)(record+512);
        sb[local]=scale;
        sb[64+local]=float(biases[param])-OFF*scale;
    }
}
template [[host_name("gx_pack_fragq")]] [[kernel]] decltype(gx_pack_fragments<false>) gx_pack_fragments<false>;
template [[host_name("gx_pack_fraglane")]] [[kernel]] decltype(gx_pack_fragments<true>) gx_pack_fragments<true>;

inline frag<bfloat> gx_fragment_codes(uint w) {
    const uint4 bits=((uint4(w,w>>4,w>>8,w>>12)&0x000f000fu)|0x43004300u);
    return frag<bfloat>(as_type<bfloat4>(bits.xy),as_type<bfloat4>(bits.zw));
}

template<bool LANE_MAJOR,int BM,int GROUP,bool SPLIT=false>
[[kernel]] void gx_dense_fragments(const device bfloat* x [[buffer(0)]], const device uint* packed [[buffer(1)]],
    const device float* sums [[buffer(4)]], constant MmArgs& shape [[buffer(5)]],
    device typename metal::conditional<SPLIT,float,bfloat>::type* y [[buffer(6)]],
    uint3 grid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint job=grid.x;
    const int rows=(shape.rows+BM-1)/BM, cols=shape.n/64, groups=shape.k/64;
    const int panel=int(job)/(rows*GROUP), span=min(GROUP,cols-panel*GROUP), local=int(job)-panel*rows*GROUP;
    const int col=panel*GROUP+local%span, row=local/span*BM;
    constexpr int SM=BM/2, TM=SM/16;
    const int tm=SM*int(sg/2), tn=int(sg%2)*32, live=clamp(shape.rows-row-tm,0,SM);
    if (!live) return;
    const short2 home=frag_home(ushort(lane));
    const AmRows<TM> starts=am_rows<TM>(x,shape.k,sums,groups,row,min(BM,shape.rows-row),tm,home,nullptr,1);
    frag<float> acc[TM][2];
    TF_UNROLL
    for(short m=0;m<TM;++m){acc[m][0]=frag<float>(0);acc[m][1]=frag<float>(0);}
    const int parts=SPLIT ? shape.experts : 1;
    const int first=groups*int(grid.y)/parts, end=groups*(int(grid.y)+1)/parts;
    for(int g=first;g<end;++g) {
        const device uint* record=packed+long(col*groups+g)*640;
        const device uint2* words=(const device uint2*)(record+(sg%2)*256);
        frag<float> part[TM][2];
        TF_UNROLL
        for(short q=0;q<4;++q) {
            uint2 codes=words[LANE_MAJOR ? lane*4+q : q*32+lane];
            const auto lo=gx_fragment_codes(codes.x),hi=gx_fragment_codes(codes.y);
            TF_UNROLL
            for(short m=0;m<TM;++m) {
                const auto a=am_frag(starts.x[m][0],starts.x[m][1],64*g+16*q,home);
                if(q==0) am_first(part[m][0],part[m][1],a,lo,hi);
                else mma_16x32<false,true>(part[m][0],part[m][1],a,lo,hi);
            }
        }
        const device float* sb=(const device float*)(record+512);
        TF_UNROLL
        for(short m=0;m<TM;++m) {
            const float x0=starts.s[m][0][g],x1=starts.s[m][1][g];
            TF_UNROLL
            for(short j=0;j<2;++j) {
                TF_UNROLL
                for(short e=0;e<4;++e) {
                    const uint c=tn+16*j+home.x+e;
                    acc[m][j][e]+=sb[c]*part[m][j][e]+sb[64+c]*x0;
                    acc[m][j][4+e]+=sb[c]*part[m][j][4+e]+sb[64+c]*x1;
                }
            }
        }
    }
    if constexpr (SPLIT) {
        static_assert(TM==1);
        device float* out=y+(long(grid.y)*shape.rows+row+tm)*shape.n+64*col+tn;
        for(short j=0;j<2;++j) frag_put_in(acc[0][j],out,shape.n,0,16*j,home,live,32);
    } else {
        am_store<TM>(acc,y+long(row+tm)*shape.n+64*col+tn,shape.n,live,home);
    }
}

template [[host_name("gx_frag_output")]] [[kernel]] decltype(gx_dense_fragments<false,32,8>) gx_dense_fragments<false,32,8>;
template [[host_name("gx_verify_frag_parts")]] [[kernel]] decltype(gx_dense_fragments<false,32,8,true>) gx_dense_fragments<false,32,8,true>;

kernel void gx_verify_frag_merge(const device float* parts [[buffer(0)]], device bfloat* out [[buffer(1)]],
    constant uint2& shape [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i>=shape.x) return;
    float sum=0;
    for (uint p=0;p<shape.y;++p) sum+=parts[long(p)*shape.x+i];
    out[i]=bfloat(sum);
}

// All 256 expert counts are known here. The wide and narrow products have
// separate descriptor lists. The second list extends to the end of the scratch.
kernel void gx_shuffle_route_tiles(const device uint* offsets [[buffer(0)]],device int4* jobs [[buffer(1)]],
    device uint* dispatch [[buffer(2)]],constant uint& slots [[buffer(3)]],uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 waves[8];
    const uint first=offsets[t],end=t==255?slots:offsets[t+1],length=end-first;
    const uint4 count=uint4((length+63)/64,(length+31)/32,(length+127)/128,0u),local=simd_prefix_exclusive_sum(count);
    if(lane==31) waves[sg]=local+count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint4 wave=lane<8?waves[lane]:uint4(0),before=simd_prefix_exclusive_sum(wave);
    const uint4 base=simd_shuffle(before,ushort(sg))+local,total=simd_shuffle(before+wave,31);
    if(t==0) {
        jobs[0]=int4(total.x,0,0,0);jobs[2048]=int4(total.y,0,0,0);jobs[8192]=int4(total.z,0,0,0);
        dispatch[0]=total.y*64;dispatch[1]=1;dispatch[2]=1;
        dispatch[3]=total.x*96;dispatch[4]=1;dispatch[5]=1;
        dispatch[6]=total.y*48;dispatch[7]=1;dispatch[8]=1;
        dispatch[9]=total.z*64;dispatch[10]=1;dispatch[11]=1;
        dispatch[12]=total.z*96;dispatch[13]=1;dispatch[14]=1;
        dispatch[15]=total.x*64;dispatch[16]=1;dispatch[17]=1;
    }
    for(uint j=0;j<count.x;++j) jobs[1+base.x+j]=int4(t,first+64*j,min(64u,length-64*j),0);
    for(uint j=0;j<count.y;++j) jobs[2049+base.y+j]=int4(t,first+32*j,min(32u,length-32*j),0);
    for(uint j=0;j<count.z;++j) jobs[8193+base.z+j]=int4(t,first+128*j,min(128u,length-128*j),0);
}

#define GX_SHUFFLE_META 0
#define GX_HALF_BRANCHLESS 0
// Each pair of neighboring SIMD lanes reads two adjacent four-code words.
// One shuffle exchanges one word from each of the two independent depth pairs.
inline ushort4 gx_transpose_weight(const device uint* bank,int k,int g,int row,short2 home) {
    const uint slice=uint(home.x)/4, odd=slice&1u;
    const device uint* base=bank+row*(k/8)+g*8+odd*2+slice/2;
    const uint first=base[0], second=base[4];
#if GX_HALF_BRANCHLESS
    const uint offset=odd*16;
    const uint send=((first>>(16-offset))&65535u)|(second<<(offset)&0xffff0000u);
    const ushort2 other=as_type<ushort2>(simd_shuffle_xor(send,ushort(1)));
    const ushort lo=ushort(first>>offset),hi=ushort(second>>offset);
    return odd ? ushort4(other.x,lo,other.y,hi):ushort4(lo,other.x,hi,other.y);
#else
    const ushort2 a=as_type<ushort2>(first),b=as_type<ushort2>(second);
    const uint send=as_type<uint>(odd?ushort2(a.x,b.x):ushort2(a.y,b.y));
    const ushort2 other=as_type<ushort2>(simd_shuffle_xor(send,ushort(1)));
    return odd ? ushort4(other.x,a.y,other.y,b.y):ushort4(a.x,other.x,b.x,other.y);
#endif
}

#undef GX_HALF_BRANCHLESS
// Each SIMD group reads one 16-column block from each right operand. GLU
// pairs gate and up at the same physical row. Down uses consecutive blocks.
inline bfloat4 gx_raw_codes(ushort word) {
    const ushort4 values=ushort4(word,word>>4,word>>8,word>>12);
    return as_type<bfloat4>((values&15u)|ushort4(0x4300));
}

template<int TM, bool DICT = false>
inline void gx_raw_frag_loop(thread frag<float> (&acc)[TM][2],thread const AmRows<TM>& inputs,
    int k,int live,const device uint* w0,const device uint* w1,const device bfloat* s0,
    const device bfloat* s1,const device bfloat* b0,const device bfloat* b1,short2 home,uint lane) {
    TF_UNROLL
    for(short m=0;m<TM;++m) { acc[m][0]=frag<float>(0);acc[m][1]=frag<float>(0); }
    if(live==0) return;
    const int groups=k/64;
    ushort4 upcoming[2][2];
    { const int following=0;
        
        TF_UNROLL
        for(short j=0;j<2;++j) {
            upcoming[j][0]=gx_transpose_weight(j?w1:w0,k,following,home.y,home);
            upcoming[j][1]=gx_transpose_weight(j?w1:w0,k,following,home.y+8,home);
        }
    }
    for(int g=0;g<groups;++g) {
        ushort4 slices[2][2];
        TF_UNROLL
        for(short j=0;j<2;++j) {
            slices[j][0]=upcoming[j][0];
            slices[j][1]=upcoming[j][1];
        }
        const int following=min(g+1,groups-1);
        
        TF_UNROLL
        for(short j=0;j<2;++j) {
            upcoming[j][0]=gx_transpose_weight(j?w1:w0,k,following,home.y,home);
            upcoming[j][1]=gx_transpose_weight(j?w1:w0,k,following,home.y+8,home);
        }
        frag<float> part[TM][2];
        TF_UNROLL
        for(short q=0;q<4;++q) {
            const int offset=(64*g+16*q+home.x)/4;
            frag<bfloat> right[2];
            TF_UNROLL
            for(short j=0;j<2;++j) {
                right[j]=frag<bfloat>(gx_raw_codes(slices[j][0][q]),gx_raw_codes(slices[j][1][q]));
            }
            TF_UNROLL
            for(short m=0;m<TM;++m) {
                const auto left=am_frag(inputs.x[m][0],inputs.x[m][1],64*g+16*q,home);
                if(q==0) am_first(part[m][0],part[m][1],left,right[0],right[1]);
                else mma_16x32<false,true>(part[m][0],part[m][1],left,right[0],right[1]);
            }
        }
        TF_UNROLL
        for(short j=0;j<2;++j) {
            const device bfloat* scales=j?s1:s0;
            const device bfloat* biases=j?b1:b0;
#if GX_SHUFFLE_META
            const uint location=(lane%16)*groups+g;
            float scale, bias;
            if constexpr (DICT) {
                const float2 pair=((const device float2*)biases)[((const device ushort*)scales)[location]];
                scale=pair.x; bias=pair.y;
            } else {
                scale=float(scales[location]); bias=float(biases[location])-OFF*scale;
            }
#endif
            TF_UNROLL
            for(short e=0;e<4;++e) {
                const uint column=home.x+TF_COL(e);
#if GX_SHUFFLE_META
                const float s=simd_shuffle(scale,ushort(column)),b=simd_shuffle(bias,ushort(column));
#else
                float s, b;
                if constexpr (DICT) {
                    const float2 pair=((const device float2*)biases)[((const device ushort*)scales)[column*groups+g]];
                    s=pair.x; b=pair.y;
                } else {
                    s=float(scales[column*groups+g]); b=float(biases[column*groups+g])-OFF*s;
                }
#endif
                TF_UNROLL
                for(short m=0;m<TM;++m) {
                    acc[m][j][e]+=s*part[m][j][e]+b*inputs.s[m][0][g];
                    acc[m][j][4+e]+=s*part[m][j][4+e]+b*inputs.s[m][1][g];
                }
            }
        }
    }
}

template<bool DICT>
[[kernel]] void gx_half_shuffle_glu_impl(const device bfloat* X [[buffer(0)]], const device uint32_t* WG [[buffer(1)]],
                               const device bfloat* SG [[buffer(2)]], const device bfloat* BG [[buffer(3)]],
                               const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                               device bfloat* Y [[buffer(6)]], const device int32_t* OFFS [[buffer(7)]],
                               const device int32_t* ORDER [[buffer(8)]], const device uint32_t* WU [[buffer(9)]],
                               const device bfloat* SU [[buffer(10)]], const device bfloat* BU [[buffer(11)]],
                               constant float2& glu [[buffer(12)]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int SM = 16, TM = SM / 16;
  int expert, row, rows, ct;
  const device int4* jobs=(const device int4*)OFFS+2048;
  const int total=jobs[0].x, panel=int(tg.x)/(total*GT_GROUP), local=int(tg.x)-panel*total*GT_GROUP;
  ct=panel*GT_GROUP+local%GT_GROUP;
  const int4 job=jobs[1+local/GT_GROUP];
  expert=job.x;row=job.y;rows=job.z;
  const int c0=ct*32;
  const int tm = SM * int(sg / 2), tn = 32 * int(sg % 2), live = clamp(rows - tm, 0, SM);
  const short2 home = frag_home(ushort(lane));
  const AmRows<TM> starts = am_rows<TM>(X, a.k, XS, a.k / TF_GROUP, row, rows, tm, home, ORDER, int(glu.x));
  frag<float> acc[TM][2];
  const long first=long(expert)*a.n+c0+tn/2;
  gx_raw_frag_loop<TM, DICT>(acc,starts,6144,live,WG+first*(a.k/8),WU+first*(a.k/8),SG+first*(a.k/64),
      SU+first*(a.k/64),DICT ? BG : BG+first*(a.k/64),DICT ? BU : BU+first*(a.k/64),home,lane);
  am_store_glu<TM>(acc, Y + long(row + tm) * a.n + c0 + tn / 2, a.n, live, home, glu.y);
}
template [[host_name("gx_half_shuffle_glu")]] [[kernel]] decltype(gx_half_shuffle_glu_impl<false>) gx_half_shuffle_glu_impl<false>;
template [[host_name("gx_half_shuffle_glu_pairs")]] [[kernel]] decltype(gx_half_shuffle_glu_impl<true>) gx_half_shuffle_glu_impl<true>;
#undef GX_SHUFFLE_META

// Eight SIMD groups cover 32 expert rows and 128 output columns.
inline ushort4 gx_down_transpose_weight(const device uint* bank,int k,int g,int row,short2 home) {
    const uint slice=uint(home.x)/4;
    const device ushort4* base=(const device ushort4*)bank;
    const ushort4 initial=base[row*(k/16)+g*4+slice];
    const ushort2 across1=as_type<ushort2>(simd_shuffle_xor(
        as_type<uint>((slice&1)?initial.xz:initial.yw),ushort(1)));
    const ushort4 exchanged=(slice&1)?ushort4(across1.x,initial.y,across1.y,initial.w):
                                    ushort4(initial.x,across1.x,initial.z,across1.y);
    const ushort2 across8=as_type<ushort2>(simd_shuffle_xor(
        as_type<uint>((slice&2)?exchanged.xy:exchanged.zw),ushort(8)));
    return (slice&2)?ushort4(across8,exchanged.zw):ushort4(exchanged.xy,across8);
}
template<int TM>
inline void gx_down_frag_loop(thread frag<float> (&acc)[TM][2],thread const AmRows<TM>& inputs,
    int k,int live,const device uint* w0,const device uint* w1,const device bfloat* s0,
    const device bfloat* s1,const device bfloat* b0,const device bfloat* b1,short2 home,uint lane) {
    TF_UNROLL
    for(short m=0;m<TM;++m) { acc[m][0]=frag<float>(0);acc[m][1]=frag<float>(0); }
    if(live==0) return;
    const int groups=k/64;
    for(int g=0;g<groups;++g) {
        ushort4 slices[2][2];
        TF_UNROLL
        for(short j=0;j<2;++j) {
            slices[j][0]=gx_down_transpose_weight(j?w1:w0,k,g,home.y,home);
            slices[j][1]=gx_down_transpose_weight(j?w1:w0,k,g,home.y+8,home);
        }
        frag<float> part[TM][2];
        TF_UNROLL
        for(short q=0;q<4;++q) {
            const int offset=(64*g+16*q+home.x)/4;
            frag<bfloat> right[2];
            TF_UNROLL
            for(short j=0;j<2;++j) {
                right[j]=frag<bfloat>(gx_raw_codes(slices[j][0][q]),gx_raw_codes(slices[j][1][q]));
            }
            TF_UNROLL
            for(short m=0;m<TM;++m) {
                const auto left=am_frag(inputs.x[m][0],inputs.x[m][1],64*g+16*q,home);
                if(q==0) am_first(part[m][0],part[m][1],left,right[0],right[1]);
                else mma_16x32<false,true>(part[m][0],part[m][1],left,right[0],right[1]);
            }
        }
        TF_UNROLL
        for(short j=0;j<2;++j) {
            const device bfloat* scales=j?s1:s0;
            const device bfloat* biases=j?b1:b0;
#if GX_SHUFFLE_META
            const uint location=(lane%16)*groups+g;
            const float2 pair=((const device float2*)biases)[((const device ushort*)scales)[location]]; const float scale=pair.x,bias=pair.y;
#endif
            TF_UNROLL
            for(short e=0;e<4;++e) {
                const uint column=home.x+TF_COL(e);
#if GX_SHUFFLE_META
                const float s=simd_shuffle(scale,ushort(column)),b=simd_shuffle(bias,ushort(column));
#else
                const float2 pair=((const device float2*)biases)[((const device ushort*)scales)[column*groups+g]]; const float s=pair.x,b=pair.y;
#endif
                TF_UNROLL
                for(short m=0;m<TM;++m) {
                    acc[m][j][e]+=s*part[m][j][e]+b*inputs.s[m][0][g];
                    acc[m][j][4+e]+=s*part[m][j][4+e]+b*inputs.s[m][1][g];
                }
            }
        }
    }
}
// am_block<BM> on gt_k_loop, outputs scattered to rows dst[i].
template <int BM>
inline void gx_down_block(const device bfloat* x, int ldx, const device float* xs, int ldxs, int row, int rows, int K,
                     int ldy, int col, long wrow0, const device uint32_t* w, const device bfloat* scales,
                     const device bfloat* biases, device TF_OUT_T* y,
                     uint sg, uint lane, const device int32_t* dst) {
  constexpr int SM = 16;
  constexpr int TM = SM / 16;
  const int tm = SM * int(sg / 4), tn = 32 * int(sg % 4), live = clamp(rows - tm, 0, SM);
  const short2 home = frag_home(ushort(lane));
  const AmRows<TM> starts = am_rows<TM>(x, ldx, xs, ldxs, row, rows, tm, home, nullptr, 1);
  frag<float> acc[TM][2];
  const long first=wrow0+tn;
  gx_down_frag_loop<TM>(acc,starts,K,live,w+first*(K/8),w+(first+16)*(K/8),scales+first*(K/64),
      scales+(first+16)*(K/64),biases,biases,home,lane);
  if (live > 0) am_scatter<TM>(acc, y, dst + row + tm, ldy, col + tn, live, home);
}

template <int BM>
[[kernel]] void gx_wide_down(const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
                                   const device bfloat* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
                                   const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                                   device TF_OUT_T* Y [[buffer(6)]], const device int32_t* OFFS [[buffer(7)]],
                                   const device int32_t* DST [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  int expert, row, rows, ct;
  const device int4* descriptors=((const device int4*)OFFS)+2048;
  const int count=descriptors[0].x, columns=a.n/128;
  const int panel=int(tg.x)/(count*32), within=int(tg.x)-panel*count*32;
  const int span=min(32,columns-panel*32);
  ct=panel*32+within%span;
  const int4 descriptor=descriptors[1+within/span];
  expert=descriptor.x; row=descriptor.y; rows=descriptor.z;
  const int col = ct * 128;
  gx_down_block<BM>(X, a.k, XS, a.k / TF_GROUP, row, rows, a.k, a.n, col, long(expert) * a.n + col, W, S, B, Y, sg,
               lane, DST);
}

template [[host_name("gx_wide_down_pairs")]] [[kernel]] decltype(gx_wide_down<32>) gx_wide_down<32>;

// One tile has exactly the same total bytes as its 4-bit codes and its
// original bf16 scales and biases. Gate/up takes alternate 16-row blocks.
constant constexpr uint GX_WEIGHT_WORDS=576;
inline uint gx_physical_row(bool glu,uint tile,uint row) {
    return glu ? tile*32+(row/32)*16+(row%16) : tile*64+row;
}
[[kernel]] void gx_pack_expert_weights(const device uint* w0 [[buffer(0)]],const device bfloat* s0 [[buffer(1)]],
    const device bfloat* b0 [[buffer(2)]],const device uint* w1 [[buffer(3)]],const device bfloat* s1 [[buffer(4)]],
    const device bfloat* b1 [[buffer(5)]],device uint* dest [[buffer(6)]],constant uint2& shape [[buffer(7)]],
    uint at [[thread_position_in_grid]]) {
    const uint tile=at/512,local=at%512,groups=shape.x/64,g=tile%groups,block=tile/groups;
    const uint lane=(local/2)%32,q=(local/64)%4;
    const short2 home=frag_home(ushort(lane));
    const uint logical=(local/256)*32+(local%2)*16+home.y;
    const bool up=shape.y && (logical&16);
    const uint row=gx_physical_row(shape.y,block,logical),k=64*g+16*q+home.x;
    const device ushort* w=(const device ushort*)(up?w1:w0);
    const uint a=w[(long(row)*shape.x+k)/4],b=w[(long(row+8)*shape.x+k)/4];
    const uint even=(a&15u)|((a&0x0f00u)>>4)|((b&15u)<<8)|((b&0x0f00u)<<4);
    const uint odd=((a&0x00f0u)>>4)|((a&0xf000u)>>8)|((b&0x00f0u)<<4)|(b&0xf000u);
    device uint* record=dest+long(tile)*GX_WEIGHT_WORDS;
    record[local]=even|(odd<<16);
    if(local<64) {
        const bool second=shape.y && (local&16);
        const long pos=long(gx_physical_row(shape.y,block,local))*groups+g;
        record[512+local]=as_type<uint>(bfloat2((second?s1:s0)[pos],(second?b1:b0)[pos]));
    }
}

inline frag<bfloat> gx_expert_fragment(uint w) {
    const uint4 bits=(uint4(w,w>>4,w>>8,w>>12)&0x000f000fu)|0x43004300u;
    return frag<bfloat>(as_type<bfloat4>(bits.xy),as_type<bfloat4>(bits.zw));
}
template<int TM>
inline void gx_expert_packed_loop(thread frag<float> (&acc)[TM][2],thread const AmRows<TM>& xs,int K,int live,
    const device uint* weights,int tn,uint t,short2 home) {
    TF_UNROLL
    for(short m=0;m<TM;++m) {acc[m][0]=frag<float>(0);acc[m][1]=frag<float>(0);}
    if(live==0) return;
    const uint lane=t%32;
    for(int g=0;g<K/64;++g) {
        const device uint* record=weights+long(g)*GX_WEIGHT_WORDS;
        const device uint2* bits=(const device uint2*)(record+tn*8);
        frag<float> part[TM][2];
        TF_UNROLL
        for(short q=0;q<4;++q) {
            const uint2 pair=bits[q*32+lane];
            const auto lo=gx_expert_fragment(pair.x),hi=gx_expert_fragment(pair.y);
            TF_UNROLL
            for(short m=0;m<TM;++m) {
                const auto left=am_frag(xs.x[m][0],xs.x[m][1],g*64+q*16,home);
                if(q==0) am_first(part[m][0],part[m][1],left,lo,hi);
                else mma_16x32<false,true>(part[m][0],part[m][1],left,lo,hi);
            }
        }
        TF_UNROLL
        for(short j=0;j<2;++j) {
            TF_UNROLL
            for(short e=0;e<4;++e) {
                const uint col=tn+16*j+home.x+TF_COL(e);
                const bfloat2 sb=as_type<bfloat2>(record[512+col]);
                const float s=float(sb.x),b=float(sb.y)-OFF*s;
                TF_UNROLL
                for(short m=0;m<TM;++m) {
                    acc[m][j][e]+=s*part[m][j][e]+b*xs.s[m][0][g];
                    acc[m][j][4+e]+=s*part[m][j][4+e]+b*xs.s[m][1][g];
                }
            }
        }
    }
}

template<bool GLU>
[[kernel]] void gx_shared_packed(const device bfloat* x [[buffer(0)]], const device uint* packed [[buffer(1)]],
    const device float* sums [[buffer(4)]], constant MmArgs& shape [[buffer(5)]], device bfloat* out [[buffer(6)]],
    constant float& limit [[buffer(7)]], uint job [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int width = GLU ? 32 : 64;
    const int rows = (shape.rows+31)/32, cols = shape.n/width;
    const int panel = int(job)/(rows*32), span = min(32, cols-panel*32);
    const int local = int(job)-panel*rows*32;
    const int col = panel*32+local%span, row = (local/span)*32;
    const int tm = 16*int(sg/2), tn = 32*int(sg%2);
    const int live = clamp(shape.rows-row-tm,0,16);
    const short2 home = frag_home(ushort(lane));
    const int groups = shape.k/64;
    const AmRows<1> starts = am_rows<1>(x,shape.k,sums,groups,row,min(32,shape.rows-row),tm,home,nullptr,1);
    frag<float> acc[1][2];
    gx_expert_packed_loop<1>(acc,starts,shape.k,live,packed+long(col)*groups*GX_WEIGHT_WORDS,
                             tn,32*sg+lane,home);
    device bfloat* y = out+long(row+tm)*shape.n+col*width;
    if constexpr (GLU) am_store_glu<1>(acc,y+tn/2,shape.n,live,home,limit);
    else am_store<1>(acc,y+tn,shape.n,live,home);
}
template [[host_name("gx_shared_gate_up")]] [[kernel]] decltype(gx_shared_packed<true>) gx_shared_packed<true>;
template [[host_name("gx_shared_down")]] [[kernel]] decltype(gx_shared_packed<false>) gx_shared_packed<false>;

// BM=128, BN=64 (32 gate + 32 up for GLU, 64 for Down), BK=128 TG-shared NAX MoE FFN.
// 8 simdgroups (256 threads) cooperatively dequantize 64x128 4-bit weights into Ws[64*136]
// (17.0 KB), sharing weights across 4x2 SGs with zero rowSums needed.
template<bool PAIRS>
inline void gx_load_sb_seg128(const device bfloat* sptr, const device bfloat* bptr, int g,
                              thread float& sc, thread float& bi) {
    if constexpr (PAIRS) {
        const bfloat2 pair = ((const device bfloat2*)bptr)[((const device ushort*)sptr)[g]];
        sc = float(pair.x); bi = float(pair.y);
    } else {
        sc = float(sptr[g]); bi = float(bptr[g]);
    }
}

inline void gx_dequant_32(uint4 w4, float sc, float bi, threadgroup bfloat4* dst) {
    const float b_off = bi - 128.0f * sc;
    TF_UNROLL
    for (short i = 0; i < 4; ++i) {
        const uint w = w4[i];
        const ushort4 n0 = ushort4(w & 15u, (w >> 4) & 15u, (w >> 8) & 15u, (w >> 12) & 15u);
        const ushort4 n1 = ushort4((w >> 16) & 15u, (w >> 20) & 15u, (w >> 24) & 15u, (w >> 28) & 15u);
        dst[2 * i] = bfloat4(fma(float4(as_type<bfloat4>(n0 | ushort4(0x4300u))), sc, b_off));
        dst[2 * i + 1] = bfloat4(fma(float4(as_type<bfloat4>(n1 | ushort4(0x4300u))), sc, b_off));
    }
}

template<typename P>
inline void gx_load_b_coop(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    TF_UNROLL
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template<typename P>
inline void gx_load_a_coop(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    TF_UNROLL
    for (short j = 0; j < 4; ++j) { pa[j] = r0[j]; pa[4 + j] = r1[j]; }
}

inline frag<bfloat> gx_frag_a_off(const device bfloat* xk, uint off0, uint off1) {
    return frag<bfloat>(*(const device bfloat4*)(xk + off0), *(const device bfloat4*)(xk + off1));
}

template<bool PAIRS>
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void gx_moe_seg128_glu_impl(
    const device bfloat* X [[buffer(0)]], const device uint32_t* WG [[buffer(1)]],
    const device bfloat* SG [[buffer(2)]], const device bfloat* BG [[buffer(3)]],
    const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
    device bfloat* Y [[buffer(6)]], const device int32_t* OFFS [[buffer(7)]],
    const device int32_t* ORDER [[buffer(8)]], const device uint32_t* WU [[buffer(9)]],
    const device bfloat* SU [[buffer(10)]], const device bfloat* BU [[buffer(11)]],
    constant float2& glu [[buffer(12)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    (void)XS;
    threadgroup bfloat Ws[64 * 136];
    const device int4* jobs = (const device int4*)OFFS + 8192;
    const int total = jobs[0].x;
    const int panel = int(tg.x) / (total * GT_GROUP), local = int(tg.x) - panel * total * GT_GROUP;
    const int ct = panel * GT_GROUP + local % GT_GROUP;
    const int4 job = jobs[1 + local / GT_GROUP];
    const int expert = job.x, row = job.y, rows = job.z;
    const int c0 = ct * 32;
    const uint t = sg * 32 + lane;
    const int sg_m = int(sg >> 1), sg_n = int(sg & 1);
    const int tm = 32 * sg_m, tn = 32 * sg_n, live = clamp(rows - tm, 0, 32);
    const short2 home = frag_home(ushort(lane));
    const int k_div = int(glu.x);
    uint a_off[2][2];
    TF_UNROLL
    for (short m = 0; m < 2; ++m) {
        TF_UNROLL
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, rows - 1);
            a_off[m][i] = uint(ORDER[row + r] / k_div) * uint(a.k) + uint(home.x);
        }
    }
    const uint rw = t >> 2, ch = t & 3u, goff = ch >> 1;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const long wrow = long(expert) * a.n + c0 + int((rw >> 5) * 16 + (rw & 15));
    const int groups = a.k / 64;
    const device uint* wbase = (is_up ? WU : WG) + wrow * (a.k / 8) + goff * 8 + (ch & 1u) * 4;
    const device bfloat* sbase = (is_up ? SU : SG) + wrow * groups + goff;
    const device bfloat* bbase = PAIRS ? (is_up ? BU : BG) : (is_up ? BU : BG) + wrow * groups + goff;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136 + ch * 32);

    using namespace mpp::tensor_ops;
    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    TF_UNROLL
    for (short e = 0; e < 16; ++e) { c0_acc[e] = 0.0f; c1_acc[e] = 0.0f; }

    for (int g = 0; g < groups; g += 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 w4 = *(const device uint4*)(wbase + g * 8);
        float sc, bi;
        gx_load_sb_seg128<PAIRS>(sbase, bbase, g, sc, bi);
        gx_dequant_32(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const device bfloat* xg = X + g * 64;
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < 128; kk += 32) {
                volatile int compiler_barrier;
                TF_UNROLL
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    gx_load_b_coop(pb, Ws, 136, tn, koff, home);
                    gx_load_a_coop(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        gx_load_a_coop(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
                (void)compiler_barrier;
            }
        }
    }
    if (live > 0) {
        frag<float> acc[2][2];
        TF_UNROLL
        for (short e = 0; e < 8; ++e) {
            acc[0][0][e] = c0_acc[e]; acc[0][1][e] = c0_acc[8 + e];
            acc[1][0][e] = c1_acc[e]; acc[1][1][e] = c1_acc[8 + e];
        }
        am_store_glu<2>(acc, Y + long(row + tm) * a.n + c0 + tn / 2, a.n, live, home, glu.y);
    }
}
template [[host_name("gx_moe_seg128_glu")]] [[kernel]] decltype(gx_moe_seg128_glu_impl<false>) gx_moe_seg128_glu_impl<false>;
template [[host_name("gx_moe_seg128_glu_pairs")]] [[kernel]] decltype(gx_moe_seg128_glu_impl<true>) gx_moe_seg128_glu_impl<true>;

template<bool PAIRS>
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void gx_moe_seg128_down_impl(
    const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
    const device bfloat* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
    const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
    device TF_OUT_T* Y [[buffer(6)]], const device int32_t* OFFS [[buffer(7)]],
    const device int32_t* DST [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    (void)XS;
    threadgroup bfloat Ws[64 * 136];
    const device int4* jobs = (const device int4*)OFFS + 8192;
    const int total = jobs[0].x;
    const int panel = int(tg.x) / (total * GT_GROUP), local = int(tg.x) - panel * total * GT_GROUP;
    const int ct = panel * GT_GROUP + local % GT_GROUP;
    const int4 job = jobs[1 + local / GT_GROUP];
    const int expert = job.x, row = job.y, rows = job.z;
    const int col = ct * 64;
    const uint t = sg * 32 + lane;
    const int sg_m = int(sg >> 1), sg_n = int(sg & 1);
    const int tm = 32 * sg_m, tn = 32 * sg_n, live = clamp(rows - tm, 0, 32);
    const short2 home = frag_home(ushort(lane));
    const int r0 = min(tm + home.y, rows - 1), r1 = min(tm + home.y + 8, rows - 1);
    const int r2 = min(tm + 16 + home.y, rows - 1), r3 = min(tm + 16 + home.y + 8, rows - 1);
    const device bfloat* xr0 = X + long(row + r0) * a.k + home.x;
    const device bfloat* xr1 = X + long(row + r1) * a.k + home.x;
    const device bfloat* xr2 = X + long(row + r2) * a.k + home.x;
    const device bfloat* xr3 = X + long(row + r3) * a.k + home.x;

    const uint rw = t >> 2, ch = t & 3u, goff = ch >> 1;
    const long wrow = long(expert) * a.n + col + int(rw);
    const int groups = a.k / 64;
    const device uint* wbase = W + wrow * (a.k / 8) + goff * 8 + (ch & 1u) * 4;
    const device bfloat* sbase = S + wrow * groups + goff;
    const device bfloat* bbase = PAIRS ? B : B + wrow * groups + goff;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136 + ch * 32);

    using namespace mpp::tensor_ops;
    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    TF_UNROLL
    for (short e = 0; e < 16; ++e) { c0_acc[e] = 0.0f; c1_acc[e] = 0.0f; }

    for (int g = 0; g < groups; g += 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 w4 = *(const device uint4*)(wbase + g * 8);
        float sc, bi;
        gx_load_sb_seg128<PAIRS>(sbase, bbase, g, sc, bi);
        gx_dequant_32(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const int kg = g * 64;
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < 128; kk += 32) {
                volatile int compiler_barrier;
                TF_UNROLL
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    gx_load_b_coop(pb, Ws, 136, tn, koff, home);
                    gx_load_a_coop(pa, xr0 + kg + koff, xr1 + kg + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        gx_load_a_coop(pa, xr2 + kg + koff, xr3 + kg + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
                (void)compiler_barrier;
            }
        }
    }
    if (live > 0) {
        frag<float> acc[2][2];
        TF_UNROLL
        for (short e = 0; e < 8; ++e) {
            acc[0][0][e] = c0_acc[e]; acc[0][1][e] = c0_acc[8 + e];
            acc[1][0][e] = c1_acc[e]; acc[1][1][e] = c1_acc[8 + e];
        }
        am_scatter<2>(acc, Y, DST + row + tm, a.n, col + tn, live, home);
    }
}
template [[host_name("gx_moe_seg128_down")]] [[kernel]] decltype(gx_moe_seg128_down_impl<false>) gx_moe_seg128_down_impl<false>;
template [[host_name("gx_moe_seg128_down_pairs")]] [[kernel]] decltype(gx_moe_seg128_down_impl<true>) gx_moe_seg128_down_impl<true>;

// BM=64, BN=64, BK=64 variant (4 SGs = 128 threads, Ws[64*72] = 9.2 KB) for <=4K chunks.
template<bool PAIRS>
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void gx_moe_seg64_glu_impl(
    const device bfloat* X [[buffer(0)]], const device uint32_t* WG [[buffer(1)]],
    const device bfloat* SG [[buffer(2)]], const device bfloat* BG [[buffer(3)]],
    const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
    device bfloat* Y [[buffer(6)]], const device int32_t* OFFS [[buffer(7)]],
    const device int32_t* ORDER [[buffer(8)]], const device uint32_t* WU [[buffer(9)]],
    const device bfloat* SU [[buffer(10)]], const device bfloat* BU [[buffer(11)]],
    constant float2& glu [[buffer(12)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    (void)XS;
    threadgroup bfloat Ws[64 * 72];
    const device int4* jobs = (const device int4*)OFFS;
    const int total = jobs[0].x;
    const int panel = int(tg.x) / (total * GT_GROUP), local = int(tg.x) - panel * total * GT_GROUP;
    const int ct = panel * GT_GROUP + local % GT_GROUP;
    const int4 job = jobs[1 + local / GT_GROUP];
    const int expert = job.x, row = job.y, rows = job.z;
    const int c0 = ct * 32;
    const uint t = sg * 32 + lane;
    const int sg_m = int(sg >> 1), sg_n = int(sg & 1);
    const int tm = 32 * sg_m, tn = 32 * sg_n, live = clamp(rows - tm, 0, 32);
    const short2 home = frag_home(ushort(lane));
    const int k_div = int(glu.x);
    uint a_off[2][2];
    TF_UNROLL
    for (short m = 0; m < 2; ++m) {
        TF_UNROLL
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, rows - 1);
            a_off[m][i] = uint(ORDER[row + r] / k_div) * uint(a.k) + uint(home.x);
        }
    }
    const uint rw = t >> 1, ch = t & 1u;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const long wrow = long(expert) * a.n + c0 + int((rw >> 5) * 16 + (rw & 15));
    const int groups = a.k / 64;
    const device uint* wbase = (is_up ? WU : WG) + wrow * (a.k / 8) + ch * 4;
    const device bfloat* sbase = (is_up ? SU : SG) + wrow * groups;
    const device bfloat* bbase = PAIRS ? (is_up ? BU : BG) : (is_up ? BU : BG) + wrow * groups;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 72 + ch * 32);

    frag<float> acc[2][2];
    TF_UNROLL
    for (short m = 0; m < 2; ++m) { acc[m][0] = frag<float>(0); acc[m][1] = frag<float>(0); }

    for (int g = 0; g < groups; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 w4 = *(const device uint4*)(wbase + g * 8);
        float sc, bi;
        gx_load_sb_seg128<PAIRS>(sbase, bbase, g, sc, bi);
        gx_dequant_32(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const device bfloat* xg = X + g * 64;
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < 64; kk += 32) {
                volatile int compiler_barrier;
                TF_UNROLL
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    frag<bfloat> b0, b1;
                    frag_get_tg(b0, Ws, 72, tn, koff, home);
                    frag_get_tg(b1, Ws, 72, tn + 16, koff, home);
                    const auto a0 = gx_frag_a_off(xg + koff, a_off[0][0], a_off[0][1]);
                    mma_16x32<false, true>(acc[0][0], acc[0][1], a0, b0, b1);
                    if (live > 16) {
                        const auto a1 = gx_frag_a_off(xg + koff, a_off[1][0], a_off[1][1]);
                        mma_16x32<false, true>(acc[1][0], acc[1][1], a1, b0, b1);
                    }
                }
                (void)compiler_barrier;
            }
        }
    }
    if (live > 0) am_store_glu<2>(acc, Y + long(row + tm) * a.n + c0 + tn / 2, a.n, live, home, glu.y);
}
template [[host_name("gx_moe_seg64_glu")]] [[kernel]] decltype(gx_moe_seg64_glu_impl<false>) gx_moe_seg64_glu_impl<false>;
template [[host_name("gx_moe_seg64_glu_pairs")]] [[kernel]] decltype(gx_moe_seg64_glu_impl<true>) gx_moe_seg64_glu_impl<true>;

template<bool PAIRS>
[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void gx_moe_seg64_down_impl(
    const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
    const device bfloat* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
    const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
    device TF_OUT_T* Y [[buffer(6)]], const device int32_t* OFFS [[buffer(7)]],
    const device int32_t* DST [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    (void)XS;
    threadgroup bfloat Ws[64 * 72];
    const device int4* jobs = (const device int4*)OFFS;
    const int total = jobs[0].x;
    const int panel = int(tg.x) / (total * GT_GROUP), local = int(tg.x) - panel * total * GT_GROUP;
    const int ct = panel * GT_GROUP + local % GT_GROUP;
    const int4 job = jobs[1 + local / GT_GROUP];
    const int expert = job.x, row = job.y, rows = job.z;
    const int col = ct * 64;
    const uint t = sg * 32 + lane;
    const int sg_m = int(sg >> 1), sg_n = int(sg & 1);
    const int tm = 32 * sg_m, tn = 32 * sg_n, live = clamp(rows - tm, 0, 32);
    const short2 home = frag_home(ushort(lane));
    const int r0 = min(tm + home.y, rows - 1), r1 = min(tm + home.y + 8, rows - 1);
    const int r2 = min(tm + 16 + home.y, rows - 1), r3 = min(tm + 16 + home.y + 8, rows - 1);
    const device bfloat* xr0 = X + long(row + r0) * a.k + home.x;
    const device bfloat* xr1 = X + long(row + r1) * a.k + home.x;
    const device bfloat* xr2 = X + long(row + r2) * a.k + home.x;
    const device bfloat* xr3 = X + long(row + r3) * a.k + home.x;

    const uint rw = t >> 1, ch = t & 1u;
    const long wrow = long(expert) * a.n + col + int(rw);
    const int groups = a.k / 64;
    const device uint* wbase = W + wrow * (a.k / 8) + ch * 4;
    const device bfloat* sbase = S + wrow * groups;
    const device bfloat* bbase = PAIRS ? B : B + wrow * groups;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 72 + ch * 32);

    frag<float> acc[2][2];
    TF_UNROLL
    for (short m = 0; m < 2; ++m) { acc[m][0] = frag<float>(0); acc[m][1] = frag<float>(0); }

    for (int g = 0; g < groups; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 w4 = *(const device uint4*)(wbase + g * 8);
        float sc, bi;
        gx_load_sb_seg128<PAIRS>(sbase, bbase, g, sc, bi);
        gx_dequant_32(w4, sc, bi, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const int kg = g * 64;
            _Pragma("clang loop unroll(disable)")
            for (int kk = 0; kk < 64; kk += 32) {
                volatile int compiler_barrier;
                TF_UNROLL
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    frag<bfloat> b0, b1;
                    frag_get_tg(b0, Ws, 72, tn, koff, home);
                    frag_get_tg(b1, Ws, 72, tn + 16, koff, home);
                    const frag<bfloat> a0(*(const device bfloat4*)(xr0 + kg + koff), *(const device bfloat4*)(xr1 + kg + koff));
                    mma_16x32<false, true>(acc[0][0], acc[0][1], a0, b0, b1);
                    if (live > 16) {
                        const frag<bfloat> a1(*(const device bfloat4*)(xr2 + kg + koff), *(const device bfloat4*)(xr3 + kg + koff));
                        mma_16x32<false, true>(acc[1][0], acc[1][1], a1, b0, b1);
                    }
                }
                (void)compiler_barrier;
            }
        }
    }
    if (live > 0) am_scatter<2>(acc, Y, DST + row + tm, a.n, col + tn, live, home);
}
template [[host_name("gx_moe_seg64_down")]] [[kernel]] decltype(gx_moe_seg64_down_impl<false>) gx_moe_seg64_down_impl<false>;
template [[host_name("gx_moe_seg64_down_pairs")]] [[kernel]] decltype(gx_moe_seg64_down_impl<true>) gx_moe_seg64_down_impl<true>;
