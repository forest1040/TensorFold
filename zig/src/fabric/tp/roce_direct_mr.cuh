// Zero-SM dual-rail CX-7 Direct-MR RoCEv2 ring synchronization kernels (included by mailbox.cu).
// Data movement uses async CUDA Copy Engine (cuMemcpyDtoDAsync_v2) over cuMemCreate(HOST_NUMA)
// direct-MR memory (zero SM copy kernels); only 1-thread stream-ordered doorbell/wait/release
// kernels execute on the GPU, guarded by a 30s %globaltimer spin watchdog (warpgrid #146).
#pragma once

#include <stdint.h>

namespace tftp_dmr {
using namespace tftp;

constexpr uint32_t kDmrMaxRails = 2u;
constexpr uint32_t kDmrRingSlots = 4u;
constexpr uint32_t kDmrFlagStride = 32u;  // 32 x u32 = 128-byte cache line per flag
constexpr uint64_t kDmrWatchdogDefaultNs = 30ULL * 1000000000ULL;  // 30s %globaltimer watchdog (warpgrid #146)

// Control words in the 4 KiB ctrl page (matches roce_direct_mr.zig).
constexpr uint32_t kDmrDoorbell = 0u;     // GPU -> host proxy: latest staged seq (1-based)
constexpr uint32_t kDmrTxDone = 1u;       // host proxy -> GPU: latest seq whose local TX CQ reaped
constexpr uint32_t kDmrConsumed = 2u;     // GPU -> host proxy: latest seq unstaged from recv_ring
constexpr uint32_t kDmrPeerAck = 3u;      // remote proxy -> local proxy (RDMA inline): peer's consumed seq
constexpr uint32_t kDmrAbort = 4u;        // host or GPU: non-zero aborts all waits immediately
constexpr uint32_t kDmrProxyFailed = 5u;  // host proxy -> GPU: non-zero on verbs/CQ fault
constexpr uint32_t kDmrActiveMask = 6u;   // host proxy -> GPU: active rail bitmask (bit 0 = rail 0, bit 1 = rail 1)
constexpr uint32_t kDmrSlotBytes = 8u;    // [8..11]: per-slot padded wire bytes (ring_slots = 4)
constexpr uint32_t kDmrFailed = 16u;      // [16..22]: valid, seq, seen, rail, why, waited_us, rail_mask
// Zero-copy Direct-MR exchange arena control words (words 64..127, 16 words/slot).
constexpr uint32_t kDmrZcReqBase = 64u;   // slot s at 64 + s*16: [0..1] src_off, [2..3] recv_off, [4] bytes, [5] mode (1=zc, 0=ring)
constexpr uint32_t kDmrZcReqStride = 16u;

// Failure reasons (matches roce_direct_mr.zig WatchdogReason).
constexpr uint32_t kDmrWhyNone = 0u;
constexpr uint32_t kDmrWhyAborted = 1u;
constexpr uint32_t kDmrWhyTimeout = 2u;
constexpr uint32_t kDmrWhyBadArgs = 3u;
constexpr uint32_t kDmrWhyProxyFailed = 4u;
constexpr uint32_t kDmrWhyNoRail = 5u;

// ABI struct passed to tp_roce_dmr_{doorbell,wait,release} (must match roce_direct_mr.zig DirectMrArgs).
struct DirectMrArgs {
    const uint32_t *flags;  // [kDmrRingSlots][kDmrMaxRails] at kDmrFlagStride words each
    uint32_t *ctrl;         // 4 KiB control page
    uint32_t *state;        // device u32 [4]: [0] epoch, [1] reserved, [2] poison, [3] reserved
    uint64_t timeout_ns;    // 0 -> kDmrWatchdogDefaultNs (30s)
    uint32_t seq;           // 1-based monotonic ring sequence number
    uint32_t padded_bytes;  // 16B-aligned wire bytes for this ring slot
    uint32_t slot;          // seq & (kDmrRingSlots - 1)
    uint32_t rail_mask;     // expected healthy rails bitmask (0b01, 0b10, or 0b11)
    uint32_t ring_slots;    // kDmrRingSlots (4)
    uint32_t pad_;
};

static_assert(sizeof(DirectMrArgs) == 56, "DirectMrArgs ABI size");

// ABI struct passed to tp_roce_dmr_zc_doorbell (must match roce_direct_mr.zig DirectMrZcArgs).
struct DirectMrZcArgs {
    uint32_t *ctrl;         // 4 KiB control page
    uint32_t *state;        // device u32 [4]
    uint64_t src_off;       // byte offset in local registered exchange arena
    uint64_t recv_off;      // byte offset in local registered exchange arena for peer's shard
    uint32_t seq;           // 1-based monotonic sequence number
    uint32_t bytes;         // exact payload bytes (> 0)
    uint32_t slot;          // seq & (kDmrRingSlots - 1)
    uint32_t rail_mask;     // expected healthy rails bitmask
};

static_assert(sizeof(DirectMrZcArgs) == 48, "DirectMrZcArgs ABI size");

__device__ __forceinline__ const uint32_t *dmr_flag(const DirectMrArgs &a, uint32_t slot, uint32_t rail) {
    return a.flags + (static_cast<uint64_t>(slot) * kDmrMaxRails + rail) * kDmrFlagStride;
}

__device__ __noinline__ void dmr_fail(const DirectMrArgs &a, uint32_t seq, uint32_t seen, uint32_t rail,
                                      uint32_t why, uint32_t waited_us, uint32_t rail_mask) {
    if (atom_cas_gpu(a.state + 2, 0u, 1u) == 0u) {
        st_relaxed_sys(a.ctrl + kDmrFailed + 1u, seq);
        st_relaxed_sys(a.ctrl + kDmrFailed + 2u, seen);
        st_relaxed_sys(a.ctrl + kDmrFailed + 3u, rail);
        st_relaxed_sys(a.ctrl + kDmrFailed + 4u, why);
        st_relaxed_sys(a.ctrl + kDmrFailed + 5u, waited_us);
        st_relaxed_sys(a.ctrl + kDmrFailed + 6u, rail_mask);
        fence_sc_sys();
        st_relaxed_sys(a.ctrl + kDmrFailed, 1u);
        st_release_sys(a.ctrl + kDmrAbort, 1u);
        fence_sc_sys();
    }
}

// Watchdog-guarded spin for (*word >= target) or (*word == target) using %globaltimer (30s default).
template <bool Ge>
__device__ __noinline__ bool dmr_spin_until(const uint32_t *word, uint32_t target, const uint32_t *ctrl,
                                            uint64_t timeout_ns, uint32_t *seen, uint32_t *why,
                                            uint32_t *waited_us) {
    const uint64_t limit_ns = timeout_ns != 0ULL ? timeout_ns : kDmrWatchdogDefaultNs;
    const uint64_t t0 = globaltimer();
    uint32_t polls = 0u;
    while (true) {
        const uint32_t v = ld_acquire_sys(word);
        const bool hit = Ge ? (static_cast<int32_t>(v - target) >= 0) : (v == target);
        if (hit) {
            *seen = v;
            return true;
        }
        if ((++polls & 63u) == 0u) {
            if (ld_relaxed_sys(ctrl + kDmrAbort) != 0u) {
                const uint64_t now = globaltimer();
                *seen = ld_acquire_sys(word);
                *why = kDmrWhyAborted;
                *waited_us = now > t0 ? static_cast<uint32_t>((now - t0) / 1000ULL) : 0u;
                return false;
            }
            if (ld_relaxed_sys(ctrl + kDmrProxyFailed) != 0u) {
                const uint64_t now = globaltimer();
                *seen = ld_acquire_sys(word);
                *why = kDmrWhyProxyFailed;
                *waited_us = now > t0 ? static_cast<uint32_t>((now - t0) / 1000ULL) : 0u;
                return false;
            }
            const uint64_t now = globaltimer();
            const bool timed_out =
                (t0 != 0ULL && now > t0 && (now - t0) >= limit_ns) || (t0 == 0ULL && polls >= (1u << 28));
            if (timed_out) {
                const uint32_t final_v = ld_acquire_sys(word);
                *seen = final_v;
                *why = kDmrWhyTimeout;
                *waited_us = now > t0 ? static_cast<uint32_t>((now - t0) / 1000ULL) : 0u;
                return Ge ? (static_cast<int32_t>(final_v - target) >= 0) : (final_v == target);
            }
            if (polls > 4096u) {
                __nanosleep(64u);
            }
        }
    }
}

}  // namespace tftp_dmr

// Present in fatbins built with zero-SM Direct-MR RoCEv2 ring support; never launched.
extern "C" __global__ void tp_roce_direct_mr_abi() {}

// 1-thread stream-ordered doorbell: runs right after CE stage copy into send_ring[slot].
extern "C" __global__ void tp_roce_dmr_doorbell(tftp_dmr::DirectMrArgs a) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (tftp::ld_relaxed_gpu(a.state + 2) != 0u) return;
    if (a.ring_slots == 0u || a.ring_slots > tftp_dmr::kDmrRingSlots || a.slot >= a.ring_slots || a.padded_bytes == 0u) {
        tftp_dmr::dmr_fail(a, a.seq, 0u, 0u, tftp_dmr::kDmrWhyBadArgs, 0u, a.rail_mask);
        return;
    }
    tftp::fence_sc_sys();
    tftp::st_relaxed_sys(a.ctrl + tftp_dmr::kDmrZcReqBase + a.slot * tftp_dmr::kDmrZcReqStride + 5u, 0u);
    tftp::st_relaxed_sys(a.ctrl + tftp_dmr::kDmrSlotBytes + a.slot, a.padded_bytes);
    tftp::st_release_sys(a.ctrl + tftp_dmr::kDmrDoorbell, a.seq);
}

// 1-thread stream-ordered zero-copy doorbell: publishes (src_off, recv_off, bytes, mode=1) without staging copy.
extern "C" __global__ void tp_roce_dmr_zc_doorbell(tftp_dmr::DirectMrZcArgs a) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (tftp::ld_relaxed_gpu(a.state + 2) != 0u) return;
    if (a.slot >= tftp_dmr::kDmrRingSlots || a.bytes == 0u) {
        tftp_dmr::DirectMrArgs fa = {};
        fa.ctrl = a.ctrl;
        fa.state = a.state;
        fa.rail_mask = a.rail_mask;
        tftp_dmr::dmr_fail(fa, a.seq, 0u, 0u, tftp_dmr::kDmrWhyBadArgs, 0u, a.rail_mask);
        return;
    }
    tftp::fence_sc_sys();
    uint32_t *req = a.ctrl + tftp_dmr::kDmrZcReqBase + a.slot * tftp_dmr::kDmrZcReqStride;
    tftp::st_relaxed_sys(req + 0u, static_cast<uint32_t>(a.src_off & 0xffffffffULL));
    tftp::st_relaxed_sys(req + 1u, static_cast<uint32_t>(a.src_off >> 32));
    tftp::st_relaxed_sys(req + 2u, static_cast<uint32_t>(a.recv_off & 0xffffffffULL));
    tftp::st_relaxed_sys(req + 3u, static_cast<uint32_t>(a.recv_off >> 32));
    tftp::st_relaxed_sys(req + 4u, a.bytes);
    tftp::st_relaxed_sys(req + 5u, 1u);
    tftp::st_release_sys(a.ctrl + tftp_dmr::kDmrDoorbell, a.seq);
}

// 1-thread stream-ordered completion wait: runs right before CE unstage copy out of recv_ring[slot].
// Polls each active CX-7 rail's sequence flag with a 30s %globaltimer spin watchdog (warpgrid #146).
extern "C" __global__ void tp_roce_dmr_wait(tftp_dmr::DirectMrArgs a) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (tftp::ld_relaxed_gpu(a.state + 2) != 0u) return;
    if (a.slot >= tftp_dmr::kDmrRingSlots) {
        tftp_dmr::dmr_fail(a, a.seq, 0u, 0u, tftp_dmr::kDmrWhyBadArgs, 0u, a.rail_mask);
        return;
    }
    const uint32_t live_mask = tftp::ld_acquire_sys(a.ctrl + tftp_dmr::kDmrActiveMask);
    const uint32_t mask = (live_mask != 0u ? live_mask : a.rail_mask) & 3u;
    if (mask == 0u) {
        tftp_dmr::dmr_fail(a, a.seq, 0u, 0u, tftp_dmr::kDmrWhyNoRail, 0u, 0u);
        return;
    }
    for (uint32_t rail = 0u; rail < tftp_dmr::kDmrMaxRails; ++rail) {
        if ((mask & (1u << rail)) == 0u) continue;
        uint32_t seen = 0u, why = 0u, waited_us = 0u;
        if (!tftp_dmr::dmr_spin_until<false>(tftp_dmr::dmr_flag(a, a.slot, rail), a.seq, a.ctrl, a.timeout_ns,
                                             &seen, &why, &waited_us)) {
            tftp_dmr::dmr_fail(a, a.seq, seen, rail, why, waited_us, mask);
            return;
        }
    }
    tftp::fence_sc_sys();
}

// 1-thread stream-ordered zero-copy wait: waits for BOTH peer's direct-MR RDMA WRITE flags AND local TX CQ completion.
// Guarantees peer_dst is visible AND local src is safe to overwrite on the next layer with 1 kernel launch total.
extern "C" __global__ void tp_roce_dmr_wait_zc(tftp_dmr::DirectMrArgs a) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (tftp::ld_relaxed_gpu(a.state + 2) != 0u) return;
    if (a.slot >= tftp_dmr::kDmrRingSlots) {
        tftp_dmr::dmr_fail(a, a.seq, 0u, 0u, tftp_dmr::kDmrWhyBadArgs, 0u, a.rail_mask);
        return;
    }
    const uint32_t live_mask = tftp::ld_acquire_sys(a.ctrl + tftp_dmr::kDmrActiveMask);
    const uint32_t mask = (live_mask != 0u ? live_mask : a.rail_mask) & 3u;
    if (mask == 0u) {
        tftp_dmr::dmr_fail(a, a.seq, 0u, 0u, tftp_dmr::kDmrWhyNoRail, 0u, 0u);
        return;
    }
    for (uint32_t rail = 0u; rail < tftp_dmr::kDmrMaxRails; ++rail) {
        if ((mask & (1u << rail)) == 0u) continue;
        uint32_t seen = 0u, why = 0u, waited_us = 0u;
        if (!tftp_dmr::dmr_spin_until<false>(tftp_dmr::dmr_flag(a, a.slot, rail), a.seq, a.ctrl, a.timeout_ns,
                                             &seen, &why, &waited_us)) {
            tftp_dmr::dmr_fail(a, a.seq, seen, rail, why, waited_us, mask);
            return;
        }
    }
    {
        uint32_t seen = 0u, why = 0u, waited_us = 0u;
        if (!tftp_dmr::dmr_spin_until<true>(a.ctrl + tftp_dmr::kDmrTxDone, a.seq, a.ctrl, a.timeout_ns,
                                            &seen, &why, &waited_us)) {
            tftp_dmr::dmr_fail(a, a.seq, seen, 0u, why, waited_us, mask);
            return;
        }
    }
    tftp::fence_sc_sys();
    tftp::st_release_gpu(a.state, a.seq);
}

// 1-thread stream-ordered slot release: runs right after CE unstage copy finishes reading recv_ring[slot].
// Publishes consumed seq (so proxy ACKs peer credit) and waits for local TX CQ completion of seq before slot reuse.
extern "C" __global__ void tp_roce_dmr_release(tftp_dmr::DirectMrArgs a) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (tftp::ld_relaxed_gpu(a.state + 2) != 0u) return;
    tftp::fence_sc_sys();
    tftp::st_release_sys(a.ctrl + tftp_dmr::kDmrConsumed, a.seq);
    uint32_t seen = 0u, why = 0u, waited_us = 0u;
    if (!tftp_dmr::dmr_spin_until<true>(a.ctrl + tftp_dmr::kDmrTxDone, a.seq, a.ctrl, a.timeout_ns,
                                        &seen, &why, &waited_us)) {
        tftp_dmr::dmr_fail(a, a.seq, seen, 0u, why, waited_us, a.rail_mask);
        return;
    }
    tftp::st_release_gpu(a.state, a.seq);
}
