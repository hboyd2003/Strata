// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_router.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
#ifdef STRATA_Q4_OPT
// qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 / 8 router of the q4_lite shape without the full softmax.  Top-K on the logits (exp is monotonic, the 1 / sum
// over all experts cancels in the renormalisation), then the softmax of the K selected logits only: 8 expf instead of 256.  The same experts as route_topk, the
// weights within fp32 rounding of it.  A separate kernel: route_topk (Qwen3.6, the Coder) keeps its bits.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk_logits(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                  int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = logits[lane + i * 32];
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;   // unrolled register mask: no dynamic values[expert / 32] local-memory spill
            }
            ids[rank] = expert;
        }
        if (rank == lane) sel_logit = best;
    }
    const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = max(selected_sum, 6.103515625e-5f);
    if (lane < K) weights[lane] = w_raw / selected_sum;
}
#endif
#if defined(STRATA_HIP_GFX906)
// gfx906 (STRATA_GFX906_ROUTER_W64=1): route_multi as ONE 64-lane wave per token instead of a 32-lane warp, bitwise.
// route_multi on wave64 leaves half of every wave idle, reduces with 2 ds_bpermute per butterfly step (10 ranks x 5
// steps) and clears the winner with a dynamic index into a 16-float array: 10.8 us per layer at any T on the MI50.
// Lane L = s + 32 h holds experts s + 32 (8 h + j), j = 0..7, i.e. route_multi lane s's values[8 h + j].
//   * the max is order-independent (fmaxf), done over order-preserving uint keys with DPP;
//   * the softmax sum keeps route_multi's order: lane s sums j = 0..7 serially, lane s + 32 continues it with
//     values 8..15, then the same xor butterfly over the 32 slots (ds_swizzle xor = __shfl_xor's partner);
//   * a rank's argmax is a total order (larger p, then the smaller id), so any reduction tree gives route_multi's
//     winner: a DPP max of the p keys, then the lowest id among the lanes that hold it;
//   * selected_sum accumulates per slot s = id & 31 in rank order and reduces with route_multi's butterfly.
__device__ __forceinline__ uint32_t w64_key(float f) {   // order-preserving: a < b  <=>  key(a) < key(b) (no NaN)
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float w64_unkey(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
template <int CTRL, int ROW_MASK, int BANK_MASK>
__device__ __forceinline__ uint32_t w64_dpp(uint32_t v) {   // lanes outside the masks read 0 (the identity of a max)
    return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, CTRL, ROW_MASK, BANK_MASK, false);
}
__device__ __forceinline__ uint32_t w64_max_u32(uint32_t v) {   // the wave's max, uniform
    v = max(v, w64_dpp<0xb1, 0xf, 0xf>(v));    // quad_perm [1,0,3,2]
    v = max(v, w64_dpp<0x4e, 0xf, 0xf>(v));    // quad_perm [2,3,0,1]
    v = max(v, w64_dpp<0x141, 0xf, 0xf>(v));   // row_half_mirror
    v = max(v, w64_dpp<0x140, 0xf, 0xf>(v));   // row_mirror: row maxima
    v = max(v, w64_dpp<0x142, 0xa, 0xf>(v));   // row_bcast15
    v = max(v, w64_dpp<0x143, 0xc, 0xf>(v));   // row_bcast31: lane 63 holds the max
    return (uint32_t) __builtin_amdgcn_readlane((int) v, 63);
}
template <int M>
__device__ __forceinline__ float w64_xor32(float v) {   // __shfl_xor(v, M, 32)'s value without an address (M < 32)
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x1f | (M << 10)));
}
__device__ __forceinline__ float w64_sum32(float v) {   // warp_sum's butterfly within each 32-lane half
    v += w64_xor32<16>(v);
    v += w64_xor32<8>(v);
    v += w64_xor32<4>(v);
    v += w64_xor32<2>(v);
    v += w64_xor32<1>(v);
    return v;
}
__launch_bounds__(64)
__global__ void route_w64(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights) {
    const int tk = (int) blockIdx.x;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = (int) threadIdx.x, s = lane & 31, h = lane >> 5;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = logits[s + 32 * (8 * h + j)];
    uint32_t km = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) km = max(km, w64_key(v[j]));
    const float maximum = w64_unkey(w64_max_u32(km));
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = expf(v[j] - maximum);
    float part = 0.0f;   // lane s: 0 + values[0] + ... + values[7], route_multi's order
    if (h == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) part += v[j];
    }
    float sum = __int_as_float(__builtin_amdgcn_ds_bpermute(s << 2, __float_as_int(part)));
    if (h == 1) {   // ... + values[8] + ... + values[15]
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += v[j];
    }
    sum = w64_sum32(sum);
    const float reciprocal = 1.0f / __int_as_float(__builtin_amdgcn_readlane(__float_as_int(sum), 32));
    uint32_t key[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p = v[j] * reciprocal;
        if (__isnanf(p)) p = -FLT_MAX;
        key[j] = w64_key(p);
    }
    constexpr uint32_t removed = 0x007fffffu;   // w64_key(-INFINITY), what route_multi writes over a winner
    float selected = 0.0f, selected_sum = 0.0f;
    int my_id = 0;
    for (int rank = 0; rank < 10; ++rank) {
        uint32_t lm = key[0];
#pragma unroll
        for (int j = 1; j < 8; ++j) lm = max(lm, key[j]);
        const uint32_t m = w64_max_u32(lm);
        int cand = 0x7fffffff;
#pragma unroll
        for (int j = 7; j >= 0; --j)
            if (key[j] == m) cand = s + 32 * (8 * h + j);
        const unsigned long long holders = __builtin_amdgcn_ballot_w64(lm == m);
        int expert;
        if ((holders & (holders - 1)) == 0) {   // one lane holds the max: its lowest j
            expert = __builtin_amdgcn_readlane(cand, (int) __builtin_ctzll(holders));
        } else {   // a tie across lanes: the smallest id
            expert = (int) ~w64_max_u32(~(uint32_t) cand);
        }
        const float best = w64_unkey(m);
        const int owner = (expert & 31) + 32 * ((expert >> 8) & 1), jw = (expert >> 5) & 7;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (lane == owner && j == jw) key[j] = removed;
        if (lane == (expert & 31)) selected_sum += best;   // route_multi's per-slot accumulation, in rank order
        if (rank == lane) { selected = best; my_id = expert; }
    }
    selected_sum = max(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(w64_sum32(selected_sum)), 0)), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) {
        ids[lane] = my_id;
        weights[lane] = selected * inverse_selected_sum;
    }
}
// doubr (VlDubr/strata-mi50 c3d0ca379c) route_wave64, verbatim: a bench / parity arm next to route_w64
// gfx906: `route` / `route_multi` with the ten picks made by the whole 64-lane wave.  The 32-lane pick spends ten
// rounds of five dependent cross-lane exchanges (ds_bpermute, an LDS round trip each): ~20 us a call on MI50, once per
// layer and window.  Here the softmax is the 32-lane code above, run by both halves of the wave (lane & 31), so every
// probability has the same bits; then each lane holds 8 of them (e = lane + 64 j) and a round is a local scan, a DPP
// max over the rows, four readlanes and a ballot.  The order is the same total order - the larger probability, on
// equality the lower expert - and the weight sum is accumulated per (expert & 31) lane in pick order and reduced by
// the same xor tree, so ids and weights are bitwise the 32-lane kernel's.  One wave per token.
template <int CTRL>
__device__ __forceinline__ float route_dpp_max(float v) {
    return fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, false)));
}
__device__ __forceinline__ float route_wave_max(float v) {
    v = route_dpp_max<0xb1>(v);    // quad_perm [1,0,3,2]
    v = route_dpp_max<0x4e>(v);    // quad_perm [2,3,0,1]
    v = route_dpp_max<0x124>(v);   // row_ror:4
    v = route_dpp_max<0x128>(v);   // row_ror:8 - every lane holds its row's maximum
    const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
    const float r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
    return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
}
__device__ __forceinline__ int route_wave_min(int v) {
#pragma unroll
    for (int mask = 32; mask; mask >>= 1) v = min(v, __shfl_xor(v, mask, 64));
    return v;
}
__launch_bounds__(64, 1)
__global__ void route_wave64(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights) {
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    const int lane = (int) threadIdx.x & 31, half = (int) threadIdx.x >> 5;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    // this lane's 8 experts: e = threadIdx.x + 64 j = lane + 32 (2 j + half)
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = half ? values[2 * j + 1] : values[2 * j];
    const int e0 = (int) threadIdx.x;
    float selected = 0.0f, selected_sum = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 10; ++rank) {
        float best = v[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (v[j] > best) { best = v[j]; bj = j; }
        }
        const float top = route_wave_max(best);
        const unsigned long long tie = __ballot(best == top);
        int expert;
        if ((tie & (tie - 1)) == 0) {
            const int wl = __ffsll((long long) tie) - 1;
            expert = __builtin_amdgcn_readlane(e0 + 64 * bj, wl);
        } else {
            expert = route_wave_min(best == top ? e0 + 64 * bj : 0x7fffffff);
        }
        if (e0 == (expert & 63)) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (j == bj) v[j] = -INFINITY;
        }
        if (lane == (expert & 31)) selected_sum += top;   // per (expert & 31) lane, in pick order
        if (threadIdx.x == rank) {
            ids[rank] = expert;
            selected = top;
        }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (threadIdx.x < 10) weights[threadIdx.x] = selected * inverse_selected_sum;
}
#endif
bool router_w64_env() {
#if defined(STRATA_HIP_GFX906)
    static const bool on = [] { const char* e = std::getenv("STRATA_GFX906_ROUTER_W64"); return e && e[0] == '1' && e[1] == 0; }();
    return on;
#else
    return false;
#endif
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    if (router_w64_env() && native_router_top10_w64(logits, ids, weights, 1, stream)) return;
    route<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    if (router_w64_env() && native_router_top10_w64(logits, ids, weights, n_tok, stream)) return;
    route_multi<<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_top10_w64(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
#if defined(STRATA_HIP_GFX906)
    if (!stream || n_tok < 1) return false;
    route_w64<<<(unsigned) n_tok, 64, 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return true;
#else
    (void) logits; (void) ids; (void) weights; (void) n_tok; (void) stream;
    return false;
#endif
}
bool native_router_top10_w64_doubr(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
#if defined(STRATA_HIP_GFX906)
    if (!stream || n_tok < 1) return false;
    route_wave64<<<(unsigned) n_tok, 64, 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return true;
#else
    (void) logits; (void) ids; (void) weights; (void) n_tok; (void) stream;
    return false;
#endif
}
bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    route_topk<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#ifdef STRATA_Q4_OPT
void native_router_topk_logits(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 256 * 4) || !valid(ids, (size_t) n_tok * 8 * 4) ||
        !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native_router_topk_logits: a stream and aligned [n,256] / [n,8] buffers");
    route_topk_logits<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, n_tok < 8 ? n_tok : 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#endif

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int lane = (int) threadIdx.x;
    const float* l = logits + (size_t) t * 512;
    int32_t* id = ids + (size_t) t * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += res[my[r]] < 0;
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (res[e] >= 0) continue;                      // already resident: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            if (l[f] > bv) { bv = l[f]; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0 && bi >= 0 && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = __shfl_sync(0xffffffffu, my[r], 0);     // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) after += res[my[r]] < 0;
    const int sw = __shfl_sync(0xffffffffu, swaps, 0);
    if (sw) {
        float m = -INFINITY;
        for (int r = 0; r < 10; ++r) m = fmaxf(m, l[my[r]]);
        float ex[10], sum = 0.0f;
        for (int r = 0; r < 10; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < 10; ++r) weights[(size_t) t * 10 + r] = ex[r] / sum;
    }
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) sw);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
