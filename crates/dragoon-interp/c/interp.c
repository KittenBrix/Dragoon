/* Fast direct-tailcall threaded interpreter for Dragoon IR.
 *
 * Compiled with Clang using `preserve_none` and `musttail`. All hot state
 * (`pc`, `state`, `ram`, `cyc`, `vregs`, `table`, `acc_i`, `acc_f`, `pin0`, `pin1`, `insn`)
 * stays in CPU registers across handler transitions with zero stack frame. */

#include "ops.h"

#ifdef DRAGOON_INTERP_PROFILE
#include <stdio.h>
#include <stdlib.h>
#define DI_PROF_N 1024u
#define DI_PROF_TRI_SZ (1u << 19)
static uint64_t g_prof_op[DI_PROF_N];
static uint64_t g_prof_bi[DI_PROF_N][DI_PROF_N];
typedef struct { uint64_t key; uint64_t cnt; } DiTri;
static DiTri g_prof_tri[DI_PROF_TRI_SZ];
static uint16_t g_enc_to_op[65536];
static _Thread_local uint16_t t_prev1 = 0, t_prev2 = 0;
static int g_prof_init = 0;
uint64_t g_di_prof_enters = 0;
uint64_t g_di_prof_cold_exits = 0;
uint64_t g_di_prof_calls = 0;
static void di_prof_dump(void) {
    const char *path = getenv("DRAGOON_INTERP_PROFILE_OUT");
    if (!path) return;
    FILE *f = fopen(path, "w");
    if (!f) return;
    uint64_t tot = 0;
    for (uint32_t i = 0; i < DI_PROF_N; i++) tot += g_prof_op[i];
    fprintf(f, "TOTAL %llu\n", (unsigned long long)tot);
    fprintf(f, "META enters=%llu cold_exits=%llu calls=%llu\n",
            (unsigned long long)g_di_prof_enters,
            (unsigned long long)g_di_prof_cold_exits,
            (unsigned long long)g_di_prof_calls);
    for (uint32_t i = 0; i < DI_PROF_N; i++)
        if (g_prof_op[i]) fprintf(f, "OP %u %llu\n", i, (unsigned long long)g_prof_op[i]);
    for (uint32_t a = 0; a < DI_PROF_N; a++)
        for (uint32_t b = 0; b < DI_PROF_N; b++)
            if (g_prof_bi[a][b] >= 50000ULL)
                fprintf(f, "BI %u %u %llu\n", a, b, (unsigned long long)g_prof_bi[a][b]);
    for (uint32_t i = 0; i < DI_PROF_TRI_SZ; i++)
        if (g_prof_tri[i].cnt >= 100000ULL) {
            uint64_t k = g_prof_tri[i].key;
            fprintf(f, "TRI %u %u %u %llu\n", (unsigned)((k >> 20) & 1023u), (unsigned)((k >> 10) & 1023u),
                    (unsigned)(k & 1023u), (unsigned long long)g_prof_tri[i].cnt);
        }
    fclose(f);
}
static uint64_t g_prof_total = 0;
static inline void di_prof_record(uint16_t enc) {
    uint16_t op = g_enc_to_op[enc];
    if (op >= DI_PROF_N) return;
    g_prof_op[op]++;
    uint64_t n = ++g_prof_total;
    uint16_t p1 = t_prev1, p2 = t_prev2;
    g_prof_bi[p1][op]++;
    uint64_t tk = ((uint64_t)p2 << 20) | ((uint64_t)p1 << 10) | (uint64_t)op;
    uint32_t h = (uint32_t)((tk * 11400714819323198485ULL) >> 45);
    for (uint32_t s = 0; s < 8u; s++) {
        uint32_t idx = (h + s) & (DI_PROF_TRI_SZ - 1u);
        if (g_prof_tri[idx].key == tk || g_prof_tri[idx].cnt == 0) {
            g_prof_tri[idx].key = tk;
            g_prof_tri[idx].cnt++;
            break;
        }
    }
    t_prev2 = p1;
    t_prev1 = op;
    if (DRAGOON_INTERP_UNLIKELY((n & 0x3ffffffULL) == 0)) {
        di_prof_dump();
    }
}
#undef DRAGOON_INTERP_DISPATCH
#define DRAGOON_INTERP_DISPATCH(next_pc)                                                                               \
    do {                                                                                                               \
        const uint64_t *_di_npc = (next_pc);                                                                           \
        uint64_t _di_ni = *_di_npc++;                                                                                  \
        di_prof_record((uint16_t)_di_ni);                                                                              \
        dragoon_interp_handler_t _di_nh = DRAGOON_INTERP_NEXT_HANDLER(_di_ni);                                         \
        DRAGOON_INTERP_MUSTTAIL return _di_nh(DRAGOON_INTERP_ARGS(_di_npc, _di_ni));                                   \
    } while (0)
#undef DRAGOON_INTERP_DISPATCH_TAG
#define DRAGOON_INTERP_DISPATCH_TAG(next_pc, tag) DRAGOON_INTERP_DISPATCH(next_pc)
#undef DRAGOON_INTERP_DISPATCH_TAG
#define DRAGOON_INTERP_DISPATCH_TAG(next_pc, tag) DRAGOON_INTERP_DISPATCH(next_pc)
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define DI_HANDLER(name) __attribute__((noinline)) DRAGOON_INTERP_CC DRAGOON_INTERP_SECTION uint64_t di_h_##name(DRAGOON_INTERP_PARAMS)

/* ---- FP rounding & NaN fast-path helpers ---- */

static inline uint32_t fp_nan32_first(uint32_t a, uint32_t b, uint32_t r) {
#if defined(__x86_64__)
    (void)a; (void)b;
    return r; /* x86-64 hardware already implements NanRule::First. */
#else
    if (DRAGOON_INTERP_UNLIKELY((r & 0x7fffffffu) > 0x7f800000u)) {
        return di_fix_nan32(0, a, b, r);
    }
    return r;
#endif
}

static inline uint64_t fp_nan64_first(uint64_t a, uint64_t b, uint64_t r) {
#if defined(__x86_64__)
    (void)a; (void)b;
    return r;
#else
    if (DRAGOON_INTERP_UNLIKELY((r & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)) {
        return di_fix_nan64(0, a, b, r);
    }
    return r;
#endif
}

static inline uint32_t fp_nan32_sig(uint32_t a, uint32_t b, uint32_t r) {
#if defined(__aarch64__)
    (void)a; (void)b;
    return r; /* This host architecture already implements NanRule::Signaling. */
#else
    if (DRAGOON_INTERP_UNLIKELY((r & 0x7fffffffu) > 0x7f800000u)) {
        return di_fix_nan32(1, a, b, r);
    }
    return r;
#endif
}

static inline uint64_t fp_nan64_sig(uint64_t a, uint64_t b, uint64_t r) {
#if defined(__aarch64__)
    (void)a; (void)b;
    return r;
#else
    if (DRAGOON_INTERP_UNLIKELY((r & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)) {
        return di_fix_nan64(1, a, b, r);
    }
    return r;
#endif
}

static inline float h_round_f32(uint8_t mode, float x) {
#if defined(__x86_64__)
    __m128 v = _mm_set_ss(x);
    switch (mode) {
    case 0: return _mm_cvtss_f32(_mm_round_ss(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    case 1: return _mm_cvtss_f32(_mm_round_ss(v, v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
    case 2: return _mm_cvtss_f32(_mm_round_ss(v, v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC));
    default: return _mm_cvtss_f32(_mm_round_ss(v, v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
    }
#else
    switch (mode) {
    case 0: return __builtin_roundevenf(x);
    case 1: return __builtin_truncf(x);
    case 2: return __builtin_ceilf(x);
    default: return __builtin_floorf(x);
    }
#endif
}

static inline double h_round_f64(uint8_t mode, double x) {
#if defined(__x86_64__)
    __m128d v = _mm_set_sd(x);
    switch (mode) {
    case 0: return _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    case 1: return _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
    case 2: return _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC));
    default: return _mm_cvtsd_f64(_mm_round_sd(v, v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
    }
#else
    switch (mode) {
    case 0: return __builtin_roundeven(x);
    case 1: return __builtin_trunc(x);
    case 2: return __builtin_ceil(x);
    default: return __builtin_floor(x);
    }
#endif
}

/* ========================================================================= */
/* Moves & Constants                                                         */
/* ========================================================================= */

DI_HANDLER(nop) { DRAGOON_INTERP_NEXT(); }

DI_HANDLER(const32_to_a) { acc_i = di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(const32_to_v) { vregs[di_a(insn)] = acc_i = di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(const32_to_p0) { pin0 = acc_i = di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(const32_to_p1) { pin1 = acc_i = di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(const64_to_a) { acc_i = *pc++; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(const64_to_v) { vregs[di_a(insn)] = acc_i = *pc++; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(const64_to_f) { acc_f = di_u64_to_f64(*pc++); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(const32_to_f) { acc_f = di_u64_to_f64(di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(mov_v_to_v) { vregs[di_a(insn)] = vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_v_to_a) { acc_i = vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_a_to_v) { vregs[di_a(insn)] = acc_i; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_p0_to_v) { vregs[di_a(insn)] = pin0; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_p1_to_v) { vregs[di_a(insn)] = pin1; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_p0_to_a) { acc_i = pin0; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_p1_to_a) { acc_i = pin1; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_v_to_p0) { pin0 = vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_v_to_p1) { pin1 = vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_a_to_p0) { pin0 = acc_i; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_a_to_p1) { pin1 = acc_i; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_f_to_v) { vregs[di_a(insn)] = di_f64_to_u64(acc_f); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_v_to_f) { acc_f = di_u64_to_f64(vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_f_to_a) { acc_i = di_f64_to_u64(acc_f); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov_a_to_f) { acc_f = di_u64_to_f64(acc_i); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mov2_vv) {
    vregs[di_a(insn)] = vregs[di_b(insn)];
    vregs[di_c(insn)] = vregs[di_d(insn)];
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(mov_v_to_v_jmp) {
    vregs[di_a(insn)] = vregs[di_b(insn)];
    cyc += (int64_t)di_c(insn);
    DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
}
DI_HANDLER(mov2_vv_jmp) {
    vregs[di_a(insn)] = vregs[di_b(insn)];
    vregs[di_c(insn)] = vregs[di_d(insn)];
    DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
}

/* ========================================================================= */
/* Guest Register Reads & Writes                                             */
/* ========================================================================= */

DI_HANDLER(get1_to_a) { acc_i = state[di_uimm32(insn)] & 1u; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get1_to_v) { vregs[di_a(insn)] = acc_i = state[di_uimm32(insn)] & 1u; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get32_to_a) { acc_i = di_rd32(state + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get32_to_v) { vregs[di_a(insn)] = acc_i = di_rd32(state + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get64_to_a) { acc_i = di_rd64(state + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get64_to_v) { vregs[di_a(insn)] = acc_i = di_rd64(state + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get64_to_f) { acc_f = di_u64_to_f64(di_rd64(state + di_uimm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get32_to_f) { acc_f = di_u64_to_f64((uint64_t)di_rd32(state + di_uimm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get128) { __builtin_memcpy(di_vec_ptr(vregs, di_a(insn)), state + di_uimm32(insn), 16); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(get32_2) {
    vregs[di_a(insn)] = di_rd32(state + di_ulo16(insn));
    vregs[di_b(insn)] = acc_i = di_rd32(state + di_uhi16(insn));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(get64_2) {
    vregs[di_a(insn)] = di_rd64(state + di_ulo16(insn));
    vregs[di_b(insn)] = acc_i = di_rd64(state + di_uhi16(insn));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(get32_4) {
    uint64_t offs = *pc++;
    vregs[di_a(insn)] = di_rd32(state + (uint16_t)offs);
    vregs[di_b(insn)] = di_rd32(state + (uint16_t)(offs >> 16));
    vregs[di_c(insn)] = di_rd32(state + (uint16_t)(offs >> 32));
    vregs[di_d(insn)] = acc_i = di_rd32(state + (uint16_t)(offs >> 48));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(get64_4) {
    uint64_t offs = *pc++;
    vregs[di_a(insn)] = di_rd64(state + (uint16_t)offs);
    vregs[di_b(insn)] = di_rd64(state + (uint16_t)(offs >> 16));
    vregs[di_c(insn)] = di_rd64(state + (uint16_t)(offs >> 32));
    vregs[di_d(insn)] = acc_i = di_rd64(state + (uint16_t)(offs >> 48));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put1_v) { state[di_uimm32(insn)] = (uint8_t)(vregs[di_a(insn)] & 1u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put1_a) { state[di_uimm32(insn)] = (uint8_t)(acc_i & 1u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put32_v) { di_wr32(state + di_uimm32(insn), (uint32_t)vregs[di_a(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put32_a) { di_wr32(state + di_uimm32(insn), (uint32_t)acc_i); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put32_imm) { di_wr32(state + di_uimm32(insn), (uint32_t)(*pc++)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put64_v) { di_wr64(state + di_uimm32(insn), vregs[di_a(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put64_a) { di_wr64(state + di_uimm32(insn), acc_i); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put64_f) { di_wr64(state + di_uimm32(insn), di_f64_to_u64(acc_f)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put32_f) { di_wr32(state + di_uimm32(insn), (uint32_t)di_f64_to_u64(acc_f)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(put128) { __builtin_memcpy(state + di_uimm32(insn), di_vec_ptr(vregs, di_a(insn)), 16); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(put32_2) {
    di_wr32(state + di_ulo16(insn), (uint32_t)vregs[di_a(insn)]);
    di_wr32(state + di_uhi16(insn), (uint32_t)vregs[di_b(insn)]);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put64_2) {
    di_wr64(state + di_ulo16(insn), vregs[di_a(insn)]);
    di_wr64(state + di_uhi16(insn), vregs[di_b(insn)]);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put64_imm) {
    di_wr64(state + di_uimm32(insn), *pc++);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(put32_4) {
    uint64_t offs = *pc++;
    di_wr32(state + (uint16_t)offs, (uint32_t)vregs[di_a(insn)]);
    di_wr32(state + (uint16_t)(offs >> 16), (uint32_t)vregs[di_b(insn)]);
    di_wr32(state + (uint16_t)(offs >> 32), (uint32_t)vregs[di_c(insn)]);
    di_wr32(state + (uint16_t)(offs >> 48), (uint32_t)vregs[di_d(insn)]);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(put64_4) {
    uint64_t offs = *pc++;
    di_wr64(state + (uint16_t)offs, vregs[di_a(insn)]);
    di_wr64(state + (uint16_t)(offs >> 16), vregs[di_b(insn)]);
    di_wr64(state + (uint16_t)(offs >> 32), vregs[di_c(insn)]);
    di_wr64(state + (uint16_t)(offs >> 48), vregs[di_d(insn)]);
    DRAGOON_INTERP_NEXT();
}

/* Inline preserve_none scalar sync stream: a = entry count (1..255).
 * Followed by ceil(count / 2) u64 words; each u32 half packs:
 *   [31:16] = state_off (u16)
 *   [15:8]  = vreg slot (u8)
 *   [7:6]   = pin_dst (0=none, 1=pin0, 2=pin1)
 *   [5:4]   = src_kind (0=vreg, 1=pin0, 2=pin1, 3=zero)
 *   [1:0]   = reg_ty (0=I1, 1=I32, 2=I64)
 * Note: updates pin0/pin1 AFTER reading all sources so simultaneous pin swaps are exact! */
DI_HANDLER(sync_stream) {
    uint32_t n = di_a(insn);
    uint64_t new_p0 = pin0, new_p1 = pin1;
    const uint32_t *entries = (const uint32_t *)pc;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t e = entries[i];
        uint32_t off = e >> 16;
        uint8_t slot = (uint8_t)(e >> 8);
        uint8_t ty = (uint8_t)(e & 3u);
        uint8_t src_k = (uint8_t)((e >> 4) & 3u);
        uint8_t pin_d = (uint8_t)((e >> 6) & 3u);
        uint64_t val = (src_k == 0) ? vregs[slot] : (src_k == 1) ? pin0 : (src_k == 2) ? pin1 : 0ULL;
        if (pin_d == 1) {
            new_p0 = (ty == 1) ? (uint64_t)(uint32_t)val : val;
        } else if (pin_d == 2) {
            new_p1 = (ty == 1) ? (uint64_t)(uint32_t)val : val;
        } else {
            if (ty == 1) di_wr32(state + off, (uint32_t)val);
            else if (ty == 2) di_wr64(state + off, val);
            else state[off] = (uint8_t)(val & 1u);
        }
    }
    pin0 = new_p0;
    pin1 = new_p1;
    pc += (n + 1u) >> 1;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(sync_cold) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    di_sync_cold(state, vregs, acc_i, acc_f, &pin0, &pin1, cold);
    DRAGOON_INTERP_NEXT();
}

/* ========================================================================= */
/* 32-bit Integer ALU                                                        */
/* ========================================================================= */

DI_HANDLER(add32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_vv_a) { acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_av_a) { acc_i = (uint32_t)((uint32_t)acc_i + (uint32_t)vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_av_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)acc_i + (uint32_t)vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_vi_a) { acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_ai_a) { acc_i = (uint32_t)((uint32_t)acc_i + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_ai_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)acc_i + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_p0i_a) { acc_i = (uint32_t)((uint32_t)pin0 + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_p0i_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)pin0 + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_p0i_p0) { pin0 = acc_i = (uint32_t)((uint32_t)pin0 + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_p1i_a) { acc_i = (uint32_t)((uint32_t)pin1 + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_p1i_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)pin1 + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_p1i_p1) { pin1 = acc_i = (uint32_t)((uint32_t)pin1 + di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_p0v_a) { acc_i = (uint32_t)((uint32_t)pin0 + (uint32_t)vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add32_p1v_a) { acc_i = (uint32_t)((uint32_t)pin1 + (uint32_t)vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(sub32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] - (uint32_t)vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub32_vv_a) { acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] - (uint32_t)vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub32_av_a) { acc_i = (uint32_t)((uint32_t)acc_i - (uint32_t)vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub32_va_a) { acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] - (uint32_t)acc_i); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] - di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub32_vi_a) { acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] - di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub32_ai_a) { acc_i = (uint32_t)((uint32_t)acc_i - di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub32_iv_a) { acc_i = (uint32_t)(di_uimm32(insn) - (uint32_t)vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub32_ia_a) { acc_i = (uint32_t)(di_uimm32(insn) - (uint32_t)acc_i); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(mul32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] * (uint32_t)vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mul32_vv_a) { acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] * (uint32_t)vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mul32_av_a) { acc_i = (uint32_t)((uint32_t)acc_i * (uint32_t)vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mul32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] * di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mul32_ai_a) { acc_i = (uint32_t)((uint32_t)acc_i * di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(and32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(vregs[di_b(insn)] & vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and32_vv_a) { acc_i = (uint32_t)(vregs[di_b(insn)] & vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and32_av_a) { acc_i = (uint32_t)(acc_i & vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] & di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and32_vi_a) { acc_i = (uint32_t)vregs[di_b(insn)] & di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and32_ai_a) { acc_i = (uint32_t)acc_i & di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and32_ai_v) { vregs[di_a(insn)] = acc_i = (uint32_t)acc_i & di_uimm32(insn); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(or32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(vregs[di_b(insn)] | vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or32_vv_a) { acc_i = (uint32_t)(vregs[di_b(insn)] | vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or32_av_a) { acc_i = (uint32_t)(acc_i | vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] | di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or32_vi_a) { acc_i = (uint32_t)vregs[di_b(insn)] | di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or32_ai_a) { acc_i = (uint32_t)acc_i | di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or32_ai_v) { vregs[di_a(insn)] = acc_i = (uint32_t)acc_i | di_uimm32(insn); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(xor32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(vregs[di_b(insn)] ^ vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(xor32_vv_a) { acc_i = (uint32_t)(vregs[di_b(insn)] ^ vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(xor32_av_a) { acc_i = (uint32_t)(acc_i ^ vregs[di_b(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(xor32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] ^ di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(xor32_vi_a) { acc_i = (uint32_t)vregs[di_b(insn)] ^ di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(xor32_ai_a) { acc_i = (uint32_t)acc_i ^ di_uimm32(insn); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(shl32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] << (vregs[di_c(insn)] & 31u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shl32_vv_a) { acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] << (vregs[di_c(insn)] & 31u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shl32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] << (di_uimm32(insn) & 31u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shl32_vi_a) { acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] << (di_uimm32(insn) & 31u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shl32_ai_a) { acc_i = (uint32_t)((uint32_t)acc_i << (di_uimm32(insn) & 31u)); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(shrs32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((int32_t)vregs[di_b(insn)] >> (vregs[di_c(insn)] & 31u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shrs32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)((int32_t)vregs[di_b(insn)] >> (di_uimm32(insn) & 31u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shrs32_vi_a) { acc_i = (uint32_t)((int32_t)vregs[di_b(insn)] >> (di_uimm32(insn) & 31u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shrs32_ai_a) { acc_i = (uint32_t)((int32_t)acc_i >> (di_uimm32(insn) & 31u)); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(shru32_vv_v) { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] >> (vregs[di_c(insn)] & 31u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shru32_vi_v) { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] >> (di_uimm32(insn) & 31u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shru32_vi_a) { acc_i = (uint32_t)vregs[di_b(insn)] >> (di_uimm32(insn) & 31u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shru32_ai_a) { acc_i = (uint32_t)acc_i >> (di_uimm32(insn) & 31u); DRAGOON_INTERP_NEXT(); }

static inline uint32_t ror32(uint32_t v, uint32_t n) { n &= 31u; return n == 0 ? v : (v >> n) | (v << (32u - n)); }
static inline uint64_t ror64(uint64_t v, uint32_t n) { n &= 63u; return n == 0 ? v : (v >> n) | (v << (64u - n)); }

DI_HANDLER(rotr32_vv_v) { vregs[di_a(insn)] = acc_i = ror32((uint32_t)vregs[di_b(insn)], (uint32_t)vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(rotr32_vi_v) { vregs[di_a(insn)] = acc_i = ror32((uint32_t)vregs[di_b(insn)], di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(rotr32_vi_a) { acc_i = ror32((uint32_t)vregs[di_b(insn)], di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(rotr32_ai_a) { acc_i = ror32((uint32_t)acc_i, di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(mulhis32_vv_v) {
    int64_t r = (int64_t)(int32_t)vregs[di_b(insn)] * (int64_t)(int32_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (uint32_t)(r >> 32);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(mulhiu32_vv_v) {
    uint64_t r = (uint64_t)(uint32_t)vregs[di_b(insn)] * (uint64_t)(uint32_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (uint32_t)(r >> 32);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(divs32_vv_v) {
    int32_t x = (int32_t)vregs[di_b(insn)], y = (int32_t)vregs[di_c(insn)];
    uint32_t r = (y == 0) ? 0u : (x == INT32_MIN && y == -1) ? (uint32_t)INT32_MIN : (uint32_t)(x / y);
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(divu32_vv_v) {
    uint32_t x = (uint32_t)vregs[di_b(insn)], y = (uint32_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (y == 0) ? 0u : (x / y);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(rems32_vv_v) {
    int32_t x = (int32_t)vregs[di_b(insn)], y = (int32_t)vregs[di_c(insn)];
    uint32_t r = (y == 0) ? (uint32_t)x : (x == INT32_MIN && y == -1) ? 0u : (uint32_t)(x % y);
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(remu32_vv_v) {
    uint32_t x = (uint32_t)vregs[di_b(insn)], y = (uint32_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (y == 0) ? x : (x % y);
    DRAGOON_INTERP_NEXT();
}

/* ========================================================================= */
/* 64-bit Integer ALU                                                        */
/* ========================================================================= */

DI_HANDLER(add64_vv_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] + vregs[di_c(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add64_vv_a) { acc_i = vregs[di_b(insn)] + vregs[di_c(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add64_av_a) { acc_i = acc_i + vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add64_vi_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(add64_ai_a) { acc_i = acc_i + (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(sub64_vv_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] - vregs[di_c(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub64_vv_a) { acc_i = vregs[di_b(insn)] - vregs[di_c(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub64_av_a) { acc_i = acc_i - vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub64_vi_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] - (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sub64_ai_a) { acc_i = acc_i - (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(mul64_vv_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] * vregs[di_c(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(mulhis64_vv_v) {
    __int128 r = (__int128)(int64_t)vregs[di_b(insn)] * (__int128)(int64_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (uint64_t)(r >> 64);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(mulhiu64_vv_v) {
    __uint128_t r = (__uint128_t)vregs[di_b(insn)] * (__uint128_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (uint64_t)(r >> 64);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(divs64_vv_v) {
    int64_t x = (int64_t)vregs[di_b(insn)], y = (int64_t)vregs[di_c(insn)];
    uint64_t r = (y == 0) ? 0ULL : (x == INT64_MIN && y == -1) ? (uint64_t)INT64_MIN : (uint64_t)(x / y);
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(divu64_vv_v) {
    uint64_t x = vregs[di_b(insn)], y = vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (y == 0) ? 0ULL : (x / y);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(rems64_vv_v) {
    int64_t x = (int64_t)vregs[di_b(insn)], y = (int64_t)vregs[di_c(insn)];
    uint64_t r = (y == 0) ? (uint64_t)x : (x == INT64_MIN && y == -1) ? 0ULL : (uint64_t)(x % y);
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(remu64_vv_v) {
    uint64_t x = vregs[di_b(insn)], y = vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (y == 0) ? x : (x % y);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(and64_vv_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] & vregs[di_c(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and64_av_a) { acc_i = acc_i & vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and64_vi_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] & (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(and64_ai_a) { acc_i = acc_i & (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(or64_vv_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] | vregs[di_c(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or64_av_a) { acc_i = acc_i | vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or64_vi_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] | (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(or64_ai_a) { acc_i = acc_i | (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(xor64_vv_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] ^ vregs[di_c(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(xor64_av_a) { acc_i = acc_i ^ vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(xor64_vi_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] ^ (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(xor64_ai_a) { acc_i = acc_i ^ (uint64_t)(int64_t)di_imm32(insn); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(shl64_vv_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] << (vregs[di_c(insn)] & 63u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shl64_vi_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] << (di_uimm32(insn) & 63u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shl64_ai_a) { acc_i = acc_i << (di_uimm32(insn) & 63u); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(shrs64_vv_v) { vregs[di_a(insn)] = acc_i = (uint64_t)((int64_t)vregs[di_b(insn)] >> (vregs[di_c(insn)] & 63u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shrs64_vi_v) { vregs[di_a(insn)] = acc_i = (uint64_t)((int64_t)vregs[di_b(insn)] >> (di_uimm32(insn) & 63u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shrs64_ai_a) { acc_i = (uint64_t)((int64_t)acc_i >> (di_uimm32(insn) & 63u)); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(shru64_vv_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] >> (vregs[di_c(insn)] & 63u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shru64_vi_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] >> (di_uimm32(insn) & 63u); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(shru64_ai_a) { acc_i = acc_i >> (di_uimm32(insn) & 63u); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(rotr64_vv_v) { vregs[di_a(insn)] = acc_i = ror64(vregs[di_b(insn)], (uint32_t)vregs[di_c(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(rotr64_vi_v) { vregs[di_a(insn)] = acc_i = ror64(vregs[di_b(insn)], di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(rotr64_ai_a) { acc_i = ror64(acc_i, di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }

/* ========================================================================= */
/* Unary Integer & Casts                                                     */
/* ========================================================================= */

DI_HANDLER(clz32_v) {
    uint32_t x = (uint32_t)vregs[di_b(insn)];
    vregs[di_a(insn)] = acc_i = (x == 0) ? 32u : (uint32_t)__builtin_clz(x);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(clz64_v) {
    uint64_t x = vregs[di_b(insn)];
    vregs[di_a(insn)] = acc_i = (x == 0) ? 64u : (uint64_t)__builtin_clzll(x);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(sext8_32_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int8_t)vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sext16_32_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int16_t)vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sext8_64_v) { vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int8_t)vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sext16_64_v) { vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int16_t)vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sext_i1_32_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(-(int32_t)(vregs[di_b(insn)] & 1u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sext_i1_64_v) { vregs[di_a(insn)] = acc_i = (uint64_t)(-(int64_t)(vregs[di_b(insn)] & 1u)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sext_32_64_v) { vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int32_t)vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(sext_32_64_a) { acc_i = (uint64_t)(int64_t)(int32_t)acc_i; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(trunc_64_32_v) { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(trunc_64_32_a) { acc_i = (uint32_t)acc_i; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(trunc_to_i1_v) { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] & 1u; DRAGOON_INTERP_NEXT(); }

/* ========================================================================= */
/* Comparisons & Select                                                      */
/* ========================================================================= */

DI_HANDLER(cmp32_vv) {
    uint32_t x = (uint32_t)vregs[di_b(insn)], y = (uint32_t)vregs[di_d(insn)];
    uint64_t r = 0;
    switch (di_c(insn)) {
    case 0: r = x == y; break;
    case 1: r = x != y; break;
    case 2: r = (int32_t)x < (int32_t)y; break;
    case 3: r = (int32_t)x <= (int32_t)y; break;
    case 4: r = x < y; break;
    case 5: r = x <= y; break;
    }
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(cmp64_vv) {
    uint64_t x = vregs[di_b(insn)], y = vregs[di_d(insn)];
    uint64_t r = 0;
    switch (di_c(insn)) {
    case 0: r = x == y; break;
    case 1: r = x != y; break;
    case 2: r = (int64_t)x < (int64_t)y; break;
    case 3: r = (int64_t)x <= (int64_t)y; break;
    case 4: r = x < y; break;
    case 5: r = x <= y; break;
    }
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(cmp32_vi) { DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp32_eq_vi) { vregs[di_a(insn)] = acc_i = ((uint32_t)vregs[di_b(insn)] == di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp32_ne_vi) { vregs[di_a(insn)] = acc_i = ((uint32_t)vregs[di_b(insn)] != di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp32_slt_vi) { vregs[di_a(insn)] = acc_i = ((int32_t)vregs[di_b(insn)] < di_imm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp32_sle_vi) { vregs[di_a(insn)] = acc_i = ((int32_t)vregs[di_b(insn)] <= di_imm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp32_ult_vi) { vregs[di_a(insn)] = acc_i = ((uint32_t)vregs[di_b(insn)] < di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp32_ule_vi) { vregs[di_a(insn)] = acc_i = ((uint32_t)vregs[di_b(insn)] <= di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp32_eq_ai) { acc_i = ((uint32_t)acc_i == di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp32_ne_ai) { acc_i = ((uint32_t)acc_i != di_uimm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp64_eq_vi) { vregs[di_a(insn)] = acc_i = (vregs[di_b(insn)] == (uint64_t)(int64_t)di_imm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(cmp64_ne_vi) { vregs[di_a(insn)] = acc_i = (vregs[di_b(insn)] != (uint64_t)(int64_t)di_imm32(insn)); DRAGOON_INTERP_NEXT(); }

DI_HANDLER(fcmp32_vv) {
    uint32_t ux = (uint32_t)vregs[di_b(insn)], uy = (uint32_t)vregs[di_d(insn)];
    float x = di_u32_to_f32(ux), y = di_u32_to_f32(uy);
    uint64_t r = 0;
    switch (di_c(insn)) {
    case 6: r = x == y; break;
    case 7: r = x < y; break;
    case 8: r = x <= y; break;
    case 9: r = ((ux & 0x7fffffffu) > 0x7f800000u) || ((uy & 0x7fffffffu) > 0x7f800000u); break;
    }
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fcmp64_vv) {
    uint64_t ux = vregs[di_b(insn)], uy = vregs[di_d(insn)];
    double x = di_u64_to_f64(ux), y = di_u64_to_f64(uy);
    uint64_t r = 0;
    switch (di_c(insn)) {
    case 6: r = x == y; break;
    case 7: r = x < y; break;
    case 8: r = x <= y; break;
    case 9: r = ((ux & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) || ((uy & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL); break;
    }
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(select_v) {
    vregs[di_a(insn)] = acc_i = (vregs[di_b(insn)] & 1u) ? vregs[di_c(insn)] : vregs[di_d(insn)];
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(select_a) {
    vregs[di_a(insn)] = acc_i = (acc_i & 1u) ? vregs[di_b(insn)] : vregs[di_c(insn)];
    DRAGOON_INTERP_NEXT();
}

/* ========================================================================= */
/* Floating-Point Scalar (First NaN rule hot paths + Signaling NaN paths)    */
/* ========================================================================= */

#if defined(__aarch64__)
#define DEF_FP32_BIN(name, expr)                                                                       \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_##name##32_vv_v(DRAGOON_INTERP_PARAMS) {\
        uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)];                   \
        float a = di_u32_to_f32(ua), b = di_u32_to_f32(ub);                                            \
        uint32_t u = di_fix_nan32(0, ua, ub, di_f32_to_u32(expr));                                     \
        vregs[di_a(insn)] = u;                                                                         \
        acc_f = di_u64_to_f64((uint64_t)u);                                                            \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    DI_HANDLER(name##32_vv_v) {                                                                        \
        float a = di_rd_f32(&vregs[di_b(insn)]), b = di_rd_f32(&vregs[di_c(insn)]);                    \
        float r = (expr);                                                                              \
        if (DRAGOON_INTERP_UNLIKELY(r != r)) {                                                         \
            DRAGOON_INTERP_MUSTTAIL return cold_##name##32_vv_v(DRAGOON_INTERP_ARGS(pc, insn));        \
        }                                                                                              \
        double d = di_from_f32(r);                                                                     \
        di_wr_f64(&vregs[di_a(insn)], d);                                                              \
        acc_f = d;                                                                                     \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_##name##32_vv_f(DRAGOON_INTERP_PARAMS) {\
        uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)];                   \
        float a = di_u32_to_f32(ua), b = di_u32_to_f32(ub);                                            \
        acc_f = di_u64_to_f64((uint64_t)di_fix_nan32(0, ua, ub, di_f32_to_u32(expr)));                 \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    DI_HANDLER(name##32_vv_f) {                                                                        \
        float a = di_rd_f32(&vregs[di_b(insn)]), b = di_rd_f32(&vregs[di_c(insn)]);                    \
        float r = (expr);                                                                              \
        if (DRAGOON_INTERP_UNLIKELY(r != r)) {                                                         \
            DRAGOON_INTERP_MUSTTAIL return cold_##name##32_vv_f(DRAGOON_INTERP_ARGS(pc, insn));        \
        }                                                                                              \
        acc_f = di_from_f32(r);                                                                        \
        DRAGOON_INTERP_NEXT();                                                                         \
    }

#define DEF_FP64_BIN(name, expr)                                                                       \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_##name##64_vv_v(DRAGOON_INTERP_PARAMS) {\
        uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)];                                       \
        double a = di_u64_to_f64(ua), b = di_u64_to_f64(ub);                                           \
        uint64_t u = di_fix_nan64(0, ua, ub, di_f64_to_u64(expr));                                     \
        vregs[di_a(insn)] = u;                                                                         \
        acc_f = di_u64_to_f64(u);                                                                      \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    DI_HANDLER(name##64_vv_v) {                                                                        \
        double a = di_rd_f64(&vregs[di_b(insn)]), b = di_rd_f64(&vregs[di_c(insn)]);                   \
        double r = (expr);                                                                             \
        if (DRAGOON_INTERP_UNLIKELY(r != r)) {                                                         \
            DRAGOON_INTERP_MUSTTAIL return cold_##name##64_vv_v(DRAGOON_INTERP_ARGS(pc, insn));        \
        }                                                                                              \
        di_wr_f64(&vregs[di_a(insn)], r);                                                              \
        acc_f = r;                                                                                     \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_##name##64_vv_f(DRAGOON_INTERP_PARAMS) {\
        uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)];                                       \
        double a = di_u64_to_f64(ua), b = di_u64_to_f64(ub);                                           \
        acc_f = di_u64_to_f64(di_fix_nan64(0, ua, ub, di_f64_to_u64(expr)));                           \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    DI_HANDLER(name##64_vv_f) {                                                                        \
        double a = di_rd_f64(&vregs[di_b(insn)]), b = di_rd_f64(&vregs[di_c(insn)]);                   \
        double r = (expr);                                                                             \
        if (DRAGOON_INTERP_UNLIKELY(r != r)) {                                                         \
            DRAGOON_INTERP_MUSTTAIL return cold_##name##64_vv_f(DRAGOON_INTERP_ARGS(pc, insn));        \
        }                                                                                              \
        acc_f = r;                                                                                     \
        DRAGOON_INTERP_NEXT();                                                                         \
    }

#define DEF_FP32_FVF(name, op)                                                                         \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_##name##32_fv_f(DRAGOON_INTERP_PARAMS) {\
        uint32_t ua = (uint32_t)di_f64_to_u64(acc_f), ub = (uint32_t)vregs[di_b(insn)];                \
        uint32_t u = di_fix_nan32(0, ua, ub, di_f32_to_u32(di_u32_to_f32(ua) op di_u32_to_f32(ub)));   \
        acc_f = di_u64_to_f64((uint64_t)u);                                                            \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    DI_HANDLER(name##32_fv_f) {                                                                        \
        float a = di_acc_f32(acc_f), b = di_rd_f32(&vregs[di_b(insn)]);                                \
        float r = a op b;                                                                              \
        if (DRAGOON_INTERP_UNLIKELY(r != r)) {                                                         \
            DRAGOON_INTERP_MUSTTAIL return cold_##name##32_fv_f(DRAGOON_INTERP_ARGS(pc, insn));        \
        }                                                                                              \
        acc_f = di_from_f32(r);                                                                        \
        DRAGOON_INTERP_NEXT();                                                                         \
    }

#define DEF_FP64_FVF(name, op)                                                                         \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_##name##64_fv_f(DRAGOON_INTERP_PARAMS) {\
        uint64_t ua = di_f64_to_u64(acc_f), ub = vregs[di_b(insn)];                                    \
        acc_f = di_u64_to_f64(di_fix_nan64(0, ua, ub, di_f64_to_u64(acc_f op di_u64_to_f64(ub))));     \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    DI_HANDLER(name##64_fv_f) {                                                                        \
        double r = acc_f op di_rd_f64(&vregs[di_b(insn)]);                                             \
        if (DRAGOON_INTERP_UNLIKELY(r != r)) {                                                         \
            DRAGOON_INTERP_MUSTTAIL return cold_##name##64_fv_f(DRAGOON_INTERP_ARGS(pc, insn));        \
        }                                                                                              \
        acc_f = r;                                                                                     \
        DRAGOON_INTERP_NEXT();                                                                         \
    }
#else
#define DEF_FP32_BIN(name, expr)                                                                       \
    DI_HANDLER(name##32_vv_v) {                                                                        \
        uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)];                   \
        float a = di_u32_to_f32(ua), b = di_u32_to_f32(ub);                                            \
        uint32_t u = fp_nan32_first(ua, ub, di_f32_to_u32(expr));                                      \
        vregs[di_a(insn)] = u;                                                                         \
        acc_f = di_u64_to_f64((uint64_t)u);                                                            \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    DI_HANDLER(name##32_vv_f) {                                                                        \
        uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)];                   \
        float a = di_u32_to_f32(ua), b = di_u32_to_f32(ub);                                            \
        uint32_t u = fp_nan32_first(ua, ub, di_f32_to_u32(expr));                                      \
        acc_f = di_u64_to_f64((uint64_t)u);                                                            \
        DRAGOON_INTERP_NEXT();                                                                         \
    }

#define DEF_FP64_BIN(name, expr)                                                                       \
    DI_HANDLER(name##64_vv_v) {                                                                        \
        uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)];                                       \
        double a = di_u64_to_f64(ua), b = di_u64_to_f64(ub);                                           \
        uint64_t u = fp_nan64_first(ua, ub, di_f64_to_u64(expr));                                      \
        vregs[di_a(insn)] = u;                                                                         \
        acc_f = di_u64_to_f64(u);                                                                      \
        DRAGOON_INTERP_NEXT();                                                                         \
    }                                                                                                  \
    DI_HANDLER(name##64_vv_f) {                                                                        \
        uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)];                                       \
        double a = di_u64_to_f64(ua), b = di_u64_to_f64(ub);                                           \
        uint64_t u = fp_nan64_first(ua, ub, di_f64_to_u64(expr));                                      \
        acc_f = di_u64_to_f64(u);                                                                      \
        DRAGOON_INTERP_NEXT();                                                                         \
    }

#define DEF_FP32_FVF(name, op)                                                                         \
    DI_HANDLER(name##32_fv_f) {                                                                        \
        uint32_t ua = (uint32_t)di_f64_to_u64(acc_f), ub = (uint32_t)vregs[di_b(insn)];                \
        uint32_t u = fp_nan32_first(ua, ub, di_f32_to_u32(di_u32_to_f32(ua) op di_u32_to_f32(ub)));    \
        acc_f = di_u64_to_f64((uint64_t)u);                                                            \
        DRAGOON_INTERP_NEXT();                                                                         \
    }

#define DEF_FP64_FVF(name, op)                                                                         \
    DI_HANDLER(name##64_fv_f) {                                                                        \
        uint64_t ua = di_f64_to_u64(acc_f), ub = vregs[di_b(insn)];                                    \
        uint64_t u = fp_nan64_first(ua, ub, di_f64_to_u64(acc_f op di_u64_to_f64(ub)));                \
        acc_f = di_u64_to_f64(u);                                                                      \
        DRAGOON_INTERP_NEXT();                                                                         \
    }
#endif

DEF_FP32_BIN(fadd, a + b)
DEF_FP32_FVF(fadd, +)
DEF_FP32_BIN(fsub, a - b)
DEF_FP32_FVF(fsub, -)
DEF_FP32_BIN(fmul, a * b)
DEF_FP32_FVF(fmul, *)
DEF_FP32_BIN(fdiv, a / b)

DEF_FP64_BIN(fadd, a + b)
DEF_FP64_FVF(fadd, +)
DEF_FP64_BIN(fsub, a - b)
DEF_FP64_FVF(fsub, -)
DEF_FP64_BIN(fmul, a * b)
DEF_FP64_FVF(fmul, *)
DEF_FP64_BIN(fdiv, a / b)

DI_HANDLER(fsqrt32_v) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)];
    uint32_t u = fp_nan32_first(ua, ua, di_f32_to_u32(__builtin_sqrtf(di_u32_to_f32(ua))));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fsqrt64_v) {
    uint64_t ua = vregs[di_b(insn)];
    uint64_t u = fp_nan64_first(ua, ua, di_f64_to_u64(__builtin_sqrt(di_u64_to_f64(ua))));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fround32_v) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)];
    uint32_t u = fp_nan32_first(ua, ua, di_f32_to_u32(h_round_f32(di_c(insn), di_u32_to_f32(ua))));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fround64_v) {
    uint64_t ua = vregs[di_b(insn)];
    uint64_t u = fp_nan64_first(ua, ua, di_f64_to_u64(h_round_f64(di_c(insn), di_u64_to_f64(ua))));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
/* Cold preserve_none tailcall wrappers so hot FP handlers stay 100% leaf/spill-free! */
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_ftof_32_64(DRAGOON_INTERP_PARAMS) {
    uint64_t u = di_ftof_nan(0, (uint32_t)vregs[di_b(insn)]);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_ftof_64_32(DRAGOON_INTERP_PARAMS) {
    uint32_t u = (uint32_t)di_ftof_nan(1, vregs[di_b(insn)]);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fwiden_v(DRAGOON_INTERP_PARAMS) {
    uint64_t u = di_fwiden_exact((uint32_t)vregs[di_b(insn)]);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fwiden_a(DRAGOON_INTERP_PARAMS) {
    acc_f = di_u64_to_f64(di_fwiden_exact((uint32_t)acc_i));
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fcut_v(DRAGOON_INTERP_PARAMS) {
    uint32_t u = di_fcut_exact(vregs[di_b(insn)]);
    vregs[di_a(insn)] = acc_i = u;
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fcut_f(DRAGOON_INTERP_PARAMS) {
    acc_i = di_fcut_exact(di_f64_to_u64(acc_f));
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_ftos_v(DRAGOON_INTERP_PARAMS) {
    uint8_t flags = di_c(insn);
    vregs[di_a(insn)] = acc_i = di_ftos_exact(flags & 1u, (flags >> 1) & 1u, vregs[di_b(insn)]);
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fma32_nan(DRAGOON_INTERP_PARAMS) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)], uc = (uint32_t)vregs[di_d(insn)];
    uint32_t u = di_fix_nan32_fma(0, ua, ub, uc, (uint32_t)di_f64_to_u64(acc_f));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fma64_nan(DRAGOON_INTERP_PARAMS) {
    uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)], uc = vregs[di_d(insn)];
    uint64_t u = di_fix_nan64_fma(0, ua, ub, uc, di_f64_to_u64(acc_f));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fma_single_tail(DRAGOON_INTERP_PARAMS) {
    uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)], uc = vregs[di_d(insn)];
    uint8_t flags = (uint8_t)di_uhi16(insn);
    uint32_t u = di_fma_single_exact((flags >> 1) & 1u, flags & 1u, ua, ub, uc);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(ftof_32_64_v) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)];
    if (DRAGOON_INTERP_UNLIKELY((ua & 0x7fffffffu) > 0x7f800000u)) {
        DRAGOON_INTERP_MUSTTAIL return cold_ftof_32_64(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint64_t u = di_f64_to_u64((double)di_u32_to_f32(ua));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ftof_64_32_v) {
    uint64_t ua = vregs[di_b(insn)];
    if (DRAGOON_INTERP_UNLIKELY((ua & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)) {
        DRAGOON_INTERP_MUSTTAIL return cold_ftof_64_32(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint32_t u = di_f32_to_u32((float)di_u64_to_f64(ua));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fwiden_v) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)];
    float f = di_u32_to_f32(ua);
    if (DRAGOON_INTERP_UNLIKELY(f != f)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fwiden_v(DRAGOON_INTERP_ARGS(pc, insn));
    }
    double d = (double)f;
    vregs[di_a(insn)] = di_f64_to_u64(d);
    acc_f = d;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fwiden_a) {
    uint32_t ua = (uint32_t)acc_i;
    float f = di_u32_to_f32(ua);
    if (DRAGOON_INTERP_UNLIKELY(f != f)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fwiden_a(DRAGOON_INTERP_ARGS(pc, insn));
    }
    acc_f = (double)f;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fcut_v) {
    uint64_t ua = vregs[di_b(insn)];
    uint32_t exp = (uint32_t)((ua >> 52) & 0x7ffu);
    if (DRAGOON_INTERP_UNLIKELY(exp >= 874u && exp <= 896u)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fcut_v(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint32_t u = ((uint32_t)(ua >> 32) & 0xc0000000u) | ((uint32_t)(ua >> 29) & 0x3fffffffu);
    vregs[di_a(insn)] = acc_i = u;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fcut_f) {
    uint64_t ua = di_f64_to_u64(acc_f);
    uint32_t exp = (uint32_t)((ua >> 52) & 0x7ffu);
    if (DRAGOON_INTERP_UNLIKELY(exp >= 874u && exp <= 896u)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fcut_f(DRAGOON_INTERP_ARGS(pc, insn));
    }
    acc_i = ((uint32_t)(ua >> 32) & 0xc0000000u) | ((uint32_t)(ua >> 29) & 0x3fffffffu);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(stof_v) {
    uint8_t flags = di_c(insn);
    uint64_t raw = vregs[di_b(insn)];
    uint64_t u;
    if (flags == 0) u = di_f32_to_u32((float)(int32_t)raw);
    else if (flags == 1) u = di_f32_to_u32((float)(int64_t)raw);
    else if (flags == 2) u = di_f64_to_u64((double)(int32_t)raw);
    else u = di_f64_to_u64((double)(int64_t)raw);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ftos_v) {
    uint8_t flags = di_c(insn);
    uint64_t raw = vregs[di_b(insn)];
    if (flags == 1) {
        /* f64 -> i32 (most common) */
        double v = di_u64_to_f64(raw);
        if (DRAGOON_INTERP_LIKELY(v >= -2147483648.0 && v < 2147483648.0)) {
            vregs[di_a(insn)] = acc_i = (uint64_t)(uint32_t)(int32_t)v;
            DRAGOON_INTERP_NEXT();
        }
    } else if (flags == 0) {
        /* f32 -> i32 */
        float v = di_u32_to_f32((uint32_t)raw);
        if (DRAGOON_INTERP_LIKELY(v >= -2147483648.0f && v < 2147483648.0f)) {
            vregs[di_a(insn)] = acc_i = (uint64_t)(uint32_t)(int32_t)v;
            DRAGOON_INTERP_NEXT();
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_ftos_v(DRAGOON_INTERP_ARGS(pc, insn));
}
DI_HANDLER(fma32_v) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)], uc = (uint32_t)vregs[di_d(insn)];
    uint8_t sub = (uint8_t)(di_uhi16(insn) & 1u);
    float fa = di_u32_to_f32(ua), fb = di_u32_to_f32(ub), fc = di_u32_to_f32(uc);
    uint32_t u = di_f32_to_u32(__builtin_fmaf(fa, fb, sub ? -fc : fc));
    acc_f = di_u64_to_f64((uint64_t)u);
    if (DRAGOON_INTERP_UNLIKELY((u & 0x7fffffffu) > 0x7f800000u)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fma32_nan(DRAGOON_INTERP_ARGS(pc, insn));
    }
    vregs[di_a(insn)] = u;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fma64_v) {
    uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)], uc = vregs[di_d(insn)];
    uint8_t sub = (uint8_t)(di_uhi16(insn) & 1u);
    double fa = di_u64_to_f64(ua), fb = di_u64_to_f64(ub), fc = di_u64_to_f64(uc);
    uint64_t u = di_f64_to_u64(__builtin_fma(fa, fb, sub ? -fc : fc));
    acc_f = di_u64_to_f64(u);
    if (DRAGOON_INTERP_UNLIKELY((u & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fma64_nan(DRAGOON_INTERP_ARGS(pc, insn));
    }
    vregs[di_a(insn)] = u;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fma_single_v) {
    uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)], uc = vregs[di_d(insn)];
    uint8_t sub = (uint8_t)(di_uhi16(insn) & 1u);
    double fa = di_u64_to_f64(ua), fb = di_u64_to_f64(ub), fc = di_u64_to_f64(uc);
    double dr = __builtin_fma(fa, fb, sub ? -fc : fc);
    uint64_t rb = di_f64_to_u64(dr);
    int mid = (((rb ^ (1ULL << 28)) & ((1ULL << 29) - 1u)) == 0);
    uint64_t exp_m1 = ((rb << 1) - 1u) >> 53;
    int subnorm_or_nan = (exp_m1 <= 896u) || ((rb & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL);
    if (DRAGOON_INTERP_UNLIKELY(mid || subnorm_or_nan)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fma_single_tail(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint32_t u = di_f32_to_u32((float)dr);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}

/* Signaling NaN rule FP ops (d = op: 0:add,1:sub,2:mul,3:div; for un: d = 0:sqrt,1:near,2:trunc,3:ceil,4:floor). */
DI_HANDLER(fp_sig_bin32) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)];
    float a = di_u32_to_f32(ua), b = di_u32_to_f32(ub), r;
    switch (di_d(insn)) {
    case 0: r = a + b; break;
    case 1: r = a - b; break;
    case 2: r = a * b; break;
    default: r = a / b; break;
    }
    uint32_t u = fp_nan32_sig(ua, ub, di_f32_to_u32(r));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fp_sig_bin64) {
    uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)];
    double a = di_u64_to_f64(ua), b = di_u64_to_f64(ub), r;
    switch (di_d(insn)) {
    case 0: r = a + b; break;
    case 1: r = a - b; break;
    case 2: r = a * b; break;
    default: r = a / b; break;
    }
    uint64_t u = fp_nan64_sig(ua, ub, di_f64_to_u64(r));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fp_sig_un32) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)];
    float a = di_u32_to_f32(ua);
    uint8_t op = di_c(insn);
    float r = (op == 0) ? __builtin_sqrtf(a) : h_round_f32(op - 1u, a);
    uint32_t u = fp_nan32_sig(ua, ua, di_f32_to_u32(r));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fp_sig_un64) {
    uint64_t ua = vregs[di_b(insn)];
    double a = di_u64_to_f64(ua);
    uint8_t op = di_c(insn);
    double r = (op == 0) ? __builtin_sqrt(a) : h_round_f64(op - 1u, a);
    uint64_t u = fp_nan64_sig(ua, ua, di_f64_to_u64(r));
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fp_sig_fma32) {
    uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)], uc = (uint32_t)vregs[di_d(insn)];
    uint8_t sub = (uint8_t)(di_uhi16(insn) & 1u);
    float fa = di_u32_to_f32(ua), fb = di_u32_to_f32(ub), fc = di_u32_to_f32(uc);
    uint32_t u = di_f32_to_u32(__builtin_fmaf(fa, fb, sub ? -fc : fc));
    if (DRAGOON_INTERP_UNLIKELY((u & 0x7fffffffu) > 0x7f800000u)) {
        u = di_fix_nan32_fma(1, ua, ub, uc, u);
    }
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fp_sig_fma64) {
    uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)], uc = vregs[di_d(insn)];
    uint8_t sub = (uint8_t)(di_uhi16(insn) & 1u);
    double fa = di_u64_to_f64(ua), fb = di_u64_to_f64(ub), fc = di_u64_to_f64(uc);
    uint64_t u = di_f64_to_u64(__builtin_fma(fa, fb, sub ? -fc : fc));
    if (DRAGOON_INTERP_UNLIKELY((u & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)) {
        u = di_fix_nan64_fma(1, ua, ub, uc, u);
    }
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}

/* ========================================================================= */
/* Fast Space 0 Loads (unmasked 32-bit, masked 32-bit, flat 64-bit, HW)      */
/* ========================================================================= */

DI_HANDLER(ld8u_v_a) { acc_i = ram[(uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld8u_v_v) { vregs[di_a(insn)] = acc_i = ram[(uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld8s_v_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int8_t)ram[(uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld16le_u_v_v) { vregs[di_a(insn)] = acc_i = di_rd16(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld16le_s_v_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int16_t)di_rd16(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld16be_u_v_v) { vregs[di_a(insn)] = acc_i = di_bswap16(di_rd16(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld16be_s_v_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int16_t)di_bswap16(di_rd16(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32le_v_a) { acc_i = di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32le_v_v) { vregs[di_a(insn)] = acc_i = di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_v_a) { acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_v_v) { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_p0_a) { acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_p0_v) { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_p1_a) { acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)pin1 + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_p1_v) { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)pin1 + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_a_a) { acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)acc_i + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_a_v) { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)acc_i + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_p0_f) { acc_f = di_u64_to_f64((uint64_t)di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn))))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_v_f) { acc_f = di_u64_to_f64((uint64_t)di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld64le_v_v) { vregs[di_a(insn)] = acc_i = di_rd64(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld64be_v_v) { vregs[di_a(insn)] = acc_i = di_bswap64(di_rd64(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld64be_p0_f) { acc_f = di_u64_to_f64(di_bswap64(di_rd64(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn))))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld64be_v_f) { acc_f = di_u64_to_f64(di_bswap64(di_rd64(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))))); DRAGOON_INTERP_NEXT(); }

/* Masked 32-bit fast loads */
#define DI_MASK32(base) (((uint32_t)(base) + (uint32_t)di_imm32(insn)) & (uint32_t)di_frame(vregs)->s0_offset_mask)
DI_HANDLER(ld8u_mask_v_v) { vregs[di_a(insn)] = acc_i = ram[DI_MASK32(vregs[di_b(insn)])]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld8u_mask_v_a) { acc_i = ram[DI_MASK32(vregs[di_b(insn)])]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld8s_mask_v_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int8_t)ram[DI_MASK32(vregs[di_b(insn)])]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld16be_u_mask_v_v) { vregs[di_a(insn)] = acc_i = di_bswap16(di_rd16(ram + DI_MASK32(vregs[di_b(insn)]))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld16be_s_mask_v_v) { vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int16_t)di_bswap16(di_rd16(ram + DI_MASK32(vregs[di_b(insn)]))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_mask_v_v) { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + DI_MASK32(vregs[di_b(insn)]))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_mask_v_a) { acc_i = di_bswap32(di_rd32(ram + DI_MASK32(vregs[di_b(insn)]))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_mask_p0_v) { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + DI_MASK32(pin0))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_mask_p0_a) { acc_i = di_bswap32(di_rd32(ram + DI_MASK32(pin0))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_mask_p1_v) { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + DI_MASK32(pin1))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_mask_p1_a) { acc_i = di_bswap32(di_rd32(ram + DI_MASK32(pin1))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_mask_a_a) { acc_i = di_bswap32(di_rd32(ram + DI_MASK32(acc_i))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32be_mask_v_f) { acc_f = di_u64_to_f64((uint64_t)di_bswap32(di_rd32(ram + DI_MASK32(vregs[di_b(insn)])))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld64be_mask_v_v) { vregs[di_a(insn)] = acc_i = di_bswap64(di_rd64(ram + DI_MASK32(vregs[di_b(insn)]))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld64be_mask_v_f) { acc_f = di_u64_to_f64(di_bswap64(di_rd64(ram + DI_MASK32(vregs[di_b(insn)])))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld64be_mask_p0_f) { acc_f = di_u64_to_f64(di_bswap64(di_rd64(ram + DI_MASK32(pin0)))); DRAGOON_INTERP_NEXT(); }

/* Flat 64-bit fast loads */
DI_HANDLER(ld8u_flat_v_v) { vregs[di_a(insn)] = acc_i = *(const uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld8s_flat_v_v) { vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)*(const int8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld16le_u_flat_v_v) { vregs[di_a(insn)] = acc_i = di_rd16((const uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld16le_s_flat_v_v) { vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int16_t)di_rd16((const uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32le_u_flat_v_v) { vregs[di_a(insn)] = acc_i = di_rd32((const uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld32le_s_flat_v_v) { vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int32_t)di_rd32((const uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld64le_flat_v_v) { vregs[di_a(insn)] = acc_i = di_rd64((const uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn))); DRAGOON_INTERP_NEXT(); }

/* HostWords fast loads (biased ram, 64-bit addr) */
DI_HANDLER(ld_hw_fast) { DRAGOON_INTERP_NEXT(); }
DI_HANDLER(ld8u_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    vregs[di_a(insn)] = acc_i = *(const uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 3u));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ld8s_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)*(const int8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 3u));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ld16be_u_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    vregs[di_a(insn)] = acc_i = di_rd16((const uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 2u)));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ld16be_s_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int16_t)di_rd16((const uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 2u)));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ld32be_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    vregs[di_a(insn)] = acc_i = di_rd32((const uint8_t *)((uintptr_t)ram + (uintptr_t)addr));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ld32be_hw_s_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int32_t)di_rd32((const uint8_t *)((uintptr_t)ram + (uintptr_t)addr));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ld32be_hw_p0_v) {
    uint64_t addr = pin0 + (uint64_t)(int64_t)di_imm32(insn);
    vregs[di_a(insn)] = acc_i = di_rd32((const uint8_t *)((uintptr_t)ram + (uintptr_t)addr));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ld32be_hw_s_p0_v) {
    uint64_t addr = pin0 + (uint64_t)(int64_t)di_imm32(insn);
    vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int32_t)di_rd32((const uint8_t *)((uintptr_t)ram + (uintptr_t)addr));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(ld64be_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    const uint8_t *p = (const uint8_t *)((uintptr_t)ram + (uintptr_t)addr);
    uint64_t hi = di_rd32(p);
    uint64_t lo = di_rd32(p + 4u);
    vregs[di_a(insn)] = acc_i = (hi << 32) | lo;
    DRAGOON_INTERP_NEXT();
}

/* ========================================================================= */
/* Fast Space 0 Stores                                                       */
/* ========================================================================= */

DI_HANDLER(st8_v_v) { ram[(uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))] = (uint8_t)vregs[di_a(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st8_v_a) { ram[(uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))] = (uint8_t)acc_i; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st16le_v_v) { di_wr16(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), (uint16_t)vregs[di_a(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st16be_v_v) { di_wr16(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap16((uint16_t)vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32le_v_v) { di_wr32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), (uint32_t)vregs[di_a(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_v_v) { di_wr32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_v_a) { di_wr32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)acc_i)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_p0_v) { di_wr32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_p0_a) { di_wr32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)acc_i)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_p0_p1) { di_wr32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)pin1)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_p1_v) { di_wr32(ram + (uint32_t)((uint32_t)pin1 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_p1_a) { di_wr32(ram + (uint32_t)((uint32_t)pin1 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)acc_i)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_p0_f) { di_wr32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)di_f64_to_u64(acc_f))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_v_f) { di_wr32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)di_f64_to_u64(acc_f))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st64le_v_v) { di_wr64(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), vregs[di_a(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st64be_v_v) { di_wr64(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap64(vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st64be_p0_f) { di_wr64(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)), di_bswap64(di_f64_to_u64(acc_f))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st64be_v_f) { di_wr64(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap64(di_f64_to_u64(acc_f))); DRAGOON_INTERP_NEXT(); }

/* Masked 32-bit fast stores */
DI_HANDLER(st8_mask_v_v) { ram[DI_MASK32(vregs[di_b(insn)])] = (uint8_t)vregs[di_a(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st8_mask_v_a) { ram[DI_MASK32(vregs[di_b(insn)])] = (uint8_t)acc_i; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st16be_mask_v_v) { di_wr16(ram + DI_MASK32(vregs[di_b(insn)]), di_bswap16((uint16_t)vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_mask_v_v) { di_wr32(ram + DI_MASK32(vregs[di_b(insn)]), di_bswap32((uint32_t)vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_mask_v_a) { di_wr32(ram + DI_MASK32(vregs[di_b(insn)]), di_bswap32((uint32_t)acc_i)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_mask_p0_v) { di_wr32(ram + DI_MASK32(pin0), di_bswap32((uint32_t)vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_mask_p0_a) { di_wr32(ram + DI_MASK32(pin0), di_bswap32((uint32_t)acc_i)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_mask_p0_p1) { di_wr32(ram + DI_MASK32(pin0), di_bswap32((uint32_t)pin1)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_mask_p1_v) { di_wr32(ram + DI_MASK32(pin1), di_bswap32((uint32_t)vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_mask_p1_a) { di_wr32(ram + DI_MASK32(pin1), di_bswap32((uint32_t)acc_i)); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32be_mask_v_f) { di_wr32(ram + DI_MASK32(vregs[di_b(insn)]), di_bswap32((uint32_t)di_f64_to_u64(acc_f))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st64be_mask_v_v) { di_wr64(ram + DI_MASK32(vregs[di_b(insn)]), di_bswap64(vregs[di_a(insn)])); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st64be_mask_v_f) { di_wr64(ram + DI_MASK32(vregs[di_b(insn)]), di_bswap64(di_f64_to_u64(acc_f))); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st64be_mask_p0_f) { di_wr64(ram + DI_MASK32(pin0), di_bswap64(di_f64_to_u64(acc_f))); DRAGOON_INTERP_NEXT(); }

/* Flat 64-bit fast stores */
DI_HANDLER(st8_flat_v_v) { *(uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn)) = (uint8_t)vregs[di_a(insn)]; DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st16le_flat_v_v) { di_wr16((uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn)), (uint16_t)vregs[di_a(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st32le_flat_v_v) { di_wr32((uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn)), (uint32_t)vregs[di_a(insn)]); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(st64le_flat_v_v) { di_wr64((uint8_t *)(uintptr_t)(vregs[di_b(insn)] + (int64_t)di_imm32(insn)), vregs[di_a(insn)]); DRAGOON_INTERP_NEXT(); }

/* HostWords fast stores */
DI_HANDLER(st8_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    *(uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 3u)) = (uint8_t)vregs[di_a(insn)];
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(st16be_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    di_wr16((uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 2u)), (uint16_t)vregs[di_a(insn)]);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(st32be_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    di_wr32((uint8_t *)((uintptr_t)ram + (uintptr_t)addr), (uint32_t)vregs[di_a(insn)]);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(st32be_hw_p0_v) {
    uint64_t addr = pin0 + (uint64_t)(int64_t)di_imm32(insn);
    di_wr32((uint8_t *)((uintptr_t)ram + (uintptr_t)addr), (uint32_t)vregs[di_a(insn)]);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(st64be_hw_v_v) {
    uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);
    uint8_t *p = (uint8_t *)((uintptr_t)ram + (uintptr_t)addr);
    uint64_t val = vregs[di_a(insn)];
    di_wr32(p, (uint32_t)(val >> 32));
    di_wr32(p + 4u, (uint32_t)val);
    DRAGOON_INTERP_NEXT();
}

/* Inline checked Space 0 fast loads & stores:
 * Leaf preserve_none cold_load_tail / cold_store_tail handle secondary fast windows (e.g. locked cache)
 * and write-gather pipes with ZERO register spills, tail-calling slow_load_tail / slow_store_tail only on true slow paths. */
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t slow_load_tail(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(pc[-1]);
    uint64_t r = di_load_general(state, ram, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(r != 0)) return r;
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t slow_store_tail(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(pc[-1]);
    uint64_t r = di_store_general(state, ram, &cyc, vregs, acc_i, acc_f, &pin0, &pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(r != 0)) return r;
    DRAGOON_INTERP_NEXT();
}

static inline uint64_t di_cold_scalar(
    uint8_t kind, uint16_t slot, const uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t pin0, uint64_t pin1, const uint64_t *consts) {
    switch (kind) {
    case DI_LOC_VREG: return vregs[slot];
    case DI_LOC_ACC_I: return acc_i;
    case DI_LOC_ACC_F: return di_f64_to_u64(acc_f);
    case DI_LOC_PIN0: return pin0;
    case DI_LOC_PIN1: return pin1;
    case DI_LOC_CONST: return consts[slot];
    default: return 0;
    }
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_load_tail(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(pc[-1]);
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_LIKELY(setup->has_fast_window && cold->space_id == 0 && cold->bytes <= 8u)) {
        uint64_t base = di_cold_scalar(cold->base_loc_kind, cold->base_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts);
        uint32_t addr = (uint32_t)base + (uint32_t)cold->offset;
        uint32_t off = addr - setup->fw_base;
        if (DRAGOON_INTERP_LIKELY(off <= setup->fw_len - (uint32_t)cold->bytes)) {
            const uint8_t *p = (const uint8_t *)((uintptr_t)ram + (uintptr_t)setup->space0_ram_bias +
                                                 (intptr_t)setup->fw_host_offset + (uintptr_t)off);
            uint64_t raw;
            switch (cold->bytes) {
            case 1: raw = *p; break;
            case 2: raw = cold->big ? di_bswap16(di_rd16(p)) : di_rd16(p); break;
            case 4: raw = cold->big ? di_bswap32(di_rd32(p)) : di_rd32(p); break;
            default: raw = cold->big ? di_bswap64(di_rd64(p)) : di_rd64(p); break;
            }
            uint32_t sh = 64u - (uint32_t)cold->bytes * 8u;
            uint64_t val = cold->signed_ext ? (uint64_t)((int64_t)(raw << sh) >> sh) : raw;
            if (cold->dst_ty == 1u) val = (uint32_t)val;
            else if (cold->dst_ty == 0u) val &= 1u;
            acc_i = val;
            if (cold->dst_loc_kind == DI_LOC_VREG) vregs[cold->dst_slot] = val;
            else if (cold->dst_loc_kind == DI_LOC_ACC_F) acc_f = di_u64_to_f64(val);
            else if (cold->dst_loc_kind == DI_LOC_PIN0) pin0 = val;
            else if (cold->dst_loc_kind == DI_LOC_PIN1) pin1 = val;
            DRAGOON_INTERP_NEXT();
        }
    }
    DRAGOON_INTERP_MUSTTAIL return slow_load_tail(DRAGOON_INTERP_ARGS(pc, insn));
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_store_tail(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(pc[-1]);
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_LIKELY(cold->space_id == 0 && cold->bytes <= 8u)) {
        uint64_t base = di_cold_scalar(cold->base_loc_kind, cold->base_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts);
        uint32_t addr = (uint32_t)base + (uint32_t)cold->offset;
        if (setup->has_fast_window) {
            uint32_t off = addr - setup->fw_base;
            if (DRAGOON_INTERP_LIKELY(off <= setup->fw_len - (uint32_t)cold->bytes)) {
                uint64_t val = di_cold_scalar(cold->val_loc_kind, cold->val_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts);
                uint8_t *p = (uint8_t *)((uintptr_t)ram + (uintptr_t)setup->space0_ram_bias +
                                         (intptr_t)setup->fw_host_offset + (uintptr_t)off);
                switch (cold->bytes) {
                case 1: *p = (uint8_t)val; break;
                case 2: di_wr16(p, cold->big ? di_bswap16((uint16_t)val) : (uint16_t)val); break;
                case 4: di_wr32(p, cold->big ? di_bswap32((uint32_t)val) : (uint32_t)val); break;
                default: di_wr64(p, cold->big ? di_bswap64(val) : val); break;
                }
                DRAGOON_INTERP_NEXT();
            }
        }
        if (setup->has_pipe && (((uint64_t)addr & setup->pipe_mask) == setup->pipe_value)) {
            uint8_t *cur = *(uint8_t **)(state + setup->pipe_cur_off);
            uint8_t *end = *(uint8_t **)(state + setup->pipe_end_off);
            if (DRAGOON_INTERP_LIKELY(cur < end)) {
                uint64_t val = di_cold_scalar(cold->val_loc_kind, cold->val_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts);
                switch (cold->bytes) {
                case 1: *cur = (uint8_t)val; break;
                case 2: di_wr16(cur, cold->big ? di_bswap16((uint16_t)val) : (uint16_t)val); break;
                case 4: di_wr32(cur, cold->big ? di_bswap32((uint32_t)val) : (uint32_t)val); break;
                default: di_wr64(cur, cold->big ? di_bswap64(val) : val); break;
                }
                *(uint8_t **)(state + setup->pipe_cur_off) = cur + cold->bytes;
                DRAGOON_INTERP_NEXT();
            }
        }
    }
    DRAGOON_INTERP_MUSTTAIL return slow_store_tail(DRAGOON_INTERP_ARGS(pc, insn));
}

/* Inline checked Space 0 loads (unmasked/biased 32-bit addr: ram = base - check_value). */
#define DEF_LD_UNM_CHK(name, base_expr, dst_stmt)                                                                      \
    DI_HANDLER(name) {                                                                                                 \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        uint32_t addr = (uint32_t)(base_expr) + (uint32_t)di_imm32(insn);                                              \
        pc += 1;                                                                                                       \
        if (DRAGOON_INTERP_UNLIKELY((addr & (uint32_t)f->s0_check_mask) != (uint32_t)f->s0_check_value)) {             \
            DRAGOON_INTERP_MUSTTAIL return cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn));                              \
        }                                                                                                              \
        dst_stmt;                                                                                                      \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_LD_UNM_CHK(ld8u_chk, vregs[di_b(insn)], vregs[di_a(insn)] = acc_i = ram[addr])
DEF_LD_UNM_CHK(ld8s_chk, vregs[di_b(insn)], vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int8_t)ram[addr])
DEF_LD_UNM_CHK(ld16be_u_chk, vregs[di_b(insn)], vregs[di_a(insn)] = acc_i = di_bswap16(di_rd16(ram + addr)))
DEF_LD_UNM_CHK(ld16be_s_chk, vregs[di_b(insn)], vregs[di_a(insn)] = acc_i = (uint32_t)(int32_t)(int16_t)di_bswap16(di_rd16(ram + addr)))
DEF_LD_UNM_CHK(ld32be_chk, vregs[di_b(insn)], vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + addr)))
DEF_LD_UNM_CHK(ld32be_chk_a, acc_i, vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + addr)))
DEF_LD_UNM_CHK(ld32be_chk_p0, pin0, vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + addr)))
DEF_LD_UNM_CHK(ld32be_chk_p1, pin1, vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + addr)))
DEF_LD_UNM_CHK(ld32be_chk_to_a, vregs[di_b(insn)], acc_i = di_bswap32(di_rd32(ram + addr)))
DEF_LD_UNM_CHK(ld32be_chk_p0_to_a, pin0, acc_i = di_bswap32(di_rd32(ram + addr)))
DEF_LD_UNM_CHK(ld32be_chk_p1_to_a, pin1, acc_i = di_bswap32(di_rd32(ram + addr)))
DEF_LD_UNM_CHK(ld32be_chk_f, vregs[di_b(insn)], acc_f = di_u64_to_f64((uint64_t)di_bswap32(di_rd32(ram + addr))))
DEF_LD_UNM_CHK(ld64be_chk, vregs[di_b(insn)], vregs[di_a(insn)] = acc_i = di_bswap64(di_rd64(ram + addr)))
DEF_LD_UNM_CHK(ld64be_chk_f, vregs[di_b(insn)], acc_f = di_u64_to_f64(di_bswap64(di_rd64(ram + addr))))

/* 1-word Known::Address dirty stores (unmasked 32-bit Space 0, no protect, dirty.shift >= 3, beyond == 0,
 * non-mirrored offset_mask == ~check_mask, biased dirty table pointer + dedicated shift byte -> zero stack spills). */
#define DI_MARK_DIRTY_INLINE(f, addr, nbytes)                                                                          \
    do {                                                                                                               \
        uint32_t _ds = (uint32_t)(f)->s0_dirty_shift;                                                                  \
        uintptr_t _db = (f)->s0_dirty_biased;                                                                          \
        *(uint8_t *)(_db + (uintptr_t)((addr) >> _ds)) = 1;                                                            \
        if ((nbytes) > 1u) {                                                                                           \
            *(uint8_t *)(_db + (uintptr_t)(((uint64_t)(addr) + ((nbytes) - 1u)) >> _ds)) = 1;                          \
        }                                                                                                              \
    } while (0)

#define DEF_ST_DIRTY(name, base_expr, nbytes, write_stmt)                                                              \
    DI_HANDLER(name) {                                                                                                 \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        uint32_t addr = (uint32_t)(base_expr) + (uint32_t)di_imm32(insn);                                              \
        DI_MARK_DIRTY_INLINE(f, addr, nbytes);                                                                         \
        write_stmt;                                                                                                    \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_ST_DIRTY(st8_dirty_v_v, vregs[di_b(insn)], 1u, ram[addr] = (uint8_t)vregs[di_a(insn)])
DEF_ST_DIRTY(st16be_dirty_v_v, vregs[di_b(insn)], 2u, di_wr16(ram + addr, di_bswap16((uint16_t)vregs[di_a(insn)])))
DEF_ST_DIRTY(st32be_dirty_v_v, vregs[di_b(insn)], 4u, di_wr32(ram + addr, di_bswap32((uint32_t)vregs[di_a(insn)])))
DEF_ST_DIRTY(st32be_dirty_p0_v, pin0, 4u, di_wr32(ram + addr, di_bswap32((uint32_t)vregs[di_a(insn)])))
DEF_ST_DIRTY(st32be_dirty_p1_v, pin1, 4u, di_wr32(ram + addr, di_bswap32((uint32_t)vregs[di_a(insn)])))
DEF_ST_DIRTY(st32be_dirty_v_a, vregs[di_b(insn)], 4u, di_wr32(ram + addr, di_bswap32((uint32_t)acc_i)))
DEF_ST_DIRTY(st32be_dirty_p0_a, pin0, 4u, di_wr32(ram + addr, di_bswap32((uint32_t)acc_i)))
DEF_ST_DIRTY(st32be_dirty_p1_a, pin1, 4u, di_wr32(ram + addr, di_bswap32((uint32_t)acc_i)))
DEF_ST_DIRTY(st32be_dirty_v_f, vregs[di_b(insn)], 4u, di_wr32(ram + addr, di_bswap32((uint32_t)di_f64_to_u64(acc_f))))
DEF_ST_DIRTY(st64be_dirty_v_v, vregs[di_b(insn)], 8u, di_wr64(ram + addr, di_bswap64(vregs[di_a(insn)])))
DEF_ST_DIRTY(st64be_dirty_v_f, vregs[di_b(insn)], 8u, di_wr64(ram + addr, di_bswap64(di_f64_to_u64(acc_f))))

/* Inline checked Space 0 stores (unmasked 32-bit addr, no protect, dirty.shift >= 3, beyond == 0, non-mirrored). */
#define DEF_ST_UNM_CHK(name, base_expr, nbytes, write_stmt)                                                            \
    DI_HANDLER(name) {                                                                                                 \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        uint32_t addr = (uint32_t)(base_expr) + (uint32_t)di_imm32(insn);                                              \
        pc += 1;                                                                                                       \
        if (DRAGOON_INTERP_UNLIKELY((addr & (uint32_t)f->s0_check_mask) != (uint32_t)f->s0_check_value)) {             \
            DRAGOON_INTERP_MUSTTAIL return cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn));                             \
        }                                                                                                              \
        DI_MARK_DIRTY_INLINE(f, addr, nbytes);                                                                         \
        write_stmt;                                                                                                    \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_ST_UNM_CHK(st8_chk, vregs[di_b(insn)], 1u, ram[addr] = (uint8_t)vregs[di_a(insn)])
DEF_ST_UNM_CHK(st16be_chk, vregs[di_b(insn)], 2u, di_wr16(ram + addr, di_bswap16((uint16_t)vregs[di_a(insn)])))
DEF_ST_UNM_CHK(st32be_chk, vregs[di_b(insn)], 4u, di_wr32(ram + addr, di_bswap32((uint32_t)vregs[di_a(insn)])))
DEF_ST_UNM_CHK(st32be_chk_a, vregs[di_b(insn)], 4u, di_wr32(ram + addr, di_bswap32((uint32_t)acc_i)))
DEF_ST_UNM_CHK(st32be_chk_p0_v, pin0, 4u, di_wr32(ram + addr, di_bswap32((uint32_t)vregs[di_a(insn)])))
DEF_ST_UNM_CHK(st32be_chk_p1_v, pin1, 4u, di_wr32(ram + addr, di_bswap32((uint32_t)vregs[di_a(insn)])))
DEF_ST_UNM_CHK(st32be_chk_p0_a, pin0, 4u, di_wr32(ram + addr, di_bswap32((uint32_t)acc_i)))
DEF_ST_UNM_CHK(st32be_chk_f, vregs[di_b(insn)], 4u, di_wr32(ram + addr, di_bswap32((uint32_t)di_f64_to_u64(acc_f))))
DEF_ST_UNM_CHK(st64be_chk, vregs[di_b(insn)], 8u, di_wr64(ram + addr, di_bswap64(vregs[di_a(insn)])))
DEF_ST_UNM_CHK(st64be_chk_f, vregs[di_b(insn)], 8u, di_wr64(ram + addr, di_bswap64(di_f64_to_u64(acc_f))))

/* Inline checked Space 0 stores with no protect and no dirty table (0 table overhead, 0 stack spills). */
#define DEF_ST_UNM_CHK_CLEAN(name, write_stmt)                                                                         \
    DI_HANDLER(name) {                                                                                                 \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        uint32_t addr = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn);                                        \
        pc += 1;                                                                                                       \
        if (DRAGOON_INTERP_UNLIKELY((addr & (uint32_t)f->s0_check_mask) != (uint32_t)f->s0_check_value)) {             \
            DRAGOON_INTERP_MUSTTAIL return cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn));                             \
        }                                                                                                              \
        write_stmt;                                                                                                    \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_ST_UNM_CHK_CLEAN(st8_chk_clean, ram[addr] = (uint8_t)vregs[di_a(insn)])
DEF_ST_UNM_CHK_CLEAN(st16be_chk_clean, di_wr16(ram + addr, di_bswap16((uint16_t)vregs[di_a(insn)])))
DEF_ST_UNM_CHK_CLEAN(st32be_chk_clean, di_wr32(ram + addr, di_bswap32((uint32_t)vregs[di_a(insn)])))
DEF_ST_UNM_CHK_CLEAN(st64be_chk_clean, di_wr64(ram + addr, di_bswap64(vregs[di_a(insn)])))

#define DEF_LD_HW_CHK(name, align_m1, read_expr)                                                                       \
    DI_HANDLER(name) {                                                                                                 \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);                                         \
        pc += 1;                                                                                                       \
        if (DRAGOON_INTERP_UNLIKELY(((addr & (align_m1)) != 0) || ((addr & f->s0_check_mask) != f->s0_check_value))) { \
            DRAGOON_INTERP_MUSTTAIL return cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn));                              \
        }                                                                                                              \
        uint64_t val = (read_expr);                                                                                    \
        vregs[di_a(insn)] = acc_i = val;                                                                               \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_LD_HW_CHK(ld8u_hw_chk, 0u, (uint64_t)*(const uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 3u)))
DEF_LD_HW_CHK(ld8s_hw_chk, 0u, (uint64_t)(int64_t)*(const int8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 3u)))
DEF_LD_HW_CHK(ld16be_u_hw_chk, 1u, (uint64_t)di_rd16((const uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 2u))))
DEF_LD_HW_CHK(ld16be_s_hw_chk, 1u, (uint64_t)(int64_t)(int16_t)di_rd16((const uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 2u))))
DEF_LD_HW_CHK(ld32be_hw_chk, 3u, (uint64_t)di_rd32((const uint8_t *)((uintptr_t)ram + (uintptr_t)addr)))
DEF_LD_HW_CHK(ld32be_hw_s_chk, 3u, (uint64_t)(int64_t)(int32_t)di_rd32((const uint8_t *)((uintptr_t)ram + (uintptr_t)addr)))
DEF_LD_HW_CHK(ld64be_hw_chk, 7u, (((uint64_t)di_rd32((const uint8_t *)((uintptr_t)ram + (uintptr_t)addr)) << 32) |
                                  (uint64_t)di_rd32((const uint8_t *)((uintptr_t)ram + (uintptr_t)addr + 4u))))

#define DEF_LD_MASK_CHK(name, read_expr)                                                                               \
    DI_HANDLER(name) {                                                                                                 \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        uint32_t addr = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn);                                        \
        pc += 1;                                                                                                       \
        if (DRAGOON_INTERP_UNLIKELY((addr & (uint32_t)f->s0_check_mask) != (uint32_t)f->s0_check_value)) {             \
            DRAGOON_INTERP_MUSTTAIL return cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn));                              \
        }                                                                                                              \
        uint32_t at = addr & (uint32_t)f->s0_offset_mask;                                                              \
        vregs[di_a(insn)] = acc_i = (read_expr);                                                                       \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_LD_MASK_CHK(ld8u_mask_chk, (uint64_t)ram[at])
DEF_LD_MASK_CHK(ld32be_mask_chk, (uint64_t)di_bswap32(di_rd32(ram + at)))
DEF_LD_MASK_CHK(ld64be_mask_chk, di_bswap64(di_rd64(ram + at)))

static inline uint8_t *s0_tbl_ptr(uint8_t base_kind, int32_t off, uint8_t *state, uint8_t *ram, uint64_t bias) {
    if (base_kind == 0) return state + off;
    if (base_kind == 1) return (uint8_t *)((uintptr_t)ram + (uintptr_t)bias) + off;
    return (uint8_t *)(intptr_t)off;
}

DI_HANDLER(st8_mask_chk) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t at = ((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)) & (uint32_t)f->s0_offset_mask;
    pc += 1;
    uint8_t *prot = f->s0_prot_ptr;
    if (prot != NULL) {
        if (DRAGOON_INTERP_UNLIKELY(prot[at >> (f->s0_tbl_info & 0xffu)] != 0)) {
            DRAGOON_INTERP_MUSTTAIL return cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn));
        }
    }
    uint8_t *dirty = f->s0_dirty_ptr;
    if (dirty != NULL) {
        dirty[at >> ((f->s0_tbl_info >> 8) & 0xffu)] = 1;
    }
    ram[at] = (uint8_t)vregs[di_a(insn)];
    DRAGOON_INTERP_NEXT();
}

#define DEF_ST_MASK_CHK(name, nbytes, write_expr)                                                                      \
    DI_HANDLER(name) {                                                                                                 \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        uint32_t at = ((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)) & (uint32_t)f->s0_offset_mask;          \
        pc += 1; /* skip ColdExit* word */                                                                             \
        {                                                                                                              \
            uint8_t *prot = f->s0_prot_ptr;                                                                            \
            if (prot != NULL) {                                                                                        \
                uint32_t pshift = (uint32_t)(f->s0_tbl_info & 0xffu);                                                  \
                uint8_t hit = prot[at >> pshift] | prot[(at + (nbytes) - 1u) >> pshift];                               \
                if (DRAGOON_INTERP_UNLIKELY(hit != 0)) {                                                               \
                    DRAGOON_INTERP_MUSTTAIL return cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn));                     \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
        {                                                                                                              \
            uint8_t *dirty = f->s0_dirty_ptr;                                                                          \
            if (dirty != NULL) {                                                                                       \
                uint64_t ti = f->s0_tbl_info;                                                                          \
                uint32_t dshift = (uint32_t)((ti >> 8) & 0xffu);                                                       \
                uint32_t beyond = (uint32_t)((ti >> 16) & 0xffffu);                                                    \
                dirty[at >> dshift] = 1;                                                                               \
                if ((nbytes) - 1u > beyond) {                                                                          \
                    dirty[(at + (nbytes) - 1u - beyond) >> dshift] = 1;                                                \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
        uint64_t val = vregs[di_a(insn)];                                                                              \
        write_expr;                                                                                                    \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_ST_MASK_CHK(st16be_mask_chk, 2u, di_wr16(ram + at, di_bswap16((uint16_t)val)))
DEF_ST_MASK_CHK(st32be_mask_chk, 4u, di_wr32(ram + at, di_bswap32((uint32_t)val)))
DEF_ST_MASK_CHK(st64be_mask_chk, 8u, di_wr64(ram + at, di_bswap64(val)))

#define DEF_ST_HW_CHK(name, align_m1, write_expr)                                                                      \
    DI_HANDLER(name) {                                                                                                 \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        uint64_t addr = vregs[di_b(insn)] + (uint64_t)(int64_t)di_imm32(insn);                                         \
        pc += 1;                                                                                                       \
        if (DRAGOON_INTERP_UNLIKELY(((addr & (align_m1)) != 0) || ((addr & f->s0_check_mask) != f->s0_check_value))) { \
            DRAGOON_INTERP_MUSTTAIL return cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn));                             \
        }                                                                                                              \
        uint64_t at = addr & f->s0_offset_mask;                                                                        \
        if (f->s0_prot_ptr != NULL) {                                                                                  \
            if (DRAGOON_INTERP_UNLIKELY(f->s0_prot_ptr[at >> (f->s0_tbl_info & 0xffu)] != 0)) {                        \
                DRAGOON_INTERP_MUSTTAIL return cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn));                         \
            }                                                                                                          \
        }                                                                                                              \
        if (f->s0_dirty_ptr != NULL) {                                                                                 \
            f->s0_dirty_ptr[at >> ((f->s0_tbl_info >> 8) & 0xffu)] = 1;                                                \
        }                                                                                                              \
        uint64_t val = vregs[di_a(insn)];                                                                              \
        write_expr;                                                                                                    \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_ST_HW_CHK(st8_hw_chk, 0u, *(uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 3u)) = (uint8_t)val)
DEF_ST_HW_CHK(st16be_hw_chk, 1u, di_wr16((uint8_t *)((uintptr_t)ram + (uintptr_t)(addr ^ 2u)), (uint16_t)val))
DEF_ST_HW_CHK(st32be_hw_chk, 3u, di_wr32((uint8_t *)((uintptr_t)ram + (uintptr_t)addr), (uint32_t)val))
DEF_ST_HW_CHK(st64be_hw_chk, 7u, do {                                                                                  \
    uint8_t *_p = (uint8_t *)((uintptr_t)ram + (uintptr_t)addr);                                                       \
    di_wr32(_p, (uint32_t)(val >> 32));                                                                                \
    di_wr32(_p + 4u, (uint32_t)val);                                                                                   \
} while (0))

/* ========================================================================= */
/* General Memory, Check, CAS, Fence                                         */
/* ========================================================================= */

DI_HANDLER(load_general) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    uint64_t r = di_load_general(state, ram, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(r != 0)) return r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(store_general) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    uint64_t r = di_store_general(state, ram, &cyc, vregs, acc_i, acc_f, &pin0, &pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(r != 0)) return r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(cas) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    uint64_t r = di_cas_general(state, ram, cyc, vregs, &acc_i, acc_f, pin0, pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(r != 0)) return r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(check_general) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    uint64_t r = di_check_general(state, ram, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(r != 0)) return r;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(check_addr32_fast) {
    uint8_t a = di_a(insn);
    uint64_t base = (a == 255) ? pin0 : (a == 254) ? pin1 : vregs[a];
    uint32_t align_m1 = di_b(insn);
    int32_t lo = di_imm32(insn);
    uint64_t w = *pc++;
    uint32_t len = (uint32_t)w;
    int32_t cold_delta = (int32_t)(w >> 32);
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t start = (uint32_t)base + (uint32_t)lo;
    uint32_t cmask = (uint32_t)f->s0_check_mask;
    uint64_t piece_size = (uint64_t)(~cmask) + 1u;
    if (DRAGOON_INTERP_UNLIKELY((start & align_m1) != 0 || ((start & cmask) != (uint32_t)f->s0_check_value) ||
                                ((uint64_t)(start & ~cmask) + len > piece_size))) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(check_addr64_fast) {
    uint8_t a = di_a(insn);
    uint64_t base = (a == 255) ? pin0 : (a == 254) ? pin1 : vregs[a];
    uint32_t align_m1 = di_b(insn);
    int32_t lo = di_imm32(insn);
    uint64_t w = *pc++;
    uint32_t len = (uint32_t)w;
    int32_t cold_delta = (int32_t)(w >> 32);
    const DragoonInterpFrame *f = di_frame(vregs);
    uint64_t start = base + (uint64_t)(int64_t)lo;
    uint64_t cmask = f->s0_check_mask;
    uint64_t piece_size = (~cmask) + 1u;
    if (DRAGOON_INTERP_UNLIKELY((start & align_m1) != 0 || ((start & cmask) != f->s0_check_value) ||
                                ((start & ~cmask) + len > piece_size))) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    DRAGOON_INTERP_NEXT();
}
/* Fast inline Space 0 Ask::Tables (non-guarded, small span <= 1 protect page & 1 dirty line step):
 * insn: a=base(255=pin0,254=pin1), b=flags(bit0=addr64, bits[7:4]=align), lo16=lo(i16), hi16=hi(i16)
 * next word: lo32=cold_delta(i32) */
DI_HANDLER(check_tables_fast) {
    uint8_t a = di_a(insn);
    uint64_t base = (a == 255) ? pin0 : (a == 254) ? pin1 : vregs[a];
    uint8_t flags = di_b(insn);
    int32_t lo = (int32_t)di_lo16(insn);
    int32_t hi = (int32_t)di_hi16(insn);
    int32_t cold_delta = (int32_t)(uint32_t)(*pc++);
    const DragoonInterpFrame *f = di_frame(vregs);
    uint64_t mask = f->s0_offset_mask;
    uint64_t ti = f->s0_tbl_info;
    uint64_t a_lo = base + (uint64_t)(int64_t)lo;
    uint64_t a_hi = base + (uint64_t)(int64_t)(hi - 1);
    if ((flags & 1u) == 0) {
        a_lo = (uint32_t)a_lo;
        a_hi = (uint32_t)a_hi;
    }
    uint64_t at_lo = a_lo & mask;
    uint64_t at_hi = a_hi & mask;
    if (ti & (1ULL << 32)) {
        uint8_t *prot = f->s0_prot_ptr;
        uint32_t pshift = (uint32_t)(ti & 0xffu);
        if (DRAGOON_INTERP_UNLIKELY((prot[at_lo >> pshift] | prot[at_hi >> pshift]) != 0)) {
            DRAGOON_INTERP_DISPATCH(pc + cold_delta);
        }
    }
    if (ti & (1ULL << 33)) {
        uint8_t *dirty = f->s0_dirty_ptr;
        uint32_t align = (uint32_t)(flags >> 4);
        uint32_t beyond = (uint32_t)((ti >> 16) & 0xffffu);
        int32_t end = (hi - lo <= (int32_t)align) ? lo : (hi - 1 - (int32_t)beyond);
        if (end < lo) end = lo;
        uint32_t shift = (uint32_t)((ti >> 8) & 0xffu);
        int32_t step = 1 << shift;
        for (int32_t o = lo; o < end; o += step) {
            uint64_t ao = base + (uint64_t)(int64_t)o;
            if ((flags & 1u) == 0) ao = (uint32_t)ao;
            dirty[(ao & mask) >> shift] = 1;
        }
        uint64_t ae = base + (uint64_t)(int64_t)end;
        if ((flags & 1u) == 0) ae = (uint32_t)ae;
        dirty[(ae & mask) >> shift] = 1;
    }
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(check_cycles) {
    uint32_t extra = di_uimm32(insn);
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(cyc > -(int64_t)extra || (setup->has_stop && __atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0))) {
        return di_cold_exit(state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
    }
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(fence) {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    DRAGOON_INTERP_NEXT();
}

/* ========================================================================= */
/* Control Flow, Polls, Guards, Linking                                      */
/* ========================================================================= */

DI_HANDLER(tick) { cyc += (int64_t)di_uimm32(insn); DRAGOON_INTERP_NEXT(); }
DI_HANDLER(jmp) { DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn)); }
DI_HANDLER(jmp_tick) { cyc += (int64_t)di_a(insn); DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn)); }
DI_HANDLER(br_a) { DRAGOON_INTERP_BRANCH(acc_i & 1u, di_imm32(insn)); }
DI_HANDLER(br_v) { DRAGOON_INTERP_BRANCH(vregs[di_a(insn)] & 1u, di_imm32(insn)); }
DI_HANDLER(br_a_tick) { cyc += (int64_t)di_b(insn); DRAGOON_INTERP_BRANCH(acc_i & 1u, di_imm32(insn)); }
DI_HANDLER(br_v_tick) { cyc += (int64_t)di_b(insn); DRAGOON_INTERP_BRANCH(vregs[di_a(insn)] & 1u, di_imm32(insn)); }

/* Fused Compare + Branch */
#define DEF_CMP32_VV_BR(name, cond) \
    DI_HANDLER(cmp32_##name##_vv_br) { \
        uint32_t x = (uint32_t)vregs[di_a(insn)], y = (uint32_t)vregs[di_b(insn)]; \
        DRAGOON_INTERP_BRANCH(cond, di_imm32(insn)); \
    }
DEF_CMP32_VV_BR(eq, x == y)
DEF_CMP32_VV_BR(ne, x != y)
DEF_CMP32_VV_BR(slt, (int32_t)x < (int32_t)y)
DEF_CMP32_VV_BR(sle, (int32_t)x <= (int32_t)y)
DEF_CMP32_VV_BR(ult, x < y)
DEF_CMP32_VV_BR(ule, x <= y)
DEF_CMP32_VV_BR(sgt, (int32_t)x > (int32_t)y)
DEF_CMP32_VV_BR(sge, (int32_t)x >= (int32_t)y)
DEF_CMP32_VV_BR(ugt, x > y)
DEF_CMP32_VV_BR(uge, x >= y)

#define DEF_CMP32_VV_TICK_BR(name, cond) \
    DI_HANDLER(cmp32_##name##_vv_tick_br) { \
        cyc += (int64_t)di_c(insn); \
        uint32_t x = (uint32_t)vregs[di_a(insn)], y = (uint32_t)vregs[di_b(insn)]; \
        DRAGOON_INTERP_BRANCH(cond, di_hi16(insn)); \
    }
DEF_CMP32_VV_TICK_BR(eq, x == y)
DEF_CMP32_VV_TICK_BR(ne, x != y)
DEF_CMP32_VV_TICK_BR(slt, (int32_t)x < (int32_t)y)
DEF_CMP32_VV_TICK_BR(sle, (int32_t)x <= (int32_t)y)
DEF_CMP32_VV_TICK_BR(ult, x < y)
DEF_CMP32_VV_TICK_BR(ule, x <= y)
DEF_CMP32_VV_TICK_BR(sgt, (int32_t)x > (int32_t)y)
DEF_CMP32_VV_TICK_BR(sge, (int32_t)x >= (int32_t)y)
DEF_CMP32_VV_TICK_BR(ugt, x > y)
DEF_CMP32_VV_TICK_BR(uge, x >= y)

#define DEF_CMP32_VI_BR(name, cond) \
    DI_HANDLER(cmp32_##name##_vi_br) { \
        cyc += (int64_t)di_b(insn); \
        uint32_t x = (uint32_t)vregs[di_a(insn)]; \
        int32_t imm = (int32_t)di_lo16(insn); \
        DRAGOON_INTERP_BRANCH(cond, di_hi16(insn)); \
    }
DEF_CMP32_VI_BR(eq, x == (uint32_t)imm)
DEF_CMP32_VI_BR(ne, x != (uint32_t)imm)
DEF_CMP32_VI_BR(slt, (int32_t)x < imm)
DEF_CMP32_VI_BR(sle, (int32_t)x <= imm)
DEF_CMP32_VI_BR(sgt, (int32_t)x > imm)
DEF_CMP32_VI_BR(sge, (int32_t)x >= imm)
DEF_CMP32_VI_BR(ult, x < (uint32_t)(uint16_t)di_lo16(insn))
DEF_CMP32_VI_BR(ule, x <= (uint32_t)(uint16_t)di_lo16(insn))
DEF_CMP32_VI_BR(ugt, x > (uint32_t)(uint16_t)di_lo16(insn))
DEF_CMP32_VI_BR(uge, x >= (uint32_t)(uint16_t)di_lo16(insn))

#define DEF_CMP32_AI_BR(name, cond) \
    DI_HANDLER(cmp32_##name##_ai_br) { \
        cyc += (int64_t)di_b(insn); \
        uint32_t x = (uint32_t)acc_i; \
        int32_t imm = (int32_t)di_lo16(insn); \
        DRAGOON_INTERP_BRANCH(cond, di_hi16(insn)); \
    }
DEF_CMP32_AI_BR(eq, x == (uint32_t)imm)
DEF_CMP32_AI_BR(ne, x != (uint32_t)imm)
DEF_CMP32_AI_BR(slt, (int32_t)x < imm)
DEF_CMP32_AI_BR(sle, (int32_t)x <= imm)
DEF_CMP32_AI_BR(sgt, (int32_t)x > imm)
DEF_CMP32_AI_BR(sge, (int32_t)x >= imm)
DEF_CMP32_AI_BR(ult, x < (uint32_t)(uint16_t)di_lo16(insn))
DEF_CMP32_AI_BR(ule, x <= (uint32_t)(uint16_t)di_lo16(insn))

#define DEF_CMP64_VV_BR(name, cond) \
    DI_HANDLER(cmp64_##name##_vv_br) { \
        uint64_t x = vregs[di_a(insn)], y = vregs[di_b(insn)]; \
        DRAGOON_INTERP_BRANCH(cond, di_imm32(insn)); \
    }
DEF_CMP64_VV_BR(eq, x == y)
DEF_CMP64_VV_BR(ne, x != y)
DEF_CMP64_VV_BR(slt, (int64_t)x < (int64_t)y)
DEF_CMP64_VV_BR(sle, (int64_t)x <= (int64_t)y)
DEF_CMP64_VV_BR(ult, x < y)
DEF_CMP64_VV_BR(ule, x <= y)

DI_HANDLER(cmp64_eq_vi_br) {
    cyc += (int64_t)di_b(insn);
    DRAGOON_INTERP_BRANCH(vregs[di_a(insn)] == (uint64_t)(int64_t)di_lo16(insn), di_hi16(insn));
}
DI_HANDLER(cmp64_ne_vi_br) {
    cyc += (int64_t)di_b(insn);
    DRAGOON_INTERP_BRANCH(vregs[di_a(insn)] != (uint64_t)(int64_t)di_lo16(insn), di_hi16(insn));
}

/* Polls */
DI_HANDLER(poll_tick) {
    cyc += (int64_t)di_a(insn);
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(cyc > 0 || __atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn));
    }
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(poll_tick_nostop) {
    cyc += (int64_t)di_a(insn);
    if (DRAGOON_INTERP_UNLIKELY(cyc > 0)) {
        DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn));
    }
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(poll_tick_jmp) {
    cyc += (int64_t)di_a(insn);
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(cyc > 0 || __atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
    }
    DRAGOON_INTERP_DISPATCH(pc + di_lo16(insn));
}
DI_HANDLER(poll_tick_jmp_nostop) {
    cyc += (int64_t)di_a(insn);
    if (DRAGOON_INTERP_UNLIKELY(cyc > 0)) {
        DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
    }
    DRAGOON_INTERP_DISPATCH(pc + di_lo16(insn));
}
DI_HANDLER(poll_tick_mov1_jmp) {
    cyc += (int64_t)di_a(insn);
    int32_t cold_delta = (int32_t)(uint32_t)(*pc++);
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(cyc > 0 || __atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    vregs[di_b(insn)] = vregs[di_c(insn)];
    DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
}
DI_HANDLER(poll_tick_mov1_jmp_nostop) {
    cyc += (int64_t)di_a(insn);
    int32_t cold_delta = (int32_t)(uint32_t)(*pc++);
    if (DRAGOON_INTERP_UNLIKELY(cyc > 0)) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    vregs[di_b(insn)] = vregs[di_c(insn)];
    DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
}
DI_HANDLER(poll_tick_mov2_jmp) {
    cyc += (int64_t)di_a(insn);
    uint64_t w = *pc++;
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(cyc > 0 || __atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + (int32_t)(w >> 32));
    }
    vregs[di_b(insn)] = vregs[di_c(insn)];
    vregs[di_d(insn)] = vregs[(uint8_t)w];
    DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
}
DI_HANDLER(poll_tick_mov2_jmp_nostop) {
    cyc += (int64_t)di_a(insn);
    uint64_t w = *pc++;
    if (DRAGOON_INTERP_UNLIKELY(cyc > 0)) {
        DRAGOON_INTERP_DISPATCH(pc + (int32_t)(w >> 32));
    }
    vregs[di_b(insn)] = vregs[di_c(insn)];
    vregs[di_d(insn)] = vregs[(uint8_t)w];
    DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
}
DI_HANDLER(poll_uncounted) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn));
    }
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(poll_uncounted_jmp) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
    }
    DRAGOON_INTERP_DISPATCH(pc + di_lo16(insn));
}

/* Guards */
DI_HANDLER(guard_a) {
    if (DRAGOON_INTERP_UNLIKELY((acc_i & 1u) == 0)) {
        DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn));
    }
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(guard_v) {
    if (DRAGOON_INTERP_UNLIKELY((vregs[di_a(insn)] & 1u) == 0)) {
        DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn));
    }
    DRAGOON_INTERP_NEXT();
}

/* Direct Links & Table Links & Leave */
DI_HANDLER(link_direct) {
    const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);
    DRAGOON_INTERP_DISPATCH(target);
}
DI_HANDLER(link_direct_tick) {
    cyc += (int64_t)di_uimm32(insn);
    const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);
    DRAGOON_INTERP_DISPATCH(target);
}
DI_HANDLER(link_direct_limit) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        /* Next word is patch target; word after that is exit stub (2 words past current pc? No: pc + 1!). */
        DRAGOON_INTERP_DISPATCH(pc + 1);
    }
    const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);
    DRAGOON_INTERP_DISPATCH(target);
}
DI_HANDLER(link_table) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    uint32_t ticks = di_uimm32(insn);
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    if (setup->has_limit && DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        return di_cold_exit(state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
    }
    uint64_t target_pc = vregs[di_a(insn)];
    uintptr_t code = 0;
    if (setup->link_kind == 1) {
        /* Links::Direct */
        uint64_t d = target_pc - setup->link_start;
        uint8_t s = setup->link_shift;
        uint64_t idx = (s == 0) ? d : ((d >> s) | (d << (64u - s)));
        if (DRAGOON_INTERP_LIKELY(idx < setup->link_count)) {
            if (setup->link_twice) {
                code = (uintptr_t)__atomic_load_n((const uint64_t *)(uintptr_t)(target_pc * 2u), __ATOMIC_ACQUIRE);
            } else {
                const uint64_t *tbl = *(const uint64_t *const *)(state + setup->link_table_off);
                code = (uintptr_t)__atomic_load_n(tbl + idx, __ATOMIC_ACQUIRE);
            }
        }
    } else if (setup->link_kind == 2) {
        /* Links::Hashed */
        uint64_t idx = (target_pc >> setup->link_shift) & ((1ULL << setup->link_bits) - 1u);
        const uint64_t *tbl = *(const uint64_t *const *)(state + setup->link_table_off);
        const uint64_t *entry = tbl + idx * 2u;
        if (entry[0] == target_pc) {
            code = (uintptr_t)entry[1];
        }
    }
    if (DRAGOON_INTERP_LIKELY(code != 0)) {
        if (setup->counts) cyc += (int64_t)ticks;
        DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
    }
    return di_cold_exit(state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
}
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_link_miss(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(pc[-1]);
    return di_cold_exit(state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_return_direct_tbl_miss(DRAGOON_INTERP_PARAMS) {
    const DragoonInterpFrame *f = di_frame(vregs);
    const DragoonInterpSetup *setup = f->setup;
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint64_t d = vregs[di_a(insn)] - f->link_start;
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

#define DI_RAS_PUSH(f_ptr, back_pc_val, ret_slot_ptr)                                                                  \
    do {                                                                                                               \
        uint32_t _top = (f_ptr)->ras_top;                                                                              \
        DragoonRasEntry *_e = &(f_ptr)->ras[_top];                                                                     \
        _e->pc = (back_pc_val);                                                                                        \
        _e->ret_slot = (ret_slot_ptr);                                                                                 \
        (f_ptr)->ras_top = (uint8_t)((_top + 1u) & (DRAGOON_INTERP_RAS_SIZE - 1u));                                    \
        uint32_t _len = (f_ptr)->ras_len;                                                                              \
        (f_ptr)->ras_len = (uint8_t)(_len + (_len < DRAGOON_INTERP_RAS_SIZE));                                         \
    } while (0)

#define DEF_LINK_DIRECT_LIMIT(name, sync_stmt)                                                                         \
    DI_HANDLER(name) {                                                                                                 \
        sync_stmt;                                                                                                     \
        const DragoonInterpSetup *setup = di_frame(vregs)->setup;                                                      \
        if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {                \
            DRAGOON_INTERP_DISPATCH(pc + 1);                                                                           \
        }                                                                                                              \
        const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);                   \
        DRAGOON_INTERP_DISPATCH(target);                                                                               \
    }

DEF_LINK_DIRECT_LIMIT(mov_p0_link_direct_limit, pin0 = vregs[di_b(insn)])
DEF_LINK_DIRECT_LIMIT(mov_v_to_v_link_direct_limit, vregs[di_a(insn)] = vregs[di_b(insn)])
DEF_LINK_DIRECT_LIMIT(const32_to_v_link_direct_limit, vregs[di_a(insn)] = (uint64_t)di_uimm32(insn))

#define DEF_LINK_CALL_DIRECT_LIMIT(name, sync_stmt)                                                                    \
    DI_HANDLER(name) {                                                                                                 \
        sync_stmt;                                                                                                     \
        DragoonInterpFrame *f = di_frame(vregs);                                                                       \
        if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + f->setup->off_stop, __ATOMIC_RELAXED) != 0)) {             \
            DRAGOON_INTERP_DISPATCH(pc + 3);                                                                           \
        }                                                                                                              \
        DI_RAS_PUSH(f, pc[1], pc + 2);                                                                                 \
        const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);                   \
        DRAGOON_INTERP_DISPATCH(target);                                                                               \
    }

DEF_LINK_CALL_DIRECT_LIMIT(link_call_direct_limit, (void)0)
DEF_LINK_CALL_DIRECT_LIMIT(mov_p0_link_call_direct_limit, pin0 = vregs[di_b(insn)])
DEF_LINK_CALL_DIRECT_LIMIT(mov_v_to_v_link_call_direct_limit, vregs[di_a(insn)] = vregs[di_b(insn)])
DEF_LINK_CALL_DIRECT_LIMIT(const32_to_v_link_call_direct_limit, vregs[di_a(insn)] = (uint64_t)di_uimm32(insn))

#define DEF_LINK_DIRECT_TBL_LIMIT(name, sync_stmt)                                                                     \
    DI_HANDLER(name) {                                                                                                 \
        sync_stmt;                                                                                                     \
        const DragoonInterpFrame *f = di_frame(vregs);                                                                 \
        pc += 1;                                                                                                       \
        if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + f->setup->off_stop, __ATOMIC_RELAXED) != 0)) {             \
            DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));                              \
        }                                                                                                              \
        uint64_t d = vregs[di_a(insn)] - f->link_start;                                                                \
        uint64_t meta = f->link_meta;                                                                                  \
        uint32_t s = (uint32_t)(meta & 0xffu);                                                                         \
        uint32_t count = (uint32_t)(meta >> 32);                                                                       \
        uint64_t idx = (d >> s) | (d << ((-s) & 63u));                                                                 \
        if (DRAGOON_INTERP_LIKELY(idx < count)) {                                                                      \
            uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);                          \
            if (DRAGOON_INTERP_LIKELY(code != 0)) {                                                                    \
                DRAGOON_INTERP_DISPATCH((const uint64_t *)code);                                                       \
            }                                                                                                          \
        }                                                                                                              \
        DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));                                  \
    }

DEF_LINK_DIRECT_TBL_LIMIT(link_direct_tbl_limit, (void)0)
DEF_LINK_DIRECT_TBL_LIMIT(mov_p0_link_direct_tbl_limit, pin0 = vregs[di_b(insn)])
DEF_LINK_DIRECT_TBL_LIMIT(mov_v_to_v_link_direct_tbl_limit, vregs[di_b(insn)] = vregs[di_c(insn)])
DEF_LINK_DIRECT_TBL_LIMIT(const32_to_v_link_direct_tbl_limit, vregs[di_b(insn)] = (uint64_t)di_uimm32(insn))

DI_HANDLER(link_call_direct_tbl_limit) {
    DragoonInterpFrame *f = di_frame(vregs);
    pc += 1; /* pc[-1]=ColdExit*, pc[0]=back_pc, pc+1=ret_slot */
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + f->setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
    }
    DI_RAS_PUSH(f, pc[0], pc + 1);
    uint64_t d = vregs[di_a(insn)] - f->link_start;
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

#define DEF_LINK_RETURN_DIRECT_TBL_LIMIT(name, sync_stmt)                                                              \
    DI_HANDLER(name) {                                                                                                 \
        sync_stmt;                                                                                                     \
        DragoonInterpFrame *f = di_frame(vregs);                                                                       \
        uint64_t target_pc = vregs[di_a(insn)];                                                                        \
        pc += 1;                                                                                                       \
        uint32_t len = f->ras_len;                                                                                     \
        if (DRAGOON_INTERP_LIKELY(len != 0)) {                                                                         \
            uint32_t top = (f->ras_top - 1u) & (DRAGOON_INTERP_RAS_SIZE - 1u);                                         \
            const DragoonRasEntry *e = &f->ras[top];                                                                   \
            if (DRAGOON_INTERP_LIKELY(e->pc == target_pc)) {                                                           \
                f->ras_top = (uint8_t)top;                                                                             \
                f->ras_len = (uint8_t)(len - 1u);                                                                      \
                uintptr_t code = (uintptr_t)__atomic_load_n(e->ret_slot, __ATOMIC_ACQUIRE);                            \
                if (DRAGOON_INTERP_LIKELY(code != 0)) {                                                                \
                    DRAGOON_INTERP_DISPATCH((const uint64_t *)code);                                                   \
                }                                                                                                      \
                DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));                          \
            }                                                                                                          \
        }                                                                                                              \
        DRAGOON_INTERP_MUSTTAIL return cold_return_direct_tbl_miss(DRAGOON_INTERP_ARGS(pc, insn));                     \
    }

DEF_LINK_RETURN_DIRECT_TBL_LIMIT(link_return_direct_tbl_limit, (void)0)
DEF_LINK_RETURN_DIRECT_TBL_LIMIT(mov_p0_link_return_direct_tbl_limit, pin0 = vregs[di_b(insn)])
DEF_LINK_RETURN_DIRECT_TBL_LIMIT(mov_v_to_v_link_return_direct_tbl_limit, vregs[di_b(insn)] = vregs[di_c(insn)])
DEF_LINK_RETURN_DIRECT_TBL_LIMIT(const32_to_v_link_return_direct_tbl_limit, vregs[di_b(insn)] = (uint64_t)di_uimm32(insn))

/* Compact scalar run sync for inline hooks: avoids memcpy@plt, vzeroupper, and YMM spills. */
static inline void di_hook_store_runs(
    const DragoonShadowRun *runs, uint32_t n, uint8_t *state, const uint64_t *vregs) {
    for (uint32_t i = 0; i < n; i++) {
        uint8_t *dst = state + runs[i].state_off;
        const uint64_t *src = vregs + runs[i].vreg_start;
        uint32_t cnt = runs[i].count;
        uint8_t ty = runs[i].ty;
        if (DRAGOON_INTERP_LIKELY(ty == 1)) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (uint32_t j = 0; j < cnt; j++) {
                di_wr32(dst + (size_t)j * 4u, (uint32_t)src[j]);
            }
        } else if (ty == 2) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (uint32_t j = 0; j < cnt; j++) {
                di_wr64(dst + (size_t)j * 8u, src[j]);
            }
        } else {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (uint32_t j = 0; j < cnt; j++) {
                dst[j] = (uint8_t)(src[j] & 1u);
            }
        }
    }
}

static inline void di_hook_load_runs(
    const DragoonShadowRun *runs, uint32_t n, const uint8_t *state, uint64_t *vregs) {
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *src = state + runs[i].state_off;
        uint64_t *dst = vregs + runs[i].vreg_start;
        uint32_t cnt = runs[i].count;
        uint8_t ty = runs[i].ty;
        if (DRAGOON_INTERP_LIKELY(ty == 1)) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (uint32_t j = 0; j < cnt; j++) {
                dst[j] = (uint64_t)di_rd32(src + (size_t)j * 4u);
            }
        } else if (ty == 2) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (uint32_t j = 0; j < cnt; j++) {
                dst[j] = di_rd64(src + (size_t)j * 8u);
            }
        } else {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (uint32_t j = 0; j < cnt; j++) {
                dst[j] = (uint64_t)(src[j] & 1u);
            }
        }
    }
}

DI_HANDLER(hook_call_return_limit) {
    DragoonInterpFrame *f = di_frame(vregs);
    const DragoonInterpSetup *setup = f->setup;
    const DragoonHookCall *h = (const DragoonHookCall *)(uintptr_t)pc[0];
    if (h->store_run_count != 0) {
        di_hook_store_runs(h->store_runs, h->store_run_count, state, vregs);
    }
    if (h->flush_pin0) {
        if (setup->pin_kind[0] == 1) di_wr32(state + setup->pin_off[0], (uint32_t)pin0);
        else if (setup->pin_kind[0] == 2) di_wr64(state + setup->pin_off[0], pin0);
    }
    if (h->flush_pin1) {
        if (setup->pin_kind[1] == 1) di_wr32(state + setup->pin_off[1], (uint32_t)pin1);
        else if (setup->pin_kind[1] == 2) di_wr64(state + setup->pin_off[1], pin1);
    }
    di_wr64(state + setup->off_pc, h->pc);
    di_wr64(state + setup->off_next, UINT64_MAX);

    uint64_t to = h->fn(h->user, state, h->pc);

    if (h->load_run_count != 0) {
        di_hook_load_runs(h->load_runs, h->load_run_count, state, vregs);
    }
    if (h->reload_pin0) {
        if (setup->pin_kind[0] == 1) pin0 = (uint64_t)di_rd32(state + setup->pin_off[0]);
        else if (setup->pin_kind[0] == 2) pin0 = di_rd64(state + setup->pin_off[0]);
    }
    if (h->reload_pin1) {
        if (setup->pin_kind[1] == 1) pin1 = (uint64_t)di_rd32(state + setup->pin_off[1]);
        else if (setup->pin_kind[1] == 2) pin1 = di_rd64(state + setup->pin_off[1]);
    }

    if (DRAGOON_INTERP_UNLIKELY(to == UINT64_MAX)) {
        if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
            return di_hook_cold_exit(setup, state, vregs, pin0, pin1, 0, 0, h->orig_exit);
        }
        uintptr_t orig = (uintptr_t)__atomic_load_n(pc + 1, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(orig != 0)) {
            DRAGOON_INTERP_DISPATCH((const uint64_t *)orig);
        }
        return di_hook_cold_exit(setup, state, vregs, pin0, pin1, 0, 0, h->orig_exit);
    }

    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        return di_hook_cold_exit(setup, state, vregs, pin0, pin1, to, 1, h->poll_exit);
    }

    uint32_t len = f->ras_len;
    if (DRAGOON_INTERP_LIKELY(len != 0)) {
        uint32_t top = (f->ras_top - 1u) & (DRAGOON_INTERP_RAS_SIZE - 1u);
        const DragoonRasEntry *e = &f->ras[top];
        if (DRAGOON_INTERP_LIKELY(e->pc == to)) {
            f->ras_top = (uint8_t)top;
            f->ras_len = (uint8_t)(len - 1u);
            uintptr_t code = (uintptr_t)__atomic_load_n(e->ret_slot, __ATOMIC_ACQUIRE);
            if (DRAGOON_INTERP_LIKELY(code != 0)) {
                DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
            }
            return di_hook_cold_exit(setup, state, vregs, pin0, pin1, to, 1, h->ret_exit);
        }
    }

    uint64_t d = to - f->link_start;
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    return di_hook_cold_exit(setup, state, vregs, pin0, pin1, to, 1, h->ret_exit);
}

/* Fast Links::Direct (!twice, !limit): leaf preserve_none handler with cached link_meta in frame! */
DI_HANDLER(link_direct_tbl) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint64_t d = vregs[di_a(insn)] - f->link_start;
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    pc += 1; /* skip ColdExit* */
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            cyc += (int64_t)di_uimm32(insn);
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

/* Fast Links::Hashed (!limit): leaf preserve_none handler with cold tailcall on miss! */
DI_HANDLER(link_hashed_tbl) {
    const DragoonInterpFrame *f = di_frame(vregs);
    const DragoonInterpSetup *setup = f->setup;
    uint64_t target_pc = vregs[di_a(insn)];
    uint64_t idx = (target_pc >> setup->link_shift) & ((1ULL << setup->link_bits) - 1u);
    const uint64_t *entry = f->link_tbl + idx * 2u;
    pc += 1; /* skip ColdExit* */
    if (DRAGOON_INTERP_LIKELY(entry[0] == target_pc)) {
        uintptr_t code = (uintptr_t)entry[1];
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            cyc += (int64_t)di_uimm32(insn);
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

DI_HANDLER(leave_cold) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    return di_cold_exit(state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
}

/* Calls, Compute, Note */
DI_HANDLER(call) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    di_call_helper(state, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(compute) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(*pc++);
    di_compute_helper(vregs, &acc_i, &acc_f, pin0, pin1, cold);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(note) {
    uint8_t *p = (uint8_t *)(uintptr_t)(*pc++);
    *p |= di_a(insn);
    DRAGOON_INTERP_NEXT();
}

/* ========================================================================= */
/* Vector Ops (V128)                                                         */
/* ========================================================================= */

DI_HANDLER(vec_const) {
    const uint8_t *src = (const uint8_t *)(uintptr_t)(*pc++);
    __builtin_memcpy(di_vec_ptr(vregs, di_a(insn)), src, 16);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_mov) {
    __builtin_memcpy(di_vec_ptr(vregs, di_a(insn)), di_vec_ptr(vregs, di_b(insn)), 16);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_bitwise) {
    uint8_t *dst = di_vec_ptr(vregs, di_a(insn));
    const uint8_t *s1 = di_vec_ptr(vregs, di_b(insn));
    const uint8_t *s2 = di_vec_ptr(vregs, di_c(insn));
    uint64_t a0 = di_rd64(s1), a1 = di_rd64(s1 + 8);
    uint64_t b0 = di_rd64(s2), b1 = di_rd64(s2 + 8);
    uint8_t op = di_d(insn);
    if (op == 0) { di_wr64(dst, a0 & b0); di_wr64(dst + 8, a1 & b1); }
    else if (op == 1) { di_wr64(dst, a0 | b0); di_wr64(dst + 8, a1 | b1); }
    else { di_wr64(dst, a0 ^ b0); di_wr64(dst + 8, a1 ^ b1); }
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_select) {
    uint8_t *dst = di_vec_ptr(vregs, di_a(insn));
    const uint8_t *src = (vregs[di_b(insn)] & 1u) ? di_vec_ptr(vregs, di_c(insn)) : di_vec_ptr(vregs, di_d(insn));
    __builtin_memcpy(dst, src, 16);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_zext) {
    uint8_t *dst = di_vec_ptr(vregs, di_a(insn));
    uint64_t v = vregs[di_b(insn)];
    if (!di_c(insn)) v = (uint32_t)v;
    di_wr64(dst, v);
    di_wr64(dst + 8, 0);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_trunc) {
    const uint8_t *src = di_vec_ptr(vregs, di_b(insn));
    uint64_t v = di_rd64(src);
    if (!di_c(insn)) v = (uint32_t)v;
    vregs[di_a(insn)] = acc_i = v;
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_splat) {
    di_vec_splat(di_vec_ptr(vregs, di_a(insn)), vregs[di_b(insn)], di_c(insn));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_extract) {
    vregs[di_a(insn)] = acc_i = di_vec_extract(di_vec_ptr(vregs, di_b(insn)), di_c(insn), di_d(insn));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_insert) {
    uint8_t ci = di_c(insn);
    di_vec_insert(di_vec_ptr(vregs, di_a(insn)), di_vec_ptr(vregs, di_b(insn)), ci & 3u, ci >> 2, vregs[di_d(insn)]);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_shift) {
    uint8_t cl = di_c(insn);
    di_vec_vshift(di_vec_ptr(vregs, di_a(insn)), di_vec_ptr(vregs, di_b(insn)), cl & 3u, cl >> 2, di_d(insn));
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_vbin) {
    uint8_t rule = di_frame(vregs)->setup->nan_rule;
    di_vec_vbin(di_vec_ptr(vregs, di_a(insn)), di_vec_ptr(vregs, di_b(insn)), di_vec_ptr(vregs, di_c(insn)), di_d(insn), (uint8_t)di_uhi16(insn), rule);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_vun) {
    uint8_t rule = di_frame(vregs)->setup->nan_rule;
    di_vec_vun(di_vec_ptr(vregs, di_a(insn)), di_vec_ptr(vregs, di_b(insn)), di_c(insn), di_d(insn), rule);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_vfma) {
    uint8_t rule = di_frame(vregs)->setup->nan_rule;
    uint16_t hi = di_uhi16(insn);
    di_vec_vfma(di_vec_ptr(vregs, di_a(insn)), di_vec_ptr(vregs, di_b(insn)), di_vec_ptr(vregs, di_c(insn)), di_vec_ptr(vregs, di_d(insn)), (uint8_t)(hi & 3u), (uint8_t)((hi >> 2) & 1u), rule);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_shuffle) {
    const uint8_t *pat = (const uint8_t *)(uintptr_t)(*pc++);
    di_vec_shuffle(di_vec_ptr(vregs, di_a(insn)), di_vec_ptr(vregs, di_b(insn)), di_vec_ptr(vregs, di_c(insn)), pat);
    DRAGOON_INTERP_NEXT();
}
DI_HANDLER(vec_lookup) {
    di_vec_lookup(di_vec_ptr(vregs, di_a(insn)), di_vec_ptr(vregs, di_b(insn)), di_vec_ptr(vregs, di_c(insn)));
    DRAGOON_INTERP_NEXT();
}

/* ========================================================================= */
/* Built-in Guest-Agnostic Fused Superinstructions                           */
/* ========================================================================= */

#include "fused.h"

/* ========================================================================= */
/* Base Handler Dispatch Table & Entry Trampoline                            */
/* ========================================================================= */

static const dragoon_interp_handler_t BASE_TABLE[DI_OP_BASE_COUNT] = {
    [DI_OP_NOP] = di_h_nop,
    [DI_OP_CONST32_TO_A] = di_h_const32_to_a,
    [DI_OP_CONST32_TO_V] = di_h_const32_to_v,
    [DI_OP_CONST32_TO_P0] = di_h_const32_to_p0,
    [DI_OP_CONST32_TO_P1] = di_h_const32_to_p1,
    [DI_OP_CONST64_TO_A] = di_h_const64_to_a,
    [DI_OP_CONST64_TO_V] = di_h_const64_to_v,
    [DI_OP_CONST64_TO_F] = di_h_const64_to_f,
    [DI_OP_CONST32_TO_F] = di_h_const32_to_f,
    [DI_OP_MOV_V_TO_V] = di_h_mov_v_to_v,
    [DI_OP_MOV_V_TO_A] = di_h_mov_v_to_a,
    [DI_OP_MOV_A_TO_V] = di_h_mov_a_to_v,
    [DI_OP_MOV_P0_TO_V] = di_h_mov_p0_to_v,
    [DI_OP_MOV_P1_TO_V] = di_h_mov_p1_to_v,
    [DI_OP_MOV_P0_TO_A] = di_h_mov_p0_to_a,
    [DI_OP_MOV_P1_TO_A] = di_h_mov_p1_to_a,
    [DI_OP_MOV_V_TO_P0] = di_h_mov_v_to_p0,
    [DI_OP_MOV_V_TO_P1] = di_h_mov_v_to_p1,
    [DI_OP_MOV_A_TO_P0] = di_h_mov_a_to_p0,
    [DI_OP_MOV_A_TO_P1] = di_h_mov_a_to_p1,
    [DI_OP_MOV_F_TO_V] = di_h_mov_f_to_v,
    [DI_OP_MOV_V_TO_F] = di_h_mov_v_to_f,
    [DI_OP_MOV_F_TO_A] = di_h_mov_f_to_a,
    [DI_OP_MOV_A_TO_F] = di_h_mov_a_to_f,
    [DI_OP_MOV2_VV] = di_h_mov2_vv,
    [DI_OP_MOV_V_TO_V_JMP] = di_h_mov_v_to_v_jmp,
    [DI_OP_MOV2_VV_JMP] = di_h_mov2_vv_jmp,

    [DI_OP_GET1_TO_A] = di_h_get1_to_a,
    [DI_OP_GET1_TO_V] = di_h_get1_to_v,
    [DI_OP_GET32_TO_A] = di_h_get32_to_a,
    [DI_OP_GET32_TO_V] = di_h_get32_to_v,
    [DI_OP_GET64_TO_A] = di_h_get64_to_a,
    [DI_OP_GET64_TO_V] = di_h_get64_to_v,
    [DI_OP_GET64_TO_F] = di_h_get64_to_f,
    [DI_OP_GET32_TO_F] = di_h_get32_to_f,
    [DI_OP_GET128] = di_h_get128,
    [DI_OP_GET32_2] = di_h_get32_2,
    [DI_OP_GET64_2] = di_h_get64_2,
    [DI_OP_GET32_4] = di_h_get32_4,
    [DI_OP_GET64_4] = di_h_get64_4,

    [DI_OP_PUT1_V] = di_h_put1_v,
    [DI_OP_PUT1_A] = di_h_put1_a,
    [DI_OP_PUT32_V] = di_h_put32_v,
    [DI_OP_PUT32_A] = di_h_put32_a,
    [DI_OP_PUT32_IMM] = di_h_put32_imm,
    [DI_OP_PUT64_V] = di_h_put64_v,
    [DI_OP_PUT64_A] = di_h_put64_a,
    [DI_OP_PUT64_F] = di_h_put64_f,
    [DI_OP_PUT32_F] = di_h_put32_f,
    [DI_OP_PUT128] = di_h_put128,
    [DI_OP_PUT32_2] = di_h_put32_2,
    [DI_OP_PUT64_2] = di_h_put64_2,
    [DI_OP_PUT64_IMM] = di_h_put64_imm,
    [DI_OP_PUT32_4] = di_h_put32_4,
    [DI_OP_PUT64_4] = di_h_put64_4,
    [DI_OP_SYNC_STREAM] = di_h_sync_stream,
    [DI_OP_SYNC_COLD] = di_h_sync_cold,

    [DI_OP_ADD32_VV_V] = di_h_add32_vv_v,
    [DI_OP_ADD32_VV_A] = di_h_add32_vv_a,
    [DI_OP_ADD32_AV_A] = di_h_add32_av_a,
    [DI_OP_ADD32_AV_V] = di_h_add32_av_v,
    [DI_OP_ADD32_VI_V] = di_h_add32_vi_v,
    [DI_OP_ADD32_VI_A] = di_h_add32_vi_a,
    [DI_OP_ADD32_AI_A] = di_h_add32_ai_a,
    [DI_OP_ADD32_AI_V] = di_h_add32_ai_v,
    [DI_OP_ADD32_P0I_A] = di_h_add32_p0i_a,
    [DI_OP_ADD32_P0I_V] = di_h_add32_p0i_v,
    [DI_OP_ADD32_P0I_P0] = di_h_add32_p0i_p0,
    [DI_OP_ADD32_P1I_A] = di_h_add32_p1i_a,
    [DI_OP_ADD32_P1I_V] = di_h_add32_p1i_v,
    [DI_OP_ADD32_P1I_P1] = di_h_add32_p1i_p1,
    [DI_OP_ADD32_P0V_A] = di_h_add32_p0v_a,
    [DI_OP_ADD32_P1V_A] = di_h_add32_p1v_a,

    [DI_OP_SUB32_VV_V] = di_h_sub32_vv_v,
    [DI_OP_SUB32_VV_A] = di_h_sub32_vv_a,
    [DI_OP_SUB32_AV_A] = di_h_sub32_av_a,
    [DI_OP_SUB32_VA_A] = di_h_sub32_va_a,
    [DI_OP_SUB32_VI_V] = di_h_sub32_vi_v,
    [DI_OP_SUB32_VI_A] = di_h_sub32_vi_a,
    [DI_OP_SUB32_AI_A] = di_h_sub32_ai_a,
    [DI_OP_SUB32_IV_A] = di_h_sub32_iv_a,
    [DI_OP_SUB32_IA_A] = di_h_sub32_ia_a,

    [DI_OP_MUL32_VV_V] = di_h_mul32_vv_v,
    [DI_OP_MUL32_VV_A] = di_h_mul32_vv_a,
    [DI_OP_MUL32_AV_A] = di_h_mul32_av_a,
    [DI_OP_MUL32_VI_V] = di_h_mul32_vi_v,
    [DI_OP_MUL32_AI_A] = di_h_mul32_ai_a,

    [DI_OP_AND32_VV_V] = di_h_and32_vv_v,
    [DI_OP_AND32_VV_A] = di_h_and32_vv_a,
    [DI_OP_AND32_AV_A] = di_h_and32_av_a,
    [DI_OP_AND32_VI_V] = di_h_and32_vi_v,
    [DI_OP_AND32_VI_A] = di_h_and32_vi_a,
    [DI_OP_AND32_AI_A] = di_h_and32_ai_a,
    [DI_OP_AND32_AI_V] = di_h_and32_ai_v,

    [DI_OP_OR32_VV_V] = di_h_or32_vv_v,
    [DI_OP_OR32_VV_A] = di_h_or32_vv_a,
    [DI_OP_OR32_AV_A] = di_h_or32_av_a,
    [DI_OP_OR32_VI_V] = di_h_or32_vi_v,
    [DI_OP_OR32_VI_A] = di_h_or32_vi_a,
    [DI_OP_OR32_AI_A] = di_h_or32_ai_a,
    [DI_OP_OR32_AI_V] = di_h_or32_ai_v,

    [DI_OP_XOR32_VV_V] = di_h_xor32_vv_v,
    [DI_OP_XOR32_VV_A] = di_h_xor32_vv_a,
    [DI_OP_XOR32_AV_A] = di_h_xor32_av_a,
    [DI_OP_XOR32_VI_V] = di_h_xor32_vi_v,
    [DI_OP_XOR32_VI_A] = di_h_xor32_vi_a,
    [DI_OP_XOR32_AI_A] = di_h_xor32_ai_a,

    [DI_OP_SHL32_VV_V] = di_h_shl32_vv_v,
    [DI_OP_SHL32_VV_A] = di_h_shl32_vv_a,
    [DI_OP_SHL32_VI_V] = di_h_shl32_vi_v,
    [DI_OP_SHL32_VI_A] = di_h_shl32_vi_a,
    [DI_OP_SHL32_AI_A] = di_h_shl32_ai_a,
    [DI_OP_SHRS32_VV_V] = di_h_shrs32_vv_v,
    [DI_OP_SHRS32_VI_V] = di_h_shrs32_vi_v,
    [DI_OP_SHRS32_VI_A] = di_h_shrs32_vi_a,
    [DI_OP_SHRS32_AI_A] = di_h_shrs32_ai_a,
    [DI_OP_SHRU32_VV_V] = di_h_shru32_vv_v,
    [DI_OP_SHRU32_VI_V] = di_h_shru32_vi_v,
    [DI_OP_SHRU32_VI_A] = di_h_shru32_vi_a,
    [DI_OP_SHRU32_AI_A] = di_h_shru32_ai_a,
    [DI_OP_ROTR32_VV_V] = di_h_rotr32_vv_v,
    [DI_OP_ROTR32_VI_V] = di_h_rotr32_vi_v,
    [DI_OP_ROTR32_VI_A] = di_h_rotr32_vi_a,
    [DI_OP_ROTR32_AI_A] = di_h_rotr32_ai_a,

    [DI_OP_MULHIS32_VV_V] = di_h_mulhis32_vv_v,
    [DI_OP_MULHIU32_VV_V] = di_h_mulhiu32_vv_v,
    [DI_OP_DIVS32_VV_V] = di_h_divs32_vv_v,
    [DI_OP_DIVU32_VV_V] = di_h_divu32_vv_v,
    [DI_OP_REMS32_VV_V] = di_h_rems32_vv_v,
    [DI_OP_REMU32_VV_V] = di_h_remu32_vv_v,

    [DI_OP_ADD64_VV_V] = di_h_add64_vv_v,
    [DI_OP_ADD64_VV_A] = di_h_add64_vv_a,
    [DI_OP_ADD64_AV_A] = di_h_add64_av_a,
    [DI_OP_ADD64_VI_V] = di_h_add64_vi_v,
    [DI_OP_ADD64_AI_A] = di_h_add64_ai_a,
    [DI_OP_SUB64_VV_V] = di_h_sub64_vv_v,
    [DI_OP_SUB64_VV_A] = di_h_sub64_vv_a,
    [DI_OP_SUB64_AV_A] = di_h_sub64_av_a,
    [DI_OP_SUB64_VI_V] = di_h_sub64_vi_v,
    [DI_OP_SUB64_AI_A] = di_h_sub64_ai_a,
    [DI_OP_MUL64_VV_V] = di_h_mul64_vv_v,
    [DI_OP_MULHIS64_VV_V] = di_h_mulhis64_vv_v,
    [DI_OP_MULHIU64_VV_V] = di_h_mulhiu64_vv_v,
    [DI_OP_DIVS64_VV_V] = di_h_divs64_vv_v,
    [DI_OP_DIVU64_VV_V] = di_h_divu64_vv_v,
    [DI_OP_REMS64_VV_V] = di_h_rems64_vv_v,
    [DI_OP_REMU64_VV_V] = di_h_remu64_vv_v,
    [DI_OP_AND64_VV_V] = di_h_and64_vv_v,
    [DI_OP_AND64_AV_A] = di_h_and64_av_a,
    [DI_OP_AND64_VI_V] = di_h_and64_vi_v,
    [DI_OP_AND64_AI_A] = di_h_and64_ai_a,
    [DI_OP_OR64_VV_V] = di_h_or64_vv_v,
    [DI_OP_OR64_AV_A] = di_h_or64_av_a,
    [DI_OP_OR64_VI_V] = di_h_or64_vi_v,
    [DI_OP_OR64_AI_A] = di_h_or64_ai_a,
    [DI_OP_XOR64_VV_V] = di_h_xor64_vv_v,
    [DI_OP_XOR64_AV_A] = di_h_xor64_av_a,
    [DI_OP_XOR64_VI_V] = di_h_xor64_vi_v,
    [DI_OP_XOR64_AI_A] = di_h_xor64_ai_a,
    [DI_OP_SHL64_VV_V] = di_h_shl64_vv_v,
    [DI_OP_SHL64_VI_V] = di_h_shl64_vi_v,
    [DI_OP_SHL64_AI_A] = di_h_shl64_ai_a,
    [DI_OP_SHRS64_VV_V] = di_h_shrs64_vv_v,
    [DI_OP_SHRS64_VI_V] = di_h_shrs64_vi_v,
    [DI_OP_SHRS64_AI_A] = di_h_shrs64_ai_a,
    [DI_OP_SHRU64_VV_V] = di_h_shru64_vv_v,
    [DI_OP_SHRU64_VI_V] = di_h_shru64_vi_v,
    [DI_OP_SHRU64_AI_A] = di_h_shru64_ai_a,
    [DI_OP_ROTR64_VV_V] = di_h_rotr64_vv_v,
    [DI_OP_ROTR64_VI_V] = di_h_rotr64_vi_v,
    [DI_OP_ROTR64_AI_A] = di_h_rotr64_ai_a,

    [DI_OP_CLZ32_V] = di_h_clz32_v,
    [DI_OP_CLZ64_V] = di_h_clz64_v,
    [DI_OP_SEXT8_32_V] = di_h_sext8_32_v,
    [DI_OP_SEXT16_32_V] = di_h_sext16_32_v,
    [DI_OP_SEXT8_64_V] = di_h_sext8_64_v,
    [DI_OP_SEXT16_64_V] = di_h_sext16_64_v,
    [DI_OP_SEXT_I1_32_V] = di_h_sext_i1_32_v,
    [DI_OP_SEXT_I1_64_V] = di_h_sext_i1_64_v,
    [DI_OP_SEXT_32_64_V] = di_h_sext_32_64_v,
    [DI_OP_SEXT_32_64_A] = di_h_sext_32_64_a,
    [DI_OP_TRUNC_64_32_V] = di_h_trunc_64_32_v,
    [DI_OP_TRUNC_64_32_A] = di_h_trunc_64_32_a,
    [DI_OP_TRUNC_TO_I1_V] = di_h_trunc_to_i1_v,

    [DI_OP_CMP32_VV] = di_h_cmp32_vv,
    [DI_OP_CMP64_VV] = di_h_cmp64_vv,
    [DI_OP_CMP32_VI] = di_h_cmp32_vi,
    [DI_OP_CMP32_EQ_VI] = di_h_cmp32_eq_vi,
    [DI_OP_CMP32_NE_VI] = di_h_cmp32_ne_vi,
    [DI_OP_CMP32_SLT_VI] = di_h_cmp32_slt_vi,
    [DI_OP_CMP32_SLE_VI] = di_h_cmp32_sle_vi,
    [DI_OP_CMP32_ULT_VI] = di_h_cmp32_ult_vi,
    [DI_OP_CMP32_ULE_VI] = di_h_cmp32_ule_vi,
    [DI_OP_CMP32_EQ_AI] = di_h_cmp32_eq_ai,
    [DI_OP_CMP32_NE_AI] = di_h_cmp32_ne_ai,
    [DI_OP_CMP64_EQ_VI] = di_h_cmp64_eq_vi,
    [DI_OP_CMP64_NE_VI] = di_h_cmp64_ne_vi,
    [DI_OP_FCMP32_VV] = di_h_fcmp32_vv,
    [DI_OP_FCMP64_VV] = di_h_fcmp64_vv,

    [DI_OP_SELECT_V] = di_h_select_v,
    [DI_OP_SELECT_A] = di_h_select_a,

    [DI_OP_FADD32_VV_V] = di_h_fadd32_vv_v,
    [DI_OP_FADD32_VV_F] = di_h_fadd32_vv_f,
    [DI_OP_FADD32_FV_F] = di_h_fadd32_fv_f,
    [DI_OP_FSUB32_VV_V] = di_h_fsub32_vv_v,
    [DI_OP_FSUB32_VV_F] = di_h_fsub32_vv_f,
    [DI_OP_FSUB32_FV_F] = di_h_fsub32_fv_f,
    [DI_OP_FMUL32_VV_V] = di_h_fmul32_vv_v,
    [DI_OP_FMUL32_VV_F] = di_h_fmul32_vv_f,
    [DI_OP_FMUL32_FV_F] = di_h_fmul32_fv_f,
    [DI_OP_FDIV32_VV_V] = di_h_fdiv32_vv_v,
    [DI_OP_FDIV32_VV_F] = di_h_fdiv32_vv_f,
    [DI_OP_FADD64_VV_V] = di_h_fadd64_vv_v,
    [DI_OP_FADD64_VV_F] = di_h_fadd64_vv_f,
    [DI_OP_FADD64_FV_F] = di_h_fadd64_fv_f,
    [DI_OP_FSUB64_VV_V] = di_h_fsub64_vv_v,
    [DI_OP_FSUB64_VV_F] = di_h_fsub64_vv_f,
    [DI_OP_FSUB64_FV_F] = di_h_fsub64_fv_f,
    [DI_OP_FMUL64_VV_V] = di_h_fmul64_vv_v,
    [DI_OP_FMUL64_VV_F] = di_h_fmul64_vv_f,
    [DI_OP_FMUL64_FV_F] = di_h_fmul64_fv_f,
    [DI_OP_FDIV64_VV_V] = di_h_fdiv64_vv_v,
    [DI_OP_FDIV64_VV_F] = di_h_fdiv64_vv_f,
    [DI_OP_FSQRT32_V] = di_h_fsqrt32_v,
    [DI_OP_FSQRT64_V] = di_h_fsqrt64_v,
    [DI_OP_FROUND32_V] = di_h_fround32_v,
    [DI_OP_FROUND64_V] = di_h_fround64_v,
    [DI_OP_FTOF_32_64_V] = di_h_ftof_32_64_v,
    [DI_OP_FTOF_64_32_V] = di_h_ftof_64_32_v,
    [DI_OP_FWIDEN_V] = di_h_fwiden_v,
    [DI_OP_FWIDEN_A] = di_h_fwiden_a,
    [DI_OP_FCUT_V] = di_h_fcut_v,
    [DI_OP_FCUT_F] = di_h_fcut_f,
    [DI_OP_STOF_V] = di_h_stof_v,
    [DI_OP_FTOS_V] = di_h_ftos_v,
    [DI_OP_FMA32_V] = di_h_fma32_v,
    [DI_OP_FMA64_V] = di_h_fma64_v,
    [DI_OP_FMA_SINGLE_V] = di_h_fma_single_v,
    [DI_OP_FP_SIG_BIN32] = di_h_fp_sig_bin32,
    [DI_OP_FP_SIG_BIN64] = di_h_fp_sig_bin64,
    [DI_OP_FP_SIG_UN32] = di_h_fp_sig_un32,
    [DI_OP_FP_SIG_UN64] = di_h_fp_sig_un64,
    [DI_OP_FP_SIG_FMA32] = di_h_fp_sig_fma32,
    [DI_OP_FP_SIG_FMA64] = di_h_fp_sig_fma64,

    [DI_OP_LD8U_V_A] = di_h_ld8u_v_a,
    [DI_OP_LD8U_V_V] = di_h_ld8u_v_v,
    [DI_OP_LD8S_V_V] = di_h_ld8s_v_v,
    [DI_OP_LD16LE_U_V_V] = di_h_ld16le_u_v_v,
    [DI_OP_LD16LE_S_V_V] = di_h_ld16le_s_v_v,
    [DI_OP_LD16BE_U_V_V] = di_h_ld16be_u_v_v,
    [DI_OP_LD16BE_S_V_V] = di_h_ld16be_s_v_v,
    [DI_OP_LD32LE_V_A] = di_h_ld32le_v_a,
    [DI_OP_LD32LE_V_V] = di_h_ld32le_v_v,
    [DI_OP_LD32BE_V_A] = di_h_ld32be_v_a,
    [DI_OP_LD32BE_V_V] = di_h_ld32be_v_v,
    [DI_OP_LD32BE_P0_A] = di_h_ld32be_p0_a,
    [DI_OP_LD32BE_P0_V] = di_h_ld32be_p0_v,
    [DI_OP_LD32BE_P1_A] = di_h_ld32be_p1_a,
    [DI_OP_LD32BE_P1_V] = di_h_ld32be_p1_v,
    [DI_OP_LD32BE_A_A] = di_h_ld32be_a_a,
    [DI_OP_LD32BE_A_V] = di_h_ld32be_a_v,
    [DI_OP_LD32BE_P0_F] = di_h_ld32be_p0_f,
    [DI_OP_LD32BE_V_F] = di_h_ld32be_v_f,
    [DI_OP_LD64LE_V_V] = di_h_ld64le_v_v,
    [DI_OP_LD64BE_V_V] = di_h_ld64be_v_v,
    [DI_OP_LD64BE_P0_F] = di_h_ld64be_p0_f,
    [DI_OP_LD64BE_V_F] = di_h_ld64be_v_f,

    [DI_OP_LD8U_MASK_V_V] = di_h_ld8u_mask_v_v,
    [DI_OP_LD8U_MASK_V_A] = di_h_ld8u_mask_v_a,
    [DI_OP_LD8S_MASK_V_V] = di_h_ld8s_mask_v_v,
    [DI_OP_LD16BE_U_MASK_V_V] = di_h_ld16be_u_mask_v_v,
    [DI_OP_LD16BE_S_MASK_V_V] = di_h_ld16be_s_mask_v_v,
    [DI_OP_LD32BE_MASK_V_V] = di_h_ld32be_mask_v_v,
    [DI_OP_LD32BE_MASK_V_A] = di_h_ld32be_mask_v_a,
    [DI_OP_LD32BE_MASK_P0_V] = di_h_ld32be_mask_p0_v,
    [DI_OP_LD32BE_MASK_P0_A] = di_h_ld32be_mask_p0_a,
    [DI_OP_LD32BE_MASK_P1_V] = di_h_ld32be_mask_p1_v,
    [DI_OP_LD32BE_MASK_P1_A] = di_h_ld32be_mask_p1_a,
    [DI_OP_LD32BE_MASK_A_A] = di_h_ld32be_mask_a_a,
    [DI_OP_LD32BE_MASK_V_F] = di_h_ld32be_mask_v_f,
    [DI_OP_LD64BE_MASK_V_V] = di_h_ld64be_mask_v_v,
    [DI_OP_LD64BE_MASK_V_F] = di_h_ld64be_mask_v_f,
    [DI_OP_LD64BE_MASK_P0_F] = di_h_ld64be_mask_p0_f,

    [DI_OP_LD8U_FLAT_V_V] = di_h_ld8u_flat_v_v,
    [DI_OP_LD8S_FLAT_V_V] = di_h_ld8s_flat_v_v,
    [DI_OP_LD16LE_U_FLAT_V_V] = di_h_ld16le_u_flat_v_v,
    [DI_OP_LD16LE_S_FLAT_V_V] = di_h_ld16le_s_flat_v_v,
    [DI_OP_LD32LE_U_FLAT_V_V] = di_h_ld32le_u_flat_v_v,
    [DI_OP_LD32LE_S_FLAT_V_V] = di_h_ld32le_s_flat_v_v,
    [DI_OP_LD64LE_FLAT_V_V] = di_h_ld64le_flat_v_v,

    [DI_OP_LD_HW_FAST] = di_h_ld_hw_fast,
    [DI_OP_LD8U_HW_V_V] = di_h_ld8u_hw_v_v,
    [DI_OP_LD8S_HW_V_V] = di_h_ld8s_hw_v_v,
    [DI_OP_LD16BE_U_HW_V_V] = di_h_ld16be_u_hw_v_v,
    [DI_OP_LD16BE_S_HW_V_V] = di_h_ld16be_s_hw_v_v,
    [DI_OP_LD32BE_HW_V_V] = di_h_ld32be_hw_v_v,
    [DI_OP_LD32BE_HW_S_V_V] = di_h_ld32be_hw_s_v_v,
    [DI_OP_LD32BE_HW_P0_V] = di_h_ld32be_hw_p0_v,
    [DI_OP_LD32BE_HW_S_P0_V] = di_h_ld32be_hw_s_p0_v,
    [DI_OP_LD64BE_HW_V_V] = di_h_ld64be_hw_v_v,

    [DI_OP_ST8_V_V] = di_h_st8_v_v,
    [DI_OP_ST8_V_A] = di_h_st8_v_a,
    [DI_OP_ST16LE_V_V] = di_h_st16le_v_v,
    [DI_OP_ST16BE_V_V] = di_h_st16be_v_v,
    [DI_OP_ST32LE_V_V] = di_h_st32le_v_v,
    [DI_OP_ST32BE_V_V] = di_h_st32be_v_v,
    [DI_OP_ST32BE_V_A] = di_h_st32be_v_a,
    [DI_OP_ST32BE_P0_V] = di_h_st32be_p0_v,
    [DI_OP_ST32BE_P0_A] = di_h_st32be_p0_a,
    [DI_OP_ST32BE_P0_P1] = di_h_st32be_p0_p1,
    [DI_OP_ST32BE_P1_V] = di_h_st32be_p1_v,
    [DI_OP_ST32BE_P1_A] = di_h_st32be_p1_a,
    [DI_OP_ST32BE_P0_F] = di_h_st32be_p0_f,
    [DI_OP_ST32BE_V_F] = di_h_st32be_v_f,
    [DI_OP_ST64LE_V_V] = di_h_st64le_v_v,
    [DI_OP_ST64BE_V_V] = di_h_st64be_v_v,
    [DI_OP_ST64BE_P0_F] = di_h_st64be_p0_f,
    [DI_OP_ST64BE_V_F] = di_h_st64be_v_f,

    [DI_OP_ST8_MASK_V_V] = di_h_st8_mask_v_v,
    [DI_OP_ST8_MASK_V_A] = di_h_st8_mask_v_a,
    [DI_OP_ST16BE_MASK_V_V] = di_h_st16be_mask_v_v,
    [DI_OP_ST32BE_MASK_V_V] = di_h_st32be_mask_v_v,
    [DI_OP_ST32BE_MASK_V_A] = di_h_st32be_mask_v_a,
    [DI_OP_ST32BE_MASK_P0_V] = di_h_st32be_mask_p0_v,
    [DI_OP_ST32BE_MASK_P0_A] = di_h_st32be_mask_p0_a,
    [DI_OP_ST32BE_MASK_P0_P1] = di_h_st32be_mask_p0_p1,
    [DI_OP_ST32BE_MASK_P1_V] = di_h_st32be_mask_p1_v,
    [DI_OP_ST32BE_MASK_P1_A] = di_h_st32be_mask_p1_a,
    [DI_OP_ST32BE_MASK_V_F] = di_h_st32be_mask_v_f,
    [DI_OP_ST64BE_MASK_V_V] = di_h_st64be_mask_v_v,
    [DI_OP_ST64BE_MASK_V_F] = di_h_st64be_mask_v_f,
    [DI_OP_ST64BE_MASK_P0_F] = di_h_st64be_mask_p0_f,

    [DI_OP_ST8_FLAT_V_V] = di_h_st8_flat_v_v,
    [DI_OP_ST16LE_FLAT_V_V] = di_h_st16le_flat_v_v,
    [DI_OP_ST32LE_FLAT_V_V] = di_h_st32le_flat_v_v,
    [DI_OP_ST64LE_FLAT_V_V] = di_h_st64le_flat_v_v,

    [DI_OP_ST8_HW_V_V] = di_h_st8_hw_v_v,
    [DI_OP_ST16BE_HW_V_V] = di_h_st16be_hw_v_v,
    [DI_OP_ST32BE_HW_V_V] = di_h_st32be_hw_v_v,
    [DI_OP_ST32BE_HW_P0_V] = di_h_st32be_hw_p0_v,
    [DI_OP_ST64BE_HW_V_V] = di_h_st64be_hw_v_v,

    [DI_OP_LD8U_HW_CHK] = di_h_ld8u_hw_chk,
    [DI_OP_LD8S_HW_CHK] = di_h_ld8s_hw_chk,
    [DI_OP_LD16BE_U_HW_CHK] = di_h_ld16be_u_hw_chk,
    [DI_OP_LD16BE_S_HW_CHK] = di_h_ld16be_s_hw_chk,
    [DI_OP_LD32BE_HW_CHK] = di_h_ld32be_hw_chk,
    [DI_OP_LD32BE_HW_S_CHK] = di_h_ld32be_hw_s_chk,
    [DI_OP_LD64BE_HW_CHK] = di_h_ld64be_hw_chk,
    [DI_OP_LD8U_MASK_CHK] = di_h_ld8u_mask_chk,
    [DI_OP_LD32BE_MASK_CHK] = di_h_ld32be_mask_chk,
    [DI_OP_LD64BE_MASK_CHK] = di_h_ld64be_mask_chk,

    [DI_OP_ST8_MASK_CHK] = di_h_st8_mask_chk,
    [DI_OP_ST16BE_MASK_CHK] = di_h_st16be_mask_chk,
    [DI_OP_ST32BE_MASK_CHK] = di_h_st32be_mask_chk,
    [DI_OP_ST64BE_MASK_CHK] = di_h_st64be_mask_chk,
    [DI_OP_ST8_HW_CHK] = di_h_st8_hw_chk,
    [DI_OP_ST16BE_HW_CHK] = di_h_st16be_hw_chk,
    [DI_OP_ST32BE_HW_CHK] = di_h_st32be_hw_chk,
    [DI_OP_ST64BE_HW_CHK] = di_h_st64be_hw_chk,

    [DI_OP_LOAD_GENERAL] = di_h_load_general,
    [DI_OP_STORE_GENERAL] = di_h_store_general,
    [DI_OP_CAS] = di_h_cas,
    [DI_OP_CHECK_GENERAL] = di_h_check_general,
    [DI_OP_CHECK_ADDR32_FAST] = di_h_check_addr32_fast,
    [DI_OP_CHECK_ADDR64_FAST] = di_h_check_addr64_fast,
    [DI_OP_CHECK_TABLES_FAST] = di_h_check_tables_fast,
    [DI_OP_CHECK_CYCLES] = di_h_check_cycles,
    [DI_OP_FENCE] = di_h_fence,

    [DI_OP_TICK] = di_h_tick,
    [DI_OP_JMP] = di_h_jmp,
    [DI_OP_JMP_TICK] = di_h_jmp_tick,
    [DI_OP_BR_A] = di_h_br_a,
    [DI_OP_BR_V] = di_h_br_v,
    [DI_OP_BR_A_TICK] = di_h_br_a_tick,
    [DI_OP_BR_V_TICK] = di_h_br_v_tick,

    [DI_OP_CMP32_EQ_VV_BR] = di_h_cmp32_eq_vv_br,
    [DI_OP_CMP32_NE_VV_BR] = di_h_cmp32_ne_vv_br,
    [DI_OP_CMP32_SLT_VV_BR] = di_h_cmp32_slt_vv_br,
    [DI_OP_CMP32_SLE_VV_BR] = di_h_cmp32_sle_vv_br,
    [DI_OP_CMP32_ULT_VV_BR] = di_h_cmp32_ult_vv_br,
    [DI_OP_CMP32_ULE_VV_BR] = di_h_cmp32_ule_vv_br,
    [DI_OP_CMP32_SGT_VV_BR] = di_h_cmp32_sgt_vv_br,
    [DI_OP_CMP32_SGE_VV_BR] = di_h_cmp32_sge_vv_br,
    [DI_OP_CMP32_UGT_VV_BR] = di_h_cmp32_ugt_vv_br,
    [DI_OP_CMP32_UGE_VV_BR] = di_h_cmp32_uge_vv_br,

    [DI_OP_CMP32_EQ_VV_TICK_BR] = di_h_cmp32_eq_vv_tick_br,
    [DI_OP_CMP32_NE_VV_TICK_BR] = di_h_cmp32_ne_vv_tick_br,
    [DI_OP_CMP32_SLT_VV_TICK_BR] = di_h_cmp32_slt_vv_tick_br,
    [DI_OP_CMP32_SLE_VV_TICK_BR] = di_h_cmp32_sle_vv_tick_br,
    [DI_OP_CMP32_ULT_VV_TICK_BR] = di_h_cmp32_ult_vv_tick_br,
    [DI_OP_CMP32_ULE_VV_TICK_BR] = di_h_cmp32_ule_vv_tick_br,
    [DI_OP_CMP32_SGT_VV_TICK_BR] = di_h_cmp32_sgt_vv_tick_br,
    [DI_OP_CMP32_SGE_VV_TICK_BR] = di_h_cmp32_sge_vv_tick_br,
    [DI_OP_CMP32_UGT_VV_TICK_BR] = di_h_cmp32_ugt_vv_tick_br,
    [DI_OP_CMP32_UGE_VV_TICK_BR] = di_h_cmp32_uge_vv_tick_br,

    [DI_OP_CMP32_EQ_VI_BR] = di_h_cmp32_eq_vi_br,
    [DI_OP_CMP32_NE_VI_BR] = di_h_cmp32_ne_vi_br,
    [DI_OP_CMP32_SLT_VI_BR] = di_h_cmp32_slt_vi_br,
    [DI_OP_CMP32_SLE_VI_BR] = di_h_cmp32_sle_vi_br,
    [DI_OP_CMP32_SGT_VI_BR] = di_h_cmp32_sgt_vi_br,
    [DI_OP_CMP32_SGE_VI_BR] = di_h_cmp32_sge_vi_br,
    [DI_OP_CMP32_ULT_VI_BR] = di_h_cmp32_ult_vi_br,
    [DI_OP_CMP32_ULE_VI_BR] = di_h_cmp32_ule_vi_br,
    [DI_OP_CMP32_UGT_VI_BR] = di_h_cmp32_ugt_vi_br,
    [DI_OP_CMP32_UGE_VI_BR] = di_h_cmp32_uge_vi_br,

    [DI_OP_CMP32_EQ_AI_BR] = di_h_cmp32_eq_ai_br,
    [DI_OP_CMP32_NE_AI_BR] = di_h_cmp32_ne_ai_br,
    [DI_OP_CMP32_SLT_AI_BR] = di_h_cmp32_slt_ai_br,
    [DI_OP_CMP32_SLE_AI_BR] = di_h_cmp32_sle_ai_br,
    [DI_OP_CMP32_SGT_AI_BR] = di_h_cmp32_sgt_ai_br,
    [DI_OP_CMP32_SGE_AI_BR] = di_h_cmp32_sge_ai_br,
    [DI_OP_CMP32_ULT_AI_BR] = di_h_cmp32_ult_ai_br,
    [DI_OP_CMP32_ULE_AI_BR] = di_h_cmp32_ule_ai_br,

    [DI_OP_CMP64_EQ_VV_BR] = di_h_cmp64_eq_vv_br,
    [DI_OP_CMP64_NE_VV_BR] = di_h_cmp64_ne_vv_br,
    [DI_OP_CMP64_SLT_VV_BR] = di_h_cmp64_slt_vv_br,
    [DI_OP_CMP64_SLE_VV_BR] = di_h_cmp64_sle_vv_br,
    [DI_OP_CMP64_ULT_VV_BR] = di_h_cmp64_ult_vv_br,
    [DI_OP_CMP64_ULE_VV_BR] = di_h_cmp64_ule_vv_br,
    [DI_OP_CMP64_EQ_VI_BR] = di_h_cmp64_eq_vi_br,
    [DI_OP_CMP64_NE_VI_BR] = di_h_cmp64_ne_vi_br,

    [DI_OP_POLL_TICK] = di_h_poll_tick,
    [DI_OP_POLL_TICK_NOSTOP] = di_h_poll_tick_nostop,
    [DI_OP_POLL_TICK_JMP] = di_h_poll_tick_jmp,
    [DI_OP_POLL_TICK_JMP_NOSTOP] = di_h_poll_tick_jmp_nostop,
    [DI_OP_POLL_TICK_MOV1_JMP] = di_h_poll_tick_mov1_jmp,
    [DI_OP_POLL_TICK_MOV1_JMP_NOSTOP] = di_h_poll_tick_mov1_jmp_nostop,
    [DI_OP_POLL_TICK_MOV2_JMP] = di_h_poll_tick_mov2_jmp,
    [DI_OP_POLL_TICK_MOV2_JMP_NOSTOP] = di_h_poll_tick_mov2_jmp_nostop,
    [DI_OP_POLL_UNCOUNTED] = di_h_poll_uncounted,
    [DI_OP_POLL_UNCOUNTED_JMP] = di_h_poll_uncounted_jmp,

    [DI_OP_GUARD_A] = di_h_guard_a,
    [DI_OP_GUARD_V] = di_h_guard_v,

    [DI_OP_LINK_DIRECT] = di_h_link_direct,
    [DI_OP_LINK_DIRECT_TICK] = di_h_link_direct_tick,
    [DI_OP_LINK_DIRECT_LIMIT] = di_h_link_direct_limit,
    [DI_OP_LINK_TABLE] = di_h_link_table,
    [DI_OP_LINK_DIRECT_TBL] = di_h_link_direct_tbl,
    [DI_OP_LINK_HASHED_TBL] = di_h_link_hashed_tbl,
    [DI_OP_LEAVE_COLD] = di_h_leave_cold,

    [DI_OP_CALL] = di_h_call,
    [DI_OP_COMPUTE] = di_h_compute,
    [DI_OP_NOTE] = di_h_note,

    [DI_OP_VEC_CONST] = di_h_vec_const,
    [DI_OP_VEC_MOV] = di_h_vec_mov,
    [DI_OP_VEC_BITWISE] = di_h_vec_bitwise,
    [DI_OP_VEC_SELECT] = di_h_vec_select,
    [DI_OP_VEC_ZEXT] = di_h_vec_zext,
    [DI_OP_VEC_TRUNC] = di_h_vec_trunc,
    [DI_OP_VEC_SPLAT] = di_h_vec_splat,
    [DI_OP_VEC_EXTRACT] = di_h_vec_extract,
    [DI_OP_VEC_INSERT] = di_h_vec_insert,
    [DI_OP_VEC_SHIFT] = di_h_vec_shift,
    [DI_OP_VEC_VBIN] = di_h_vec_vbin,
    [DI_OP_VEC_VUN] = di_h_vec_vun,
    [DI_OP_VEC_VFMA] = di_h_vec_vfma,
    [DI_OP_VEC_SHUFFLE] = di_h_vec_shuffle,
    [DI_OP_VEC_LOOKUP] = di_h_vec_lookup,

    [DI_OP_FUSED_ADD32_VI_CMP_EQ_BR] = di_h_fused_add32_vi_cmp_eq_br,
    [DI_OP_FUSED_ADD32_VI_CMP_NE_BR] = di_h_fused_add32_vi_cmp_ne_br,
    [DI_OP_FUSED_ADD32_VI_CMP_SLT_BR] = di_h_fused_add32_vi_cmp_slt_br,
    [DI_OP_FUSED_ADD32_VI_CMP_ULT_BR] = di_h_fused_add32_vi_cmp_ult_br,
    [DI_OP_FUSED_ADD32_VI_CMP_NE_V_BR] = di_h_fused_add32_vi_cmp_ne_v_br,
    [DI_OP_FUSED_ADD32_VI_CMP_ULT_V_BR] = di_h_fused_add32_vi_cmp_ult_v_br,
    [DI_OP_FUSED_ADD32_VI_CMP_SLT_V_BR] = di_h_fused_add32_vi_cmp_slt_v_br,
    [DI_OP_FUSED_LD8U_MASK_ADD_IMM] = di_h_fused_ld8u_mask_add_imm,
    [DI_OP_FUSED_AND32_VI_CMP_EQ0_BR] = di_h_fused_and32_vi_cmp_eq0_br,
    [DI_OP_FUSED_AND32_VI_CMP_NE0_BR] = di_h_fused_and32_vi_cmp_ne0_br,
    [DI_OP_FUSED_ROTR32_AND32_VI] = di_h_fused_rotr32_and32_vi,
    [DI_OP_FUSED_SHL32_ADD32_V] = di_h_fused_shl32_add32_v,
    [DI_OP_FUSED_LD32BE_ADD32_V] = di_h_fused_ld32be_add32_v,
    [DI_OP_FUSED_LD32BE_MASK_ADD32_V] = di_h_fused_ld32be_mask_add32_v,
    [DI_OP_FUSED_LD32BE_FWIDEN_V] = di_h_fused_ld32be_fwiden_v,
    [DI_OP_FUSED_LD32BE_MASK_FWIDEN_V] = di_h_fused_ld32be_mask_fwiden_v,
    [DI_OP_FUSED_FCUT_ST32BE_MASK_V] = di_h_fused_fcut_st32be_mask_v,
    [DI_OP_FUSED_FCUT_ST32BE_V] = di_h_fused_fcut_st32be_v,
    [DI_OP_FUSED_FMUL32_FADD32_F] = di_h_fused_fmul32_fadd32_f,
    [DI_OP_FUSED_FMUL64_FADD64_F] = di_h_fused_fmul64_fadd64_f,
    [DI_OP_FUSED_SEXT32_SUB64_VI] = di_h_fused_sext32_sub64_vi,
    [DI_OP_FUSED_ADD32_VI_SEXT64] = di_h_fused_add32_vi_sext64,
    [DI_OP_FUSED_ADD32_VV_SEXT64] = di_h_fused_add32_vv_sext64,
    [DI_OP_FUSED_ADD32_INPLACE2] = di_h_fused_add32_inplace2,
    [DI_OP_FUSED_ADD32_INPLACE3] = di_h_fused_add32_inplace3,
    [DI_OP_FUSED_OR_AND32_CMP_NE0_BR] = di_h_fused_or_and32_cmp_ne0_br,
    [DI_OP_FUSED_OR_AND32_CMP_EQ0_BR] = di_h_fused_or_and32_cmp_eq0_br,
    [DI_OP_FUSED_LD32BE_MASK_REG] = di_h_fused_ld32be_mask_reg,
    [DI_OP_FUSED_LD8U_MASK_REG] = di_h_fused_ld8u_mask_reg,
    [DI_OP_FUSED_ADD32_VI_CMP_NE0_POLL_BR] = di_h_fused_add32_vi_cmp_ne0_poll_br,
    [DI_OP_FUSED_ADD32_VI_CMP_NE0_POLL_BR_NOSTOP] = di_h_fused_add32_vi_cmp_ne0_poll_br_nostop,
    [DI_OP_ST32BE_MASK_CHK_A] = di_h_st32be_mask_chk_a,
    [DI_OP_LD8U_CHK] = di_h_ld8u_chk,
    [DI_OP_LD8S_CHK] = di_h_ld8s_chk,
    [DI_OP_LD16BE_U_CHK] = di_h_ld16be_u_chk,
    [DI_OP_LD16BE_S_CHK] = di_h_ld16be_s_chk,
    [DI_OP_LD32BE_CHK] = di_h_ld32be_chk,
    [DI_OP_LD32BE_CHK_A] = di_h_ld32be_chk_a,
    [DI_OP_LD32BE_CHK_P0] = di_h_ld32be_chk_p0,
    [DI_OP_LD32BE_CHK_P1] = di_h_ld32be_chk_p1,
    [DI_OP_LD32BE_CHK_TO_A] = di_h_ld32be_chk_to_a,
    [DI_OP_LD32BE_CHK_P0_TO_A] = di_h_ld32be_chk_p0_to_a,
    [DI_OP_LD32BE_CHK_P1_TO_A] = di_h_ld32be_chk_p1_to_a,
    [DI_OP_LD32BE_CHK_F] = di_h_ld32be_chk_f,
    [DI_OP_LD64BE_CHK] = di_h_ld64be_chk,
    [DI_OP_LD64BE_CHK_F] = di_h_ld64be_chk_f,
    [DI_OP_ST8_DIRTY_V_V] = di_h_st8_dirty_v_v,
    [DI_OP_ST16BE_DIRTY_V_V] = di_h_st16be_dirty_v_v,
    [DI_OP_ST32BE_DIRTY_V_V] = di_h_st32be_dirty_v_v,
    [DI_OP_ST32BE_DIRTY_P0_V] = di_h_st32be_dirty_p0_v,
    [DI_OP_ST32BE_DIRTY_P1_V] = di_h_st32be_dirty_p1_v,
    [DI_OP_ST32BE_DIRTY_V_A] = di_h_st32be_dirty_v_a,
    [DI_OP_ST32BE_DIRTY_P0_A] = di_h_st32be_dirty_p0_a,
    [DI_OP_ST32BE_DIRTY_P1_A] = di_h_st32be_dirty_p1_a,
    [DI_OP_ST32BE_DIRTY_V_F] = di_h_st32be_dirty_v_f,
    [DI_OP_ST64BE_DIRTY_V_V] = di_h_st64be_dirty_v_v,
    [DI_OP_ST64BE_DIRTY_V_F] = di_h_st64be_dirty_v_f,
    [DI_OP_ST8_CHK] = di_h_st8_chk,
    [DI_OP_ST16BE_CHK] = di_h_st16be_chk,
    [DI_OP_ST32BE_CHK] = di_h_st32be_chk,
    [DI_OP_ST32BE_CHK_A] = di_h_st32be_chk_a,
    [DI_OP_ST32BE_CHK_P0_V] = di_h_st32be_chk_p0_v,
    [DI_OP_ST32BE_CHK_P1_V] = di_h_st32be_chk_p1_v,
    [DI_OP_ST32BE_CHK_P0_A] = di_h_st32be_chk_p0_a,
    [DI_OP_ST32BE_CHK_F] = di_h_st32be_chk_f,
    [DI_OP_ST64BE_CHK] = di_h_st64be_chk,
    [DI_OP_ST64BE_CHK_F] = di_h_st64be_chk_f,
    [DI_OP_PUT32_3] = di_h_put32_3,
    [DI_OP_PUT64_3] = di_h_put64_3,
    [DI_OP_MOV_V_TO_P0P1] = di_h_mov_v_to_p0p1,
    [DI_OP_MOV_V_TO_P0_JMP] = di_h_mov_v_to_p0_jmp,
    [DI_OP_MOV_V_TO_P1_JMP] = di_h_mov_v_to_p1_jmp,
    [DI_OP_MOV_P0_LINK_DIRECT] = di_h_mov_p0_link_direct,
    [DI_OP_MOV_P1_LINK_DIRECT] = di_h_mov_p1_link_direct,
    [DI_OP_MOV_P0_LINK_DIRECT_TBL] = di_h_mov_p0_link_direct_tbl,
    [DI_OP_MOV_P1_LINK_DIRECT_TBL] = di_h_mov_p1_link_direct_tbl,
    [DI_OP_POLL_UNCOUNTED_MOV1_JMP] = di_h_poll_uncounted_mov1_jmp,
    [DI_OP_POLL_UNCOUNTED_MOV2_JMP] = di_h_poll_uncounted_mov2_jmp,
    [DI_OP_FUSED_GET32_ST32BE_V] = di_h_fused_get32_st32be_v,
    [DI_OP_FUSED_GET64_FCUT_ST32BE_V] = di_h_fused_get64_fcut_st32be_v,
    [DI_OP_FUSED_GET32_AND32_IMM] = di_h_fused_get32_and32_imm,
    [DI_OP_FUSED_GET32_ADD32_IMM] = di_h_fused_get32_add32_imm,
    [DI_OP_FUSED_LD32BE_2_V] = di_h_fused_ld32be_2_v,
    [DI_OP_FUSED_LD32BE_2_P0] = di_h_fused_ld32be_2_p0,
    [DI_OP_FUSED_ST32BE_2_V] = di_h_fused_st32be_2_v,
    [DI_OP_FUSED_ST32BE_P0_P0] = di_h_fused_st32be_p0_p0,
    [DI_OP_FUSED_CHECK_ADDR32_TABLES_FAST] = di_h_fused_check_addr32_tables_fast,
    [DI_OP_FUSED_SHL32_OR32_V] = di_h_fused_shl32_or32_v,
    [DI_OP_FUSED_SHRU32_AND32_V] = di_h_fused_shru32_and32_v,
    [DI_OP_FUSED_FMUL32_TO_F64] = di_h_fused_fmul32_to_f64,
    [DI_OP_FUSED_FADD32_TO_F64] = di_h_fused_fadd32_to_f64,
    [DI_OP_FUSED_FSUB32_TO_F64] = di_h_fused_fsub32_to_f64,
    [DI_OP_FUSED_GUARD_CMP32_EQ_VI] = di_h_fused_guard_cmp32_eq_vi,
    [DI_OP_FUSED_GUARD_CMP32_NE_VI] = di_h_fused_guard_cmp32_ne_vi,
    [DI_OP_FUSED_AND32_VI_POLL_UNCOUNTED] = di_h_fused_and32_vi_poll_uncounted,
    [DI_OP_FUSED_AND32_AI_POLL_UNCOUNTED] = di_h_fused_and32_ai_poll_uncounted,
    [DI_OP_PUT32_P0] = di_h_put32_p0,
    [DI_OP_PUT32_P1] = di_h_put32_p1,
    [DI_OP_PUT32_IMM2] = di_h_put32_imm2,
    [DI_OP_PUT32_IMM_AND_V] = di_h_put32_imm_and_v,
    [DI_OP_PUT32_AND_64_V] = di_h_put32_and_64_v,
    [DI_OP_PUT64_8] = di_h_put64_8,
    [DI_OP_PUT32_2_JMP] = di_h_put32_2_jmp,
    [DI_OP_PUT32_IMM_LINK_DIRECT] = di_h_put32_imm_link_direct,
    [DI_OP_PUT32_IMM_LINK_DIRECT_TBL] = di_h_put32_imm_link_direct_tbl,
    [DI_OP_FUSED_ADD32_VI_CMP_SLE_BR] = di_h_fused_add32_vi_cmp_sle_br,
    [DI_OP_FUSED_ADD32_VI_CMP_SGT_BR] = di_h_fused_add32_vi_cmp_sgt_br,
    [DI_OP_FUSED_ADD32_VI_CMP_SGE_BR] = di_h_fused_add32_vi_cmp_sge_br,
    [DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR] = di_h_fused_sext32_cmp32_eq_vi_br,
    [DI_OP_FUSED_SEXT32_CMP32_NE_VI_BR] = di_h_fused_sext32_cmp32_ne_vi_br,
    [DI_OP_FUSED_GET32_CMP32_EQ_VI_BR] = di_h_fused_get32_cmp32_eq_vi_br,
    [DI_OP_FUSED_GET32_CMP32_NE_VI_BR] = di_h_fused_get32_cmp32_ne_vi_br,
    [DI_OP_FUSED_GET32_AND32_IMM_CMP_EQ0_BR] = di_h_fused_get32_and32_imm_cmp_eq0_br,
    [DI_OP_FUSED_GET32_AND32_IMM_CMP_NE0_BR] = di_h_fused_get32_and32_imm_cmp_ne0_br,
    [DI_OP_FUSED_GET32_SEXT64] = di_h_fused_get32_sext64,
    [DI_OP_FUSED_SHL32_AND32_V] = di_h_fused_shl32_and32_v,
    [DI_OP_FUSED_GET32_CHECK_ADDR32_FAST] = di_h_fused_get32_check_addr32_fast,
    [DI_OP_FUSED_CHECK_ADDR32_LD32BE] = di_h_fused_check_addr32_ld32be,
    [DI_OP_FUSED_CHECK_ADDR32_LD8U] = di_h_fused_check_addr32_ld8u,
    [DI_OP_FUSED_GET32_CHECK_ADDR32_LD32BE] = di_h_fused_get32_check_addr32_ld32be,
    [DI_OP_FUSED_GET32_CHECK_ADDR32_LD8U] = di_h_fused_get32_check_addr32_ld8u,
    [DI_OP_FUSED_GET32_LD32BE_CHK] = di_h_fused_get32_ld32be_chk,
    [DI_OP_FUSED_GET32_LD8U_CHK] = di_h_fused_get32_ld8u_chk,
    [DI_OP_FUSED_LD8U_CHK_ADD32_VI] = di_h_fused_ld8u_chk_add32_vi,
    [DI_OP_FUSED_LD32BE_CHK_CHASE] = di_h_fused_ld32be_chk_chase,
    [DI_OP_MOV3_VV] = di_h_mov3_vv,
    [DI_OP_MOV4_VV] = di_h_mov4_vv,
    [DI_OP_CONST32_TO_V2] = di_h_const32_to_v2,
    [DI_OP_CONST32_TO_V_LINK_DIRECT] = di_h_const32_to_v_link_direct,
    [DI_OP_CONST32_TO_V_LINK_DIRECT_TBL] = di_h_const32_to_v_link_direct_tbl,
    [DI_OP_MOV_V_TO_V_LINK_DIRECT] = di_h_mov_v_to_v_link_direct,
    [DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL] = di_h_mov_v_to_v_link_direct_tbl,
    [DI_OP_LD64BE_P0_V] = di_h_ld64be_p0_v,
    [DI_OP_ST64BE_P0_V] = di_h_st64be_p0_v,
    [DI_OP_FUSED_LD32BE_4_V] = di_h_fused_ld32be_4_v,
    [DI_OP_FUSED_ST32BE_4_V] = di_h_fused_st32be_4_v,
    [DI_OP_FUSED_FCUT_ST32BE_2_V] = di_h_fused_fcut_st32be_2_v,
    [DI_OP_FUSED_ST8_CHK_ADD32_VI] = di_h_fused_st8_chk_add32_vi,
    [DI_OP_FUSED_LD8U_CHK_ST8_CHK] = di_h_fused_ld8u_chk_st8_chk,
    [DI_OP_CHECK_ADDR32_FAST_V] = di_h_check_addr32_fast_v,
    [DI_OP_CHECK_ADDR32_FAST_P0] = di_h_check_addr32_fast_p0,
    [DI_OP_FUSED_CHECK_ADDR32_TABLES2_V] = di_h_fused_check_addr32_tables2_v,
    [DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0] = di_h_fused_check_addr32_tables2_p0,
    [DI_OP_ST8_CHK_CLEAN] = di_h_st8_chk_clean,
    [DI_OP_ST16BE_CHK_CLEAN] = di_h_st16be_chk_clean,
    [DI_OP_ST32BE_CHK_CLEAN] = di_h_st32be_chk_clean,
    [DI_OP_ST64BE_CHK_CLEAN] = di_h_st64be_chk_clean,
    [DI_OP_MOV_P0_LINK_DIRECT_LIMIT] = di_h_mov_p0_link_direct_limit,
    [DI_OP_MOV_V_TO_V_LINK_DIRECT_LIMIT] = di_h_mov_v_to_v_link_direct_limit,
    [DI_OP_CONST32_TO_V_LINK_DIRECT_LIMIT] = di_h_const32_to_v_link_direct_limit,
    [DI_OP_LINK_CALL_DIRECT_LIMIT] = di_h_link_call_direct_limit,
    [DI_OP_MOV_P0_LINK_CALL_DIRECT_LIMIT] = di_h_mov_p0_link_call_direct_limit,
    [DI_OP_MOV_V_TO_V_LINK_CALL_DIRECT_LIMIT] = di_h_mov_v_to_v_link_call_direct_limit,
    [DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT] = di_h_const32_to_v_link_call_direct_limit,
    [DI_OP_LINK_DIRECT_TBL_LIMIT] = di_h_link_direct_tbl_limit,
    [DI_OP_MOV_P0_LINK_DIRECT_TBL_LIMIT] = di_h_mov_p0_link_direct_tbl_limit,
    [DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL_LIMIT] = di_h_mov_v_to_v_link_direct_tbl_limit,
    [DI_OP_CONST32_TO_V_LINK_DIRECT_TBL_LIMIT] = di_h_const32_to_v_link_direct_tbl_limit,
    [DI_OP_LINK_CALL_DIRECT_TBL_LIMIT] = di_h_link_call_direct_tbl_limit,
    [DI_OP_LINK_RETURN_DIRECT_TBL_LIMIT] = di_h_link_return_direct_tbl_limit,
    [DI_OP_MOV_P0_LINK_RETURN_DIRECT_TBL_LIMIT] = di_h_mov_p0_link_return_direct_tbl_limit,
    [DI_OP_MOV_V_TO_V_LINK_RETURN_DIRECT_TBL_LIMIT] = di_h_mov_v_to_v_link_return_direct_tbl_limit,
    [DI_OP_CONST32_TO_V_LINK_RETURN_DIRECT_TBL_LIMIT] = di_h_const32_to_v_link_return_direct_tbl_limit,
    [DI_OP_HOOK_CALL_RETURN_LIMIT] = di_h_hook_call_return_limit,
    [DI_OP_FUSED_CHECK_ADDR32_TABLES2_V_OFF] = di_h_fused_check_addr32_tables2_v_off,
    [DI_OP_CHECK_TABLES2_V] = di_h_check_tables2_v,
    [DI_OP_CHECK_TABLES2_P0] = di_h_check_tables2_p0,
};

const dragoon_interp_handler_t *dragoon_interp_base_table(void) { return BASE_TABLE; }
uint32_t dragoon_interp_base_op_count(void) { return (uint32_t)DI_OP_BASE_COUNT; }

/* Entry function matching `dragoon_runtime::Enter`. */
#if defined(__x86_64__)
__attribute__((sysv_abi))
#endif
size_t dragoon_interp_enter(uint8_t *state, size_t code, void *out_exit) {
    const uint64_t *pc = (const uint64_t *)(uintptr_t)code;
    const DragoonInterpSetup *setup = (const DragoonInterpSetup *)(uintptr_t)pc[-1];

    DragoonInterpFrame frame;
    frame.setup = setup;
    frame.out_exit = out_exit;

    uint8_t *ram = NULL;
    if (setup->space0_exists && !setup->space0_flat) {
        uint8_t *base = setup->quick_low ? (uint8_t *)(uintptr_t)setup->quick_low
                                         : *(uint8_t **)(state + setup->off_ram0);
        ram = (uint8_t *)((uintptr_t)base - (uintptr_t)setup->space0_ram_bias);
    }

    frame.link_tbl = ((setup->link_kind == 1 && !setup->link_twice) || setup->link_kind == 2)
                         ? *(const uint64_t *const *)(state + setup->link_table_off)
                         : NULL;
    frame.link_start = setup->link_start;
    frame.link_epoch_ptr = setup->link_epoch_ptr;
    frame.link_cache = NULL;
    frame.link_meta = (uint64_t)setup->link_shift | ((uint64_t)setup->link_count << 32);
#ifdef DRAGOON_INTERP_PROFILE
    g_di_prof_enters++;
    if (!g_prof_init) {
        g_prof_init = 1;
        atexit(di_prof_dump);
        uintptr_t base = (uintptr_t)setup->handler_base;
        for (uint32_t i = 0; i < (uint32_t)DI_OP_BASE_COUNT; i++) {
            uintptr_t a = (uintptr_t)BASE_TABLE[i];
            if (a >= base) g_enc_to_op[(a - base) >> 3] = (uint16_t)i;
        }
    }
#endif
    frame.s0_offset_mask = setup->space0_offset_mask;
    frame.s0_check_mask = setup->space0_check_mask;
    frame.s0_check_value = setup->space0_check_value;
    frame.s0_prot_ptr =
        setup->space0_has_protect
            ? s0_tbl_ptr(setup->space0_protect_base, setup->space0_protect_off, state, ram, setup->space0_ram_bias)
            : NULL;
    frame.s0_dirty_ptr =
        setup->space0_has_dirty
            ? s0_tbl_ptr(setup->space0_dirty_base, setup->space0_dirty_off, state, ram, setup->space0_ram_bias)
            : NULL;
    frame.s0_dirty_shift = setup->space0_dirty_shift;
    frame.ras_top = 0;
    frame.ras_len = 0;
    frame.s0_dirty_biased = setup->space0_has_dirty
                                ? ((uintptr_t)frame.s0_dirty_ptr -
                                   (uintptr_t)(setup->space0_check_value >> setup->space0_dirty_shift))
                                : 0u;
    frame.s0_tbl_info = (uint64_t)setup->space0_protect_shift | ((uint64_t)setup->space0_dirty_shift << 8) |
                        ((uint64_t)setup->space0_dirty_beyond << 16) | ((uint64_t)setup->space0_has_protect << 32) |
                        ((uint64_t)setup->space0_has_dirty << 33);

    int64_t cyc = 0;
    if (setup->counts) {
        uint64_t c = di_rd64(state + setup->off_cycles);
        uint64_t d = di_rd64(state + setup->off_deadline);
        cyc = (int64_t)(c - d);
    }

    di_shadow_load(setup, state, frame.vregs);

    uint64_t pin0 = 0, pin1 = 0;
    if (setup->pin_kind[0] == 1) pin0 = (uint64_t)di_rd32(state + setup->pin_off[0]);
    else if (setup->pin_kind[0] == 2) pin0 = di_rd64(state + setup->pin_off[0]);
    if (setup->pin_kind[1] == 1) pin1 = (uint64_t)di_rd32(state + setup->pin_off[1]);
    else if (setup->pin_kind[1] == 2) pin1 = di_rd64(state + setup->pin_off[1]);

    uint64_t first = *pc++;
    const void *table = setup->handler_base;
    dragoon_interp_handler_t h = DRAGOON_INTERP_NEXT_HANDLER(first);
    return (size_t)h(pc, state, ram, cyc, frame.vregs, table, 0, 0.0, pin0, pin1, first);
}
