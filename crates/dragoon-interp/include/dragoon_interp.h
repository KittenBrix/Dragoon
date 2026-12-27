/* Public C ABI for Dragoon's fast threaded interpreter.
 *
 * Downstream emulators may include this header to write profile-selected custom
 * superinstruction handlers in C using the exact same `preserve_none` + `musttail`
 * calling convention as the built-in handlers. */
#ifndef DRAGOON_INTERP_H
#define DRAGOON_INTERP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__clang__) && (defined(__x86_64__) || defined(__aarch64__)) && defined(__has_attribute)
#if __has_attribute(preserve_none)
#define DRAGOON_INTERP_CC __attribute__((preserve_none))
#else
#define DRAGOON_INTERP_CC
#endif
#if __has_attribute(musttail)
#define DRAGOON_INTERP_MUSTTAIL __attribute__((musttail))
#else
#define DRAGOON_INTERP_MUSTTAIL
#endif
#else
#define DRAGOON_INTERP_CC
#define DRAGOON_INTERP_MUSTTAIL
#endif

#if defined(__clang__) || defined(__GNUC__)
#define DRAGOON_INTERP_COLD __attribute__((cold, noinline))
#define DRAGOON_INTERP_LIKELY(x) __builtin_expect(!!(x), 1)
#define DRAGOON_INTERP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define DRAGOON_INTERP_COLD
#define DRAGOON_INTERP_LIKELY(x) (x)
#define DRAGOON_INTERP_UNLIKELY(x) (x)
#endif

#if defined(__APPLE__)
#define DRAGOON_INTERP_SECTION __attribute__((section("__TEXT,__dragoon_interp,regular,pure_instructions"), aligned(8)))
#elif defined(_WIN32)
#define DRAGOON_INTERP_SECTION __attribute__((section(".di$a"), aligned(8)))
#else
#define DRAGOON_INTERP_SECTION __attribute__((section("dragoon_interp"), aligned(8)))
#endif

/* Convenience macro for defining emulator custom superinstruction handlers in the same
 * contiguous 8-byte-aligned code section as built-in handlers. */
#define DRAGOON_INTERP_HANDLER(name)                                                                                   \
    DRAGOON_INTERP_CC DRAGOON_INTERP_SECTION uint64_t name(DRAGOON_INTERP_PARAMS)

/* Forward-declare a built-in handler exported by Dragoon for direct tail-call chaining. */
#define DRAGOON_INTERP_DECL_HANDLER(name) extern DRAGOON_INTERP_CC uint64_t di_h_##name(DRAGOON_INTERP_PARAMS)

/* Direct tail-call chain to a known next handler without an indirect jump or dispatch lookup. */
#define DRAGOON_INTERP_CHAIN_TO(target_fn)                                                                             \
    do {                                                                                                               \
        const uint64_t *_di_npc = pc;                                                                                  \
        uint64_t _di_ni = *_di_npc++;                                                                                  \
        DRAGOON_INTERP_MUSTTAIL return (target_fn)(DRAGOON_INTERP_ARGS(_di_npc, _di_ni));                              \
    } while (0)

/* Maximum opcodes in a dispatch table (built-in + emulator custom superinstructions). */
#define DRAGOON_INTERP_MAX_OPS 1024u

/* Number of inline scalar virtual register slots in DragoonInterpFrame. */
#define DRAGOON_INTERP_VREGS 256u
/* Number of inline 128-bit vector register slots in DragoonInterpFrame. */
#define DRAGOON_INTERP_VEC_REGS 64u

/* Handler function signature. All hot state stays in CPU registers across tail calls. */
typedef uint64_t (*dragoon_interp_handler_t)(
    const uint64_t *pc,
    uint8_t *state,
    uint8_t *ram,
    int64_t cyc,
    uint64_t *vregs,
    const void *table,
    uint64_t acc_i,
    double acc_f,
    uint64_t pin0,
    uint64_t pin1,
    uint64_t insn
) DRAGOON_INTERP_CC;

/* Parameter list and forwarding arguments for handler definitions. */
#define DRAGOON_INTERP_PARAMS                                                                                          \
    const uint64_t *pc, uint8_t *state, uint8_t *ram, int64_t cyc, uint64_t *vregs, const void *table, uint64_t acc_i, \
        double acc_f, uint64_t pin0, uint64_t pin1, uint64_t insn

#define DRAGOON_INTERP_ARGS(next_pc, next_insn)                                                                        \
    (next_pc), state, ram, cyc, vregs, table, acc_i, acc_f, pin0, pin1, (next_insn)

/* One-load computed dispatch: the low 16 bits of each instruction word store
 * `(handler_addr - handler_base) >> 3`, eliminating the dependent dispatch-table load. */
#define DRAGOON_INTERP_NEXT_HANDLER(insn_word)                                                                         \
    ((dragoon_interp_handler_t)((const uint8_t *)table + ((uintptr_t)(uint16_t)(insn_word) << 3)))

/* Tail-call dispatch to the instruction at `next_pc`. */
#define DRAGOON_INTERP_DISPATCH(next_pc)                                                                               \
    do {                                                                                                               \
        const uint64_t *_di_npc = (next_pc);                                                                           \
        uint64_t _di_ni = *_di_npc++;                                                                                  \
        dragoon_interp_handler_t _di_nh = DRAGOON_INTERP_NEXT_HANDLER(_di_ni);                                         \
        DRAGOON_INTERP_MUSTTAIL return _di_nh(DRAGOON_INTERP_ARGS(_di_npc, _di_ni));                                   \
    } while (0)

#define DRAGOON_INTERP_NEXT() DRAGOON_INTERP_DISPATCH(pc)

/* Split conditional dispatch: keeps separate indirect jump sites for taken vs fallthrough
 * so the CPU's indirect branch predictor tracks each path independently instead of merging via cmov. */
#if defined(__clang__) || defined(__GNUC__)
#define DRAGOON_INTERP_DISPATCH_TAG(next_pc, tag)                                                                      \
    do {                                                                                                               \
        const uint64_t *_di_npc = (next_pc);                                                                           \
        uint64_t _di_ni = *_di_npc++;                                                                                  \
        dragoon_interp_handler_t _di_nh = DRAGOON_INTERP_NEXT_HANDLER(_di_ni);                                         \
        __asm__ volatile(tag : "+r"(_di_nh));                                                                          \
        DRAGOON_INTERP_MUSTTAIL return _di_nh(DRAGOON_INTERP_ARGS(_di_npc, _di_ni));                                   \
    } while (0)
#define DRAGOON_INTERP_BRANCH(cond, delta)                                                                             \
    do {                                                                                                               \
        if (cond) {                                                                                                    \
            DRAGOON_INTERP_DISPATCH_TAG(pc + (delta), "/*di_t*/");                                                     \
        } else {                                                                                                       \
            DRAGOON_INTERP_DISPATCH_TAG(pc, "/*di_f*/");                                                               \
        }                                                                                                              \
    } while (0)
#else
#define DRAGOON_INTERP_BRANCH(cond, delta)                                                                             \
    do {                                                                                                               \
        if (cond) {                                                                                                    \
            DRAGOON_INTERP_DISPATCH(pc + (delta));                                                                     \
        } else {                                                                                                       \
            DRAGOON_INTERP_NEXT();                                                                                     \
        }                                                                                                              \
    } while (0)
#endif

/* Instruction word decoding helpers (64-bit word: [15:0]=op, [23:16]=a, [31:24]=b, [63:32]=imm). */
static inline uint16_t di_op(uint64_t insn) { return (uint16_t)insn; }
static inline uint8_t di_a(uint64_t insn) { return (uint8_t)(insn >> 16); }
static inline uint8_t di_b(uint64_t insn) { return (uint8_t)(insn >> 24); }
static inline uint8_t di_c(uint64_t insn) { return (uint8_t)(insn >> 32); }
static inline uint8_t di_d(uint64_t insn) { return (uint8_t)(insn >> 40); }
static inline int32_t di_imm32(uint64_t insn) { return (int32_t)(uint32_t)(insn >> 32); }
static inline uint32_t di_uimm32(uint64_t insn) { return (uint32_t)(insn >> 32); }
static inline int16_t di_lo16(uint64_t insn) { return (int16_t)(uint16_t)(insn >> 32); }
static inline int16_t di_hi16(uint64_t insn) { return (int16_t)(uint16_t)(insn >> 48); }
static inline uint16_t di_ulo16(uint64_t insn) { return (uint16_t)(insn >> 32); }
static inline uint16_t di_uhi16(uint64_t insn) { return (uint16_t)(insn >> 48); }

/* Bit-preserving float <-> integer conversions (never quiet signaling NaNs). */
static inline uint64_t di_f64_to_u64(double d) {
    uint64_t u;
    __builtin_memcpy(&u, &d, 8);
    return u;
}
static inline double di_u64_to_f64(uint64_t u) {
    double d;
    __builtin_memcpy(&d, &u, 8);
    return d;
}
static inline uint32_t di_f32_to_u32(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}
static inline float di_u32_to_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
static inline float di_acc_f32(double acc_f) { return di_u32_to_f32((uint32_t)di_f64_to_u64(acc_f)); }
static inline double di_from_f32(float f) { return di_u64_to_f64((uint64_t)di_f32_to_u32(f)); }
static inline float di_rd_f32(const uint64_t *slot) {
    float f;
    __builtin_memcpy(&f, slot, 4);
    return f;
}
static inline double di_rd_f64(const uint64_t *slot) {
    double d;
    __builtin_memcpy(&d, slot, 8);
    return d;
}
static inline void di_wr_f64(uint64_t *slot, double d) { __builtin_memcpy(slot, &d, 8); }

/* Unaligned host memory helpers. */
static inline uint16_t di_rd16(const uint8_t *p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}
static inline uint32_t di_rd32(const uint8_t *p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}
static inline uint64_t di_rd64(const uint8_t *p) {
    uint64_t v;
    __builtin_memcpy(&v, p, 8);
    return v;
}
static inline void di_wr16(uint8_t *p, uint16_t v) { __builtin_memcpy(p, &v, 2); }
static inline void di_wr32(uint8_t *p, uint32_t v) { __builtin_memcpy(p, &v, 4); }
static inline void di_wr64(uint8_t *p, uint64_t v) { __builtin_memcpy(p, &v, 8); }

static inline uint16_t di_bswap16(uint16_t v) { return __builtin_bswap16(v); }
static inline uint32_t di_bswap32(uint32_t v) { return __builtin_bswap32(v); }
static inline uint64_t di_bswap64(uint64_t v) { return __builtin_bswap64(v); }

/* Value location tags used in cold exit/sync/call descriptors. */
typedef enum DragoonInterpLocKind {
    DI_LOC_VREG = 0,
    DI_LOC_ACC_I = 1,
    DI_LOC_ACC_F = 2,
    DI_LOC_PIN0 = 3,
    DI_LOC_PIN1 = 4,
    DI_LOC_CONST = 5,
    DI_LOC_VEC = 6,
    DI_LOC_NONE = 7,
    DI_LOC_EVAL = 8,
} DragoonInterpLocKind;

/* One guest register write in a cold exit/sync map. */
typedef struct DragoonInterpRegWrite {
    uint32_t state_off; /* byte offset in guest state */
    uint8_t reg_ty;     /* 0=I1, 1=I32, 2=I64, 3=V128 */
    uint8_t loc_kind;   /* DragoonInterpLocKind */
    uint16_t slot;      /* vreg/vec slot or constant index */
    uint8_t pin_idx;    /* 0=not pinned, 1=pin0, 2=pin1 */
    uint8_t _pad[3];
} DragoonInterpRegWrite;

/* Space descriptor (mirrors dragoon_ir::guest::Space). */
typedef struct DragoonInterpSpace {
    int32_t base_off; /* byte offset of space base pointer in state, or INT32_MIN if flat */
    uint8_t addr64;
    uint8_t host_words;
    uint8_t unaligned;
    uint8_t guarded;
    uint8_t flat;
    uint8_t has_protect;
    uint8_t protect_base; /* 0=State, 1=Memory, 2=Zero */
    uint8_t protect_shift;
    int32_t protect_off;
    uint8_t has_dirty;
    uint8_t dirty_base; /* 0=State, 1=Memory, 2=Zero */
    uint8_t dirty_shift;
    uint16_t dirty_beyond;
    int32_t dirty_off;
    uint64_t check_mask;
    uint64_t check_value;
    uint64_t offset_mask;
    uint64_t ram_bias; /* subtracted from base_ptr for space 0 */
} DragoonInterpSpace;

/* Contiguous run of shadowed scalar guest registers stored directly in frame.vregs[vreg_start..]. */
typedef struct DragoonShadowRun {
    uint32_t state_off;
    uint16_t vreg_start;
    uint16_t count;
    uint8_t ty; /* 0=I1, 1=I32, 2=I64 */
    uint8_t _pad[3];
} DragoonShadowRun;

/* Per-compiler setup shared by all regions compiled by it (accessed via pc[-1] on entry). */
typedef struct DragoonInterpSetup {
    int32_t off_cycles;
    int32_t off_deadline;
    int32_t off_pc;
    int32_t off_next;
    int32_t off_stop;
    int32_t off_ram0;
    uint8_t counts;
    uint8_t has_stop;
    uint8_t has_limit;
    uint8_t nan_rule; /* 0=First, 1=Signaling */
    uint8_t pin_kind[2]; /* 0=none, 1=I32, 2=I64 */
    uint32_t pin_off[2];
    uint8_t link_kind; /* 0=none, 1=Direct, 2=Hashed */
    uint8_t link_shift;
    uint8_t link_bits;
    uint8_t link_twice;
    int32_t link_table_off;
    uint64_t link_start;
    uint32_t link_count;
    uint8_t space0_exists;
    uint8_t space0_flat;
    uint8_t space0_host_words;
    uint8_t space0_has_protect;
    uint8_t space0_protect_base;
    uint8_t space0_protect_shift;
    uint8_t space0_has_dirty;
    uint8_t space0_dirty_base;
    uint8_t space0_dirty_shift;
    uint8_t _pad0_b;
    uint16_t space0_dirty_beyond;
    int32_t space0_protect_off;
    int32_t space0_dirty_off;
    uint32_t _pad0_c;
    uint64_t space0_ram_bias;
    uint64_t space0_offset_mask;
    uint64_t space0_check_mask;
    uint64_t space0_check_value;
    void *load_fn;
    void *store_fn;
    const void *const *helper_fns;
    uint32_t helper_count;
    void *fast_store_fn;
    uintptr_t fast_store_user;
    uint8_t has_pipe;
    uint8_t leave_on_fault;
    uint8_t _pad1[2];
    uint32_t quick_low;
    uint64_t pipe_mask;
    uint64_t pipe_value;
    int32_t pipe_cur_off;
    int32_t pipe_end_off;
    uint8_t has_fast_window;
    uint8_t _pad2[3];
    uint32_t fw_base;
    uint32_t fw_len;
    int32_t fw_host_offset;
    const DragoonInterpSpace *spaces;
    uint32_t space_count;
    const void *handler_base;
    const dragoon_interp_handler_t *table;
    const uint64_t *link_epoch_ptr;
    const DragoonShadowRun *shadow_runs;
    uint32_t shadow_run_count;
    uint32_t shadow_reg_count;
} DragoonInterpSetup;

/* Return-address stack entry for fast predicted guest returns (`Layout::limit()`). */
typedef struct DragoonRasEntry {
    uint64_t pc;
    const uint64_t *ret_slot;
} DragoonRasEntry;

#define DRAGOON_INTERP_RAS_SIZE 32u

/* Stack-allocated execution frame; `vregs` passed to handlers points to `frame.vregs[0]`.
 * Pre-resolved Space-0 masks/table pointers sit directly below `vregs[0]` for single-load access. */
typedef struct DragoonInterpFrame {
    const DragoonInterpSetup *setup;
    void *out_exit;
    const uint64_t *link_tbl;
    uint64_t link_start;
    const uint64_t *link_epoch_ptr;
    void *link_cache;
    uint64_t link_meta; /* [7:0]=link_shift, [63:32]=link_count */
    uint64_t s0_offset_mask;
    uint64_t s0_check_mask;
    uint64_t s0_check_value;
    uint8_t *s0_prot_ptr;
    uint8_t *s0_dirty_ptr;
    uintptr_t s0_dirty_biased; /* (uintptr_t)s0_dirty_ptr - (s0_check_value >> s0_dirty_shift) */
    uint8_t s0_dirty_shift;    /* dedicated byte for fast dirty/checked store handlers */
    uint8_t ras_top;           /* next slot to write in `ras[]` (0..31) */
    uint8_t ras_len;           /* valid entries in `ras[]` (0..32) */
    uint8_t _s0_pad[5];
    uint64_t s0_tbl_info; /* [7:0]=prot_shift, [15:8]=dirty_shift, [31:16]=dirty_beyond, [32]=has_prot, [33]=has_dirty */
    uint64_t vregs[DRAGOON_INTERP_VREGS];
    /* 16-byte aligned inline vector slots. */
    uint8_t vecs[DRAGOON_INTERP_VEC_REGS * 16];
    /* Return-address stack (pushed by Leave::Call, popped by Leave::Return). */
    DragoonRasEntry ras[DRAGOON_INTERP_RAS_SIZE];
} DragoonInterpFrame;

static inline DragoonInterpFrame *di_frame(uint64_t *vregs) {
    return (DragoonInterpFrame *)((uint8_t *)vregs - offsetof(DragoonInterpFrame, vregs));
}

static inline uint8_t *di_vec_ptr(uint64_t *vregs, uint8_t slot) {
    return di_frame(vregs)->vecs + ((size_t)slot * 16u);
}

/* Built-in handler table and entry function. */
const dragoon_interp_handler_t *dragoon_interp_base_table(void);
uint32_t dragoon_interp_base_op_count(void);

#ifdef __cplusplus
}
#endif

#endif /* DRAGOON_INTERP_H */
