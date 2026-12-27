/* Cold helpers for Dragoon's threaded interpreter:
 * exits, slow memory paths, helpers, CAS, checks, exact FP edge cases, and V128 vectors. */

#include "ops.h"
#include <math.h>
#include <string.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

typedef struct DragoonLoaded {
    uint64_t value;
    uint64_t leave;
} DragoonLoaded;

typedef DragoonLoaded (*di_load_fn_t)(uint8_t *state, const void *exit, uint64_t addr);
typedef uint64_t (*di_store_fn_t)(uint8_t *state, const void *exit, uint64_t addr, uint64_t val);
typedef uint64_t (*di_fast_store_fn_t)(uintptr_t user, uint64_t addr, uint64_t val, uint32_t acc);
typedef uint64_t (*di_helper_fn_t)(uint8_t *state, const void *exit, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);

/* ---- Value reading/writing helpers ---- */

static inline uint64_t read_loc_scalar_eval(
    uint8_t kind, uint16_t slot, uint64_t *vregs, uint64_t acc_i, double acc_f, uint64_t pin0, uint64_t pin1,
    const uint64_t *consts, const uint64_t *evals) {
    switch (kind) {
    case DI_LOC_VREG: return vregs[slot];
    case DI_LOC_ACC_I: return acc_i;
    case DI_LOC_ACC_F: return di_f64_to_u64(acc_f);
    case DI_LOC_PIN0: return pin0;
    case DI_LOC_PIN1: return pin1;
    case DI_LOC_CONST: return consts[slot];
    case DI_LOC_EVAL: return evals[slot];
    default: return 0;
    }
}

static inline uint64_t read_loc_scalar(
    uint8_t kind, uint16_t slot, uint64_t *vregs, uint64_t acc_i, double acc_f, uint64_t pin0, uint64_t pin1,
    const uint64_t *consts) {
    return read_loc_scalar_eval(kind, slot, vregs, acc_i, acc_f, pin0, pin1, consts, NULL);
}

static void eval_cold_temps(
    const DragoonColdExit *cold, uint64_t *vregs, uint64_t acc_i, double acc_f, uint64_t pin0, uint64_t pin1,
    uint64_t *out) {
    for (uint32_t i = 0; i < cold->eval_count; i++) {
        const DragoonColdEval *e = &cold->evals[i];
        uint64_t a = read_loc_scalar_eval(e->a_kind, e->a_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts, out);
        uint64_t b = (e->b_kind != DI_LOC_NONE)
                         ? read_loc_scalar_eval(e->b_kind, e->b_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts, out)
                         : 0;
        uint64_t r = 0;
        switch (e->kind) {
        case 0: /* ZExt */
            r = a;
            break;
        case 1: /* SExt: 0=I1->I32, 1=I1->I64, 2=I32->I64 */
            if (e->flags == 0) r = (uint32_t)(-(int32_t)(a & 1u));
            else if (e->flags == 1) r = (uint64_t)(-(int64_t)(a & 1u));
            else r = (uint64_t)(int64_t)(int32_t)a;
            break;
        case 2: /* Trunc: 0=to I1, 1=to I32 */
            r = (e->flags == 0) ? (a & 1u) : (uint64_t)(uint32_t)a;
            break;
        case 3: /* FToF: 0=32->64, 1=64->32 */
            if (e->flags == 0) {
                uint32_t ua = (uint32_t)a;
                r = ((ua & 0x7fffffffu) > 0x7f800000u) ? di_ftof_nan(0, ua) : di_f64_to_u64((double)di_u32_to_f32(ua));
            } else {
                r = ((a & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) ? di_ftof_nan(1, a)
                                                                          : (uint64_t)di_f32_to_u32((float)di_u64_to_f64(a));
            }
            break;
        case 4: /* FWiden */
            r = di_fwiden_exact((uint32_t)a);
            break;
        case 5: /* FCut */
            r = (uint64_t)di_fcut_exact(a);
            break;
        case 6: /* SToF */
            if (e->flags == 0) r = di_f32_to_u32((float)(int32_t)a);
            else if (e->flags == 1) r = di_f32_to_u32((float)(int64_t)a);
            else if (e->flags == 2) r = di_f64_to_u64((double)(int32_t)a);
            else r = di_f64_to_u64((double)(int64_t)a);
            break;
        case 7: /* FToS */
            r = di_ftos_exact(e->flags & 1u, (e->flags >> 1) & 1u, a);
            break;
        case 8: /* UnInt */
            switch (e->flags) {
            case 0: r = ((uint32_t)a == 0) ? 32u : (uint32_t)__builtin_clz((uint32_t)a); break;
            case 1: r = (a == 0) ? 64u : (uint64_t)__builtin_clzll(a); break;
            case 2: r = (uint32_t)(int32_t)(int8_t)a; break;
            case 3: r = (uint32_t)(int32_t)(int16_t)a; break;
            case 4: r = (uint64_t)(int64_t)(int8_t)a; break;
            default: r = (uint64_t)(int64_t)(int16_t)a; break;
            }
            break;
        case 9: { /* Bin32 */
            uint32_t x = (uint32_t)a, y = (uint32_t)b;
            switch (e->flags) {
            case 0: r = (uint32_t)(x + y); break;
            case 1: r = (uint32_t)(x - y); break;
            case 2: r = (uint32_t)(x * y); break;
            case 3: r = x & y; break;
            case 4: r = x | y; break;
            case 5: r = x ^ y; break;
            case 6: r = x << (y & 31u); break;
            case 7: r = (uint32_t)((int32_t)x >> (y & 31u)); break;
            case 8: r = x >> (y & 31u); break;
            default: {
                uint32_t s = y & 31u;
                r = (s == 0) ? x : ((x >> s) | (x << (32u - s)));
                break;
            }
            }
            break;
        }
        case 10: { /* Bin64 */
            switch (e->flags) {
            case 0: r = a + b; break;
            case 1: r = a - b; break;
            case 2: r = a * b; break;
            case 3: r = a & b; break;
            case 4: r = a | b; break;
            case 5: r = a ^ b; break;
            case 6: r = a << (b & 63u); break;
            case 7: r = (uint64_t)((int64_t)a >> (b & 63u)); break;
            case 8: r = a >> (b & 63u); break;
            default: {
                uint32_t s = (uint32_t)b & 63u;
                r = (s == 0) ? a : ((a >> s) | (a << (64u - s)));
                break;
            }
            }
            break;
        }
        case 11: { /* Cmp32 */
            uint32_t x = (uint32_t)a, y = (uint32_t)b;
            float fx = di_u32_to_f32(x), fy = di_u32_to_f32(y);
            switch (e->flags) {
            case 0: r = x == y; break;
            case 1: r = x != y; break;
            case 2: r = (int32_t)x < (int32_t)y; break;
            case 3: r = (int32_t)x <= (int32_t)y; break;
            case 4: r = x < y; break;
            case 5: r = x <= y; break;
            case 6: r = fx == fy; break;
            case 7: r = fx < fy; break;
            case 8: r = fx <= fy; break;
            default: r = ((x & 0x7fffffffu) > 0x7f800000u) || ((y & 0x7fffffffu) > 0x7f800000u); break;
            }
            break;
        }
        case 12: { /* Cmp64 */
            double fx = di_u64_to_f64(a), fy = di_u64_to_f64(b);
            switch (e->flags) {
            case 0: r = a == b; break;
            case 1: r = a != b; break;
            case 2: r = (int64_t)a < (int64_t)b; break;
            case 3: r = (int64_t)a <= (int64_t)b; break;
            case 4: r = a < b; break;
            case 5: r = a <= b; break;
            case 6: r = fx == fy; break;
            case 7: r = fx < fy; break;
            case 8: r = fx <= fy; break;
            default: r = ((a & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) ||
                         ((b & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL);
                     break;
            }
            break;
        }
        case 13: { /* Select */
            uint64_t c = read_loc_scalar_eval(e->c_kind, e->c_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts, out);
            r = (a & 1u) ? b : c;
            break;
        }
        default: break;
        }
        out[i] = r;
    }
}

static inline const uint8_t *read_loc_vec(uint8_t kind, uint16_t slot, uint64_t *vregs, const uint8_t *vec_consts) {
    if (kind == DI_LOC_CONST) return vec_consts + ((size_t)slot * 16u);
    return di_vec_ptr(vregs, (uint8_t)slot);
}

static inline void flush_pins_to_state(const DragoonInterpSetup *setup, uint8_t *state, uint64_t pin0, uint64_t pin1) {
    uint64_t pins[2] = { pin0, pin1 };
    for (int i = 0; i < 2; i++) {
        if (setup->pin_kind[i] == 1) {
            di_wr32(state + setup->pin_off[i], (uint32_t)pins[i]);
        } else if (setup->pin_kind[i] == 2) {
            di_wr64(state + setup->pin_off[i], pins[i]);
        }
    }
}

static inline void reload_pins_from_state(const DragoonInterpSetup *setup, const uint8_t *state, uint64_t *pin0, uint64_t *pin1) {
    uint64_t *pins[2] = { pin0, pin1 };
    for (int i = 0; i < 2; i++) {
        if (setup->pin_kind[i] == 1) {
            *pins[i] = (uint64_t)di_rd32(state + setup->pin_off[i]);
        } else if (setup->pin_kind[i] == 2) {
            *pins[i] = di_rd64(state + setup->pin_off[i]);
        }
    }
}

static void flush_writes_to_state(
    uint8_t *state, uint64_t *vregs, uint64_t acc_i, double acc_f, uint64_t pin0, uint64_t pin1,
    const DragoonColdExit *cold, const uint64_t *evals) {
    for (uint32_t i = 0; i < cold->write_count; i++) {
        const DragoonInterpRegWrite *w = &cold->writes[i];
        uint8_t *dst = state + w->state_off;
        if (w->reg_ty == 3) {
            const uint8_t *src = read_loc_vec(w->loc_kind, w->slot, vregs, cold->vec_consts);
            __builtin_memcpy(dst, src, 16);
        } else {
            uint64_t val =
                read_loc_scalar_eval(w->loc_kind, w->slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts, evals);
            if (w->reg_ty == 0) {
                *dst = (uint8_t)(val & 1u);
            } else if (w->reg_ty == 1) {
                di_wr32(dst, (uint32_t)val);
            } else {
                di_wr64(dst, val);
            }
        }
    }
}

static void flush_state_for_exit(
    const DragoonInterpSetup *setup, uint8_t *state, int64_t cyc, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold) {
    uint64_t eval_vals[256];
    if (cold->eval_count > 0) {
        eval_cold_temps(cold, vregs, acc_i, acc_f, pin0, pin1, eval_vals);
    }
    di_shadow_store(setup, state, vregs);
    flush_pins_to_state(setup, state, pin0, pin1);
    flush_writes_to_state(state, vregs, acc_i, acc_f, pin0, pin1, cold, eval_vals);
    if (setup->counts) {
        uint64_t deadline = di_rd64(state + setup->off_deadline);
        di_wr64(state + setup->off_cycles, (uint64_t)cyc + deadline);
    }
    if (cold->pc_loc_kind != DI_LOC_NONE) {
        uint64_t pc_val =
            read_loc_scalar_eval(cold->pc_loc_kind, cold->pc_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts, eval_vals);
        di_wr64(state + setup->off_pc, pc_val);
    }
    if (cold->next_loc_kind != DI_LOC_NONE) {
        uint64_t next_val = read_loc_scalar_eval(
            cold->next_loc_kind, cold->next_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts, eval_vals);
        di_wr64(state + setup->off_next, next_val);
    }
}

#ifdef DRAGOON_INTERP_PROFILE
extern uint64_t g_di_prof_cold_exits;
extern uint64_t g_di_prof_calls;
#endif

DRAGOON_INTERP_COLD uint64_t di_cold_exit(
    uint8_t *state, int64_t cyc, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold) {
#ifdef DRAGOON_INTERP_PROFILE
    g_di_prof_cold_exits++;
#endif
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    flush_state_for_exit(setup, state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
    return (uint64_t)(uintptr_t)cold->runtime_exit;
}

DRAGOON_INTERP_COLD uint64_t di_hook_cold_exit(
    const DragoonInterpSetup *setup, uint8_t *state, uint64_t *vregs, uint64_t pin0, uint64_t pin1,
    uint64_t target_pc, int write_pc, const void *runtime_exit) {
#ifdef DRAGOON_INTERP_PROFILE
    g_di_prof_cold_exits++;
#endif
    di_shadow_store(setup, state, vregs);
    flush_pins_to_state(setup, state, pin0, pin1);
    if (write_pc) {
        di_wr64(state + setup->off_pc, target_pc);
    }
    return (uint64_t)(uintptr_t)runtime_exit;
}

DRAGOON_INTERP_COLD void di_sync_cold(
    uint8_t *state, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t *pin0, uint64_t *pin1, const DragoonColdExit *cold) {
    uint64_t new_p0 = *pin0;
    uint64_t new_p1 = *pin1;
    uint64_t old_p0 = new_p0;
    uint64_t old_p1 = new_p1;
    for (uint32_t i = 0; i < cold->write_count; i++) {
        const DragoonInterpRegWrite *w = &cold->writes[i];
        uint8_t *dst = state + w->state_off;
        if (w->reg_ty == 3) {
            const uint8_t *src = read_loc_vec(w->loc_kind, w->slot, vregs, cold->vec_consts);
            __builtin_memcpy(dst, src, 16);
        } else {
            uint64_t val = read_loc_scalar(w->loc_kind, w->slot, vregs, acc_i, acc_f, old_p0, old_p1, cold->consts);
            if (w->pin_idx == 1) {
                new_p0 = (w->reg_ty == 1) ? (uint64_t)(uint32_t)val : val;
            } else if (w->pin_idx == 2) {
                new_p1 = (w->reg_ty == 1) ? (uint64_t)(uint32_t)val : val;
            }
            if (w->reg_ty == 0) {
                *dst = (uint8_t)(val & 1u);
            } else if (w->reg_ty == 1) {
                di_wr32(dst, (uint32_t)val);
            } else {
                di_wr64(dst, val);
            }
        }
    }
    *pin0 = new_p0;
    *pin1 = new_p1;
}

/* ---- Space / memory helpers ---- */

static inline uint8_t *space_base_ptr(const DragoonInterpSetup *setup, const DragoonInterpSpace *sp, uint8_t *state, uint8_t *ram, uint8_t space_id) {
    if (sp->flat) return (uint8_t *)0;
    if (space_id == 0) return (uint8_t *)((uintptr_t)ram + sp->ram_bias);
    return *(uint8_t **)(state + sp->base_off);
}

static inline uint8_t *table_base_ptr(uint8_t base_kind, int32_t offset, uint8_t *state, uint8_t *mem) {
    if (base_kind == 0) return state + offset;
    if (base_kind == 1) return mem + offset;
    return (uint8_t *)(intptr_t)offset;
}

static inline uint64_t read_plain_mem(const uint8_t *mem, const DragoonInterpSpace *sp, uint64_t at, uint8_t bytes, uint8_t big) {
    if (sp->host_words) {
        switch (bytes) {
        case 1: return mem[at ^ 3u];
        case 2: {
            uint16_t v = di_rd16(mem + (at ^ 2u));
            return big ? v : di_bswap16(v);
        }
        case 4: {
            uint32_t v = di_rd32(mem + at);
            return big ? v : di_bswap32(v);
        }
        case 8: {
            uint32_t w0 = di_rd32(mem + at);
            uint32_t w1 = di_rd32(mem + at + 4u);
            if (big) return ((uint64_t)w0 << 32) | (uint64_t)w1;
            return ((uint64_t)di_bswap32(w1) << 32) | (uint64_t)di_bswap32(w0);
        }
        default: return 0;
        }
    }
    const uint8_t *p = mem + at;
    switch (bytes) {
    case 1: return *p;
    case 2: {
        uint16_t v = di_rd16(p);
        return big ? di_bswap16(v) : v;
    }
    case 4: {
        uint32_t v = di_rd32(p);
        return big ? di_bswap32(v) : v;
    }
    case 8: {
        uint64_t v = di_rd64(p);
        return big ? di_bswap64(v) : v;
    }
    default: return 0;
    }
}

static inline void write_plain_mem(uint8_t *mem, const DragoonInterpSpace *sp, uint64_t at, uint8_t bytes, uint8_t big, uint64_t val) {
    if (sp->host_words) {
        switch (bytes) {
        case 1: mem[at ^ 3u] = (uint8_t)val; return;
        case 2: di_wr16(mem + (at ^ 2u), big ? (uint16_t)val : di_bswap16((uint16_t)val)); return;
        case 4: di_wr32(mem + at, big ? (uint32_t)val : di_bswap32((uint32_t)val)); return;
        case 8:
            if (big) {
                di_wr32(mem + at, (uint32_t)(val >> 32));
                di_wr32(mem + at + 4u, (uint32_t)val);
            } else {
                di_wr32(mem + at, di_bswap32((uint32_t)val));
                di_wr32(mem + at + 4u, di_bswap32((uint32_t)(val >> 32)));
            }
            return;
        default: return;
        }
    }
    uint8_t *p = mem + at;
    switch (bytes) {
    case 1: *p = (uint8_t)val; return;
    case 2: di_wr16(p, big ? di_bswap16((uint16_t)val) : (uint16_t)val); return;
    case 4: di_wr32(p, big ? di_bswap32((uint32_t)val) : (uint32_t)val); return;
    case 8: di_wr64(p, big ? di_bswap64(val) : val); return;
    default: return;
    }
}

static inline void mark_dirty_range(const DragoonInterpSpace *sp, uint8_t *state, uint8_t *mem, uint64_t at, uint8_t bytes) {
    if (!sp->has_dirty) return;
    uint8_t *dirty = table_base_ptr(sp->dirty_base, sp->dirty_off, state, mem);
    uint8_t align = sp->unaligned ? 1u : bytes;
    int32_t end = ((int32_t)bytes <= (int32_t)align) ? 0 : ((int32_t)bytes - 1 - (int32_t)sp->dirty_beyond);
    if (end < 0) end = 0;
    uint64_t step = 1ULL << sp->dirty_shift;
    for (int32_t o = 0; o < end; o += (int32_t)step) {
        dirty[(at + (uint64_t)o) >> sp->dirty_shift] = 1;
    }
    dirty[(at + (uint64_t)end) >> sp->dirty_shift] = 1;
}

static inline int is_protected_range(const DragoonInterpSpace *sp, uint8_t *state, uint8_t *mem, uint64_t at, uint8_t bytes) {
    if (!sp->has_protect) return 0;
    uint8_t *prot = table_base_ptr(sp->protect_base, sp->protect_off, state, mem);
    uint64_t first = at >> sp->protect_shift;
    uint64_t last = (at + (uint64_t)bytes - 1u) >> sp->protect_shift;
    for (uint64_t e = first; e <= last; e++) {
        if (prot[e] != 0) return 1;
    }
    return 0;
}

static inline uint64_t extend_loaded(uint64_t raw, uint8_t bytes, uint8_t signed_ext, uint8_t dst_ty) {
    uint32_t shift = 64u - (uint32_t)bytes * 8u;
    uint64_t x = signed_ext ? (uint64_t)((int64_t)(raw << shift) >> shift) : raw;
    if (dst_ty == 1) x = (uint32_t)x;
    else if (dst_ty == 0) x &= 1u;
    return x;
}

static inline void write_dst_scalar(uint8_t loc_kind, uint16_t slot, uint64_t val, uint64_t *vregs, uint64_t *acc_i, double *acc_f, uint64_t *pin0, uint64_t *pin1) {
    *acc_i = val;
    switch (loc_kind) {
    case DI_LOC_VREG: vregs[slot] = val; break;
    case DI_LOC_ACC_F: *acc_f = di_u64_to_f64(val); break;
    case DI_LOC_PIN0: *pin0 = val; break;
    case DI_LOC_PIN1: *pin1 = val; break;
    default: break;
    }
}

DRAGOON_INTERP_COLD uint64_t di_load_general(
    uint8_t *state, uint8_t *ram, int64_t *cyc, uint64_t *vregs, uint64_t *acc_i, double *acc_f,
    uint64_t *pin0, uint64_t *pin1, const DragoonColdExit *cold) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    const DragoonInterpSpace *sp = &setup->spaces[cold->space_id];
    uint64_t base = read_loc_scalar(cold->base_loc_kind, cold->base_slot, vregs, *acc_i, *acc_f, *pin0, *pin1, cold->consts);
    uint64_t addr = base + (uint64_t)(int64_t)cold->offset;
    if (!sp->addr64) addr = (uint32_t)addr;

    uint8_t align = sp->unaligned ? 1u : cold->bytes;
    int aligned = (addr & ((uint64_t)align - 1u)) == 0;
    int plain = (addr & sp->check_mask) == sp->check_value;
    uint8_t *mem = space_base_ptr(setup, sp, state, ram, cold->space_id);

    if (aligned && plain) {
        uint64_t at = addr & sp->offset_mask;
        if (cold->bytes == 16) {
            __builtin_memcpy(di_vec_ptr(vregs, (uint8_t)cold->dst_slot), mem + at, 16);
            return 0;
        }
        uint64_t raw = read_plain_mem(mem, sp, at, cold->bytes, cold->big);
        uint64_t val = extend_loaded(raw, cold->bytes, cold->signed_ext, cold->dst_ty);
        write_dst_scalar(cold->dst_loc_kind, cold->dst_slot, val, vregs, acc_i, acc_f, pin0, pin1);
        return 0;
    }

    if (cold->space_id == 0 && setup->has_fast_window && cold->bytes <= 8u) {
        uint32_t off = (uint32_t)addr - setup->fw_base;
        if (off <= setup->fw_len - (uint32_t)cold->bytes) {
            const uint8_t *p = mem + (intptr_t)setup->fw_host_offset + (uintptr_t)off;
            uint64_t raw;
            switch (cold->bytes) {
            case 1: raw = *p; break;
            case 2: raw = cold->big ? di_bswap16(di_rd16(p)) : di_rd16(p); break;
            case 4: raw = cold->big ? di_bswap32(di_rd32(p)) : di_rd32(p); break;
            default: raw = cold->big ? di_bswap64(di_rd64(p)) : di_rd64(p); break;
            }
            uint64_t val = extend_loaded(raw, cold->bytes, cold->signed_ext, cold->dst_ty);
            write_dst_scalar(cold->dst_loc_kind, cold->dst_slot, val, vregs, acc_i, acc_f, pin0, pin1);
            return 0;
        }
    }

    if (cold->bytes == 16) {
        /* Vector slow load leaves with Why::Guard. */
        flush_state_for_exit(setup, state, *cyc, vregs, *acc_i, *acc_f, *pin0, *pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }

    if (sp->guarded && cold->known != 0 && setup->leave_on_fault) {
        flush_state_for_exit(setup, state, *cyc, vregs, *acc_i, *acc_f, *pin0, *pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }

    flush_state_for_exit(setup, state, *cyc, vregs, *acc_i, *acc_f, *pin0, *pin1, cold);
    di_load_fn_t load_fn = (di_load_fn_t)setup->load_fn;
    DragoonLoaded r = load_fn(state, cold->runtime_exit, addr);
    if (r.leave != 0) {
        return (uint64_t)(uintptr_t)cold->runtime_exit | 1u;
    }
    if (setup->counts) {
        uint64_t c = di_rd64(state + setup->off_cycles);
        uint64_t d = di_rd64(state + setup->off_deadline);
        *cyc = (int64_t)(c - d);
    }
    uint64_t val = extend_loaded(r.value, cold->bytes, cold->signed_ext, cold->dst_ty);
    write_dst_scalar(cold->dst_loc_kind, cold->dst_slot, val, vregs, acc_i, acc_f, pin0, pin1);
    return 0;
}

DRAGOON_INTERP_COLD uint64_t di_store_general(
    uint8_t *state, uint8_t *ram, int64_t *cyc, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t *pin0, uint64_t *pin1, const DragoonColdExit *cold) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    const DragoonInterpSpace *sp = &setup->spaces[cold->space_id];
    uint64_t base = read_loc_scalar(cold->base_loc_kind, cold->base_slot, vregs, acc_i, acc_f, *pin0, *pin1, cold->consts);
    uint64_t addr = base + (uint64_t)(int64_t)cold->offset;
    if (!sp->addr64) addr = (uint32_t)addr;

    uint8_t align = sp->unaligned ? 1u : cold->bytes;
    int aligned = (addr & ((uint64_t)align - 1u)) == 0;
    int plain = (addr & sp->check_mask) == sp->check_value;
    uint8_t *mem = space_base_ptr(setup, sp, state, ram, cold->space_id);

    if (aligned && plain) {
        uint64_t at = addr & sp->offset_mask;
        int prot = (cold->known >= 2) ? 0 : is_protected_range(sp, state, mem, at, cold->bytes);
        if (!prot) {
            if (cold->known < 2) {
                mark_dirty_range(sp, state, mem, at, cold->bytes);
            }
            if (cold->bytes == 16) {
                const uint8_t *src = read_loc_vec(cold->val_loc_kind, cold->val_slot, vregs, cold->vec_consts);
                __builtin_memcpy(mem + at, src, 16);
                return 0;
            }
            uint64_t val = read_loc_scalar(cold->val_loc_kind, cold->val_slot, vregs, acc_i, acc_f, *pin0, *pin1, cold->consts);
            write_plain_mem(mem, sp, at, cold->bytes, cold->big, val);
            return 0;
        }
    }

    if (cold->bytes == 16) {
        flush_state_for_exit(setup, state, *cyc, vregs, acc_i, acc_f, *pin0, *pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }

    uint64_t val = read_loc_scalar(cold->val_loc_kind, cold->val_slot, vregs, acc_i, acc_f, *pin0, *pin1, cold->consts);
    if (cold->bytes < 8) {
        val &= (1ULL << (cold->bytes * 8u)) - 1u;
    }

    if (sp->guarded && cold->known != 0 && setup->leave_on_fault) {
        flush_state_for_exit(setup, state, *cyc, vregs, acc_i, acc_f, *pin0, *pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }

    /* Optional secondary fast window (for Space 0 non-guarded checked spaces). */
    if (cold->space_id == 0 && setup->has_fast_window && cold->bytes <= 8u) {
        uint32_t off = (uint32_t)addr - setup->fw_base;
        if (off <= setup->fw_len - (uint32_t)cold->bytes) {
            uint8_t *p = mem + (intptr_t)setup->fw_host_offset + (uintptr_t)off;
            switch (cold->bytes) {
            case 1: *p = (uint8_t)val; break;
            case 2: di_wr16(p, cold->big ? di_bswap16((uint16_t)val) : (uint16_t)val); break;
            case 4: di_wr32(p, cold->big ? di_bswap32((uint32_t)val) : (uint32_t)val); break;
            case 8: di_wr64(p, cold->big ? di_bswap64(val) : val); break;
            }
            return 0;
        }
    }

    /* Optional write-gather pipe (for Space 0 non-guarded checked spaces). */
    if (cold->space_id == 0 && setup->has_pipe && (addr & setup->pipe_mask) == setup->pipe_value) {
        uint8_t *cur = *(uint8_t **)(state + setup->pipe_cur_off);
        uint8_t *end = *(uint8_t **)(state + setup->pipe_end_off);
        if (cur < end) {
            switch (cold->bytes) {
            case 1: *cur = (uint8_t)val; break;
            case 2: di_wr16(cur, cold->big ? di_bswap16((uint16_t)val) : (uint16_t)val); break;
            case 4: di_wr32(cur, cold->big ? di_bswap32((uint32_t)val) : (uint32_t)val); break;
            case 8: di_wr64(cur, cold->big ? di_bswap64(val) : val); break;
            }
            *(uint8_t **)(state + setup->pipe_cur_off) = cur + cold->bytes;
            return 0;
        }
    }

    /* Optional stateless fast_store (for non-guarded spaces). */
    if (!sp->guarded && setup->fast_store_fn != NULL) {
        di_fast_store_fn_t fs = (di_fast_store_fn_t)setup->fast_store_fn;
        uint32_t acc_bits = (uint32_t)cold->bytes | (cold->big ? 0x100u : 0u);
        if (fs(setup->fast_store_user, addr, val, acc_bits) == 0) {
            return 0;
        }
        flush_state_for_exit(setup, state, *cyc, vregs, acc_i, acc_f, *pin0, *pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }

    flush_state_for_exit(setup, state, *cyc, vregs, acc_i, acc_f, *pin0, *pin1, cold);
    di_store_fn_t store_fn = (di_store_fn_t)setup->store_fn;
    if (store_fn(state, cold->runtime_exit, addr, val) != 0) {
        return (uint64_t)(uintptr_t)cold->runtime_exit | 1u;
    }
    if (setup->counts) {
        uint64_t c = di_rd64(state + setup->off_cycles);
        uint64_t d = di_rd64(state + setup->off_deadline);
        *cyc = (int64_t)(c - d);
    }
    return 0;
}

DRAGOON_INTERP_COLD uint64_t di_cas_general(
    uint8_t *state, uint8_t *ram, int64_t cyc, uint64_t *vregs, uint64_t *acc_i, double acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    const DragoonInterpSpace *sp = &setup->spaces[cold->space_id];
    uint64_t addr = read_loc_scalar(cold->base_loc_kind, cold->base_slot, vregs, *acc_i, acc_f, pin0, pin1, cold->consts);
    if (!sp->addr64) addr = (uint32_t)addr;

    /* CAS must always be naturally aligned, plain, and unprotected. */
    if ((addr & ((uint64_t)cold->bytes - 1u)) != 0 || (addr & sp->check_mask) != sp->check_value) {
        flush_state_for_exit(setup, state, cyc, vregs, *acc_i, acc_f, pin0, pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }
    uint8_t *mem = space_base_ptr(setup, sp, state, ram, cold->space_id);
    uint64_t at = addr & sp->offset_mask;
    if (is_protected_range(sp, state, mem, at, cold->bytes)) {
        flush_state_for_exit(setup, state, cyc, vregs, *acc_i, acc_f, pin0, pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }
    /* Marks dirty even if exchange fails. */
    mark_dirty_range(sp, state, mem, at, cold->bytes);

    uint64_t old_v = read_loc_scalar(cold->old_loc_kind, cold->old_slot, vregs, *acc_i, acc_f, pin0, pin1, cold->consts);
    uint64_t new_v = read_loc_scalar(cold->val_loc_kind, cold->val_slot, vregs, *acc_i, acc_f, pin0, pin1, cold->consts);
    uint64_t found = 0;

    if (sp->host_words) {
        switch (cold->bytes) {
        case 1: {
            uint8_t exp = (uint8_t)old_v, des = (uint8_t)new_v;
            __atomic_compare_exchange_n(mem + (at ^ 3u), &exp, des, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            found = exp;
            break;
        }
        case 2: {
            uint16_t exp = cold->big ? (uint16_t)old_v : di_bswap16((uint16_t)old_v);
            uint16_t des = cold->big ? (uint16_t)new_v : di_bswap16((uint16_t)new_v);
            __atomic_compare_exchange_n((uint16_t *)(mem + (at ^ 2u)), &exp, des, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            found = cold->big ? exp : di_bswap16(exp);
            break;
        }
        case 4: {
            uint32_t exp = cold->big ? (uint32_t)old_v : di_bswap32((uint32_t)old_v);
            uint32_t des = cold->big ? (uint32_t)new_v : di_bswap32((uint32_t)new_v);
            __atomic_compare_exchange_n((uint32_t *)(mem + at), &exp, des, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            found = cold->big ? exp : di_bswap32(exp);
            break;
        }
        case 8: {
            uint64_t exp, des;
            if (cold->big) {
                exp = ((uint64_t)(uint32_t)old_v << 32) | (uint32_t)(old_v >> 32);
                des = ((uint64_t)(uint32_t)new_v << 32) | (uint32_t)(new_v >> 32);
            } else {
                exp = ((uint64_t)di_bswap32((uint32_t)(old_v >> 32)) << 32) | di_bswap32((uint32_t)old_v);
                des = ((uint64_t)di_bswap32((uint32_t)(new_v >> 32)) << 32) | di_bswap32((uint32_t)new_v);
            }
            __atomic_compare_exchange_n((uint64_t *)(mem + at), &exp, des, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            uint32_t w0 = (uint32_t)exp, w1 = (uint32_t)(exp >> 32);
            found = cold->big ? (((uint64_t)w0 << 32) | w1) : (((uint64_t)di_bswap32(w1) << 32) | di_bswap32(w0));
            break;
        }
        }
    } else {
        uint8_t *p = mem + at;
        switch (cold->bytes) {
        case 1: {
            uint8_t exp = (uint8_t)old_v, des = (uint8_t)new_v;
            __atomic_compare_exchange_n(p, &exp, des, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            found = exp;
            break;
        }
        case 2: {
            uint16_t exp = cold->big ? di_bswap16((uint16_t)old_v) : (uint16_t)old_v;
            uint16_t des = cold->big ? di_bswap16((uint16_t)new_v) : (uint16_t)new_v;
            __atomic_compare_exchange_n((uint16_t *)p, &exp, des, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            found = cold->big ? di_bswap16(exp) : exp;
            break;
        }
        case 4: {
            uint32_t exp = cold->big ? di_bswap32((uint32_t)old_v) : (uint32_t)old_v;
            uint32_t des = cold->big ? di_bswap32((uint32_t)new_v) : (uint32_t)new_v;
            __atomic_compare_exchange_n((uint32_t *)p, &exp, des, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            found = cold->big ? di_bswap32(exp) : exp;
            break;
        }
        case 8: {
            uint64_t exp = cold->big ? di_bswap64(old_v) : old_v;
            uint64_t des = cold->big ? di_bswap64(new_v) : new_v;
            __atomic_compare_exchange_n((uint64_t *)p, &exp, des, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            found = cold->big ? di_bswap64(exp) : exp;
            break;
        }
        }
    }

    if (cold->dst_ty == 1) found = (uint32_t)found;
    *acc_i = found;
    if (cold->dst_loc_kind == DI_LOC_VREG) vregs[cold->dst_slot] = found;
    return 0;
}

DRAGOON_INTERP_COLD uint64_t di_check_general(
    uint8_t *state, uint8_t *ram, int64_t cyc, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    const DragoonInterpSpace *sp = &setup->spaces[cold->space_id];
    uint64_t base = read_loc_scalar(cold->base_loc_kind, cold->base_slot, vregs, acc_i, acc_f, pin0, pin1, cold->consts);
    int32_t lo = cold->offset;
    int32_t hi = cold->check_hi;
    uint64_t start = base + (uint64_t)(int64_t)lo;
    if (!sp->addr64) start = (uint32_t)start;
    int aligned = (start & ((uint64_t)cold->align - 1u)) == 0;

    if (cold->ask == 0) {
        /* Ask::Address: single-piece space. */
        uint64_t len = (uint64_t)((int64_t)hi - (int64_t)lo);
        uint64_t mask_inv = sp->addr64 ? ~sp->check_mask : (uint32_t)~sp->check_mask;
        uint64_t piece_size = mask_inv + 1u;
        int ok = aligned && ((start & sp->check_mask) == sp->check_value) && ((start & mask_inv) + len <= piece_size);
        if (ok) return 0;
        flush_state_for_exit(setup, state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }
    if (cold->ask == 1) {
        /* Ask::Align */
        if (aligned) return 0;
        flush_state_for_exit(setup, state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }
    if (cold->ask == 2) {
        /* Ask::Near: aligned and base is sign-extended 32-bit. */
        int near_ok = ((int64_t)base == (int64_t)(int32_t)base);
        if (aligned && near_ok) return 0;
        flush_state_for_exit(setup, state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
        return (uint64_t)(uintptr_t)cold->runtime_exit;
    }

    /* Ask::Tables */
    uint8_t *mem = space_base_ptr(setup, sp, state, ram, cold->space_id);
    if (sp->has_protect) {
        uint8_t *prot = table_base_ptr(sp->protect_base, sp->protect_off, state, mem);
        int64_t step = 1LL << sp->protect_shift;
        for (int64_t o = lo; o < hi; o += step) {
            uint64_t a = base + (uint64_t)o;
            if (!sp->addr64) a = (uint32_t)a;
            uint64_t at = sp->guarded ? (uint64_t)(uint32_t)(a - sp->check_value) : (a & sp->offset_mask);
            if (prot[at >> sp->protect_shift] != 0) {
                flush_state_for_exit(setup, state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
                return (uint64_t)(uintptr_t)cold->runtime_exit;
            }
        }
        uint64_t a_last = base + (uint64_t)((int64_t)hi - 1);
        if (!sp->addr64) a_last = (uint32_t)a_last;
        uint64_t at_last = sp->guarded ? (uint64_t)(uint32_t)(a_last - sp->check_value) : (a_last & sp->offset_mask);
        if (prot[at_last >> sp->protect_shift] != 0) {
            flush_state_for_exit(setup, state, cyc, vregs, acc_i, acc_f, pin0, pin1, cold);
            return (uint64_t)(uintptr_t)cold->runtime_exit;
        }
    }
    if (sp->has_dirty) {
        uint8_t *dirty = table_base_ptr(sp->dirty_base, sp->dirty_off, state, mem);
        int64_t end = ((int64_t)hi - (int64_t)lo <= (int64_t)cold->align) ? (int64_t)lo : ((int64_t)hi - 1 - (int64_t)sp->dirty_beyond);
        if (end < (int64_t)lo) end = (int64_t)lo;
        int64_t step = 1LL << sp->dirty_shift;
        for (int64_t o = lo; o < end; o += step) {
            uint64_t a = base + (uint64_t)o;
            if (!sp->addr64) a = (uint32_t)a;
            uint64_t at = sp->guarded ? (uint64_t)(uint32_t)(a - sp->check_value) : (a & sp->offset_mask);
            dirty[at >> sp->dirty_shift] = 1;
        }
        uint64_t a_end = base + (uint64_t)end;
        if (!sp->addr64) a_end = (uint32_t)a_end;
        uint64_t at_end = sp->guarded ? (uint64_t)(uint32_t)(a_end - sp->check_value) : (a_end & sp->offset_mask);
        dirty[at_end >> sp->dirty_shift] = 1;
    }
    return 0;
}

DRAGOON_INTERP_COLD void di_call_helper(
    uint8_t *state, int64_t *cyc, uint64_t *vregs, uint64_t *acc_i, double *acc_f,
    uint64_t *pin0, uint64_t *pin1, const DragoonColdExit *cold) {
#ifdef DRAGOON_INTERP_PROFILE
    g_di_prof_calls++;
#endif
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    uint64_t args[4] = { 0, 0, 0, 0 };
    for (uint8_t i = 0; i < cold->helper_n; i++) {
        args[i] = read_loc_scalar(cold->arg_loc_kind[i], cold->arg_slot[i], vregs, *acc_i, *acc_f, *pin0, *pin1, cold->consts);
    }
    flush_state_for_exit(setup, state, *cyc, vregs, *acc_i, *acc_f, *pin0, *pin1, cold);
    di_helper_fn_t fn = (di_helper_fn_t)setup->helper_fns[cold->helper_id];
    uint64_t r = fn(state, cold->runtime_exit, args[0], args[1], args[2], args[3]);
    if (setup->counts) {
        uint64_t c = di_rd64(state + setup->off_cycles);
        uint64_t d = di_rd64(state + setup->off_deadline);
        *cyc = (int64_t)(c - d);
    }
    di_shadow_load(setup, state, vregs);
    reload_pins_from_state(setup, state, pin0, pin1);
    if (cold->dst_ty == 1) r = (uint32_t)r;
    else if (cold->dst_ty == 0) r &= 1u;
    if (cold->dst_loc_kind != DI_LOC_NONE) {
        write_dst_scalar(cold->dst_loc_kind, cold->dst_slot, r, vregs, acc_i, acc_f, pin0, pin1);
    }
}

DRAGOON_INTERP_COLD void di_compute_helper(
    uint64_t *vregs, uint64_t *acc_i, double *acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold) {
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    uint64_t args[4] = { 0, 0, 0, 0 };
    for (uint8_t i = 0; i < cold->helper_n; i++) {
        args[i] = read_loc_scalar(cold->arg_loc_kind[i], cold->arg_slot[i], vregs, *acc_i, *acc_f, pin0, pin1, cold->consts);
    }
    di_helper_fn_t fn = (di_helper_fn_t)setup->helper_fns[cold->helper_id];
    uint64_t r = fn(NULL, NULL, args[0], args[1], args[2], args[3]);
    if (cold->dst_ty == 1) r = (uint32_t)r;
    else if (cold->dst_ty == 0) r &= 1u;
    *acc_i = r;
    if (cold->dst_loc_kind == DI_LOC_VREG) vregs[cold->dst_slot] = r;
    else if (cold->dst_loc_kind == DI_LOC_ACC_F) *acc_f = di_u64_to_f64(r);
}

/* ---- Exact Floating-Point Edge Cases (NaN rules, fma_single, fwiden, fcut, ftos) ---- */

static inline int is_nan32(uint32_t x) { return (x & 0x7fffffffu) > 0x7f800000u; }
static inline int is_nan64(uint64_t x) { return (x & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL; }

static uint32_t fix_nan32_arr(uint8_t rule, const uint32_t *ops, int n, uint32_t r) {
    const uint32_t quiet = 1u << 22;
    if (rule == 0) {
        /* NanRule::First */
        for (int i = 0; i < n; i++) {
            if (is_nan32(ops[i])) return ops[i] | quiet;
        }
        return is_nan32(r) ? 0xffc00000u : r;
    }
    /* NanRule::Signaling */
    for (int i = 0; i < n; i++) {
        if (is_nan32(ops[i]) && (ops[i] & quiet) == 0) return ops[i] | quiet;
    }
    for (int i = 0; i < n; i++) {
        if (is_nan32(ops[i])) return ops[i] | quiet;
    }
    return is_nan32(r) ? 0x7fc00000u : r;
}

static uint64_t fix_nan64_arr(uint8_t rule, const uint64_t *ops, int n, uint64_t r) {
    const uint64_t quiet = 1ULL << 51;
    if (rule == 0) {
        for (int i = 0; i < n; i++) {
            if (is_nan64(ops[i])) return ops[i] | quiet;
        }
        return is_nan64(r) ? 0xfff8000000000000ULL : r;
    }
    for (int i = 0; i < n; i++) {
        if (is_nan64(ops[i]) && (ops[i] & quiet) == 0) return ops[i] | quiet;
    }
    for (int i = 0; i < n; i++) {
        if (is_nan64(ops[i])) return ops[i] | quiet;
    }
    return is_nan64(r) ? 0x7ff8000000000000ULL : r;
}

DRAGOON_INTERP_COLD uint32_t di_fix_nan32(uint8_t rule, uint32_t a, uint32_t b, uint32_t r) {
    uint32_t ops[2] = { a, b };
    return fix_nan32_arr(rule, ops, 2, r);
}

DRAGOON_INTERP_COLD uint64_t di_fix_nan64(uint8_t rule, uint64_t a, uint64_t b, uint64_t r) {
    uint64_t ops[2] = { a, b };
    return fix_nan64_arr(rule, ops, 2, r);
}

DRAGOON_INTERP_COLD uint32_t di_fix_nan32_fma(uint8_t rule, uint32_t a, uint32_t b, uint32_t c, uint32_t r) {
    if (rule == 0) {
        uint32_t ops[3] = { a, b, c };
        return fix_nan32_arr(0, ops, 3, r);
    }
    const uint32_t quiet = 1u << 22;
    int c_quiet = is_nan32(c) && ((c & quiet) != 0);
    int ab_zero_inf = (!is_nan32(a) && !is_nan32(b)) &&
                      (((a & 0x7fffffffu) == 0x7f800000u && (b & 0x7fffffffu) == 0) ||
                       ((b & 0x7fffffffu) == 0x7f800000u && (a & 0x7fffffffu) == 0));
    if (c_quiet && ab_zero_inf) return 0x7fc00000u;
    uint32_t ops[3] = { c, a, b };
    return fix_nan32_arr(1, ops, 3, r);
}

DRAGOON_INTERP_COLD uint64_t di_fix_nan64_fma(uint8_t rule, uint64_t a, uint64_t b, uint64_t c, uint64_t r) {
    if (rule == 0) {
        uint64_t ops[3] = { a, b, c };
        return fix_nan64_arr(0, ops, 3, r);
    }
    const uint64_t quiet = 1ULL << 51;
    int c_quiet = is_nan64(c) && ((c & quiet) != 0);
    int ab_zero_inf = (!is_nan64(a) && !is_nan64(b)) &&
                      (((a & 0x7fffffffffffffffULL) == 0x7ff0000000000000ULL && (b & 0x7fffffffffffffffULL) == 0) ||
                       ((b & 0x7fffffffffffffffULL) == 0x7ff0000000000000ULL && (a & 0x7fffffffffffffffULL) == 0));
    if (c_quiet && ab_zero_inf) return 0x7ff8000000000000ULL;
    uint64_t ops[3] = { c, a, b };
    return fix_nan64_arr(1, ops, 3, r);
}

DRAGOON_INTERP_COLD uint64_t di_ftof_nan(uint8_t from64, uint64_t x) {
    if (!from64) {
        uint64_t sign = (x >> 31) & 1u;
        uint64_t payload = x & 0x3fffffu;
        return (sign << 63) | 0x7ff8000000000000ULL | (payload << 29);
    }
    uint64_t sign = x >> 63;
    uint64_t payload = (x & 0x0007ffffffffffffULL) >> 29;
    return (sign << 31) | 0x7fc00000u | payload;
}

static int fma_missing_sign(uint8_t sub, uint64_t a, uint64_t b, uint64_t c, uint64_t r) {
    struct Part { int64_t sign; uint64_t m; int32_t e; } p[4];
    uint64_t raw[4] = { a, b, c, r };
    for (int i = 0; i < 4; i++) {
        int32_t exp = (int32_t)((raw[i] >> 52) & 0x7ffu);
        uint64_t rest = raw[i] & ((1ULL << 52) - 1u);
        p[i].sign = (raw[i] >> 63) ? -1 : 1;
        if (exp == 0) {
            p[i].m = rest;
            p[i].e = -1074;
        } else {
            p[i].m = rest | (1ULL << 52);
            p[i].e = exp - 1075;
        }
    }
    struct Term { int64_t sign; __uint128_t m; int32_t e; } terms[3] = {
        { p[0].sign * p[1].sign, (__uint128_t)p[0].m * (__uint128_t)p[1].m, p[0].e + p[1].e },
        { sub ? -p[2].sign : p[2].sign, (__uint128_t)p[2].m, p[2].e },
        { -p[3].sign, (__uint128_t)p[3].m, p[3].e },
    };
    int64_t digits[142];
    __builtin_memset(digits, 0, sizeof(digits));
    for (int t = 0; t < 3; t++) {
        uint32_t shift = (uint32_t)(terms[t].e + 2200);
        uint32_t word = shift / 32u;
        uint32_t bit = shift % 32u;
        for (int i = 0; i < 4; i++) {
            uint64_t part = (uint64_t)(uint32_t)(terms[t].m >> (32 * i)) << bit;
            digits[word + (uint32_t)i] += terms[t].sign * (int64_t)(part & 0xffffffffu);
            digits[word + (uint32_t)i + 1u] += terms[t].sign * (int64_t)(part >> 32);
        }
    }
    int64_t carry = 0;
    int any = 0;
    for (int i = 0; i < 142; i++) {
        int64_t d = digits[i] + carry;
        any |= ((d & 0xffffffffLL) != 0);
        carry = d >> 32;
    }
    return (carry < 0) ? -1 : (any ? 1 : 0);
}

DRAGOON_INTERP_COLD uint32_t di_fma_single_exact(uint8_t rule, uint8_t sub, uint64_t a, uint64_t b, uint64_t c) {
    double da = di_u64_to_f64(a);
    double db = di_u64_to_f64(b);
    double dc = di_u64_to_f64(c);
    double dr = __builtin_fma(da, db, sub ? -dc : dc);
    uint64_t r = di_f64_to_u64(dr);
    if (is_nan64(r)) {
        r = di_fix_nan64_fma(rule, a, b, c, r);
        return (uint32_t)di_ftof_nan(1, r);
    }
    int finite_all = (((a << 1) >> 53) != 0x7ffu) && (((b << 1) >> 53) != 0x7ffu) &&
                     (((c << 1) >> 53) != 0x7ffu) && (((r << 1) >> 53) != 0x7ffu);
    int err = ((r << 1) != 0 && finite_all) ? fma_missing_sign(sub, a, b, c, r) : 0;
    uint64_t odd = r;
    if ((r & 1u) == 0 && err != 0) {
        if ((err > 0) == ((r >> 63) == 0)) odd = r + 1u;
        else odd = r - 1u;
    }
    return di_f32_to_u32((float)di_u64_to_f64(odd));
}

DRAGOON_INTERP_COLD uint64_t di_fwiden_exact(uint32_t x) {
    uint64_t sign = (uint64_t)(x >> 31) << 63;
    uint32_t exp = (x >> 23) & 0xffu;
    uint64_t rest = (uint64_t)(x & 0x7fffffu);
    uint64_t bits;
    if (exp == 0) {
        if (rest == 0) {
            bits = 0;
        } else {
            uint32_t up = (uint32_t)__builtin_clzll(rest) - 40u;
            bits = ((uint64_t)(1023u - 126u - up) << 52) | (((rest << up) & 0x7fffffu) << 29);
        }
    } else if (exp == 0xffu) {
        bits = (0x7ffULL << 52) | (rest << 29);
    } else {
        bits = ((uint64_t)(exp + 1023u - 127u) << 52) | (rest << 29);
    }
    return sign | bits;
}

DRAGOON_INTERP_COLD uint32_t di_fcut_exact(uint64_t x) {
    uint32_t exp = (uint32_t)((x >> 52) & 0x7ffu);
    if (exp >= 874u && exp <= 896u) {
        uint32_t whole = (1u << 23) | (uint32_t)((x >> 29) & 0x7fffffu);
        return ((uint32_t)(x >> 63) << 31) | (whole >> (897u - exp));
    }
    return ((uint32_t)(x >> 32) & 0xc0000000u) | ((uint32_t)(x >> 29) & 0x3fffffffu);
}

DRAGOON_INTERP_COLD uint64_t di_ftos_exact(uint8_t src64, uint8_t dst64, uint64_t x) {
    double v = src64 ? di_u64_to_f64(x) : (double)di_u32_to_f32((uint32_t)x);
    if (isnan(v)) return 0;
    if (!dst64) {
        if (v >= 2147483648.0) return 0x7fffffffu;
        if (v <= -2147483648.0) return 0x80000000u;
        return (uint64_t)(uint32_t)(int32_t)v;
    }
    if (v >= 9223372036854775808.0) return 0x7fffffffffffffffULL;
    if (v <= -9223372036854775808.0) return 0x8000000000000000ULL;
    return (uint64_t)(int64_t)v;
}

/* ---- Rounding helper (independent of host MXCSR/FPCR rounding mode) ---- */

static inline double di_round_f64(uint8_t mode, double x) {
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

static inline float di_round_f32(uint8_t mode, float x) {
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

/* ---- Vector Operations (V128) ---- */

static inline uint64_t read_lane(const uint8_t *v, uint8_t lane, uint32_t i) {
    switch (lane) {
    case 0: return v[i];
    case 1: return di_rd16(v + i * 2u);
    case 2: return di_rd32(v + i * 4u);
    default: return di_rd64(v + i * 8u);
    }
}

static inline void write_lane(uint8_t *v, uint8_t lane, uint32_t i, uint64_t x) {
    switch (lane) {
    case 0: v[i] = (uint8_t)x; break;
    case 1: di_wr16(v + i * 2u, (uint16_t)x); break;
    case 2: di_wr32(v + i * 4u, (uint32_t)x); break;
    default: di_wr64(v + i * 8u, x); break;
    }
}

static inline int64_t sign_ext_lane(uint8_t lane, uint64_t x) {
    uint32_t shift = 64u - (8u << lane);
    return (int64_t)(x << shift) >> shift;
}

/* VBin enum order matches dragoon_ir::ir::VBin exactly:
 * 0:Add, 1:Sub, 2:Mul, 3:MulLowS, 4:MulLowU, 5:MinS, 6:MinU, 7:MaxS, 8:MaxU, 9:Eq, 10:GtS,
 * 11:Shl, 12:ShrU, 13:FAdd, 14:FSub, 15:FMul, 16:FDiv, 17:FMin, 18:FMax, 19:FEq, 20:FLt, 21:FLe, 22:FUn */
DRAGOON_INTERP_COLD void di_vec_vbin(uint8_t *dst, const uint8_t *s1, const uint8_t *s2, uint8_t op, uint8_t lane, uint8_t nan_rule) {
    uint32_t bits = 8u << lane;
    uint32_t count = 128u / bits;
    uint8_t out[16];
    for (uint32_t i = 0; i < count; i++) {
        uint64_t a = read_lane(s1, lane, i);
        uint64_t b = read_lane(s2, lane, i);
        int64_t sa = sign_ext_lane(lane, a);
        int64_t sb = sign_ext_lane(lane, b);
        uint64_t r = 0;
        switch (op) {
        case 0: r = a + b; break;
        case 1: r = a - b; break;
        case 2: r = a * b; break;
        case 3: r = (uint64_t)((int64_t)(int32_t)a * (int64_t)(int32_t)b); break;
        case 4: r = (uint64_t)(uint32_t)a * (uint64_t)(uint32_t)b; break;
        case 5: r = (uint64_t)(sa < sb ? sa : sb); break;
        case 6: r = a < b ? a : b; break;
        case 7: r = (uint64_t)(sa > sb ? sa : sb); break;
        case 8: r = a > b ? a : b; break;
        case 9: r = (a == b) ? ~0ULL : 0ULL; break;
        case 10: r = (sa > sb) ? ~0ULL : 0ULL; break;
        case 11: r = (b >= bits) ? 0ULL : (a << b); break;
        case 12: r = (b >= bits) ? 0ULL : (a >> b); break;
        case 13: case 14: case 15: case 16: {
            if (lane == 2) {
                float fa = di_u32_to_f32((uint32_t)a), fb = di_u32_to_f32((uint32_t)b), fr;
                if (op == 13) fr = fa + fb;
                else if (op == 14) fr = fa - fb;
                else if (op == 15) fr = fa * fb;
                else fr = fa / fb;
                uint32_t u = di_f32_to_u32(fr);
                if (is_nan32(u)) u = di_fix_nan32(nan_rule, (uint32_t)a, (uint32_t)b, u);
                r = u;
            } else {
                double fa = di_u64_to_f64(a), fb = di_u64_to_f64(b), fr;
                if (op == 13) fr = fa + fb;
                else if (op == 14) fr = fa - fb;
                else if (op == 15) fr = fa * fb;
                else fr = fa / fb;
                uint64_t u = di_f64_to_u64(fr);
                if (is_nan64(u)) u = di_fix_nan64(nan_rule, a, b, u);
                r = u;
            }
            break;
        }
        case 17: {
            int lt = (lane == 2) ? (di_u32_to_f32((uint32_t)a) < di_u32_to_f32((uint32_t)b)) : (di_u64_to_f64(a) < di_u64_to_f64(b));
            r = lt ? a : b;
            break;
        }
        case 18: {
            int gt = (lane == 2) ? (di_u32_to_f32((uint32_t)b) < di_u32_to_f32((uint32_t)a)) : (di_u64_to_f64(b) < di_u64_to_f64(a));
            r = gt ? a : b;
            break;
        }
        case 19: {
            int eq = (lane == 2) ? (di_u32_to_f32((uint32_t)a) == di_u32_to_f32((uint32_t)b)) : (di_u64_to_f64(a) == di_u64_to_f64(b));
            r = eq ? ~0ULL : 0ULL;
            break;
        }
        case 20: {
            int lt = (lane == 2) ? (di_u32_to_f32((uint32_t)a) < di_u32_to_f32((uint32_t)b)) : (di_u64_to_f64(a) < di_u64_to_f64(b));
            r = lt ? ~0ULL : 0ULL;
            break;
        }
        case 21: {
            int le = (lane == 2) ? (di_u32_to_f32((uint32_t)a) <= di_u32_to_f32((uint32_t)b)) : (di_u64_to_f64(a) <= di_u64_to_f64(b));
            r = le ? ~0ULL : 0ULL;
            break;
        }
        case 22: {
            int un = (lane == 2) ? (is_nan32((uint32_t)a) || is_nan32((uint32_t)b)) : (is_nan64(a) || is_nan64(b));
            r = un ? ~0ULL : 0ULL;
            break;
        }
        }
        write_lane(out, lane, i, r);
    }
    __builtin_memcpy(dst, out, 16);
}

/* VUn enum order: 0:Abs, 1:WidenS, 2:WidenU, 3:FSqrt, 4:FNearest, 5:FTrunc, 6:FCeil, 7:FFloor, 8:SToF, 9:FToS */
DRAGOON_INTERP_COLD void di_vec_vun(uint8_t *dst, const uint8_t *s1, uint8_t op, uint8_t lane, uint8_t nan_rule) {
    uint8_t out[16];
    if (op == 1 || op == 2) {
        uint8_t twice = lane + 1u;
        uint32_t count = 128u / (8u << twice);
        for (uint32_t i = 0; i < count; i++) {
            uint64_t a = read_lane(s1, lane, i);
            uint64_t r = (op == 1) ? (uint64_t)sign_ext_lane(lane, a) : a;
            write_lane(out, twice, i, r);
        }
        __builtin_memcpy(dst, out, 16);
        return;
    }
    uint32_t count = 128u / (8u << lane);
    for (uint32_t i = 0; i < count; i++) {
        uint64_t a = read_lane(s1, lane, i);
        uint64_t r = 0;
        switch (op) {
        case 0: {
            int64_t sa = sign_ext_lane(lane, a);
            r = sa < 0 ? (uint64_t)(-sa) : (uint64_t)sa;
            break;
        }
        case 3: {
            if (lane == 2) {
                uint32_t u = di_f32_to_u32(__builtin_sqrtf(di_u32_to_f32((uint32_t)a)));
                if (is_nan32(u)) u = di_fix_nan32(nan_rule, (uint32_t)a, (uint32_t)a, u);
                r = u;
            } else {
                uint64_t u = di_f64_to_u64(__builtin_sqrt(di_u64_to_f64(a)));
                if (is_nan64(u)) u = di_fix_nan64(nan_rule, a, a, u);
                r = u;
            }
            break;
        }
        case 4: case 5: case 6: case 7: {
            uint8_t mode = op - 4u;
            if (lane == 2) {
                uint32_t u = di_f32_to_u32(di_round_f32(mode, di_u32_to_f32((uint32_t)a)));
                if (is_nan32(u)) u = di_fix_nan32(nan_rule, (uint32_t)a, (uint32_t)a, u);
                r = u;
            } else {
                uint64_t u = di_f64_to_u64(di_round_f64(mode, di_u64_to_f64(a)));
                if (is_nan64(u)) u = di_fix_nan64(nan_rule, a, a, u);
                r = u;
            }
            break;
        }
        case 8: r = di_f32_to_u32((float)(int32_t)a); break;
        case 9: r = di_ftos_exact(0, 0, a); break;
        }
        write_lane(out, lane, i, r);
    }
    __builtin_memcpy(dst, out, 16);
}

DRAGOON_INTERP_COLD void di_vec_vshift(uint8_t *dst, const uint8_t *s1, uint8_t op, uint8_t lane, uint8_t amount) {
    uint32_t count = 128u / (8u << lane);
    uint8_t out[16];
    for (uint32_t i = 0; i < count; i++) {
        uint64_t a = read_lane(s1, lane, i);
        uint64_t r;
        if (op == 0) r = a << amount;
        else if (op == 1) r = (uint64_t)(sign_ext_lane(lane, a) >> amount);
        else r = a >> amount;
        write_lane(out, lane, i, r);
    }
    __builtin_memcpy(dst, out, 16);
}

DRAGOON_INTERP_COLD void di_vec_vfma(uint8_t *dst, const uint8_t *fa, const uint8_t *fb, const uint8_t *fc, uint8_t lane, uint8_t sub, uint8_t nan_rule) {
    uint32_t count = 128u / (8u << lane);
    uint8_t out[16];
    for (uint32_t i = 0; i < count; i++) {
        uint64_t a = read_lane(fa, lane, i);
        uint64_t b = read_lane(fb, lane, i);
        uint64_t c = read_lane(fc, lane, i);
        uint64_t r;
        if (lane == 2) {
            float x = di_u32_to_f32((uint32_t)a);
            float y = di_u32_to_f32((uint32_t)b);
            float z = di_u32_to_f32((uint32_t)c);
            uint32_t u = di_f32_to_u32(__builtin_fmaf(x, y, sub ? -z : z));
            if (is_nan32(u)) u = di_fix_nan32_fma(nan_rule, (uint32_t)a, (uint32_t)b, (uint32_t)c, u);
            r = u;
        } else {
            double x = di_u64_to_f64(a);
            double y = di_u64_to_f64(b);
            double z = di_u64_to_f64(c);
            uint64_t u = di_f64_to_u64(__builtin_fma(x, y, sub ? -z : z));
            if (is_nan64(u)) u = di_fix_nan64_fma(nan_rule, a, b, c, u);
            r = u;
        }
        write_lane(out, lane, i, r);
    }
    __builtin_memcpy(dst, out, 16);
}

DRAGOON_INTERP_COLD void di_vec_splat(uint8_t *dst, uint64_t val, uint8_t lane) {
    uint32_t count = 128u / (8u << lane);
    for (uint32_t i = 0; i < count; i++) {
        write_lane(dst, lane, i, val);
    }
}

DRAGOON_INTERP_COLD uint64_t di_vec_extract(const uint8_t *src, uint8_t lane, uint8_t idx) {
    return read_lane(src, lane, idx);
}

DRAGOON_INTERP_COLD void di_vec_insert(uint8_t *dst, const uint8_t *src, uint8_t lane, uint8_t idx, uint64_t val) {
    if (dst != src) __builtin_memcpy(dst, src, 16);
    write_lane(dst, lane, idx, val);
}

DRAGOON_INTERP_COLD void di_vec_shuffle(uint8_t *dst, const uint8_t *s1, const uint8_t *s2, const uint8_t *pat) {
    uint8_t out[16];
    for (int i = 0; i < 16; i++) {
        uint8_t p = pat[i];
        if (p < 16) out[i] = s1[p];
        else if (p < 32) out[i] = s2[p - 16];
        else out[i] = 0;
    }
    __builtin_memcpy(dst, out, 16);
}

DRAGOON_INTERP_COLD void di_vec_lookup(uint8_t *dst, const uint8_t *s1, const uint8_t *s2) {
    uint8_t out[16];
    for (int i = 0; i < 16; i++) {
        uint8_t idx = s2[i];
        out[i] = (idx < 16) ? s1[idx] : 0;
    }
    __builtin_memcpy(dst, out, 16);
}
