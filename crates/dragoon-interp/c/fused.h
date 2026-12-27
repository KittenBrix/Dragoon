/* Guest-agnostic built-in fused superinstruction handlers (included by interp.c). */

/* vregs[a] = acc_i = (u32)(vregs[a] + (int8_t)b); if ((u32)acc_i == (uint32_t)(int32_t)lo16) pc += hi16 */
DI_HANDLER(fused_add32_vi_cmp_eq_br) {
    uint8_t a = di_a(insn);
    int8_t delta = (int8_t)di_b(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)delta;
    vregs[a] = acc_i = v;
    DRAGOON_INTERP_BRANCH(v == (uint32_t)(int32_t)di_lo16(insn), di_hi16(insn));
}

DI_HANDLER(fused_add32_vi_cmp_ne_br) {
    uint8_t a = di_a(insn);
    int8_t delta = (int8_t)di_b(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)delta;
    vregs[a] = acc_i = v;
    DRAGOON_INTERP_BRANCH(v != (uint32_t)(int32_t)di_lo16(insn), di_hi16(insn));
}

DI_HANDLER(fused_add32_vi_cmp_slt_br) {
    uint8_t a = di_a(insn);
    int8_t delta = (int8_t)di_b(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)delta;
    vregs[a] = acc_i = v;
    DRAGOON_INTERP_BRANCH((int32_t)v < (int32_t)di_lo16(insn), di_hi16(insn));
}

DI_HANDLER(fused_add32_vi_cmp_ult_br) {
    uint8_t a = di_a(insn);
    int8_t delta = (int8_t)di_b(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)delta;
    vregs[a] = acc_i = v;
    DRAGOON_INTERP_BRANCH(v < (uint32_t)(uint16_t)di_lo16(insn), di_hi16(insn));
}

/* vregs[a] = acc_i = (u32)(vregs[a] + (int8_t)b); cyc += d; if (v != vregs[c]) pc += hi16 */
DI_HANDLER(fused_add32_vi_cmp_ne_v_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    cyc += (int64_t)di_d(insn);
    DRAGOON_INTERP_BRANCH(v != (uint32_t)vregs[di_c(insn)], di_hi16(insn));
}

DI_HANDLER(fused_add32_vi_cmp_ult_v_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    cyc += (int64_t)di_d(insn);
    DRAGOON_INTERP_BRANCH(v < (uint32_t)vregs[di_c(insn)], di_hi16(insn));
}

DI_HANDLER(fused_add32_vi_cmp_slt_v_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    cyc += (int64_t)di_d(insn);
    DRAGOON_INTERP_BRANCH((int32_t)v < (int32_t)vregs[di_c(insn)], di_hi16(insn));
}

/* acc_i = (u32)(ram[((u32)vregs[b] + lo16) & mask] + (uint8_t)a) */
DI_HANDLER(fused_ld8u_mask_add_imm) {
    uint32_t mask = (uint32_t)di_frame(vregs)->s0_offset_mask;
    uint32_t addr = (uint32_t)vregs[di_b(insn)] + (uint32_t)(int32_t)di_lo16(insn);
    acc_i = (uint32_t)ram[addr & mask] + (uint32_t)(int32_t)(int8_t)di_a(insn);
    DRAGOON_INTERP_NEXT();
}

/* if (((u32)vregs[a] & (uint32_t)ulo16) == 0) pc += hi16 */
DI_HANDLER(fused_and32_vi_cmp_eq0_br) {
    DRAGOON_INTERP_BRANCH(((uint32_t)vregs[di_a(insn)] & (uint32_t)di_ulo16(insn)) == 0, di_hi16(insn));
}

DI_HANDLER(fused_and32_vi_cmp_ne0_br) {
    DRAGOON_INTERP_BRANCH(((uint32_t)vregs[di_a(insn)] & (uint32_t)di_ulo16(insn)) != 0, di_hi16(insn));
}

/* vregs[a] = acc_i = rotr32((u32)vregs[b], d) & (u32)(*pc++) -- wait: 1 word if mask in imm32!
 * Wait: b = src, a = dst, c = rot (in low 5 bits of a? No: next word is mask32? Even better:
 * 2-word fused op: insn=(op, a=dst, b=src, imm32=rot), next_word = mask32 (still 1 dispatch instead of 2!) */
DI_HANDLER(fused_rotr32_and32_vi) {
    uint32_t v = (uint32_t)vregs[di_b(insn)];
    uint32_t s = di_uimm32(insn) & 31u;
    uint32_t mask = (uint32_t)(*pc++);
    uint32_t r = (s == 0 ? v : ((v >> s) | (v << (32u - s)))) & mask;
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

/* vregs[a] = acc_i = (u32)(((u32)vregs[b] << (d & 31)) + (u32)vregs[c]) */
DI_HANDLER(fused_shl32_add32_v) {
    uint32_t r = ((uint32_t)vregs[di_b(insn)] << (di_d(insn) & 31u)) + (uint32_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

/* vregs[a] = acc_i = (u32)(bswap32(ram[(u32)(vregs[b] + imm32)]) + (u32)vregs[a]) */
DI_HANDLER(fused_ld32be_add32_v) {
    uint32_t addr = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn);
    uint32_t loaded = di_bswap32(di_rd32(ram + addr));
    uint8_t a = di_a(insn);
    uint32_t r = loaded + (uint32_t)vregs[a];
    vregs[a] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld32be_mask_add32_v) {
    uint32_t mask = (uint32_t)di_frame(vregs)->s0_offset_mask;
    uint32_t addr = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn);
    uint32_t loaded = di_bswap32(di_rd32(ram + (addr & mask)));
    uint8_t a = di_a(insn);
    uint32_t r = loaded + (uint32_t)vregs[a];
    vregs[a] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_fwiden(DRAGOON_INTERP_PARAMS) {
    uint64_t u = di_fwiden_exact((uint32_t)acc_i);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld32be_fwiden_v) {
    uint32_t ua = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))));
    float f = di_u32_to_f32(ua);
    if (DRAGOON_INTERP_UNLIKELY(f != f)) {
        acc_i = ua;
        DRAGOON_INTERP_MUSTTAIL return cold_fused_fwiden(DRAGOON_INTERP_ARGS(pc, insn));
    }
    double d = (double)f;
    vregs[di_a(insn)] = di_f64_to_u64(d);
    acc_f = d;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld32be_mask_fwiden_v) {
    uint32_t mask = (uint32_t)di_frame(vregs)->s0_offset_mask;
    uint32_t ua = di_bswap32(di_rd32(ram + (((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)) & mask)));
    float f = di_u32_to_f32(ua);
    if (DRAGOON_INTERP_UNLIKELY(f != f)) {
        acc_i = ua;
        DRAGOON_INTERP_MUSTTAIL return cold_fused_fwiden(DRAGOON_INTERP_ARGS(pc, insn));
    }
    double d = (double)f;
    vregs[di_a(insn)] = di_f64_to_u64(d);
    acc_f = d;
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_fcut_st_mask(DRAGOON_INTERP_PARAMS) {
    uint32_t mask = (uint32_t)di_frame(vregs)->s0_offset_mask;
    uint32_t u = di_fcut_exact(vregs[di_a(insn)]);
    uint32_t at = ((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)) & mask;
    di_wr32(ram + at, di_bswap32(u));
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_fcut_st(DRAGOON_INTERP_PARAMS) {
    uint32_t u = di_fcut_exact(vregs[di_a(insn)]);
    uint32_t at = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn);
    di_wr32(ram + at, di_bswap32(u));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_fcut_st32be_mask_v) {
    uint64_t ua = vregs[di_a(insn)];
    uint32_t exp = (uint32_t)((ua >> 52) & 0x7ffu);
    if (DRAGOON_INTERP_UNLIKELY(exp >= 874u && exp <= 896u)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fused_fcut_st_mask(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint32_t u = ((uint32_t)(ua >> 32) & 0xc0000000u) | ((uint32_t)(ua >> 29) & 0x3fffffffu);
    uint32_t mask = (uint32_t)di_frame(vregs)->s0_offset_mask;
    uint32_t at = ((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)) & mask;
    di_wr32(ram + at, di_bswap32(u));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_fcut_st32be_v) {
    uint64_t ua = vregs[di_a(insn)];
    uint32_t exp = (uint32_t)((ua >> 52) & 0x7ffu);
    if (DRAGOON_INTERP_UNLIKELY(exp >= 874u && exp <= 896u)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fused_fcut_st(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint32_t u = ((uint32_t)(ua >> 32) & 0xc0000000u) | ((uint32_t)(ua >> 29) & 0x3fffffffu);
    uint32_t at = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn);
    di_wr32(ram + at, di_bswap32(u));
    DRAGOON_INTERP_NEXT();
}

/* acc_f = f32((f32(acc_f) * f32(vregs[a])) + f32(vregs[b])) (First NaN rule, non-fused rounding) */
DI_HANDLER(fused_fmul32_fadd32_f) {
    float x = di_acc_f32(acc_f);
    float y = di_u32_to_f32((uint32_t)vregs[di_a(insn)]);
    float z = di_u32_to_f32((uint32_t)vregs[di_b(insn)]);
    float p = x * y;
    float r = p + z;
    uint32_t u = di_f32_to_u32(r);
#if !defined(__x86_64__)
    if (DRAGOON_INTERP_UNLIKELY((u & 0x7fffffffu) > 0x7f800000u)) {
        uint32_t pu = di_f32_to_u32(p);
        if ((pu & 0x7fffffffu) > 0x7f800000u) pu = di_fix_nan32(0, di_f32_to_u32(x), di_f32_to_u32(y), pu);
        u = di_fix_nan32(0, pu, di_f32_to_u32(z), u);
    }
#endif
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_fmul64_fadd64_f) {
    double y = di_u64_to_f64(vregs[di_a(insn)]);
    double z = di_u64_to_f64(vregs[di_b(insn)]);
    double p = acc_f * y;
    double r = p + z;
    uint64_t u = di_f64_to_u64(r);
#if !defined(__x86_64__)
    if (DRAGOON_INTERP_UNLIKELY((u & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)) {
        uint64_t pu = di_f64_to_u64(p);
        if ((pu & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) pu = di_fix_nan64(0, di_f64_to_u64(acc_f), vregs[di_a(insn)], pu);
        u = di_fix_nan64(0, pu, vregs[di_b(insn)], u);
    }
#endif
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}

/* vregs[a] = acc_i = (i64)(i32)vregs[b] - (i64)(int32_t)imm32 */
DI_HANDLER(fused_sext32_sub64_vi) {
    vregs[di_a(insn)] = acc_i = (uint64_t)((int64_t)(int32_t)vregs[di_b(insn)] - (int64_t)di_imm32(insn));
    DRAGOON_INTERP_NEXT();
}

/* vregs[a] = acc_i = (i64)(i32)((u32)vregs[b] + imm32) */
DI_HANDLER(fused_add32_vi_sext64) {
    uint32_t r = (uint32_t)vregs[di_b(insn)] + di_uimm32(insn);
    vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int32_t)r;
    DRAGOON_INTERP_NEXT();
}

/* vregs[a] = acc_i = (i64)(i32)((u32)vregs[b] + (u32)vregs[c]) */
DI_HANDLER(fused_add32_vv_sext64) {
    uint32_t r = (uint32_t)vregs[di_b(insn)] + (uint32_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int32_t)r;
    DRAGOON_INTERP_NEXT();
}

/* vregs[a] = (u32)(vregs[a] + (i8)c); vregs[b] = (u32)(vregs[b] + (i8)d) */
DI_HANDLER(fused_add32_inplace2) {
    uint8_t a = di_a(insn), b = di_b(insn);
    vregs[a] = (uint32_t)((uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_c(insn));
    vregs[b] = acc_i = (uint32_t)((uint32_t)vregs[b] + (uint32_t)(int32_t)(int8_t)di_d(insn));
    DRAGOON_INTERP_NEXT();
}

/* vregs[a] += (i8)d; vregs[b] += (i8)(hi16 & 0xff); vregs[c] += (i8)(hi16 >> 8) */
DI_HANDLER(fused_add32_inplace3) {
    uint8_t a = di_a(insn), b = di_b(insn), c = di_c(insn);
    uint16_t hi = di_uhi16(insn);
    vregs[a] = (uint32_t)((uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_d(insn));
    vregs[b] = (uint32_t)((uint32_t)vregs[b] + (uint32_t)(int32_t)(int8_t)(uint8_t)hi);
    vregs[c] = acc_i = (uint32_t)((uint32_t)vregs[c] + (uint32_t)(int32_t)(int8_t)(uint8_t)(hi >> 8));
    DRAGOON_INTERP_NEXT();
}

/* cyc += d; if ((((u32)vregs[a] | (u32)vregs[b]) & (u32)c) != 0) pc += hi16 */
DI_HANDLER(fused_or_and32_cmp_ne0_br) {
    cyc += (int64_t)di_d(insn);
    DRAGOON_INTERP_BRANCH((((uint32_t)vregs[di_a(insn)] | (uint32_t)vregs[di_b(insn)]) & (uint32_t)di_c(insn)) != 0,
                          di_hi16(insn));
}

DI_HANDLER(fused_or_and32_cmp_eq0_br) {
    cyc += (int64_t)di_d(insn);
    DRAGOON_INTERP_BRANCH((((uint32_t)vregs[di_a(insn)] | (uint32_t)vregs[di_b(insn)]) & (uint32_t)di_c(insn)) == 0,
                          di_hi16(insn));
}

/* vregs[a] = acc_i = bswap32(ram[((u32)vregs[b] + (u32)vregs[c]) & mask]) */
DI_HANDLER(fused_ld32be_mask_reg) {
    uint32_t mask = (uint32_t)di_frame(vregs)->s0_offset_mask;
    uint32_t addr = ((uint32_t)vregs[di_b(insn)] + (uint32_t)vregs[di_c(insn)]) & mask;
    vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + addr));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld8u_mask_reg) {
    uint32_t mask = (uint32_t)di_frame(vregs)->s0_offset_mask;
    uint32_t addr = ((uint32_t)vregs[di_b(insn)] + (uint32_t)vregs[di_c(insn)]) & mask;
    vregs[di_a(insn)] = acc_i = ram[addr];
    DRAGOON_INTERP_NEXT();
}

/* Loop latch: vregs[a] += (i8)b; if (v != 0) { cyc += c; if (poll) cold; pc += hi16; } */
DI_HANDLER(fused_add32_vi_cmp_ne0_poll_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    int32_t cold_delta = (int32_t)(uint32_t)(*pc++);
    if (DRAGOON_INTERP_LIKELY(v != 0)) {
        cyc += (int64_t)di_c(insn);
        const DragoonInterpSetup *setup = di_frame(vregs)->setup;
        if (DRAGOON_INTERP_UNLIKELY(cyc > 0 || __atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
            DRAGOON_INTERP_DISPATCH(pc + cold_delta);
        }
        DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
    }
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_add32_vi_cmp_ne0_poll_br_nostop) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    int32_t cold_delta = (int32_t)(uint32_t)(*pc++);
    if (DRAGOON_INTERP_LIKELY(v != 0)) {
        cyc += (int64_t)di_c(insn);
        if (DRAGOON_INTERP_UNLIKELY(cyc > 0)) {
            DRAGOON_INTERP_DISPATCH(pc + cold_delta);
        }
        DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
    }
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(st32be_mask_chk_a) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t at = ((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)) & (uint32_t)f->s0_offset_mask;
    pc += 1;
    {
        uint8_t *prot = f->s0_prot_ptr;
        if (prot != NULL) {
            uint32_t pshift = (uint32_t)(f->s0_tbl_info & 0xffu);
            uint8_t hit = prot[at >> pshift] | prot[(at + 3u) >> pshift];
            if (DRAGOON_INTERP_UNLIKELY(hit != 0)) {
                DRAGOON_INTERP_MUSTTAIL return cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn));
            }
        }
    }
    {
        uint8_t *dirty = f->s0_dirty_ptr;
        if (dirty != NULL) {
            uint64_t ti = f->s0_tbl_info;
            uint32_t dshift = (uint32_t)((ti >> 8) & 0xffu);
            uint32_t beyond = (uint32_t)((ti >> 16) & 0xffffu);
            dirty[at >> dshift] = 1;
            if (3u > beyond) {
                dirty[(at + 3u - beyond) >> dshift] = 1;
            }
        }
    }
    di_wr32(ram + at, di_bswap32((uint32_t)acc_i));
    DRAGOON_INTERP_NEXT();
}

/* ---- Profile-driven Sync / Link / Uncounted Poll / Generic Fusions ---- */

DI_HANDLER(put32_3) {
    uint64_t w = *pc++;
    di_wr32(state + di_uhi16(insn), (uint32_t)vregs[di_a(insn)]);
    di_wr32(state + (uint16_t)w, (uint32_t)vregs[di_b(insn)]);
    di_wr32(state + (uint16_t)(w >> 16), (uint32_t)vregs[di_c(insn)]);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put64_3) {
    uint64_t w = *pc++;
    di_wr64(state + di_uhi16(insn), vregs[di_a(insn)]);
    di_wr64(state + (uint16_t)w, vregs[di_b(insn)]);
    di_wr64(state + (uint16_t)(w >> 16), vregs[di_c(insn)]);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(mov_v_to_p0p1) {
    pin0 = vregs[di_a(insn)];
    pin1 = vregs[di_b(insn)];
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(mov_v_to_p0_jmp) {
    pin0 = vregs[di_b(insn)];
    DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn));
}

DI_HANDLER(mov_v_to_p1_jmp) {
    pin1 = vregs[di_b(insn)];
    DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn));
}

DI_HANDLER(mov_p0_link_direct) {
    pin0 = vregs[di_b(insn)];
    cyc += (int64_t)di_uimm32(insn);
    const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);
    DRAGOON_INTERP_DISPATCH(target);
}

DI_HANDLER(mov_p1_link_direct) {
    pin1 = vregs[di_b(insn)];
    cyc += (int64_t)di_uimm32(insn);
    const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);
    DRAGOON_INTERP_DISPATCH(target);
}

DI_HANDLER(mov_p0_link_direct_tbl) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint64_t d = vregs[di_a(insn)] - f->link_start;
    pin0 = vregs[di_b(insn)];
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    pc += 1;
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            cyc += (int64_t)di_uimm32(insn);
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

DI_HANDLER(mov_p1_link_direct_tbl) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint64_t d = vregs[di_a(insn)] - f->link_start;
    pin1 = vregs[di_b(insn)];
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    pc += 1;
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            cyc += (int64_t)di_uimm32(insn);
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

DI_HANDLER(poll_uncounted_mov1_jmp) {
    int32_t cold_delta = (int32_t)(uint32_t)(*pc++);
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    vregs[di_b(insn)] = vregs[di_c(insn)];
    DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
}

DI_HANDLER(poll_uncounted_mov2_jmp) {
    uint64_t w = *pc++;
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + (int32_t)(w >> 32));
    }
    vregs[di_b(insn)] = vregs[di_c(insn)];
    vregs[di_d(insn)] = vregs[(uint8_t)w];
    DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
}

/* Get32(reg_off=ulo16) -> Fast Unmasked St32be(base=vregs[b], off=hi16) */
DI_HANDLER(fused_get32_st32be_v) {
    uint32_t val = di_rd32(state + di_ulo16(insn));
    uint32_t addr = (uint32_t)vregs[di_b(insn)] + (uint32_t)(int32_t)di_hi16(insn);
    di_wr32(ram + addr, di_bswap32(val));
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_get64_fcut_st(DRAGOON_INTERP_PARAMS) {
    uint32_t u = di_fcut_exact(di_rd64(state + di_ulo16(insn)));
    uint32_t addr = (uint32_t)vregs[di_b(insn)] + (uint32_t)(int32_t)di_hi16(insn);
    di_wr32(ram + addr, di_bswap32(u));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_get64_fcut_st32be_v) {
    uint64_t ua = di_rd64(state + di_ulo16(insn));
    uint32_t exp = (uint32_t)((ua >> 52) & 0x7ffu);
    if (DRAGOON_INTERP_UNLIKELY(exp >= 874u && exp <= 896u)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fused_get64_fcut_st(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint32_t u = ((uint32_t)(ua >> 32) & 0xc0000000u) | ((uint32_t)(ua >> 29) & 0x3fffffffu);
    uint32_t addr = (uint32_t)vregs[di_b(insn)] + (uint32_t)(int32_t)di_hi16(insn);
    di_wr32(ram + addr, di_bswap32(u));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_get32_and32_imm) {
    uint32_t r = di_rd32(state + di_ulo16(insn)) & (uint32_t)di_uhi16(insn);
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_get32_add32_imm) {
    uint32_t r = di_rd32(state + di_ulo16(insn)) + (uint32_t)(int32_t)di_hi16(insn);
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld32be_2_v) {
    uint64_t w = *pc++;
    uint32_t base = (uint32_t)vregs[di_c(insn)];
    uint32_t v0 = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)w)));
    uint32_t v1 = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(w >> 32))));
    vregs[di_a(insn)] = v0;
    vregs[di_b(insn)] = acc_i = v1;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld32be_2_p0) {
    uint32_t base = (uint32_t)pin0;
    uint32_t v0 = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(int32_t)di_lo16(insn))));
    uint32_t v1 = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(int32_t)di_hi16(insn))));
    vregs[di_a(insn)] = v0;
    vregs[di_b(insn)] = acc_i = v1;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_st32be_2_v) {
    uint64_t w = *pc++;
    uint32_t base = (uint32_t)vregs[di_c(insn)];
    di_wr32(ram + (uint32_t)(base + (uint32_t)w), di_bswap32((uint32_t)vregs[di_a(insn)]));
    di_wr32(ram + (uint32_t)(base + (uint32_t)(w >> 32)), di_bswap32((uint32_t)vregs[di_b(insn)]));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_st32be_p0_p0) {
    di_wr32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)pin0));
    DRAGOON_INTERP_NEXT();
}

/* Fused Check(Ask::Address) + Check(Ask::Tables) on same Space 0 base (no protect, i16 spans). */
DI_HANDLER(fused_check_addr32_tables_fast) {
    uint8_t a = di_a(insn);
    uint32_t base = (uint32_t)((a == 255) ? pin0 : (a == 254) ? pin1 : vregs[a]);
    uint8_t flags = di_b(insn);
    int32_t lo0 = (int32_t)di_lo16(insn);
    int32_t hi0 = (int32_t)di_hi16(insn);
    uint64_t w = *pc++;
    int32_t lo1 = (int32_t)(int16_t)(uint16_t)w;
    int32_t hi1 = (int32_t)(int16_t)(uint16_t)(w >> 16);
    int32_t cold_delta = (int32_t)(w >> 32);
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t start = base + (uint32_t)lo0;
    uint32_t cmask = (uint32_t)f->s0_check_mask;
    uint32_t align0_m1 = (uint32_t)(flags & 0x0fu);
    uint64_t piece_size = (uint64_t)(~cmask) + 1u;
    uint32_t len0 = (uint32_t)(hi0 - lo0);
    if (DRAGOON_INTERP_UNLIKELY((start & align0_m1) != 0 || ((start & cmask) != (uint32_t)f->s0_check_value) ||
                                ((uint64_t)(start & ~cmask) + len0 > piece_size))) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    uint64_t ti = f->s0_tbl_info;
    uint8_t *dirty = f->s0_dirty_ptr;
    uint32_t mask = (uint32_t)f->s0_offset_mask;
    uint32_t align1 = (uint32_t)(flags >> 4);
    uint32_t beyond = (uint32_t)((ti >> 16) & 0xffffu);
    int32_t end = (hi1 - lo1 <= (int32_t)align1) ? lo1 : (hi1 - 1 - (int32_t)beyond);
    if (end < lo1) end = lo1;
    uint32_t shift = (uint32_t)((ti >> 8) & 0xffu);
    int32_t step = 1 << shift;
    for (int32_t o = lo1; o < end; o += step) {
        dirty[((base + (uint32_t)o) & mask) >> shift] = 1;
    }
    dirty[((base + (uint32_t)end) & mask) >> shift] = 1;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_shl32_or32_v) {
    uint32_t r = ((uint32_t)vregs[di_b(insn)] << (di_d(insn) & 31u)) | (uint32_t)vregs[di_c(insn)];
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_shru32_and32_v) {
    uint32_t mask = (uint32_t)(*pc++);
    uint32_t r = ((uint32_t)vregs[di_b(insn)] >> (di_c(insn) & 31u)) & mask;
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

#define DEF_FOP32_TO_F64(name, expr)                                                                                   \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_##name##32_to_f64(DRAGOON_INTERP_PARAMS) {        \
        uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)];                                   \
        float a = di_u32_to_f32(ua), b = di_u32_to_f32(ub);                                                            \
        float r = (expr);                                                                                              \
        uint32_t u = fp_nan32_first(ua, ub, di_f32_to_u32(r));                                                         \
        uint64_t du = ((u & 0x7fffffffu) > 0x7f800000u) ? di_ftof_nan(0, u) : di_f64_to_u64((double)di_u32_to_f32(u)); \
        vregs[di_a(insn)] = du;                                                                                        \
        acc_f = di_u64_to_f64(du);                                                                                     \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }                                                                                                                  \
    DI_HANDLER(fused_##name##32_to_f64) {                                                                              \
        float a = di_u32_to_f32((uint32_t)vregs[di_b(insn)]);                                                          \
        float b = di_u32_to_f32((uint32_t)vregs[di_c(insn)]);                                                          \
        float r = (expr);                                                                                              \
        if (DRAGOON_INTERP_UNLIKELY(r != r)) {                                                                         \
            DRAGOON_INTERP_MUSTTAIL return cold_fused_##name##32_to_f64(DRAGOON_INTERP_ARGS(pc, insn));                \
        }                                                                                                              \
        double d = (double)r;                                                                                          \
        vregs[di_a(insn)] = di_f64_to_u64(d);                                                                          \
        acc_f = d;                                                                                                     \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

DEF_FOP32_TO_F64(fmul, a * b)
DEF_FOP32_TO_F64(fadd, a + b)
DEF_FOP32_TO_F64(fsub, a - b)

DI_HANDLER(fused_guard_cmp32_eq_vi) {
    if (DRAGOON_INTERP_UNLIKELY((uint32_t)vregs[di_a(insn)] != (uint32_t)(int32_t)di_lo16(insn))) {
        DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
    }
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_guard_cmp32_ne_vi) {
    if (DRAGOON_INTERP_UNLIKELY((uint32_t)vregs[di_a(insn)] == (uint32_t)(int32_t)di_lo16(insn))) {
        DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn));
    }
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_and32_vi_poll_uncounted) {
    int32_t cold_delta = (int32_t)(uint32_t)(*pc++);
    uint32_t r = (uint32_t)vregs[di_b(insn)] & di_uimm32(insn);
    vregs[di_a(insn)] = acc_i = r;
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_and32_ai_poll_uncounted) {
    int32_t cold_delta = (int32_t)(uint32_t)(*pc++);
    uint32_t r = (uint32_t)acc_i & di_uimm32(insn);
    vregs[di_a(insn)] = acc_i = r;
    const DragoonInterpSetup *setup = di_frame(vregs)->setup;
    if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + setup->off_stop, __ATOMIC_RELAXED) != 0)) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    DRAGOON_INTERP_NEXT();
}

/* ---- Wave 1 Profile-driven Guest-Agnostic Fusions ---- */

DI_HANDLER(put32_p0) {
    di_wr32(state + di_uimm32(insn), (uint32_t)pin0);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put32_p1) {
    di_wr32(state + di_uimm32(insn), (uint32_t)pin1);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put32_imm2) {
    uint64_t w = *pc++;
    di_wr32(state + di_ulo16(insn), (uint32_t)w);
    di_wr32(state + di_uhi16(insn), (uint32_t)(w >> 32));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put32_imm_and_v) {
    uint32_t imm = (uint32_t)(*pc++);
    di_wr32(state + di_ulo16(insn), (uint32_t)vregs[di_a(insn)]);
    di_wr32(state + di_uhi16(insn), imm);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put32_and_64_v) {
    di_wr32(state + di_ulo16(insn), (uint32_t)vregs[di_a(insn)]);
    di_wr64(state + di_uhi16(insn), vregs[di_b(insn)]);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put64_8) {
    uint64_t w1 = *pc++;
    uint64_t o0 = *pc++;
    uint64_t o1 = *pc++;
    di_wr64(state + (uint16_t)o0, vregs[di_a(insn)]);
    di_wr64(state + (uint16_t)(o0 >> 16), vregs[di_b(insn)]);
    di_wr64(state + (uint16_t)(o0 >> 32), vregs[di_c(insn)]);
    di_wr64(state + (uint16_t)(o0 >> 48), vregs[di_d(insn)]);
    di_wr64(state + (uint16_t)o1, vregs[(uint8_t)w1]);
    di_wr64(state + (uint16_t)(o1 >> 16), vregs[(uint8_t)(w1 >> 8)]);
    di_wr64(state + (uint16_t)(o1 >> 32), vregs[(uint8_t)(w1 >> 16)]);
    di_wr64(state + (uint16_t)(o1 >> 48), vregs[(uint8_t)(w1 >> 24)]);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(put32_2_jmp) {
    int32_t disp = (int32_t)(uint32_t)(*pc++);
    di_wr32(state + di_ulo16(insn), (uint32_t)vregs[di_a(insn)]);
    di_wr32(state + di_uhi16(insn), (uint32_t)vregs[di_b(insn)]);
    DRAGOON_INTERP_DISPATCH(pc + disp);
}

DI_HANDLER(put32_imm_link_direct) {
    uint64_t w = *pc++;
    di_wr32(state + di_uimm32(insn), (uint32_t)w);
    cyc += (int64_t)(uint32_t)(w >> 32);
    const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);
    DRAGOON_INTERP_DISPATCH(target);
}

DI_HANDLER(put32_imm_link_direct_tbl) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint64_t d = vregs[di_a(insn)] - f->link_start;
    uint64_t w = *pc++;
    di_wr32(state + di_uimm32(insn), (uint32_t)w);
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    pc += 1;
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            cyc += (int64_t)(uint32_t)(w >> 32);
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

DI_HANDLER(fused_add32_vi_cmp_sle_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    DRAGOON_INTERP_BRANCH((int32_t)v <= (int32_t)di_lo16(insn), di_hi16(insn));
}

DI_HANDLER(fused_add32_vi_cmp_sgt_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    DRAGOON_INTERP_BRANCH((int32_t)v > (int32_t)di_lo16(insn), di_hi16(insn));
}

DI_HANDLER(fused_add32_vi_cmp_sge_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    DRAGOON_INTERP_BRANCH((int32_t)v >= (int32_t)di_lo16(insn), di_hi16(insn));
}

DI_HANDLER(fused_sext32_cmp32_eq_vi_br) {
    uint32_t x = (uint32_t)vregs[di_b(insn)];
    vregs[di_a(insn)] = (uint64_t)(int64_t)(int32_t)x;
    DRAGOON_INTERP_BRANCH(x == (uint32_t)(int32_t)di_lo16(insn), di_hi16(insn));
}

DI_HANDLER(fused_sext32_cmp32_ne_vi_br) {
    uint32_t x = (uint32_t)vregs[di_b(insn)];
    vregs[di_a(insn)] = (uint64_t)(int64_t)(int32_t)x;
    DRAGOON_INTERP_BRANCH(x != (uint32_t)(int32_t)di_lo16(insn), di_hi16(insn));
}

DI_HANDLER(fused_get32_cmp32_eq_vi_br) {
    uint32_t imm = (uint32_t)(*pc++);
    uint32_t x = di_rd32(state + di_ulo16(insn));
    uint8_t dst = di_a(insn);
    if (dst != 255) vregs[dst] = x;
    acc_i = x;
    DRAGOON_INTERP_BRANCH(x == imm, di_hi16(insn));
}

DI_HANDLER(fused_get32_cmp32_ne_vi_br) {
    uint32_t imm = (uint32_t)(*pc++);
    uint32_t x = di_rd32(state + di_ulo16(insn));
    uint8_t dst = di_a(insn);
    if (dst != 255) vregs[dst] = x;
    acc_i = x;
    DRAGOON_INTERP_BRANCH(x != imm, di_hi16(insn));
}

DI_HANDLER(fused_get32_and32_imm_cmp_eq0_br) {
    uint32_t mask = (uint32_t)(*pc++);
    uint32_t x = di_rd32(state + di_ulo16(insn));
    DRAGOON_INTERP_BRANCH((x & mask) == 0, di_hi16(insn));
}

DI_HANDLER(fused_get32_and32_imm_cmp_ne0_br) {
    uint32_t mask = (uint32_t)(*pc++);
    uint32_t x = di_rd32(state + di_ulo16(insn));
    DRAGOON_INTERP_BRANCH((x & mask) != 0, di_hi16(insn));
}

DI_HANDLER(fused_get32_sext64) {
    uint64_t r = (uint64_t)(int64_t)(int32_t)di_rd32(state + di_uimm32(insn));
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_shl32_and32_v) {
    uint32_t mask = (uint32_t)(*pc++);
    uint32_t r = ((uint32_t)vregs[di_b(insn)] << (di_c(insn) & 31u)) & mask;
    vregs[di_a(insn)] = acc_i = r;
    DRAGOON_INTERP_NEXT();
}

/* Word 1: enc_lohi(op, dst_vreg, align_m1, reg_off16, lo16); Word 2: len32 | (cold_delta32 << 32) */
DI_HANDLER(fused_get32_check_addr32_fast) {
    uint32_t base = di_rd32(state + di_ulo16(insn));
    vregs[di_a(insn)] = acc_i = base;
    uint64_t w = *pc++;
    uint32_t len = (uint32_t)w;
    int32_t cold_delta = (int32_t)(w >> 32);
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t start = base + (uint32_t)(int32_t)di_hi16(insn);
    uint32_t cmask = (uint32_t)f->s0_check_mask;
    uint64_t piece_size = (uint64_t)(~cmask) + 1u;
    if (DRAGOON_INTERP_UNLIKELY((start & di_b(insn)) != 0 || ((start & cmask) != (uint32_t)f->s0_check_value) ||
                                ((uint64_t)(start & (uint32_t)f->s0_offset_mask) + len > piece_size))) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    DRAGOON_INTERP_NEXT();
}

/* Word 1: enc(op, dst_val, base_slot, lo_sub_cval); Word 2: limit32 | (off16 << 32) | (cold_delta16 << 48) */
DI_HANDLER(fused_check_addr32_ld32be) {
    uint32_t base = (uint32_t)vregs[di_b(insn)];
    uint64_t w = *pc++;
    uint32_t rel = base + di_uimm32(insn);
    if (DRAGOON_INTERP_UNLIKELY(rel > (uint32_t)w)) {
        DRAGOON_INTERP_DISPATCH(pc + (int16_t)(w >> 48));
    }
    uint32_t v = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)(w >> 32))));
    vregs[di_a(insn)] = acc_i = v;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_check_addr32_ld8u) {
    uint32_t base = (uint32_t)vregs[di_b(insn)];
    uint64_t w = *pc++;
    uint32_t rel = base + di_uimm32(insn);
    if (DRAGOON_INTERP_UNLIKELY(rel > (uint32_t)w)) {
        DRAGOON_INTERP_DISPATCH(pc + (int16_t)(w >> 48));
    }
    uint32_t v = ram[(uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)(w >> 32))];
    vregs[di_a(insn)] = acc_i = v;
    DRAGOON_INTERP_NEXT();
}

/* Word 1: enc_lohi(op, dst_base, dst_val, reg_off16, load_off16)
 * Word 2: lo16 | (len12 << 16) | (align_m1_4 << 28) | (cold_delta32 << 32) */
DI_HANDLER(fused_get32_check_addr32_ld32be) {
    uint32_t base = di_rd32(state + di_ulo16(insn));
    vregs[di_a(insn)] = base;
    uint64_t w = *pc++;
    int32_t lo = (int32_t)(int16_t)(uint16_t)w;
    uint32_t len = (uint32_t)((w >> 16) & 0xfffu);
    uint32_t align_m1 = (uint32_t)((w >> 28) & 0xfu);
    int32_t cold_delta = (int32_t)(w >> 32);
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t start = base + (uint32_t)lo;
    uint32_t cmask = (uint32_t)f->s0_check_mask;
    uint64_t piece_size = (uint64_t)(~cmask) + 1u;
    if (DRAGOON_INTERP_UNLIKELY((start & align_m1) != 0 || ((start & cmask) != (uint32_t)f->s0_check_value) ||
                                ((uint64_t)(start & (uint32_t)f->s0_offset_mask) + len > piece_size))) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    uint32_t v = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(int32_t)di_hi16(insn))));
    vregs[di_b(insn)] = acc_i = v;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_get32_check_addr32_ld8u) {
    uint32_t base = di_rd32(state + di_ulo16(insn));
    vregs[di_a(insn)] = base;
    uint64_t w = *pc++;
    int32_t lo = (int32_t)(int16_t)(uint16_t)w;
    uint32_t len = (uint32_t)((w >> 16) & 0xfffu);
    uint32_t align_m1 = (uint32_t)((w >> 28) & 0xfu);
    int32_t cold_delta = (int32_t)(w >> 32);
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t start = base + (uint32_t)lo;
    uint32_t cmask = (uint32_t)f->s0_check_mask;
    uint64_t piece_size = (uint64_t)(~cmask) + 1u;
    if (DRAGOON_INTERP_UNLIKELY((start & align_m1) != 0 || ((start & cmask) != (uint32_t)f->s0_check_value) ||
                                ((uint64_t)(start & (uint32_t)f->s0_offset_mask) + len > piece_size))) {
        DRAGOON_INTERP_DISPATCH(pc + cold_delta);
    }
    uint32_t v = ram[(uint32_t)(base + (uint32_t)(int32_t)di_hi16(insn))];
    vregs[di_b(insn)] = acc_i = v;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_get32_ld32be_chk) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t base = di_rd32(state + di_ulo16(insn));
    vregs[di_a(insn)] = base;
    uint32_t addr = base + (uint32_t)(int32_t)di_hi16(insn);
    pc += 1;
    if (DRAGOON_INTERP_LIKELY((addr & (uint32_t)f->s0_check_mask) == (uint32_t)f->s0_check_value &&
                              (uint64_t)(addr & (uint32_t)f->s0_offset_mask) + 4u <= (uint64_t)(~(uint32_t)f->s0_check_mask) + 1u)) {
        vregs[di_b(insn)] = acc_i = di_bswap32(di_rd32(ram + addr));
        DRAGOON_INTERP_NEXT();
    }
    DRAGOON_INTERP_MUSTTAIL return cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn));
}

DI_HANDLER(fused_get32_ld8u_chk) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t base = di_rd32(state + di_ulo16(insn));
    vregs[di_a(insn)] = base;
    uint32_t addr = base + (uint32_t)(int32_t)di_hi16(insn);
    pc += 1;
    if (DRAGOON_INTERP_LIKELY((addr & (uint32_t)f->s0_check_mask) == (uint32_t)f->s0_check_value)) {
        vregs[di_b(insn)] = acc_i = ram[addr];
        DRAGOON_INTERP_NEXT();
    }
    DRAGOON_INTERP_MUSTTAIL return cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn));
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_ld8u_chk_add32(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)(pc[-1]);
    uint32_t old_base = (uint32_t)vregs[di_b(insn)];
    uint64_t ret = di_load_general(state, ram, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(ret != 0)) return ret;
    uint32_t nv = old_base + (uint32_t)(int32_t)(int8_t)di_d(insn);
    vregs[di_c(insn)] = acc_i = nv;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld8u_chk_add32_vi) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t base = (uint32_t)vregs[di_b(insn)];
    uint32_t addr = base + (uint32_t)(int32_t)di_hi16(insn);
    pc += 1;
    if (DRAGOON_INTERP_LIKELY((addr & (uint32_t)f->s0_check_mask) == (uint32_t)f->s0_check_value)) {
        vregs[di_a(insn)] = ram[addr];
        uint32_t nv = base + (uint32_t)(int32_t)(int8_t)di_d(insn);
        vregs[di_c(insn)] = acc_i = nv;
        DRAGOON_INTERP_NEXT();
    }
    DRAGOON_INTERP_MUSTTAIL return cold_fused_ld8u_chk_add32(DRAGOON_INTERP_ARGS(pc, insn));
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_ld32be_chk_chase0(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold0 = (const DragoonColdExit *)(uintptr_t)(pc[-2]);
    const DragoonColdExit *cold1 = (const DragoonColdExit *)(uintptr_t)(pc[-1]);
    uint64_t ret = di_load_general(state, ram, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold0);
    if (DRAGOON_INTERP_UNLIKELY(ret != 0)) return ret;
    ret = di_load_general(state, ram, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold1);
    if (DRAGOON_INTERP_UNLIKELY(ret != 0)) return ret;
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_ld32be_chk_chase1(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold0 = (const DragoonColdExit *)(uintptr_t)(pc[-2]);
    const DragoonColdExit *cold1 = (const DragoonColdExit *)(uintptr_t)(pc[-1]);
    vregs[cold0->dst_slot] = acc_i;
    uint64_t ret = di_load_general(state, ram, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold1);
    if (DRAGOON_INTERP_UNLIKELY(ret != 0)) return ret;
    DRAGOON_INTERP_NEXT();
}

/* Pointer chase: p = *(be32*)(vregs[b] + lo16); vregs[a] = acc_i = *(be32*)(p + hi16) */
DI_HANDLER(fused_ld32be_chk_chase) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t cmask = (uint32_t)f->s0_check_mask;
    uint32_t cval = (uint32_t)f->s0_check_value;
    uint32_t omask = (uint32_t)f->s0_offset_mask;
    uint64_t psize = (uint64_t)(~cmask) + 1u;
    uint32_t a0 = (uint32_t)vregs[di_b(insn)] + (uint32_t)(int32_t)di_lo16(insn);
    pc += 2;
    if (DRAGOON_INTERP_UNLIKELY((a0 & cmask) != cval || (uint64_t)(a0 & omask) + 4u > psize)) {
        DRAGOON_INTERP_MUSTTAIL return cold_fused_ld32be_chk_chase0(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint32_t p = di_bswap32(di_rd32(ram + a0));
    uint32_t a1 = p + (uint32_t)(int32_t)di_hi16(insn);
    if (DRAGOON_INTERP_UNLIKELY((a1 & cmask) != cval || (uint64_t)(a1 & omask) + 4u > psize)) {
        acc_i = p;
        DRAGOON_INTERP_MUSTTAIL return cold_fused_ld32be_chk_chase1(DRAGOON_INTERP_ARGS(pc, insn));
    }
    vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + a1));
    DRAGOON_INTERP_NEXT();
}

/* ---- Direct Guest-Register Shadowing Sync/Link Ops ---- */

DI_HANDLER(mov3_vv) {
    uint16_t hi = di_uhi16(insn);
    vregs[di_a(insn)] = vregs[di_b(insn)];
    vregs[di_c(insn)] = vregs[di_d(insn)];
    vregs[(uint8_t)hi] = vregs[(uint8_t)(hi >> 8)];
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(mov4_vv) {
    uint64_t w = *pc++;
    uint16_t hi = di_uhi16(insn);
    vregs[di_a(insn)] = vregs[di_b(insn)];
    vregs[di_c(insn)] = vregs[di_d(insn)];
    vregs[(uint8_t)hi] = vregs[(uint8_t)(hi >> 8)];
    vregs[(uint8_t)w] = vregs[(uint8_t)(w >> 8)];
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(const32_to_v2) {
    uint64_t w = *pc++;
    vregs[di_a(insn)] = (uint32_t)w;
    vregs[di_b(insn)] = (uint32_t)(w >> 32);
    DRAGOON_INTERP_NEXT();
}

/* Word 1: enc(op, dst, tick8, imm32); Word 2: patch_target64 */
DI_HANDLER(const32_to_v_link_direct) {
    vregs[di_a(insn)] = di_uimm32(insn);
    cyc += (int64_t)di_b(insn);
    const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);
    DRAGOON_INTERP_DISPATCH(target);
}

/* Word 1: enc(op, pc_slot, dst, imm32); Word 2: ColdExit* */
DI_HANDLER(const32_to_v_link_direct_tbl) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint64_t d = vregs[di_a(insn)] - f->link_start;
    vregs[di_b(insn)] = di_uimm32(insn);
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    pc += 1;
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

/* Word 1: enc(op, dst, src, tick32); Word 2: patch_target64 */
DI_HANDLER(mov_v_to_v_link_direct) {
    vregs[di_a(insn)] = vregs[di_b(insn)];
    cyc += (int64_t)di_uimm32(insn);
    const uint64_t *target = (const uint64_t *)(uintptr_t)__atomic_load_n(pc, __ATOMIC_ACQUIRE);
    DRAGOON_INTERP_DISPATCH(target);
}

/* Word 1: enc_abcd(op, pc_slot, dst, src, 0, tick16); Word 2: ColdExit* */
DI_HANDLER(mov_v_to_v_link_direct_tbl) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint64_t d = vregs[di_a(insn)] - f->link_start;
    vregs[di_b(insn)] = vregs[di_c(insn)];
    uint64_t meta = f->link_meta;
    uint32_t s = (uint32_t)(meta & 0xffu);
    uint32_t count = (uint32_t)(meta >> 32);
    uint64_t idx = (d >> s) | (d << ((-s) & 63u));
    pc += 1;
    if (DRAGOON_INTERP_LIKELY(idx < count)) {
        uintptr_t code = (uintptr_t)__atomic_load_n(f->link_tbl + idx, __ATOMIC_ACQUIRE);
        if (DRAGOON_INTERP_LIKELY(code != 0)) {
            cyc += (int64_t)di_uhi16(insn);
            DRAGOON_INTERP_DISPATCH((const uint64_t *)code);
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_link_miss(DRAGOON_INTERP_ARGS(pc, insn));
}

/* ---- Batch load/store, pin0 64-bit, and checked byte-loop fusions ---- */

DI_HANDLER(ld64be_p0_v) {
    vregs[di_a(insn)] = acc_i = di_bswap64(di_rd64(ram + (uint32_t)((uint32_t)pin0 + di_uimm32(insn))));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(st64be_p0_v) {
    di_wr64(ram + (uint32_t)((uint32_t)pin0 + di_uimm32(insn)), di_bswap64(vregs[di_a(insn)]));
    DRAGOON_INTERP_NEXT();
}

/* Word 1: enc_abcd(op, d0, d1, d2, d3, base); Word 2: 4 x i16 offsets */
DI_HANDLER(fused_ld32be_4_v) {
    uint64_t w = *pc++;
    uint32_t base = (uint32_t)vregs[di_uhi16(insn)];
    uint32_t v0 = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)w)));
    uint32_t v1 = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)(w >> 16))));
    uint32_t v2 = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)(w >> 32))));
    uint32_t v3 = di_bswap32(di_rd32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)(w >> 48))));
    vregs[di_a(insn)] = v0;
    vregs[di_b(insn)] = v1;
    vregs[di_c(insn)] = v2;
    vregs[di_d(insn)] = acc_i = v3;
    DRAGOON_INTERP_NEXT();
}

/* Word 1: enc_abcd(op, s0, s1, s2, s3, base); Word 2: 4 x i16 offsets */
DI_HANDLER(fused_st32be_4_v) {
    uint64_t w = *pc++;
    uint32_t base = (uint32_t)vregs[di_uhi16(insn)];
    di_wr32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)w), di_bswap32((uint32_t)vregs[di_a(insn)]));
    di_wr32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)(w >> 16)), di_bswap32((uint32_t)vregs[di_b(insn)]));
    di_wr32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)(w >> 32)), di_bswap32((uint32_t)vregs[di_c(insn)]));
    di_wr32(ram + (uint32_t)(base + (uint32_t)(int32_t)(int16_t)(uint16_t)(w >> 48)), di_bswap32((uint32_t)vregs[di_d(insn)]));
    DRAGOON_INTERP_NEXT();
}

/* Word 1: enc_abcd(op, s0, s1, base, 0, 0); Word 2: off0 | (off1 << 32) */
DI_HANDLER(fused_fcut_st32be_2_v) {
    uint64_t w = *pc++;
    uint32_t base = (uint32_t)vregs[di_c(insn)];
    uint64_t x0 = vregs[di_a(insn)];
    uint64_t x1 = vregs[di_b(insn)];
    uint32_t e0 = (uint32_t)((x0 >> 52) & 0x7ffu);
    uint32_t e1 = (uint32_t)((x1 >> 52) & 0x7ffu);
    uint32_t r0 = DRAGOON_INTERP_UNLIKELY(e0 >= 874u && e0 <= 896u)
                      ? di_fcut_exact(x0)
                      : (((uint32_t)(x0 >> 32) & 0xc0000000u) | ((uint32_t)(x0 >> 29) & 0x3fffffffu));
    uint32_t r1 = DRAGOON_INTERP_UNLIKELY(e1 >= 874u && e1 <= 896u)
                      ? di_fcut_exact(x1)
                      : (((uint32_t)(x1 >> 32) & 0xc0000000u) | ((uint32_t)(x1 >> 29) & 0x3fffffffu));
    di_wr32(ram + (uint32_t)(base + (uint32_t)w), di_bswap32(r0));
    di_wr32(ram + (uint32_t)(base + (uint32_t)(w >> 32)), di_bswap32(r1));
    DRAGOON_INTERP_NEXT();
}

/* Word 1: enc_abcd(op, val_slot, base_slot, dst_add, delta_i8, off_i16); Word 2: ColdExit* */
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_st8_chk_add32_vi(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)pc[-1];
    uint32_t base = (uint32_t)vregs[di_b(insn)];
    uint64_t rc = di_store_general(state, ram, &cyc, vregs, acc_i, acc_f, &pin0, &pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(rc != 0)) {
        return rc;
    }
    vregs[di_c(insn)] = acc_i = (uint32_t)(base + (int32_t)(int8_t)di_d(insn));
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_st8_chk_add32_vi) {
    pc += 1;
    uint32_t base = (uint32_t)vregs[di_b(insn)];
    uint32_t addr = base + (uint32_t)(int32_t)di_hi16(insn);
    const DragoonInterpFrame *f = di_frame(vregs);
    if (DRAGOON_INTERP_LIKELY((addr & (uint32_t)f->s0_check_mask) == (uint32_t)f->s0_check_value)) {
        uint64_t ti = f->s0_tbl_info;
        uint32_t at = addr & (uint32_t)f->s0_offset_mask;
        if (DRAGOON_INTERP_LIKELY(!(ti & (1ULL << 32)) || f->s0_prot_ptr[at >> (ti & 0xffu)] == 0)) {
            if (ti & (1ULL << 33)) f->s0_dirty_ptr[at >> ((ti >> 8) & 0xffu)] = 1;
            ram[addr] = (uint8_t)vregs[di_a(insn)];
            vregs[di_c(insn)] = acc_i = (uint32_t)(base + (int32_t)(int8_t)di_d(insn));
            DRAGOON_INTERP_NEXT();
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_fused_st8_chk_add32_vi(DRAGOON_INTERP_ARGS(pc, insn));
}

/* Word 1: enc_abcd(op, ld_base, st_base, ld_off_i8, st_off_i8, 0); Word 2: ld ColdExit*; Word 3: st ColdExit* */
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t cold_fused_ld8u_chk_st8_chk(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold_ld = (const DragoonColdExit *)(uintptr_t)pc[-2];
    const DragoonColdExit *cold_st = (const DragoonColdExit *)(uintptr_t)pc[-1];
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t laddr = (uint32_t)vregs[di_a(insn)] + (uint32_t)(int32_t)(int8_t)di_c(insn);
    if ((laddr & (uint32_t)f->s0_check_mask) == (uint32_t)f->s0_check_value) {
        acc_i = ram[laddr];
    } else {
        uint64_t rc = di_load_general(state, ram, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold_ld);
        if (DRAGOON_INTERP_UNLIKELY(rc != 0)) {
            return rc;
        }
    }
    uint64_t rc = di_store_general(state, ram, &cyc, vregs, acc_i, acc_f, &pin0, &pin1, cold_st);
    if (DRAGOON_INTERP_UNLIKELY(rc != 0)) {
        return rc;
    }
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld8u_chk_st8_chk) {
    pc += 2;
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t cmask = (uint32_t)f->s0_check_mask;
    uint32_t cval = (uint32_t)f->s0_check_value;
    uint32_t laddr = (uint32_t)vregs[di_a(insn)] + (uint32_t)(int32_t)(int8_t)di_c(insn);
    uint32_t saddr = (uint32_t)vregs[di_b(insn)] + (uint32_t)(int32_t)(int8_t)di_d(insn);
    uint64_t ti = f->s0_tbl_info;
    if (DRAGOON_INTERP_LIKELY(((laddr & cmask) == cval) && ((saddr & cmask) == cval))) {
        uint32_t sat = saddr & (uint32_t)f->s0_offset_mask;
        if (DRAGOON_INTERP_LIKELY(!(ti & (1ULL << 32)) || f->s0_prot_ptr[sat >> (ti & 0xffu)] == 0)) {
            uint8_t byte_v = ram[laddr];
            if (ti & (1ULL << 33)) f->s0_dirty_ptr[sat >> ((ti >> 8) & 0xffu)] = 1;
            ram[saddr] = byte_v;
            acc_i = byte_v;
            DRAGOON_INTERP_NEXT();
        }
    }
    DRAGOON_INTERP_MUSTTAIL return cold_fused_ld8u_chk_st8_chk(DRAGOON_INTERP_ARGS(pc, insn));
}

/* 1-compare range checks for single-piece unaligned 32-bit Space 0 (0 frame loads!).
 * Word 1: enc(op, base_slot, 0, lo - check_value); Word 2: limit32 | (cold_delta32 << 32) */
DI_HANDLER(check_addr32_fast_v) {
    uint64_t w = *pc++;
    uint32_t rel = (uint32_t)vregs[di_a(insn)] + di_uimm32(insn);
    if (DRAGOON_INTERP_UNLIKELY(rel > (uint32_t)w)) {
        DRAGOON_INTERP_DISPATCH(pc + (int32_t)(w >> 32));
    }
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(check_addr32_fast_p0) {
    uint64_t w = *pc++;
    uint32_t rel = (uint32_t)pin0 + di_uimm32(insn);
    if (DRAGOON_INTERP_UNLIKELY(rel > (uint32_t)w)) {
        DRAGOON_INTERP_DISPATCH(pc + (int32_t)(w >> 32));
    }
    DRAGOON_INTERP_NEXT();
}

/* 1-compare range check + 2 unconditional dirty marks (no loop, no protect check!).
 * Word 1: enc(op, base_slot, d1_u8, lo0 - check_value) (with lo1 == lo0, so d0 == 0);
 * Word 2: limit32 | (cold_delta32 << 32) */
DI_HANDLER(fused_check_addr32_tables2_v) {
    uint64_t w = *pc++;
    uint32_t rel = (uint32_t)vregs[di_a(insn)] + di_uimm32(insn);
    if (DRAGOON_INTERP_UNLIKELY(rel > (uint32_t)w)) {
        DRAGOON_INTERP_DISPATCH(pc + (int32_t)(w >> 32));
    }
    const DragoonInterpFrame *f = di_frame(vregs);
    uint8_t *dirty = f->s0_dirty_ptr;
    uint32_t shift = f->s0_dirty_shift;
    dirty[rel >> shift] = 1;
    dirty[(rel + (uint32_t)di_b(insn)) >> shift] = 1;
    DRAGOON_INTERP_NEXT();
}

/* Same for arbitrary u8 d0 = lo1 - lo0 and u16 d1 = end - lo0 (i16 cold_delta in w[63:48]).
 * Word 1: enc(op, base_slot, d0_u8, lo0 - check_value);
 * Word 2: limit32 | ((uint64_t)d1_u16 << 32) | ((uint64_t)(uint16_t)(int16_t)cold_delta << 48) */
DI_HANDLER(fused_check_addr32_tables2_v_off) {
    uint64_t w = *pc++;
    uint32_t rel = (uint32_t)vregs[di_a(insn)] + di_uimm32(insn);
    if (DRAGOON_INTERP_UNLIKELY(rel > (uint32_t)w)) {
        DRAGOON_INTERP_DISPATCH(pc + (int16_t)(w >> 48));
    }
    const DragoonInterpFrame *f = di_frame(vregs);
    uint8_t *dirty = f->s0_dirty_ptr;
    uint32_t shift = f->s0_dirty_shift;
    dirty[(rel + (uint32_t)di_b(insn)) >> shift] = 1;
    dirty[(rel + (uint32_t)(uint16_t)(w >> 32)) >> shift] = 1;
    DRAGOON_INTERP_NEXT();
}

/* Same for Pin0 (r1), supporting arbitrary u8 d0 = lo1 - lo0 and u8 d1 = end - lo0.
 * Word 1: enc(op, d0_u8, d1_u8, lo0 - check_value); Word 2: limit32 | (cold_delta32 << 32) */
DI_HANDLER(fused_check_addr32_tables2_p0) {
    uint64_t w = *pc++;
    uint32_t rel = (uint32_t)pin0 + di_uimm32(insn);
    if (DRAGOON_INTERP_UNLIKELY(rel > (uint32_t)w)) {
        DRAGOON_INTERP_DISPATCH(pc + (int32_t)(w >> 32));
    }
    const DragoonInterpFrame *f = di_frame(vregs);
    uint8_t *dirty = f->s0_dirty_ptr;
    uint32_t shift = f->s0_dirty_shift;
    dirty[(rel + (uint32_t)di_a(insn)) >> shift] = 1;
    dirty[(rel + (uint32_t)di_b(insn)) >> shift] = 1;
    DRAGOON_INTERP_NEXT();
}

/* Standalone 2-mark dirty check (no protect table, non-guarded 32-bit Space 0, span <= 1 << shift).
 * Word 1: enc(op, base_slot, span_u8, lo32) */
DI_HANDLER(check_tables2_v) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t addr = (uint32_t)vregs[di_a(insn)] + di_uimm32(insn);
    uint32_t mask = (uint32_t)f->s0_offset_mask;
    uint32_t shift = f->s0_dirty_shift;
    uint8_t *dirty = f->s0_dirty_ptr;
    dirty[(addr & mask) >> shift] = 1;
    dirty[((addr + (uint32_t)di_b(insn)) & mask) >> shift] = 1;
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(check_tables2_p0) {
    const DragoonInterpFrame *f = di_frame(vregs);
    uint32_t addr = (uint32_t)pin0 + di_uimm32(insn);
    uint32_t mask = (uint32_t)f->s0_offset_mask;
    uint32_t shift = f->s0_dirty_shift;
    uint8_t *dirty = f->s0_dirty_ptr;
    dirty[(addr & mask) >> shift] = 1;
    dirty[((addr + (uint32_t)di_b(insn)) & mask) >> shift] = 1;
    DRAGOON_INTERP_NEXT();
}
