/* Guest-agnostic built-in fused superinstruction handlers (included by interp.c). */

/* vregs[a] = acc_i = (u32)(vregs[a] + (int8_t)b); if ((u32)acc_i == (uint32_t)(int32_t)lo16) pc += hi16 */
DI_HANDLER(fused_add32_vi_cmp_eq_br) {
    uint8_t a = di_a(insn);
    int8_t delta = (int8_t)di_b(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)delta;
    vregs[a] = acc_i = v;
    if (v == (uint32_t)(int32_t)di_lo16(insn)) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_add32_vi_cmp_ne_br) {
    uint8_t a = di_a(insn);
    int8_t delta = (int8_t)di_b(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)delta;
    vregs[a] = acc_i = v;
    if (v != (uint32_t)(int32_t)di_lo16(insn)) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_add32_vi_cmp_slt_br) {
    uint8_t a = di_a(insn);
    int8_t delta = (int8_t)di_b(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)delta;
    vregs[a] = acc_i = v;
    if ((int32_t)v < (int32_t)di_lo16(insn)) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_add32_vi_cmp_ult_br) {
    uint8_t a = di_a(insn);
    int8_t delta = (int8_t)di_b(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)delta;
    vregs[a] = acc_i = v;
    if (v < (uint32_t)(uint16_t)di_lo16(insn)) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
}

/* vregs[a] = acc_i = (u32)(vregs[a] + (int8_t)b); cyc += d; if (v != vregs[c]) pc += hi16 */
DI_HANDLER(fused_add32_vi_cmp_ne_v_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    cyc += (int64_t)di_d(insn);
    if (v != (uint32_t)vregs[di_c(insn)]) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_add32_vi_cmp_ult_v_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    cyc += (int64_t)di_d(insn);
    if (v < (uint32_t)vregs[di_c(insn)]) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_add32_vi_cmp_slt_v_br) {
    uint8_t a = di_a(insn);
    uint32_t v = (uint32_t)vregs[a] + (uint32_t)(int32_t)(int8_t)di_b(insn);
    vregs[a] = acc_i = v;
    cyc += (int64_t)di_d(insn);
    if ((int32_t)v < (int32_t)vregs[di_c(insn)]) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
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
    if (((uint32_t)vregs[di_a(insn)] & (uint32_t)di_ulo16(insn)) == 0) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_and32_vi_cmp_ne0_br) {
    if (((uint32_t)vregs[di_a(insn)] & (uint32_t)di_ulo16(insn)) != 0) pc += di_hi16(insn);
    DRAGOON_INTERP_NEXT();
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
    uint32_t exp = (ua >> 23) & 0xffu;
    if (DRAGOON_INTERP_UNLIKELY(exp == 0 || exp == 0xffu)) {
        acc_i = ua;
        DRAGOON_INTERP_MUSTTAIL return cold_fused_fwiden(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint64_t u = ((uint64_t)(ua >> 31) << 63) | ((uint64_t)(exp + 1023u - 127u) << 52) | ((uint64_t)(ua & 0x7fffffu) << 29);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_ld32be_mask_fwiden_v) {
    uint32_t mask = (uint32_t)di_frame(vregs)->s0_offset_mask;
    uint32_t ua = di_bswap32(di_rd32(ram + (((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)) & mask)));
    uint32_t exp = (ua >> 23) & 0xffu;
    if (DRAGOON_INTERP_UNLIKELY(exp == 0 || exp == 0xffu)) {
        acc_i = ua;
        DRAGOON_INTERP_MUSTTAIL return cold_fused_fwiden(DRAGOON_INTERP_ARGS(pc, insn));
    }
    uint64_t u = ((uint64_t)(ua >> 31) << 63) | ((uint64_t)(exp + 1023u - 127u) << 52) | ((uint64_t)(ua & 0x7fffffu) << 29);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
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
    if ((((uint32_t)vregs[di_a(insn)] | (uint32_t)vregs[di_b(insn)]) & (uint32_t)di_c(insn)) != 0) {
        pc += di_hi16(insn);
    }
    DRAGOON_INTERP_NEXT();
}

DI_HANDLER(fused_or_and32_cmp_eq0_br) {
    cyc += (int64_t)di_d(insn);
    if ((((uint32_t)vregs[di_a(insn)] | (uint32_t)vregs[di_b(insn)]) & (uint32_t)di_c(insn)) == 0) {
        pc += di_hi16(insn);
    }
    DRAGOON_INTERP_NEXT();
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
