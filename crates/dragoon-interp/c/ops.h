/* Built-in opcode table shared between C (`interp.c`, `cold.c`, `fused.h`) and Rust (`src/ops.rs`). */
#ifndef DRAGOON_INTERP_OPS_H
#define DRAGOON_INTERP_OPS_H

#include "dragoon_interp.h"

/* Cold-only pure expression rematerialized only when a cold exit triggers. */
typedef struct DragoonColdEval {
    uint8_t kind;   /* 0=ZExt,1=SExt,2=Trunc,3=FToF,4=FWiden,5=FCut,6=SToF,7=FToS,8=UnInt,9=Bin32,10=Bin64,11=Cmp32,12=Cmp64,13=Select */
    uint8_t flags;  /* sub-op / CmpKind / width flags */
    uint8_t a_kind; /* DragoonInterpLocKind (may be DI_LOC_EVAL for earlier eval) */
    uint8_t b_kind;
    uint8_t c_kind;
    uint8_t _pad;
    uint16_t a_slot;
    uint16_t b_slot;
    uint16_t c_slot;
    uint32_t _pad2;
} DragoonColdEval;

/* Cold exit descriptor stored in Region::tables (pointed to inline by cold ops). */
typedef struct DragoonColdExit {
    /* Points to dragoon_runtime::Exit stored inside Region::tables. */
    const void *runtime_exit;
    const DragoonInterpRegWrite *writes;
    const uint64_t *consts;
    const uint8_t *vec_consts; /* 16 bytes per vector constant */
    const DragoonColdEval *evals;
    uint32_t write_count;
    uint32_t eval_count;
    uint8_t pc_loc_kind;
    uint8_t next_loc_kind;
    uint16_t pc_slot;
    uint16_t next_slot;
    /* Extra metadata for slow load/store/cas/check/call. */
    uint8_t space_id;
    uint8_t bytes;
    uint8_t big;
    uint8_t signed_ext;
    uint8_t dst_ty;       /* 0=I1, 1=I32, 2=I64, 3=V128, 4=None */
    uint8_t dst_loc_kind; /* DI_LOC_VREG, DI_LOC_ACC_I, DI_LOC_ACC_F, DI_LOC_VEC, DI_LOC_NONE */
    uint16_t dst_slot;
    uint8_t base_loc_kind;
    uint8_t val_loc_kind;
    uint16_t base_slot;
    uint16_t val_slot;
    uint8_t old_loc_kind;
    uint16_t old_slot;
    uint8_t ask; /* Ask::Address=0, Align=1, Near=2, Tables=3 */
    uint8_t align;
    uint8_t known; /* Known::Nothing=0, Address=1, Marked=2, Fast=3 */
    uint8_t helper_n;
    uint16_t helper_id;
    uint8_t arg_loc_kind[4];
    uint16_t arg_slot[4];
    int32_t offset;
    int32_t check_hi;
    uint32_t check_cycles;
    uint8_t is_fault_exit; /* 1 if this cold exit is Why::Fault */
    uint8_t _pad[3];
} DragoonColdExit;

/* Vector / ternary / misc extended sub-op descriptor or inline opcodes. */
typedef enum DragoonInterpOp {
    /* ---- Moves & constants ---- */
    DI_OP_NOP = 0,
    DI_OP_CONST32_TO_A,      /* acc_i = uimm32 */
    DI_OP_CONST32_TO_V,      /* vregs[a] = acc_i = uimm32 */
    DI_OP_CONST32_TO_P0,     /* pin0 = acc_i = uimm32 */
    DI_OP_CONST32_TO_P1,     /* pin1 = acc_i = uimm32 */
    DI_OP_CONST64_TO_A,      /* acc_i = *pc++ */
    DI_OP_CONST64_TO_V,      /* vregs[a] = acc_i = *pc++ */
    DI_OP_CONST64_TO_F,      /* acc_f = u64_to_f64(*pc++) */
    DI_OP_CONST32_TO_F,      /* acc_f = u64_to_f64(uimm32) */
    DI_OP_MOV_V_TO_V,        /* vregs[a] = vregs[b] */
    DI_OP_MOV_V_TO_A,        /* acc_i = vregs[b] */
    DI_OP_MOV_A_TO_V,        /* vregs[a] = acc_i */
    DI_OP_MOV_P0_TO_V,       /* vregs[a] = pin0 */
    DI_OP_MOV_P1_TO_V,       /* vregs[a] = pin1 */
    DI_OP_MOV_P0_TO_A,       /* acc_i = pin0 */
    DI_OP_MOV_P1_TO_A,       /* acc_i = pin1 */
    DI_OP_MOV_V_TO_P0,       /* pin0 = vregs[b] */
    DI_OP_MOV_V_TO_P1,       /* pin1 = vregs[b] */
    DI_OP_MOV_A_TO_P0,       /* pin0 = acc_i */
    DI_OP_MOV_A_TO_P1,       /* pin1 = acc_i */
    DI_OP_MOV_F_TO_V,        /* vregs[a] = f64_to_u64(acc_f) */
    DI_OP_MOV_V_TO_F,        /* acc_f = u64_to_f64(vregs[b]) */
    DI_OP_MOV_F_TO_A,        /* acc_i = f64_to_u64(acc_f) */
    DI_OP_MOV_A_TO_F,        /* acc_f = u64_to_f64(acc_i) */
    DI_OP_MOV2_VV,           /* vregs[a] = vregs[b]; vregs[c] = vregs[d] */
    DI_OP_MOV_V_TO_V_JMP,    /* vregs[a] = vregs[b]; cyc += c; pc += hi16 */
    DI_OP_MOV2_VV_JMP,       /* vregs[a] = vregs[b]; vregs[c] = vregs[d]; pc += hi16 */

    /* ---- Guest register reads & writes ---- */
    DI_OP_GET1_TO_A,         /* acc_i = state[uimm32] & 1 */
    DI_OP_GET1_TO_V,         /* vregs[a] = acc_i = state[uimm32] & 1 */
    DI_OP_GET32_TO_A,        /* acc_i = *(u32*)(state + uimm32) */
    DI_OP_GET32_TO_V,        /* vregs[a] = acc_i = *(u32*)(state + uimm32) */
    DI_OP_GET64_TO_A,        /* acc_i = *(u64*)(state + uimm32) */
    DI_OP_GET64_TO_V,        /* vregs[a] = acc_i = *(u64*)(state + uimm32) */
    DI_OP_GET64_TO_F,        /* acc_f = *(double*)(state + uimm32) */
    DI_OP_GET32_TO_F,        /* acc_f = u64_to_f64(*(u32*)(state + uimm32)) */
    DI_OP_GET128,            /* vecs[a] = *(u128*)(state + uimm32) */
    DI_OP_GET32_2,           /* vregs[a] = *(u32*)(state + ulo16); vregs[b] = *(u32*)(state + uhi16) */
    DI_OP_GET64_2,           /* vregs[a] = *(u64*)(state + ulo16); vregs[b] = *(u64*)(state + uhi16) */
    DI_OP_GET32_4,           /* 4 x get32: a,b,c,d = dst slots, next word = 4 x u16 offsets */
    DI_OP_GET64_4,           /* 4 x get64: a,b,c,d = dst slots, next word = 4 x u16 offsets */

    DI_OP_PUT1_V,            /* state[uimm32] = (u8)vregs[a] */
    DI_OP_PUT1_A,            /* state[uimm32] = (u8)acc_i */
    DI_OP_PUT32_V,           /* *(u32*)(state + uimm32) = (u32)vregs[a] */
    DI_OP_PUT32_A,           /* *(u32*)(state + uimm32) = (u32)acc_i */
    DI_OP_PUT32_IMM,         /* *(u32*)(state + hi16) = lo16? No: next word imm32, or separate */
    DI_OP_PUT64_V,           /* *(u64*)(state + uimm32) = vregs[a] */
    DI_OP_PUT64_A,           /* *(u64*)(state + uimm32) = acc_i */
    DI_OP_PUT64_F,           /* *(double*)(state + uimm32) = acc_f */
    DI_OP_PUT32_F,           /* *(u32*)(state + uimm32) = (u32)f64_to_u64(acc_f) */
    DI_OP_PUT128,            /* *(u128*)(state + uimm32) = vecs[a] */
    DI_OP_PUT32_2,           /* *(u32*)(state + ulo16) = vregs[a]; *(u32*)(state + uhi16) = vregs[b] */
    DI_OP_PUT64_2,           /* *(u64*)(state + ulo16) = vregs[a]; *(u64*)(state + uhi16) = vregs[b] */
    DI_OP_PUT64_IMM,         /* *(u64*)(state + uimm32) = *pc++ */
    DI_OP_PUT32_4,           /* 4 x put32: a,b,c,d = src slots, next word = 4 x u16 offsets */
    DI_OP_PUT64_4,           /* 4 x put64: a,b,c,d = src slots, next word = 4 x u16 offsets */
    DI_OP_SYNC_STREAM,       /* inline preserve_none scalar sync stream: a=count, followed by packed u32 entries! */
    DI_OP_SYNC_COLD,         /* inline ColdExit* in *pc++: flush register map (also updates pin0/pin1) */

    /* ---- 32-bit Integer ALU (hot register + immediate specializations) ---- */
    DI_OP_ADD32_VV_V,
    DI_OP_ADD32_VV_A,
    DI_OP_ADD32_AV_A,
    DI_OP_ADD32_AV_V,
    DI_OP_ADD32_VI_V,
    DI_OP_ADD32_VI_A,
    DI_OP_ADD32_AI_A,
    DI_OP_ADD32_AI_V,
    DI_OP_ADD32_P0I_A,
    DI_OP_ADD32_P0I_V,
    DI_OP_ADD32_P0I_P0,
    DI_OP_ADD32_P1I_A,
    DI_OP_ADD32_P1I_V,
    DI_OP_ADD32_P1I_P1,
    DI_OP_ADD32_P0V_A,
    DI_OP_ADD32_P1V_A,

    DI_OP_SUB32_VV_V,
    DI_OP_SUB32_VV_A,
    DI_OP_SUB32_AV_A,
    DI_OP_SUB32_VA_A,
    DI_OP_SUB32_VI_V,
    DI_OP_SUB32_VI_A,
    DI_OP_SUB32_AI_A,
    DI_OP_SUB32_IV_A,        /* imm32 - vregs[b] */
    DI_OP_SUB32_IA_A,        /* imm32 - acc_i */

    DI_OP_MUL32_VV_V,
    DI_OP_MUL32_VV_A,
    DI_OP_MUL32_AV_A,
    DI_OP_MUL32_VI_V,
    DI_OP_MUL32_AI_A,

    DI_OP_AND32_VV_V,
    DI_OP_AND32_VV_A,
    DI_OP_AND32_AV_A,
    DI_OP_AND32_VI_V,
    DI_OP_AND32_VI_A,
    DI_OP_AND32_AI_A,
    DI_OP_AND32_AI_V,

    DI_OP_OR32_VV_V,
    DI_OP_OR32_VV_A,
    DI_OP_OR32_AV_A,
    DI_OP_OR32_VI_V,
    DI_OP_OR32_VI_A,
    DI_OP_OR32_AI_A,
    DI_OP_OR32_AI_V,

    DI_OP_XOR32_VV_V,
    DI_OP_XOR32_VV_A,
    DI_OP_XOR32_AV_A,
    DI_OP_XOR32_VI_V,
    DI_OP_XOR32_VI_A,
    DI_OP_XOR32_AI_A,

    DI_OP_SHL32_VV_V,
    DI_OP_SHL32_VV_A,
    DI_OP_SHL32_VI_V,
    DI_OP_SHL32_VI_A,
    DI_OP_SHL32_AI_A,
    DI_OP_SHRS32_VV_V,
    DI_OP_SHRS32_VI_V,
    DI_OP_SHRS32_VI_A,
    DI_OP_SHRS32_AI_A,
    DI_OP_SHRU32_VV_V,
    DI_OP_SHRU32_VI_V,
    DI_OP_SHRU32_VI_A,
    DI_OP_SHRU32_AI_A,
    DI_OP_ROTR32_VV_V,
    DI_OP_ROTR32_VI_V,
    DI_OP_ROTR32_VI_A,
    DI_OP_ROTR32_AI_A,

    DI_OP_MULHIS32_VV_V,
    DI_OP_MULHIU32_VV_V,
    DI_OP_DIVS32_VV_V,
    DI_OP_DIVU32_VV_V,
    DI_OP_REMS32_VV_V,
    DI_OP_REMU32_VV_V,

    /* ---- 64-bit Integer ALU ---- */
    DI_OP_ADD64_VV_V,
    DI_OP_ADD64_VV_A,
    DI_OP_ADD64_AV_A,
    DI_OP_ADD64_VI_V,
    DI_OP_ADD64_AI_A,
    DI_OP_SUB64_VV_V,
    DI_OP_SUB64_VV_A,
    DI_OP_SUB64_AV_A,
    DI_OP_SUB64_VI_V,
    DI_OP_SUB64_AI_A,
    DI_OP_MUL64_VV_V,
    DI_OP_MULHIS64_VV_V,
    DI_OP_MULHIU64_VV_V,
    DI_OP_DIVS64_VV_V,
    DI_OP_DIVU64_VV_V,
    DI_OP_REMS64_VV_V,
    DI_OP_REMU64_VV_V,
    DI_OP_AND64_VV_V,
    DI_OP_AND64_AV_A,
    DI_OP_AND64_VI_V,
    DI_OP_AND64_AI_A,
    DI_OP_OR64_VV_V,
    DI_OP_OR64_AV_A,
    DI_OP_OR64_VI_V,
    DI_OP_OR64_AI_A,
    DI_OP_XOR64_VV_V,
    DI_OP_XOR64_AV_A,
    DI_OP_XOR64_VI_V,
    DI_OP_XOR64_AI_A,
    DI_OP_SHL64_VV_V,
    DI_OP_SHL64_VI_V,
    DI_OP_SHL64_AI_A,
    DI_OP_SHRS64_VV_V,
    DI_OP_SHRS64_VI_V,
    DI_OP_SHRS64_AI_A,
    DI_OP_SHRU64_VV_V,
    DI_OP_SHRU64_VI_V,
    DI_OP_SHRU64_AI_A,
    DI_OP_ROTR64_VV_V,
    DI_OP_ROTR64_VI_V,
    DI_OP_ROTR64_AI_A,

    /* ---- Unary integer & casts ---- */
    DI_OP_CLZ32_V,
    DI_OP_CLZ64_V,
    DI_OP_SEXT8_32_V,
    DI_OP_SEXT16_32_V,
    DI_OP_SEXT8_64_V,
    DI_OP_SEXT16_64_V,
    DI_OP_SEXT_I1_32_V,
    DI_OP_SEXT_I1_64_V,
    DI_OP_SEXT_32_64_V,
    DI_OP_SEXT_32_64_A,
    DI_OP_TRUNC_64_32_V,
    DI_OP_TRUNC_64_32_A,
    DI_OP_TRUNC_TO_I1_V,

    /* ---- Comparisons (producing i1 into vregs[a] and acc_i) ---- */
    DI_OP_CMP32_VV,          /* c = CmpKind, vregs[a] = acc_i = cmp(vregs[b], vregs[d]) */
    DI_OP_CMP64_VV,
    DI_OP_CMP32_VI,          /* b=src, a=dst, c=CmpKind? No: separate per CmpKind for speed! */
    DI_OP_CMP32_EQ_VI,
    DI_OP_CMP32_NE_VI,
    DI_OP_CMP32_SLT_VI,
    DI_OP_CMP32_SLE_VI,
    DI_OP_CMP32_ULT_VI,
    DI_OP_CMP32_ULE_VI,
    DI_OP_CMP32_EQ_AI,
    DI_OP_CMP32_NE_AI,
    DI_OP_CMP64_EQ_VI,
    DI_OP_CMP64_NE_VI,
    DI_OP_FCMP32_VV,         /* c = CmpKind (FEq..FUn) */
    DI_OP_FCMP64_VV,

    /* ---- Select ---- */
    DI_OP_SELECT_V,          /* vregs[a] = acc_i = (vregs[b] & 1) ? vregs[c] : vregs[d] */
    DI_OP_SELECT_A,          /* vregs[a] = acc_i = (acc_i & 1) ? vregs[b] : vregs[c] */

    /* ---- Floating-point scalar (First & Signaling NaN rules compiled in!) ---- */
    DI_OP_FADD32_VV_V,
    DI_OP_FADD32_VV_F,
    DI_OP_FADD32_FV_F,
    DI_OP_FSUB32_VV_V,
    DI_OP_FSUB32_VV_F,
    DI_OP_FSUB32_FV_F,
    DI_OP_FMUL32_VV_V,
    DI_OP_FMUL32_VV_F,
    DI_OP_FMUL32_FV_F,
    DI_OP_FDIV32_VV_V,
    DI_OP_FDIV32_VV_F,
    DI_OP_FADD64_VV_V,
    DI_OP_FADD64_VV_F,
    DI_OP_FADD64_FV_F,
    DI_OP_FSUB64_VV_V,
    DI_OP_FSUB64_VV_F,
    DI_OP_FSUB64_FV_F,
    DI_OP_FMUL64_VV_V,
    DI_OP_FMUL64_VV_F,
    DI_OP_FMUL64_FV_F,
    DI_OP_FDIV64_VV_V,
    DI_OP_FDIV64_VV_F,
    DI_OP_FSQRT32_V,
    DI_OP_FSQRT64_V,
    DI_OP_FROUND32_V,        /* c = 0:Nearest, 1:Trunc, 2:Ceil, 3:Floor */
    DI_OP_FROUND64_V,
    DI_OP_FTOF_32_64_V,
    DI_OP_FTOF_64_32_V,
    DI_OP_FWIDEN_V,
    DI_OP_FWIDEN_A,          /* acc_f = widen((u32)acc_i) */
    DI_OP_FCUT_V,
    DI_OP_FCUT_F,            /* acc_i = cut(acc_f) */
    DI_OP_STOF_V,            /* c: bit0=src64, bit1=dst64 */
    DI_OP_FTOS_V,            /* c: bit0=src64, bit1=dst64 */
    DI_OP_FMA32_V,           /* d: bit0=sub, a=dst, b=fa, c=fb, next/hi=fc -> pack: a=dst,b=fa,c=fb,d=fc,hi16=flags */
    DI_OP_FMA64_V,
    DI_OP_FMA_SINGLE_V,      /* f64 -> f32 rounded once! */
    /* Signaling-NaN rule FP variants (zero branch on nan_rule!) */
    DI_OP_FP_SIG_BIN32,
    DI_OP_FP_SIG_BIN64,
    DI_OP_FP_SIG_UN32,
    DI_OP_FP_SIG_UN64,
    DI_OP_FP_SIG_FMA32,
    DI_OP_FP_SIG_FMA64,

    /* ---- Fast Space 0 Loads (unmasked 32-bit addr, biased ram) ---- */
    DI_OP_LD8U_V_A,
    DI_OP_LD8U_V_V,
    DI_OP_LD8S_V_V,
    DI_OP_LD16LE_U_V_V,
    DI_OP_LD16LE_S_V_V,
    DI_OP_LD16BE_U_V_V,
    DI_OP_LD16BE_S_V_V,
    DI_OP_LD32LE_V_A,
    DI_OP_LD32LE_V_V,
    DI_OP_LD32BE_V_A,
    DI_OP_LD32BE_V_V,
    DI_OP_LD32BE_P0_A,
    DI_OP_LD32BE_P0_V,
    DI_OP_LD32BE_P1_A,
    DI_OP_LD32BE_P1_V,
    DI_OP_LD32BE_A_A,
    DI_OP_LD32BE_A_V,
    DI_OP_LD32BE_P0_F,       /* float load directly into acc_f */
    DI_OP_LD32BE_V_F,
    DI_OP_LD64LE_V_V,
    DI_OP_LD64BE_V_V,
    DI_OP_LD64BE_P0_F,
    DI_OP_LD64BE_V_F,

    /* ---- Fast Space 0 Loads (masked 32-bit addr: ram + ((base+off) & offset_mask)) ---- */
    DI_OP_LD8U_MASK_V_V,
    DI_OP_LD8U_MASK_V_A,
    DI_OP_LD8S_MASK_V_V,
    DI_OP_LD16BE_U_MASK_V_V,
    DI_OP_LD16BE_S_MASK_V_V,
    DI_OP_LD32BE_MASK_V_V,
    DI_OP_LD32BE_MASK_V_A,
    DI_OP_LD32BE_MASK_P0_V,
    DI_OP_LD32BE_MASK_P0_A,
    DI_OP_LD32BE_MASK_P1_V,
    DI_OP_LD32BE_MASK_P1_A,
    DI_OP_LD32BE_MASK_A_A,
    DI_OP_LD32BE_MASK_V_F,
    DI_OP_LD64BE_MASK_V_V,
    DI_OP_LD64BE_MASK_V_F,
    DI_OP_LD64BE_MASK_P0_F,

    /* ---- Fast Space 0 Loads (flat 64-bit addr: *(base + off)) ---- */
    DI_OP_LD8U_FLAT_V_V,
    DI_OP_LD8S_FLAT_V_V,
    DI_OP_LD16LE_U_FLAT_V_V,
    DI_OP_LD16LE_S_FLAT_V_V,
    DI_OP_LD32LE_U_FLAT_V_V,
    DI_OP_LD32LE_S_FLAT_V_V,
    DI_OP_LD64LE_FLAT_V_V,

    /* ---- Fast Space 0 Loads (HostWords 64-bit/32-bit addr, biased ram) ---- */
    DI_OP_LD_HW_FAST,
    DI_OP_LD8U_HW_V_V,
    DI_OP_LD8S_HW_V_V,
    DI_OP_LD16BE_U_HW_V_V,
    DI_OP_LD16BE_S_HW_V_V,
    DI_OP_LD32BE_HW_V_V,
    DI_OP_LD32BE_HW_S_V_V,
    DI_OP_LD32BE_HW_P0_V,
    DI_OP_LD32BE_HW_S_P0_V,
    DI_OP_LD64BE_HW_V_V,

    /* ---- Fast Space 0 Stores (unmasked 32-bit addr, biased ram) ---- */
    DI_OP_ST8_V_V,
    DI_OP_ST8_V_A,
    DI_OP_ST16LE_V_V,
    DI_OP_ST16BE_V_V,
    DI_OP_ST32LE_V_V,
    DI_OP_ST32BE_V_V,
    DI_OP_ST32BE_V_A,
    DI_OP_ST32BE_P0_V,
    DI_OP_ST32BE_P0_A,
    DI_OP_ST32BE_P0_P1,
    DI_OP_ST32BE_P1_V,
    DI_OP_ST32BE_P1_A,
    DI_OP_ST32BE_P0_F,
    DI_OP_ST32BE_V_F,
    DI_OP_ST64LE_V_V,
    DI_OP_ST64BE_V_V,
    DI_OP_ST64BE_P0_F,
    DI_OP_ST64BE_V_F,

    /* ---- Fast Space 0 Stores (masked 32-bit addr) ---- */
    DI_OP_ST8_MASK_V_V,
    DI_OP_ST8_MASK_V_A,
    DI_OP_ST16BE_MASK_V_V,
    DI_OP_ST32BE_MASK_V_V,
    DI_OP_ST32BE_MASK_V_A,
    DI_OP_ST32BE_MASK_P0_V,
    DI_OP_ST32BE_MASK_P0_A,
    DI_OP_ST32BE_MASK_P0_P1,
    DI_OP_ST32BE_MASK_P1_V,
    DI_OP_ST32BE_MASK_P1_A,
    DI_OP_ST32BE_MASK_V_F,
    DI_OP_ST64BE_MASK_V_V,
    DI_OP_ST64BE_MASK_V_F,
    DI_OP_ST64BE_MASK_P0_F,

    /* ---- Fast Space 0 Stores (flat 64-bit addr) ---- */
    DI_OP_ST8_FLAT_V_V,
    DI_OP_ST16LE_FLAT_V_V,
    DI_OP_ST32LE_FLAT_V_V,
    DI_OP_ST64LE_FLAT_V_V,

    /* ---- Fast Space 0 Stores (HostWords) ---- */
    DI_OP_ST8_HW_V_V,
    DI_OP_ST16BE_HW_V_V,
    DI_OP_ST32BE_HW_V_V,
    DI_OP_ST32BE_HW_P0_V,
    DI_OP_ST64BE_HW_V_V,

    /* ---- Inline Checked Fast Loads & Stores for Space 0 (zero C call on fast path!) ---- */
    DI_OP_LD8U_HW_CHK,
    DI_OP_LD8S_HW_CHK,
    DI_OP_LD16BE_U_HW_CHK,
    DI_OP_LD16BE_S_HW_CHK,
    DI_OP_LD32BE_HW_CHK,
    DI_OP_LD32BE_HW_S_CHK,
    DI_OP_LD64BE_HW_CHK,
    DI_OP_LD8U_MASK_CHK,
    DI_OP_LD32BE_MASK_CHK,
    DI_OP_LD64BE_MASK_CHK,

    DI_OP_ST8_MASK_CHK,      /* a=val, b=base, imm32=off, next=ColdExit* (for slow path only!) */
    DI_OP_ST16BE_MASK_CHK,
    DI_OP_ST32BE_MASK_CHK,
    DI_OP_ST64BE_MASK_CHK,
    DI_OP_ST8_HW_CHK,
    DI_OP_ST16BE_HW_CHK,
    DI_OP_ST32BE_HW_CHK,     /* HostWords checked 32-bit store (range+align+prot+dirty inline!) */
    DI_OP_ST64BE_HW_CHK,

    /* ---- General / Checked / Slow Memory, Check, CAS, Fence ---- */
    DI_OP_LOAD_GENERAL,      /* inline ColdExit* in *pc++ */
    DI_OP_STORE_GENERAL,     /* inline ColdExit* in *pc++ */
    DI_OP_CAS,               /* inline ColdExit* in *pc++ */
    DI_OP_CHECK_GENERAL,     /* inline ColdExit* in *pc++ */
    DI_OP_CHECK_ADDR32_FAST, /* fast inline Space 0 Address check! a=base(255=pin0,254=pin1), b=align, next=len|cold_delta */
    DI_OP_CHECK_ADDR64_FAST, /* fast inline 64-bit Space 0 Address check! */
    DI_OP_CHECK_TABLES_FAST, /* fast inline Space 0 Tables check (protect + dirty)! */
    DI_OP_CHECK_CYCLES,      /* imm32=cycles, next word=ColdExit* */
    DI_OP_FENCE,

    /* ---- Control Flow, Polls, Guards, Linking ---- */
    DI_OP_TICK,              /* cyc += uimm32 */
    DI_OP_JMP,               /* pc += imm32 */
    DI_OP_JMP_TICK,          /* cyc += a; pc += imm32 */
    DI_OP_BR_A,              /* if (acc_i & 1) pc += imm32 */
    DI_OP_BR_V,              /* if (vregs[a] & 1) pc += imm32 */
    DI_OP_BR_A_TICK,         /* cyc += b; if (acc_i & 1) pc += imm32 */
    DI_OP_BR_V_TICK,         /* cyc += b; if (vregs[a] & 1) pc += imm32 */

    /* Fused Compare + Branch (taken if condition holds; imm16_hi=target_delta or imm32=target_delta!) */
    DI_OP_CMP32_EQ_VV_BR,    /* if ((u32)vregs[a] == (u32)vregs[b]) pc += imm32 (b=s2? pack: a=s1, b=s2, imm32=delta!) */
    DI_OP_CMP32_NE_VV_BR,
    DI_OP_CMP32_SLT_VV_BR,
    DI_OP_CMP32_SLE_VV_BR,
    DI_OP_CMP32_ULT_VV_BR,
    DI_OP_CMP32_ULE_VV_BR,
    DI_OP_CMP32_SGT_VV_BR,
    DI_OP_CMP32_SGE_VV_BR,
    DI_OP_CMP32_UGT_VV_BR,
    DI_OP_CMP32_UGE_VV_BR,

    DI_OP_CMP32_EQ_VV_TICK_BR, /* a=s1, b=s2, c=tick(u8), hi16=delta(i16) */
    DI_OP_CMP32_NE_VV_TICK_BR,
    DI_OP_CMP32_SLT_VV_TICK_BR,
    DI_OP_CMP32_SLE_VV_TICK_BR,
    DI_OP_CMP32_ULT_VV_TICK_BR,
    DI_OP_CMP32_ULE_VV_TICK_BR,
    DI_OP_CMP32_SGT_VV_TICK_BR,
    DI_OP_CMP32_SGE_VV_TICK_BR,
    DI_OP_CMP32_UGT_VV_TICK_BR,
    DI_OP_CMP32_UGE_VV_TICK_BR,

    DI_OP_CMP32_EQ_VI_BR,    /* a=s1, b=tick, lo16=imm16_signed, hi16=target_delta */
    DI_OP_CMP32_NE_VI_BR,
    DI_OP_CMP32_SLT_VI_BR,
    DI_OP_CMP32_SLE_VI_BR,
    DI_OP_CMP32_SGT_VI_BR,
    DI_OP_CMP32_SGE_VI_BR,
    DI_OP_CMP32_ULT_VI_BR,
    DI_OP_CMP32_ULE_VI_BR,
    DI_OP_CMP32_UGT_VI_BR,
    DI_OP_CMP32_UGE_VI_BR,

    DI_OP_CMP32_EQ_AI_BR,    /* b=tick, lo16=imm16_signed, hi16=target_delta */
    DI_OP_CMP32_NE_AI_BR,
    DI_OP_CMP32_SLT_AI_BR,
    DI_OP_CMP32_SLE_AI_BR,
    DI_OP_CMP32_SGT_AI_BR,
    DI_OP_CMP32_SGE_AI_BR,
    DI_OP_CMP32_ULT_AI_BR,
    DI_OP_CMP32_ULE_AI_BR,

    DI_OP_CMP64_EQ_VV_BR,
    DI_OP_CMP64_NE_VV_BR,
    DI_OP_CMP64_SLT_VV_BR,
    DI_OP_CMP64_SLE_VV_BR,
    DI_OP_CMP64_ULT_VV_BR,
    DI_OP_CMP64_ULE_VV_BR,
    DI_OP_CMP64_EQ_VI_BR,
    DI_OP_CMP64_NE_VI_BR,

    DI_OP_POLL_TICK,         /* a=tick(u8), imm32=cold_delta */
    DI_OP_POLL_TICK_NOSTOP,  /* a=tick(u8), imm32=cold_delta */
    DI_OP_POLL_TICK_JMP,     /* a=tick(u8), lo16=target_delta, hi16=cold_delta */
    DI_OP_POLL_TICK_JMP_NOSTOP,
    DI_OP_POLL_TICK_MOV1_JMP,       /* a=tick, b=d0, c=s0, hi16=target_delta, next=cold_delta(i32) */
    DI_OP_POLL_TICK_MOV1_JMP_NOSTOP,
    DI_OP_POLL_TICK_MOV2_JMP,       /* a=tick, b=d0, c=s0, d=d1, hi16=target_delta, next=(u32)s1 | ((i32)cold_delta<<32) */
    DI_OP_POLL_TICK_MOV2_JMP_NOSTOP,
    DI_OP_POLL_UNCOUNTED,    /* imm32=cold_delta */
    DI_OP_POLL_UNCOUNTED_JMP,/* lo16=target_delta, hi16=cold_delta */

    DI_OP_GUARD_A,           /* if (!(acc_i & 1)) pc += imm32 (to cold stub) */
    DI_OP_GUARD_V,           /* if (!(vregs[a] & 1)) pc += imm32 (to cold stub) */

    DI_OP_LINK_DIRECT,       /* target = atomic_load(*pc); dispatch(target) (patchable!) */
    DI_OP_LINK_DIRECT_TICK,  /* cyc += uimm32; target = atomic_load(*pc); dispatch(target) */
    DI_OP_LINK_DIRECT_LIMIT, /* check stop byte before atomic_load(*pc) */
    DI_OP_LINK_TABLE,        /* dynamic pc in vregs[a]; imm32=tick; next=*ColdExit */
    DI_OP_LINK_DIRECT_TBL,   /* fast Links::Direct (!twice, !limit): a=pc_slot, imm32=tick, next=*ColdExit */
    DI_OP_LINK_HASHED_TBL,   /* fast Links::Hashed (!limit): a=pc_slot, imm32=tick, next=*ColdExit */
    DI_OP_LEAVE_COLD,        /* inline ColdExit* in *pc++ -> return to Rust */

    DI_OP_CALL,              /* inline ColdExit* in *pc++ */
    DI_OP_COMPUTE,           /* inline ColdExit* in *pc++ */
    DI_OP_NOTE,              /* a=bit_mask, next word = byte_ptr: *(u8*)ptr |= a */

    /* ---- Vector ops (V128) ---- */
    DI_OP_VEC_CONST,         /* a=dst, next word=const uint8_t* (16 bytes) */
    DI_OP_VEC_MOV,           /* a=dst, b=src */
    DI_OP_VEC_BITWISE,       /* a=dst, b=s1, c=s2, d=0:And,1:Or,2:Xor */
    DI_OP_VEC_SELECT,        /* a=dst, b=cond_scalar, c=s1, d=s2 */
    DI_OP_VEC_ZEXT,          /* a=dst_vec, b=src_scalar, c=is_i64 */
    DI_OP_VEC_TRUNC,         /* a=dst_scalar, b=src_vec, c=is_i64 */
    DI_OP_VEC_SPLAT,         /* a=dst_vec, b=src_scalar, c=lane */
    DI_OP_VEC_EXTRACT,       /* a=dst_scalar, b=src_vec, c=lane, d=idx */
    DI_OP_VEC_INSERT,        /* a=dst_vec, b=src_vec, c=lane|(idx<<2), d=val_scalar */
    DI_OP_VEC_SHIFT,         /* a=dst_vec, b=src_vec, c=op|(lane<<2), d=amount */
    DI_OP_VEC_VBIN,          /* a=dst_vec, b=s1, c=s2, d=vbin_op, hi16=lane */
    DI_OP_VEC_VUN,           /* a=dst_vec, b=s1, c=vun_op, d=lane */
    DI_OP_VEC_VFMA,          /* a=dst_vec, b=fa, c=fb, d=fc, hi16=lane|(sub<<2) */
    DI_OP_VEC_SHUFFLE,       /* a=dst_vec, b=s1, c=s2, next word=const uint8_t* pattern(16B) */
    DI_OP_VEC_LOOKUP,        /* a=dst_vec, b=s1, c=s2 */

    /* ---- Guest-agnostic fused superinstructions (c/fused.h) ---- */
    DI_OP_FUSED_ADD32_VI_CMP_EQ_BR,   /* vregs[a] = acc_i = (u32)(vregs[a] + (i8)b); if (acc_i == lo16) pc += hi16 */
    DI_OP_FUSED_ADD32_VI_CMP_NE_BR,   /* loop counter increment/decrement + branch! */
    DI_OP_FUSED_ADD32_VI_CMP_SLT_BR,
    DI_OP_FUSED_ADD32_VI_CMP_ULT_BR,
    DI_OP_FUSED_ADD32_VI_CMP_NE_V_BR, /* vregs[a] += (i8)b; if (vregs[a] != vregs[c]) pc += hi16 (tick in d!) */
    DI_OP_FUSED_ADD32_VI_CMP_ULT_V_BR,/* vregs[a] += (i8)b; if (vregs[a] < vregs[c]) pc += hi16 (tick in d!) */
    DI_OP_FUSED_ADD32_VI_CMP_SLT_V_BR,/* vregs[a] += (i8)b; if ((i32)vregs[a] < (i32)vregs[c]) pc += hi16 (tick in d!) */
    DI_OP_FUSED_LD8U_MASK_ADD_IMM,    /* acc_i = ram[(vregs[b]+off)&mask] + c */
    DI_OP_FUSED_AND32_VI_CMP_EQ0_BR,  /* if (((u32)vregs[a] & mask16) == 0) pc += hi16 */
    DI_OP_FUSED_AND32_VI_CMP_NE0_BR,  /* if (((u32)vregs[a] & mask16) != 0) pc += hi16 */
    DI_OP_FUSED_ROTR32_AND32_VI,      /* vregs[a] = acc_i = rotr32(vregs[b], uimm32) & *(u32*)pc++ */
    DI_OP_FUSED_SHL32_ADD32_V,        /* vregs[a] = acc_i = (u32)((vregs[b] << d) + vregs[c]) */
    DI_OP_FUSED_LD32BE_ADD32_V,       /* vregs[a] = acc_i = bswap32(ram[vregs[b]+off]) + vregs[a] */
    DI_OP_FUSED_LD32BE_MASK_ADD32_V,  /* masked accumulate! */
    DI_OP_FUSED_LD32BE_FWIDEN_V,      /* vregs[a] = fwiden(bswap32(ram[vregs[b]+off])) */
    DI_OP_FUSED_LD32BE_MASK_FWIDEN_V, /* masked load32be + fwiden */
    DI_OP_FUSED_FCUT_ST32BE_MASK_V,   /* store32be_mask(ram[vregs[b]+off], fcut(vregs[a])) */
    DI_OP_FUSED_FCUT_ST32BE_V,        /* store32be(ram[vregs[b]+off], fcut(vregs[a])) */
    DI_OP_FUSED_FMUL32_FADD32_F,      /* acc_f = f32(acc_f) * f32(vregs[a]) + f32(vregs[b]) */
    DI_OP_FUSED_FMUL64_FADD64_F,
    DI_OP_FUSED_SEXT32_SUB64_VI,      /* vregs[a] = acc_i = (i64)(i32)vregs[b] - (i64)imm32 */
    DI_OP_FUSED_ADD32_VI_SEXT64,      /* vregs[a] = acc_i = (i64)(i32)((u32)vregs[b] + imm32) */
    DI_OP_FUSED_ADD32_VV_SEXT64,      /* vregs[a] = acc_i = (i64)(i32)((u32)vregs[b] + (u32)vregs[c]) */
    DI_OP_FUSED_ADD32_INPLACE2,       /* vregs[a] += (i8)c; vregs[b] += (i8)d */
    DI_OP_FUSED_ADD32_INPLACE3,       /* a,b,c = slots; d,(hi16&ff),(hi16>>8) = i8 deltas */
    DI_OP_FUSED_OR_AND32_CMP_NE0_BR,  /* if (((vregs[a] | vregs[b]) & c) != 0) pc += hi16 (d=tick) */
    DI_OP_FUSED_OR_AND32_CMP_EQ0_BR,  /* if (((vregs[a] | vregs[b]) & c) == 0) pc += hi16 (d=tick) */
    DI_OP_FUSED_LD32BE_MASK_REG,      /* vregs[a] = acc_i = bswap32(ram[(vregs[b]+vregs[c]) & mask]) */
    DI_OP_FUSED_LD8U_MASK_REG,        /* vregs[a] = acc_i = ram[(vregs[b]+vregs[c]) & mask] */
    DI_OP_FUSED_ADD32_VI_CMP_NE0_POLL_BR,        /* vregs[a]+=(i8)b; if (v!=0) { cyc+=c; if (poll) cold; pc+=hi16; } */
    DI_OP_FUSED_ADD32_VI_CMP_NE0_POLL_BR_NOSTOP, /* same without stop byte */
    DI_OP_ST32BE_MASK_CHK_A,          /* checked masked 32-bit store reading acc_i instead of vregs[a] */

    /* ---- Inline Checked Space 0 Loads (unmasked/biased 32-bit addr) ---- */
    DI_OP_LD8U_CHK,
    DI_OP_LD8S_CHK,
    DI_OP_LD16BE_U_CHK,
    DI_OP_LD16BE_S_CHK,
    DI_OP_LD32BE_CHK,
    DI_OP_LD32BE_CHK_A,               /* base=acc_i, dst=vregs[a]+acc_i */
    DI_OP_LD32BE_CHK_P0,              /* base=pin0, dst=vregs[a]+acc_i */
    DI_OP_LD32BE_CHK_P1,              /* base=pin1, dst=vregs[a]+acc_i */
    DI_OP_LD32BE_CHK_TO_A,            /* base=vregs[b], dst=acc_i only */
    DI_OP_LD32BE_CHK_P0_TO_A,         /* base=pin0, dst=acc_i only */
    DI_OP_LD32BE_CHK_P1_TO_A,         /* base=pin1, dst=acc_i only */
    DI_OP_LD32BE_CHK_F,               /* base=vregs[b], dst=acc_f only */
    DI_OP_LD64BE_CHK,
    DI_OP_LD64BE_CHK_F,               /* base=vregs[b], dst=acc_f only */

    /* ---- 1-Word Known::Tables Dirty Stores (unmasked/biased 32-bit Space 0, no protect) ---- */
    DI_OP_ST8_DIRTY_V_V,
    DI_OP_ST16BE_DIRTY_V_V,
    DI_OP_ST32BE_DIRTY_V_V,
    DI_OP_ST32BE_DIRTY_P0_V,
    DI_OP_ST32BE_DIRTY_P1_V,
    DI_OP_ST32BE_DIRTY_V_A,
    DI_OP_ST32BE_DIRTY_P0_A,
    DI_OP_ST32BE_DIRTY_P1_A,
    DI_OP_ST32BE_DIRTY_V_F,
    DI_OP_ST64BE_DIRTY_V_V,
    DI_OP_ST64BE_DIRTY_V_F,

    /* ---- Inline Checked Space 0 Stores (unmasked/biased 32-bit addr) ---- */
    DI_OP_ST8_CHK,
    DI_OP_ST16BE_CHK,
    DI_OP_ST32BE_CHK,
    DI_OP_ST32BE_CHK_A,
    DI_OP_ST32BE_CHK_P0_V,
    DI_OP_ST32BE_CHK_P1_V,
    DI_OP_ST32BE_CHK_P0_A,
    DI_OP_ST32BE_CHK_F,
    DI_OP_ST64BE_CHK,
    DI_OP_ST64BE_CHK_F,

    /* ---- Profile-driven Sync / Link / Uncounted Poll / Generic Fusions ---- */
    DI_OP_PUT32_3,
    DI_OP_PUT64_3,
    DI_OP_MOV_V_TO_P0P1,
    DI_OP_MOV_V_TO_P0_JMP,
    DI_OP_MOV_V_TO_P1_JMP,
    DI_OP_MOV_P0_LINK_DIRECT,
    DI_OP_MOV_P1_LINK_DIRECT,
    DI_OP_MOV_P0_LINK_DIRECT_TBL,
    DI_OP_MOV_P1_LINK_DIRECT_TBL,
    DI_OP_POLL_UNCOUNTED_MOV1_JMP,
    DI_OP_POLL_UNCOUNTED_MOV2_JMP,
    DI_OP_FUSED_GET32_ST32BE_V,
    DI_OP_FUSED_GET64_FCUT_ST32BE_V,
    DI_OP_FUSED_GET32_AND32_IMM,
    DI_OP_FUSED_GET32_ADD32_IMM,
    DI_OP_FUSED_LD32BE_2_V,
    DI_OP_FUSED_LD32BE_2_P0,
    DI_OP_FUSED_ST32BE_2_V,
    DI_OP_FUSED_ST32BE_P0_P0,
    DI_OP_FUSED_CHECK_ADDR32_TABLES_FAST,
    DI_OP_FUSED_SHL32_OR32_V,
    DI_OP_FUSED_SHRU32_AND32_V,
    DI_OP_FUSED_FMUL32_TO_F64,
    DI_OP_FUSED_FADD32_TO_F64,
    DI_OP_FUSED_FSUB32_TO_F64,
    DI_OP_FUSED_GUARD_CMP32_EQ_VI,
    DI_OP_FUSED_GUARD_CMP32_NE_VI,
    DI_OP_FUSED_AND32_VI_POLL_UNCOUNTED,
    DI_OP_FUSED_AND32_AI_POLL_UNCOUNTED,

    /* ---- Wave 1 Profile-driven Guest-Agnostic Fusions ---- */
    DI_OP_PUT32_P0,
    DI_OP_PUT32_P1,
    DI_OP_PUT32_IMM2,
    DI_OP_PUT32_IMM_AND_V,
    DI_OP_PUT32_AND_64_V,
    DI_OP_PUT64_8,
    DI_OP_PUT32_2_JMP,
    DI_OP_PUT32_IMM_LINK_DIRECT,
    DI_OP_PUT32_IMM_LINK_DIRECT_TBL,
    DI_OP_FUSED_ADD32_VI_CMP_SLE_BR,
    DI_OP_FUSED_ADD32_VI_CMP_SGT_BR,
    DI_OP_FUSED_ADD32_VI_CMP_SGE_BR,
    DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR,
    DI_OP_FUSED_SEXT32_CMP32_NE_VI_BR,
    DI_OP_FUSED_GET32_CMP32_EQ_VI_BR,
    DI_OP_FUSED_GET32_CMP32_NE_VI_BR,
    DI_OP_FUSED_GET32_AND32_IMM_CMP_EQ0_BR,
    DI_OP_FUSED_GET32_AND32_IMM_CMP_NE0_BR,
    DI_OP_FUSED_GET32_SEXT64,
    DI_OP_FUSED_SHL32_AND32_V,
    DI_OP_FUSED_GET32_CHECK_ADDR32_FAST,
    DI_OP_FUSED_CHECK_ADDR32_LD32BE,
    DI_OP_FUSED_CHECK_ADDR32_LD8U,
    DI_OP_FUSED_GET32_CHECK_ADDR32_LD32BE,
    DI_OP_FUSED_GET32_CHECK_ADDR32_LD8U,
    DI_OP_FUSED_GET32_LD32BE_CHK,
    DI_OP_FUSED_GET32_LD8U_CHK,
    DI_OP_FUSED_LD8U_CHK_ADD32_VI,
    DI_OP_FUSED_LD32BE_CHK_CHASE,

    /* ---- Direct Guest-Register Shadowing Sync/Link Ops ---- */
    DI_OP_MOV3_VV,
    DI_OP_MOV4_VV,
    DI_OP_CONST32_TO_V2,
    DI_OP_CONST32_TO_V_LINK_DIRECT,
    DI_OP_CONST32_TO_V_LINK_DIRECT_TBL,
    DI_OP_MOV_V_TO_V_LINK_DIRECT,
    DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL,

    /* ---- Batch load/store, pin0 64-bit, checked byte-loop, and 1-compare range checks ---- */
    DI_OP_LD64BE_P0_V,
    DI_OP_ST64BE_P0_V,
    DI_OP_FUSED_LD32BE_4_V,
    DI_OP_FUSED_ST32BE_4_V,
    DI_OP_FUSED_FCUT_ST32BE_2_V,
    DI_OP_FUSED_ST8_CHK_ADD32_VI,
    DI_OP_FUSED_LD8U_CHK_ST8_CHK,
    DI_OP_CHECK_ADDR32_FAST_V,
    DI_OP_CHECK_ADDR32_FAST_P0,
    DI_OP_FUSED_CHECK_ADDR32_TABLES2_V,
    DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0,
    DI_OP_ST8_CHK_CLEAN,
    DI_OP_ST16BE_CHK_CLEAN,
    DI_OP_ST32BE_CHK_CLEAN,
    DI_OP_ST64BE_CHK_CLEAN,

    /* ---- Limit-mode direct links, return-address stack calls/returns, and fused syncs ---- */
    DI_OP_MOV_P0_LINK_DIRECT_LIMIT,
    DI_OP_MOV_V_TO_V_LINK_DIRECT_LIMIT,
    DI_OP_CONST32_TO_V_LINK_DIRECT_LIMIT,
    DI_OP_LINK_CALL_DIRECT_LIMIT,
    DI_OP_MOV_P0_LINK_CALL_DIRECT_LIMIT,
    DI_OP_MOV_V_TO_V_LINK_CALL_DIRECT_LIMIT,
    DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT,
    DI_OP_LINK_DIRECT_TBL_LIMIT,
    DI_OP_MOV_P0_LINK_DIRECT_TBL_LIMIT,
    DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL_LIMIT,
    DI_OP_CONST32_TO_V_LINK_DIRECT_TBL_LIMIT,
    DI_OP_LINK_CALL_DIRECT_TBL_LIMIT,
    DI_OP_LINK_RETURN_DIRECT_TBL_LIMIT,
    DI_OP_MOV_P0_LINK_RETURN_DIRECT_TBL_LIMIT,
    DI_OP_MOV_V_TO_V_LINK_RETURN_DIRECT_TBL_LIMIT,
    DI_OP_CONST32_TO_V_LINK_RETURN_DIRECT_TBL_LIMIT,
    DI_OP_HOOK_CALL_RETURN_LIMIT,
    DI_OP_FUSED_CHECK_ADDR32_TABLES2_V_OFF,
    DI_OP_CHECK_TABLES2_V,
    DI_OP_CHECK_TABLES2_P0,

    DI_OP_BASE_COUNT
} DragoonInterpOp;

typedef uint64_t (*di_replacement_fn_t)(void *user, uint8_t *state, uint64_t pc);

/* Descriptor for a single-handler replacement hook (`DI_OP_HOOK_CALL_RETURN_LIMIT`). */
typedef struct DragoonHookCall {
    di_replacement_fn_t fn;
    void *user;
    uint64_t pc;
    const DragoonShadowRun *store_runs;
    const DragoonShadowRun *load_runs;
    const void *orig_exit;
    const void *ret_exit;
    const void *poll_exit;
    uint32_t store_run_count;
    uint32_t load_run_count;
    uint8_t flush_pin0;
    uint8_t flush_pin1;
    uint8_t reload_pin0;
    uint8_t reload_pin1;
} DragoonHookCall;

/* Cold helper entrypoints implemented in cold.c (called from interp.c). */
DRAGOON_INTERP_COLD uint64_t di_cold_exit(
    uint8_t *state, int64_t cyc, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold);

DRAGOON_INTERP_COLD uint64_t di_hook_cold_exit(
    const DragoonInterpSetup *setup, uint8_t *state, uint64_t *vregs, uint64_t pin0, uint64_t pin1,
    uint64_t target_pc, int write_pc, const void *runtime_exit);

DRAGOON_INTERP_COLD void di_sync_cold(
    uint8_t *state, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t *pin0, uint64_t *pin1, const DragoonColdExit *cold);

DRAGOON_INTERP_COLD uint64_t di_load_general(
    uint8_t *state, uint8_t *ram, int64_t *cyc, uint64_t *vregs, uint64_t *acc_i, double *acc_f,
    uint64_t *pin0, uint64_t *pin1, const DragoonColdExit *cold);

DRAGOON_INTERP_COLD uint64_t di_store_general(
    uint8_t *state, uint8_t *ram, int64_t *cyc, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t *pin0, uint64_t *pin1, const DragoonColdExit *cold);

DRAGOON_INTERP_COLD uint64_t di_cas_general(
    uint8_t *state, uint8_t *ram, int64_t cyc, uint64_t *vregs, uint64_t *acc_i, double acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold);

DRAGOON_INTERP_COLD uint64_t di_check_general(
    uint8_t *state, uint8_t *ram, int64_t cyc, uint64_t *vregs, uint64_t acc_i, double acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold);

DRAGOON_INTERP_COLD void di_call_helper(
    uint8_t *state, int64_t *cyc, uint64_t *vregs, uint64_t *acc_i, double *acc_f,
    uint64_t *pin0, uint64_t *pin1, const DragoonColdExit *cold);

DRAGOON_INTERP_COLD void di_compute_helper(
    uint64_t *vregs, uint64_t *acc_i, double *acc_f,
    uint64_t pin0, uint64_t pin1, const DragoonColdExit *cold);

DRAGOON_INTERP_COLD uint32_t di_fix_nan32(uint8_t rule, uint32_t a, uint32_t b, uint32_t r);
DRAGOON_INTERP_COLD uint64_t di_fix_nan64(uint8_t rule, uint64_t a, uint64_t b, uint64_t r);
DRAGOON_INTERP_COLD uint32_t di_fix_nan32_fma(uint8_t rule, uint32_t a, uint32_t b, uint32_t c, uint32_t r);
DRAGOON_INTERP_COLD uint64_t di_fix_nan64_fma(uint8_t rule, uint64_t a, uint64_t b, uint64_t c, uint64_t r);
DRAGOON_INTERP_COLD uint32_t di_fma_single_exact(uint8_t rule, uint8_t sub, uint64_t a, uint64_t b, uint64_t c);
DRAGOON_INTERP_COLD uint64_t di_fwiden_exact(uint32_t x);
DRAGOON_INTERP_COLD uint32_t di_fcut_exact(uint64_t x);
DRAGOON_INTERP_COLD uint64_t di_ftof_nan(uint8_t from64, uint64_t x);
DRAGOON_INTERP_COLD uint64_t di_ftos_exact(uint8_t src64, uint8_t dst64, uint64_t x);

/* Vector cold helpers. */
DRAGOON_INTERP_COLD void di_vec_vbin(uint8_t *dst, const uint8_t *s1, const uint8_t *s2, uint8_t op, uint8_t lane, uint8_t nan_rule);
DRAGOON_INTERP_COLD void di_vec_vun(uint8_t *dst, const uint8_t *s1, uint8_t op, uint8_t lane, uint8_t nan_rule);
DRAGOON_INTERP_COLD void di_vec_vshift(uint8_t *dst, const uint8_t *s1, uint8_t op, uint8_t lane, uint8_t amount);
DRAGOON_INTERP_COLD void di_vec_vfma(uint8_t *dst, const uint8_t *fa, const uint8_t *fb, const uint8_t *fc, uint8_t lane, uint8_t sub, uint8_t nan_rule);
DRAGOON_INTERP_COLD void di_vec_splat(uint8_t *dst, uint64_t val, uint8_t lane);
DRAGOON_INTERP_COLD uint64_t di_vec_extract(const uint8_t *src, uint8_t lane, uint8_t idx);
DRAGOON_INTERP_COLD void di_vec_insert(uint8_t *dst, const uint8_t *src, uint8_t lane, uint8_t idx, uint64_t val);
DRAGOON_INTERP_COLD void di_vec_shuffle(uint8_t *dst, const uint8_t *s1, const uint8_t *s2, const uint8_t *pat);
DRAGOON_INTERP_COLD void di_vec_lookup(uint8_t *dst, const uint8_t *s1, const uint8_t *s2);

#if defined(__x86_64__) && defined(__AVX2__)
#include <immintrin.h>
#endif

/* Contiguous bulk sync between caller `state` and shadowed guest registers in `frame.vregs[0..shadow_reg_count]`. */
static inline void di_shadow_load_runs(
    const DragoonShadowRun *runs, uint32_t n, const uint8_t *state, uint64_t *vregs) {
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *src = state + runs[i].state_off;
        uint64_t *dst = vregs + runs[i].vreg_start;
        uint32_t cnt = runs[i].count;
        uint8_t ty = runs[i].ty;
        if (ty == 2) {
            __builtin_memcpy(dst, src, (size_t)cnt * 8u);
        } else if (ty == 1) {
            uint32_t j = 0;
#if defined(__x86_64__) && defined(__AVX2__)
            for (; j + 4u <= cnt; j += 4u) {
                __m128i v4 = _mm_loadu_si128((const __m128i *)(src + (size_t)j * 4u));
                _mm256_storeu_si256((__m256i *)(dst + j), _mm256_cvtepu32_epi64(v4));
            }
#else
            for (; j + 4u <= cnt; j += 4u) {
                dst[j] = (uint64_t)di_rd32(src + (size_t)j * 4u);
                dst[j + 1u] = (uint64_t)di_rd32(src + (size_t)(j + 1u) * 4u);
                dst[j + 2u] = (uint64_t)di_rd32(src + (size_t)(j + 2u) * 4u);
                dst[j + 3u] = (uint64_t)di_rd32(src + (size_t)(j + 3u) * 4u);
            }
#endif
            for (; j < cnt; j++) dst[j] = (uint64_t)di_rd32(src + (size_t)j * 4u);
        } else {
            for (uint32_t j = 0; j < cnt; j++) dst[j] = (uint64_t)(src[j] & 1u);
        }
    }
}

static inline void di_shadow_store_runs(
    const DragoonShadowRun *runs, uint32_t n, uint8_t *state, const uint64_t *vregs) {
    for (uint32_t i = 0; i < n; i++) {
        uint8_t *dst = state + runs[i].state_off;
        const uint64_t *src = vregs + runs[i].vreg_start;
        uint32_t cnt = runs[i].count;
        uint8_t ty = runs[i].ty;
        if (ty == 2) {
            __builtin_memcpy(dst, src, (size_t)cnt * 8u);
        } else if (ty == 1) {
            uint32_t j = 0;
#if defined(__x86_64__) && defined(__AVX2__)
            const __m256i shuf = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
            for (; j + 4u <= cnt; j += 4u) {
                __m256i v4 = _mm256_loadu_si256((const __m256i *)(src + j));
                __m256i packed = _mm256_permutevar8x32_epi32(v4, shuf);
                _mm_storeu_si128((__m128i *)(dst + (size_t)j * 4u), _mm256_castsi256_si128(packed));
            }
#else
            for (; j + 4u <= cnt; j += 4u) {
                di_wr32(dst + (size_t)j * 4u, (uint32_t)src[j]);
                di_wr32(dst + (size_t)(j + 1u) * 4u, (uint32_t)src[j + 1u]);
                di_wr32(dst + (size_t)(j + 2u) * 4u, (uint32_t)src[j + 2u]);
                di_wr32(dst + (size_t)(j + 3u) * 4u, (uint32_t)src[j + 3u]);
            }
#endif
            for (; j < cnt; j++) di_wr32(dst + (size_t)j * 4u, (uint32_t)src[j]);
        } else {
            for (uint32_t j = 0; j < cnt; j++) dst[j] = (uint8_t)(src[j] & 1u);
        }
    }
}

static inline void di_shadow_load(const DragoonInterpSetup *setup, const uint8_t *state, uint64_t *vregs) {
    di_shadow_load_runs(setup->shadow_runs, setup->shadow_run_count, state, vregs);
}

static inline void di_shadow_store(const DragoonInterpSetup *setup, uint8_t *state, const uint64_t *vregs) {
    di_shadow_store_runs(setup->shadow_runs, setup->shadow_run_count, state, vregs);
}

#endif /* DRAGOON_INTERP_OPS_H */
