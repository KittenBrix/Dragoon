//! C-ABI runtime structures shared between Rust (`dragoon-interp`) and C (`interp.c`, `cold.c`).

use crate::ops::{BASE_OP_COUNT, MAX_OPS};
use crate::{CustomChain, CustomOp, Quick, Tuning};
use dragoon_ir::Type;
use dragoon_ir::guest::{Base, NanRule, Storage};
use dragoon_runtime::{Exit, Links, Setup};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

/// Location tag mirrored with `enum DragoonInterpLocKind` in `dragoon_interp.h`.
pub const LOC_VREG: u8 = 0;
pub const LOC_ACC_I: u8 = 1;
pub const LOC_ACC_F: u8 = 2;
pub const LOC_PIN0: u8 = 3;
pub const LOC_PIN1: u8 = 4;
pub const LOC_CONST: u8 = 5;
pub const LOC_VEC: u8 = 6;
pub const LOC_NONE: u8 = 7;
pub const LOC_EVAL: u8 = 8;

/// Mirror of `DragoonColdEval` in `c/ops.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CColdEval {
    pub kind: u8,
    pub flags: u8,
    pub a_kind: u8,
    pub b_kind: u8,
    pub c_kind: u8,
    pub _pad: u8,
    pub a_slot: u16,
    pub b_slot: u16,
    pub c_slot: u16,
    pub _pad2: u32,
}

/// Mirror of `DragoonInterpRegWrite` in `dragoon_interp.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CRegWrite {
    pub state_off: u32,
    pub reg_ty: u8,
    pub loc_kind: u8,
    pub slot: u16,
    pub pin_idx: u8,
    pub _pad: [u8; 3],
}

/// Mirror of `DragoonInterpSpace` in `dragoon_interp.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CSpace {
    pub base_off: i32,
    pub addr64: u8,
    pub host_words: u8,
    pub unaligned: u8,
    pub guarded: u8,
    pub flat: u8,
    pub has_protect: u8,
    pub protect_base: u8,
    pub protect_shift: u8,
    pub protect_off: i32,
    pub has_dirty: u8,
    pub dirty_base: u8,
    pub dirty_shift: u8,
    pub dirty_beyond: u16,
    pub dirty_off: i32,
    pub check_mask: u64,
    pub check_value: u64,
    pub offset_mask: u64,
    pub ram_bias: u64,
}

/// Mirror of `DragoonShadowRun` in `dragoon_interp.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CShadowRun {
    pub state_off: u32,
    pub vreg_start: u16,
    pub count: u16,
    pub ty: u8,
    pub _pad: [u8; 3],
}

/// Mirror of `DragoonInterpSetup` in `dragoon_interp.h`.
#[repr(C)]
#[derive(Debug)]
pub struct CSetup {
    pub off_cycles: i32,
    pub off_deadline: i32,
    pub off_pc: i32,
    pub off_next: i32,
    pub off_stop: i32,
    pub off_ram0: i32,
    pub counts: u8,
    pub has_stop: u8,
    pub has_limit: u8,
    pub nan_rule: u8,
    pub pin_kind: [u8; 2],
    pub pin_off: [u32; 2],
    pub link_kind: u8,
    pub link_shift: u8,
    pub link_bits: u8,
    pub link_twice: u8,
    pub link_table_off: i32,
    pub link_start: u64,
    pub link_count: u32,
    pub space0_exists: u8,
    pub space0_flat: u8,
    pub space0_host_words: u8,
    pub space0_has_protect: u8,
    pub space0_protect_base: u8,
    pub space0_protect_shift: u8,
    pub space0_has_dirty: u8,
    pub space0_dirty_base: u8,
    pub space0_dirty_shift: u8,
    pub _pad0_b: u8,
    pub space0_dirty_beyond: u16,
    pub space0_protect_off: i32,
    pub space0_dirty_off: i32,
    pub _pad0_c: u32,
    pub space0_ram_bias: u64,
    pub space0_offset_mask: u64,
    pub space0_check_mask: u64,
    pub space0_check_value: u64,
    pub load_fn: *mut c_void,
    pub store_fn: *mut c_void,
    pub helper_fns: *const *const c_void,
    pub helper_count: u32,
    pub fast_store_fn: *mut c_void,
    pub fast_store_user: usize,
    pub has_pipe: u8,
    pub leave_on_fault: u8,
    pub _pad1: [u8; 2],
    pub quick_low: u32,
    pub pipe_mask: u64,
    pub pipe_value: u64,
    pub pipe_cur_off: i32,
    pub pipe_end_off: i32,
    pub has_fast_window: u8,
    pub _pad2: [u8; 3],
    pub fw_base: u32,
    pub fw_len: u32,
    pub fw_host_offset: i32,
    pub spaces: *const CSpace,
    pub space_count: u32,
    pub handler_base: *const c_void,
    pub table: *const usize,
    pub link_epoch_ptr: *const u64,
    pub shadow_runs: *const CShadowRun,
    pub shadow_run_count: u32,
    pub shadow_reg_count: u32,
}

unsafe impl Send for CSetup {}
unsafe impl Sync for CSetup {}

/// Mirror of `DragoonColdExit` in `c/ops.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CColdExit {
    pub runtime_exit: *const Exit,
    pub writes: *const CRegWrite,
    pub consts: *const u64,
    pub vec_consts: *const u8,
    pub evals: *const CColdEval,
    pub write_count: u32,
    pub eval_count: u32,
    pub pc_loc_kind: u8,
    pub next_loc_kind: u8,
    pub pc_slot: u16,
    pub next_slot: u16,
    pub space_id: u8,
    pub bytes: u8,
    pub big: u8,
    pub signed_ext: u8,
    pub dst_ty: u8,
    pub dst_loc_kind: u8,
    pub dst_slot: u16,
    pub base_loc_kind: u8,
    pub val_loc_kind: u8,
    pub base_slot: u16,
    pub val_slot: u16,
    pub old_loc_kind: u8,
    pub old_slot: u16,
    pub ask: u8,
    pub align: u8,
    pub known: u8,
    pub helper_n: u8,
    pub helper_id: u16,
    pub arg_loc_kind: [u8; 4],
    pub arg_slot: [u16; 4],
    pub offset: i32,
    pub check_hi: i32,
    pub check_cycles: u32,
    pub is_fault_exit: u8,
    pub _pad: [u8; 3],
}

unsafe impl Send for CColdExit {}
unsafe impl Sync for CColdExit {}

impl Default for CColdExit {
    fn default() -> Self {
        Self {
            runtime_exit: std::ptr::null(),
            writes: std::ptr::null(),
            consts: std::ptr::null(),
            vec_consts: std::ptr::null(),
            evals: std::ptr::null(),
            write_count: 0,
            eval_count: 0,
            pc_loc_kind: LOC_NONE,
            next_loc_kind: LOC_NONE,
            pc_slot: 0,
            next_slot: 0,
            space_id: 0,
            bytes: 0,
            big: 0,
            signed_ext: 0,
            dst_ty: 4,
            dst_loc_kind: LOC_NONE,
            dst_slot: 0,
            base_loc_kind: LOC_NONE,
            val_loc_kind: LOC_NONE,
            base_slot: 0,
            val_slot: 0,
            old_loc_kind: LOC_NONE,
            old_slot: 0,
            ask: 0,
            align: 1,
            known: 0,
            helper_n: 0,
            helper_id: 0,
            arg_loc_kind: [LOC_NONE; 4],
            arg_slot: [0; 4],
            offset: 0,
            check_hi: 0,
            check_cycles: 0,
            is_fault_exit: 0,
            _pad: [0; 3],
        }
    }
}

/// Pinned heap-owned setup shared across all regions produced by one compiler.
pub struct OwnedSetup {
    pub setup: Setup,
    pub tuning: Tuning,
    pub quick: Quick,
    pub c_setup: Box<CSetup>,
    pub _spaces: Box<[CSpace]>,
    pub _helpers: Box<[*const c_void]>,
    pub _table: Box<[usize]>,
    pub op_enc: Box<[u16; MAX_OPS]>,
    pub _link_epoch: Option<Arc<std::sync::atomic::AtomicU64>>,
    pub _shadow_runs: Box<[CShadowRun]>,
    pub reg_shadow: Box<[Option<u8>]>,
    pub shadow_count: u8,
    pub custom_ops: Vec<Arc<CustomOp>>,
    pub chain2_map: HashMap<(u16, u16), u16>,
    pub chain3_map: HashMap<(u16, u16, u16), u16>,
    /// Whether Space 0 uses biased unmasked fast loads/stores (`ram + (u32)addr`).
    pub space0_unmasked_32: bool,
    /// Whether Space 0 uses masked fast loads/stores (`ram + ((u32)addr & offset_mask)`).
    pub space0_masked_32: bool,
    /// Whether Space 0 is flat 64-bit.
    pub space0_flat: bool,
    /// Whether Space 0 uses `HostWords` with biased ram.
    pub space0_hw_biased: bool,
}

unsafe impl Send for OwnedSetup {}
unsafe impl Sync for OwnedSetup {}

impl std::fmt::Debug for OwnedSetup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedSetup").field("tuning", &self.tuning).finish_non_exhaustive()
    }
}

unsafe extern "C" {
    pub fn dragoon_interp_base_table() -> *const usize;
    pub fn dragoon_interp_base_op_count() -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    pub fn dragoon_interp_enter(state: *mut u8, code: usize, out_exit: *mut c_void) -> usize;
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    pub fn dragoon_interp_enter(state: *mut u8, code: usize, out_exit: *mut c_void) -> usize;
}

impl OwnedSetup {
    pub fn new(
        setup: Setup,
        tuning: Tuning,
        quick: Quick,
        custom_ops: Vec<Arc<CustomOp>>,
        custom_chains: Vec<CustomChain>,
    ) -> Arc<Self> {
        let base_count = unsafe { dragoon_interp_base_op_count() };
        assert_eq!(base_count, u32::from(BASE_OP_COUNT), "C/Rust opcode table count mismatch");
        assert!(
            usize::from(BASE_OP_COUNT) + custom_ops.len() + custom_chains.len() <= MAX_OPS,
            "too many custom superinstructions and chains"
        );

        let mut table = vec![0usize; MAX_OPS];
        let base_ptr = unsafe { dragoon_interp_base_table() };
        let base_slice = unsafe { std::slice::from_raw_parts(base_ptr, usize::from(BASE_OP_COUNT)) };
        table[..usize::from(BASE_OP_COUNT)].copy_from_slice(base_slice);
        for (i, custom) in custom_ops.iter().enumerate() {
            table[usize::from(BASE_OP_COUNT) + i] = custom.handler;
        }
        let chain_base = usize::from(BASE_OP_COUNT) + custom_ops.len();
        for (i, ch) in custom_chains.iter().enumerate() {
            table[chain_base + i] = ch.handler;
        }
        let active_count = chain_base + custom_chains.len();
        let min_handler = table[..active_count].iter().copied().filter(|&a| a != 0).min().unwrap_or(0);
        let handler_base = min_handler & !7usize;
        let mut op_enc = Box::new([0u16; MAX_OPS]);
        for (i, &addr) in table[..active_count].iter().enumerate() {
            if addr == 0 {
                continue;
            }
            let delta = addr.checked_sub(handler_base).expect("handler below handler_base");
            assert_eq!(delta & 7, 0, "handler {i} at {addr:#x} is not 8-byte aligned");
            let shifted = delta >> 3;
            assert!(
                shifted <= u16::MAX as usize,
                "handler {i} at {addr:#x} exceeds 512 KiB span from {handler_base:#x} (delta={delta})"
            );
            op_enc[i] = shifted as u16;
        }
        let mut chain2_map = HashMap::new();
        let mut chain3_map = HashMap::new();
        for (i, ch) in custom_chains.iter().enumerate() {
            let enc_id = op_enc[chain_base + i];
            if ch.third_op == u16::MAX {
                chain2_map.insert((ch.first_op, ch.second_op), enc_id);
            } else {
                chain3_map.insert((ch.first_op, ch.second_op, ch.third_op), enc_id);
            }
        }
        let table = table.into_boxed_slice();

        let base_kind = |b: Base| match b {
            Base::State => 0u8,
            Base::Memory => 1u8,
            Base::Zero => 2u8,
        };

        let (has_fast_window, fw_base, fw_len, fw_host_offset) = match quick.fast_window {
            Some(fw) if fw.len > 0 => (1, fw.base, fw.len, fw.host_offset),
            _ => (0, 0, 0, 0),
        };

        let mut spaces = Vec::with_capacity(setup.guest.spaces.len());
        let mut base_idx = 0usize;
        for (i, s) in setup.guest.spaces.iter().enumerate() {
            let base_off = if s.flat() {
                i32::MIN
            } else {
                let off = setup.layout.bases[base_idx];
                base_idx += 1;
                off
            };
            let ram_bias =
                if i == 0 && s.piece().is_some() && s.check_value & s.offset_mask == 0 { s.check_value } else { 0 };
            spaces.push(CSpace {
                base_off,
                addr64: u8::from(s.addr == Type::I64),
                host_words: u8::from(s.storage == Storage::HostWords),
                unaligned: u8::from(s.unaligned),
                guarded: u8::from(s.guarded),
                flat: u8::from(s.flat()),
                has_protect: u8::from(s.protect.is_some()),
                protect_base: s.protect.map_or(0, |p| base_kind(p.base)),
                protect_shift: s.protect.map_or(0, |p| p.shift),
                protect_off: s.protect.map_or(0, |p| p.offset),
                has_dirty: u8::from(s.dirty.is_some()),
                dirty_base: s.dirty.map_or(0, |d| base_kind(d.base)),
                dirty_shift: s.dirty.map_or(0, |d| d.shift),
                dirty_beyond: s.dirty.map_or(0, |d| d.beyond),
                dirty_off: s.dirty.map_or(0, |d| d.offset),
                check_mask: s.check_mask,
                check_value: s.check_value,
                offset_mask: s.offset_mask,
                ram_bias,
            });
        }
        let spaces = spaces.into_boxed_slice();

        let helpers: Box<[*const c_void]> =
            setup.handlers.helpers.iter().map(|&f| f as *const c_void).collect::<Vec<_>>().into_boxed_slice();

        let mut pin_kind = [0u8; 2];
        let mut pin_off = [0u32; 2];
        for (i, reg) in tuning.pinned.iter().enumerate() {
            if let Some(r) = reg {
                let d = &setup.guest.regs[r.0 as usize];
                pin_kind[i] = match d.ty {
                    Type::I32 => 1,
                    Type::I64 => 2,
                    other => panic!("pinned register {} has unsupported type {other:?}", d.name),
                };
                pin_off[i] = d.offset;
            }
        }

        // Shadow non-pinned, non-overlapping scalar guest registers directly in `frame.vregs[0..shadow_count]`.
        const MAX_SHADOW_REGS: usize = 128;
        let reg_size = |ty: Type| -> u32 {
            match ty {
                Type::I1 => 1,
                Type::I32 => 4,
                Type::I64 => 8,
                Type::V128 => 16,
            }
        };
        let mut reg_shadow = vec![None; setup.guest.regs.len()];
        let mut candidates: Vec<(u8, u32, usize)> = Vec::new();
        for (i, d) in setup.guest.regs.iter().enumerate() {
            let r = dragoon_ir::guest::Reg(i as u16);
            if tuning.pinned[0] == Some(r) || tuning.pinned[1] == Some(r) || d.ty == Type::V128 {
                continue;
            }
            let s_i = d.offset;
            let e_i = s_i.saturating_add(reg_size(d.ty));
            let overlaps = setup.guest.regs.iter().enumerate().any(|(j, other)| {
                if j == i {
                    return false;
                }
                let s_j = other.offset;
                let e_j = s_j.saturating_add(reg_size(other.ty));
                s_i < e_j && s_j < e_i
            });
            if overlaps {
                continue;
            }
            let ty_code = match d.ty {
                Type::I1 => 0u8,
                Type::I32 => 1u8,
                Type::I64 => 2u8,
                Type::V128 => unreachable!(),
            };
            candidates.push((ty_code, d.offset, i));
        }
        // Group contiguous same-type registers by `(ty, offset)` for compact vectorized runs.
        candidates.sort_unstable_by_key(|&(ty, off, _)| (ty, off));
        candidates.truncate(MAX_SHADOW_REGS);
        let shadow_count = candidates.len() as u8;
        let mut shadow_runs: Vec<CShadowRun> = Vec::new();
        for (slot, &(ty, off, reg_idx)) in candidates.iter().enumerate() {
            reg_shadow[reg_idx] = Some(slot as u8);
            let stride = match ty {
                0 => 1u32,
                1 => 4u32,
                _ => 8u32,
            };
            if let Some(last) = shadow_runs.last_mut()
                && last.ty == ty
                && last.state_off + u32::from(last.count) * stride == off
            {
                last.count += 1;
            } else {
                shadow_runs.push(CShadowRun { state_off: off, vreg_start: slot as u16, count: 1, ty, _pad: [0; 3] });
            }
        }
        let shadow_runs = shadow_runs.into_boxed_slice();
        let reg_shadow = reg_shadow.into_boxed_slice();

        let (link_kind, link_shift, link_bits, link_twice, link_table_off, link_start, link_count) =
            match setup.layout.links {
                None => (0, 0, 0, 0, 0, 0, 0),
                Some(Links::Direct(d)) => (1, d.shift, 0, u8::from(d.twice), d.table, d.start, d.count),
                Some(Links::Hashed(h)) => (2, h.shift, h.bits, 0, h.table, 0, 0),
            };

        let (
            space0_exists,
            space0_flat,
            space0_host_words,
            space0_has_protect,
            space0_protect_base,
            space0_protect_shift,
            space0_protect_off,
            space0_has_dirty,
            space0_dirty_base,
            space0_dirty_shift,
            space0_dirty_beyond,
            space0_dirty_off,
            off_ram0,
            s0_bias,
            s0_om,
            s0_cm,
            s0_cv,
        ) = if let Some(s0) = spaces.first() {
            (
                1,
                s0.flat,
                s0.host_words,
                s0.has_protect,
                s0.protect_base,
                s0.protect_shift,
                s0.protect_off,
                s0.has_dirty,
                s0.dirty_base,
                s0.dirty_shift,
                s0.dirty_beyond,
                s0.dirty_off,
                s0.base_off,
                s0.ram_bias,
                s0.offset_mask,
                s0.check_mask,
                s0.check_value,
            )
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, i32::MIN, 0, 0, 0, 0)
        };

        let (has_pipe, pipe_mask, pipe_value, pipe_cur_off, pipe_end_off) = match quick.pipe {
            Some(p) => (1, p.mask, p.value, p.cur, p.end),
            None => (0, 0, 0, 0, 0),
        };

        let c_setup = Box::new(CSetup {
            off_cycles: setup.layout.cycles,
            off_deadline: setup.layout.deadline,
            off_pc: setup.layout.pc,
            off_next: setup.layout.next,
            off_stop: setup.layout.stop.unwrap_or(i32::MIN),
            off_ram0,
            counts: u8::from(setup.layout.counts),
            has_stop: u8::from(setup.layout.stop.is_some()),
            has_limit: u8::from(setup.layout.limit().is_some()),
            nan_rule: u8::from(setup.guest.nan == NanRule::Signaling),
            pin_kind,
            pin_off,
            link_kind,
            link_shift,
            link_bits,
            link_twice,
            link_table_off,
            link_start,
            link_count,
            space0_exists,
            space0_flat,
            space0_host_words,
            space0_has_protect,
            space0_protect_base,
            space0_protect_shift,
            space0_has_dirty,
            space0_dirty_base,
            space0_dirty_shift,
            _pad0_b: 0,
            space0_dirty_beyond,
            space0_protect_off,
            space0_dirty_off,
            _pad0_c: 0,
            space0_ram_bias: s0_bias,
            space0_offset_mask: s0_om,
            space0_check_mask: s0_cm,
            space0_check_value: s0_cv,
            load_fn: setup.handlers.load as *mut c_void,
            store_fn: setup.handlers.store as *mut c_void,
            helper_fns: helpers.as_ptr(),
            helper_count: helpers.len() as u32,
            fast_store_fn: quick.store.map_or(std::ptr::null_mut(), |f| f as *mut c_void),
            fast_store_user: quick.user,
            has_pipe,
            leave_on_fault: u8::from(quick.leave_on_fault),
            _pad1: [0; 2],
            quick_low: quick.low.map_or(0, |v| v as u32),
            pipe_mask,
            pipe_value,
            pipe_cur_off,
            pipe_end_off,
            has_fast_window,
            _pad2: [0; 3],
            fw_base,
            fw_len,
            fw_host_offset,
            spaces: spaces.as_ptr(),
            space_count: spaces.len() as u32,
            handler_base: handler_base as *const c_void,
            table: table.as_ptr(),
            link_epoch_ptr: std::ptr::null(),
            shadow_runs: shadow_runs.as_ptr(),
            shadow_run_count: shadow_runs.len() as u32,
            shadow_reg_count: u32::from(shadow_count),
        });

        let space0 = setup.guest.spaces.first();
        let space0_flat_b = space0.is_some_and(|s| s.flat());
        let space0_unmasked_32 = space0.is_some_and(|s| {
            s.addr == Type::I32
                && s.storage == Storage::Bytes
                && ((s.piece().is_some() && s.check_value & s.offset_mask == 0)
                    || (s.open() && s.offset_mask == u32::MAX.into()))
        });
        let space0_masked_32 = space0.is_some_and(|s| {
            s.addr == Type::I32
                && s.storage == Storage::Bytes
                && !space0_unmasked_32
                && s.offset_mask <= u32::MAX.into()
        });
        let space0_hw_biased = space0.is_some_and(|s| {
            s.storage == Storage::HostWords && s.piece().is_some() && s.check_value & s.offset_mask == 0
        });

        Arc::new(Self {
            setup,
            tuning,
            quick,
            c_setup,
            _spaces: spaces,
            _helpers: helpers,
            _table: table,
            op_enc,
            _link_epoch: None,
            _shadow_runs: shadow_runs,
            reg_shadow,
            shadow_count,
            custom_ops,
            chain2_map,
            chain3_map,
            space0_unmasked_32,
            space0_masked_32,
            space0_flat: space0_flat_b,
            space0_hw_biased,
        })
    }

    pub fn c_ptr(&self) -> usize {
        (&raw const *self.c_setup) as usize
    }

    /// Computes coalesced shadow runs and pin flags for registers overlapping `ranges`
    /// (`None` means all shadowed/pinned registers).
    pub fn shadow_runs_for(
        &self,
        a: Option<&[(u32, u32)]>,
        b: Option<&[(u32, u32)]>,
    ) -> (Box<[CShadowRun]>, [bool; 2]) {
        let all = a.is_none() || b.is_none();
        let pin = self.tuning.pinned;
        if all {
            return (self._shadow_runs.clone(), [pin[0].is_some(), pin[1].is_some()]);
        }
        let ra = a.unwrap();
        let rb = b.unwrap();
        let overlaps = |offset: u32, ty: Type| -> bool {
            let bytes = match ty {
                Type::I1 => 1u32,
                Type::I32 => 4u32,
                Type::I64 => 8u32,
                Type::V128 => 16u32,
            };
            let end = offset.saturating_add(bytes);
            ra.iter().chain(rb.iter()).any(|&(off, size)| size > 0 && off < end && offset < off.saturating_add(size))
        };

        let mut selected: Vec<(u32, u16, u8)> = Vec::new();
        for (idx, reg) in self.setup.guest.regs.iter().enumerate() {
            let Some(slot) = self.reg_shadow[idx] else { continue };
            if !overlaps(reg.offset, reg.ty) {
                continue;
            }
            let ty = match reg.ty {
                Type::I1 => 0u8,
                Type::I32 => 1u8,
                Type::I64 => 2u8,
                Type::V128 => continue,
            };
            selected.push((reg.offset, u16::from(slot), ty));
        }
        selected.sort_unstable_by_key(|&(off, slot, _)| (off, slot));

        let mut runs: Vec<CShadowRun> = Vec::new();
        for (off, slot, ty) in selected {
            let step = match ty {
                0 => 1u32,
                1 => 4u32,
                _ => 8u32,
            };
            if let Some(last) = runs.last_mut()
                && last.ty == ty
                && last.vreg_start + last.count == slot
                && last.state_off + u32::from(last.count) * step == off
            {
                last.count += 1;
            } else {
                runs.push(CShadowRun { state_off: off, vreg_start: slot, count: 1, ty, _pad: [0; 3] });
            }
        }

        let mut pin_flags = [false; 2];
        for i in 0..2 {
            if let Some(r) = pin[i] {
                let d = &self.setup.guest.regs[r.0 as usize];
                pin_flags[i] = overlaps(d.offset, d.ty);
            }
        }
        (runs.into_boxed_slice(), pin_flags)
    }
}

/// Mirror of `DragoonHookCall` in `c/ops.h`.
#[repr(C)]
#[derive(Debug)]
pub struct CHookCall {
    pub fn_ptr: *const c_void,
    pub user: *mut c_void,
    pub pc: u64,
    pub store_runs: *const CShadowRun,
    pub load_runs: *const CShadowRun,
    pub orig_exit: *const c_void,
    pub ret_exit: *const c_void,
    pub poll_exit: *const c_void,
    pub store_run_count: u32,
    pub load_run_count: u32,
    pub flush_pin0: u8,
    pub flush_pin1: u8,
    pub reload_pin0: u8,
    pub reload_pin1: u8,
}

/// Owned tables for a single-handler replacement-hook region kept alive in `Region::tables`.
#[derive(Debug)]
pub struct HookRegionTables {
    pub _setup: Arc<OwnedSetup>,
    pub _exits: Box<[Exit; 3]>,
    pub _store_runs: Box<[CShadowRun]>,
    pub _load_runs: Box<[CShadowRun]>,
    pub hook: Box<CHookCall>,
}

unsafe impl Send for HookRegionTables {}
unsafe impl Sync for HookRegionTables {}

impl HookRegionTables {
    pub fn size_bytes(&self) -> usize {
        size_of_val(self)
            + size_of_val(&*self._exits)
            + size_of_val(&*self._store_runs)
            + size_of_val(&*self._load_runs)
            + size_of_val(&*self.hook)
    }
}

/// Owned cold exit tables kept alive in `Region::tables`.
#[derive(Debug)]
pub struct RegionTables {
    pub _setup: Arc<OwnedSetup>,
    pub exits: Box<[Exit]>,
    pub cold: Box<[CColdExit]>,
    pub writes: Box<[CRegWrite]>,
    pub evals: Box<[CColdEval]>,
    pub consts: Box<[u64]>,
    pub vec_consts: Box<[u8]>,
}

unsafe impl Send for RegionTables {}
unsafe impl Sync for RegionTables {}

impl RegionTables {
    pub fn size_bytes(&self) -> usize {
        size_of_val(self)
            + size_of_val(&*self.exits)
            + size_of_val(&*self.cold)
            + size_of_val(&*self.writes)
            + size_of_val(&*self.evals)
            + size_of_val(&*self.consts)
            + size_of_val(&*self.vec_consts)
    }
}
