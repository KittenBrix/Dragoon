//! C-ABI runtime structures shared between Rust (`dragoon-interp`) and C (`interp.c`, `cold.c`).

use crate::ops::{BASE_OP_COUNT, MAX_OPS};
use crate::{CustomOp, Quick, Tuning};
use dragoon_ir::Type;
use dragoon_ir::guest::{Base, NanRule, Storage};
use dragoon_runtime::{Exit, Links, Setup};
use std::ffi::c_void;
use std::sync::Arc;

/// Location tag mirrored with `enum DragoonInterpLocKind` in `dragoon_interp.h`.
pub const LOC_VREG: u8 = 0;
pub const LOC_ACC_I: u8 = 1;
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
    pub spaces: *const CSpace,
    pub space_count: u32,
    pub table: *const usize,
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
    pub custom_ops: Vec<Arc<CustomOp>>,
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
    pub fn new(setup: Setup, tuning: Tuning, quick: Quick, custom_ops: Vec<Arc<CustomOp>>) -> Arc<Self> {
        let base_count = unsafe { dragoon_interp_base_op_count() };
        assert_eq!(base_count, u32::from(BASE_OP_COUNT), "C/Rust opcode table count mismatch");
        assert!(usize::from(BASE_OP_COUNT) + custom_ops.len() <= MAX_OPS, "too many custom superinstructions");

        let mut table = vec![0usize; MAX_OPS];
        let base_ptr = unsafe { dragoon_interp_base_table() };
        let base_slice = unsafe { std::slice::from_raw_parts(base_ptr, usize::from(BASE_OP_COUNT)) };
        table[..usize::from(BASE_OP_COUNT)].copy_from_slice(base_slice);
        for (i, custom) in custom_ops.iter().enumerate() {
            table[usize::from(BASE_OP_COUNT) + i] = custom.handler;
        }
        let table = table.into_boxed_slice();

        let base_kind = |b: Base| match b {
            Base::State => 0u8,
            Base::Memory => 1u8,
            Base::Zero => 2u8,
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
            spaces: spaces.as_ptr(),
            space_count: spaces.len() as u32,
            table: table.as_ptr(),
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
            custom_ops,
            space0_unmasked_32,
            space0_masked_32,
            space0_flat: space0_flat_b,
            space0_hw_biased,
        })
    }

    pub fn c_ptr(&self) -> usize {
        (&raw const *self.c_setup) as usize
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
