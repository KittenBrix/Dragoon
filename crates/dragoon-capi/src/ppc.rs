use crate::{
    CapiPipe, Compute, FastStore, InterpOptions, Marks, Options, SlowHandlers, SlowLoad, SlowStore, interp_slow,
};
use dragoon_engine::{Context, Decoder, Engine};
use dragoon_interp::Pipe;
use dragoon_ir::guest::{Base, ByteMap, Reg, Space, Storage};
use dragoon_ir::{Around, Function, Guest, Shape, Type};
use dragoon_ppc::{Liveness, Offsets};

/// 32-bit PowerPC code with paired singles, for the engine.
struct Decode {
    at: Offsets,
    check_mask: u32,
    check_value: u32,
    offset_mask: u32,
    margin: bool,
    guarded: bool,
    dirty: Option<ByteMap>,
    msr: Option<(u32, Option<u32>)>,
    liveness: Liveness,
}

impl Decoder for Decode {
    fn guest(&self) -> Guest {
        let memory = Space {
            name: "memory".into(),
            addr: Type::I32,
            check_mask: self.check_mask.into(),
            check_value: self.check_value.into(),
            offset_mask: self.offset_mask.into(),
            storage: Storage::Bytes,
            unaligned: true,
            margin: self.margin,
            guarded: self.guarded,
            dirty: self.dirty,
            protect: None,
        };
        match self.msr {
            Some((msr, pending)) => dragoon_ppc::guest_with_msr(self.at, memory, msr, pending),
            None => dragoon_ppc::guest(self.at, memory),
        }
    }

    unsafe fn context(&self, state: *const u8) -> Context {
        unsafe { state.add(self.at.gqr as usize).cast::<Context>().read() }
    }

    fn lift(
        &self,
        guest: &Guest,
        fetch: &dyn Fn(u64) -> Option<u32>,
        around: &Around,
        context: Option<&Context>,
        pc: u64,
        shape: Shape,
    ) -> Function {
        dragoon_ppc::lift_with(guest, &|pc| fetch(pc.into()), around, context.copied(), pc as u32, shape, self.liveness)
    }
}

/// `dragoon_ppc_registers`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct Registers {
    pub gpr: u32,
    pub fpr: u32,
    pub cr: u32,
    pub lr: u32,
    pub ctr: u32,
    pub ca: u32,
    pub gqr: u32,
    pub reserve: u32,
    pub reserved: u32,
}

/// `dragoon_ppc_memory`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct PpcMemory {
    pub check_mask: u32,
    pub check_value: u32,
    pub offset_mask: u32,
    pub load: Option<SlowLoad>,
    pub store: Option<SlowStore>,
    pub fast_store: Option<FastStore>,
    pub pipe: *const CapiPipe,
    pub dirty: *const Marks,
    pub dirty_in_memory: bool,
    pub has_msr: bool,
    pub msr: u32,
    pub has_pending: bool,
    pub pending: u32,
    pub guarded: bool,
    pub low: u32,
}

/// An engine for PowerPC code.
///
/// # Safety
/// See `dragoon.h`. That goes for all functions here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_ppc_new(
    options: *const Options,
    registers: *const Registers,
    estimates: *const [Compute; 2],
) -> *mut Engine {
    unsafe { dragoon_ppc_memory_new(options, registers, estimates, std::ptr::null()) }
}

fn ppc_setup(
    options: &Options,
    registers: &Registers,
    mem: Option<&PpcMemory>,
    catch_faults: bool,
) -> (Decode, Option<SlowHandlers>) {
    let Registers { gpr, fpr, cr, lr, ctr, ca, gqr, reserve, reserved } = *registers;
    let at = Offsets { gpr, fpr, cr, lr, ctr, ca, gqr, reserve, reserved };
    let (check_mask, check_value, offset_mask, guarded, dirty, slow, msr) = match mem {
        Some(m) => {
            let dirty = unsafe { m.dirty.as_ref() }.map(|d| ByteMap {
                base: if m.dirty_in_memory { Base::Memory } else { Base::State },
                offset: d.table,
                shift: d.shift.try_into().unwrap(),
                beyond: d.beyond.try_into().unwrap(),
            });
            let pipe =
                unsafe { m.pipe.as_ref() }.map(|p| Pipe { mask: p.mask, value: p.value, cur: p.cur, end: p.end });
            if m.guarded && catch_faults {
                dragoon_runtime::faults::catch();
            }
            let low = (m.low != 0).then(|| i32::try_from(m.low).expect("low address must fit below 2 GiB"));
            let checked = m.check_mask != 0
                || m.load.is_some()
                || m.store.is_some()
                || m.fast_store.is_some()
                || pipe.is_some()
                || m.guarded
                || low.is_some();
            let msr = m.has_msr.then_some((m.msr, m.has_pending.then_some(m.pending)));
            (
                m.check_mask,
                m.check_value,
                m.offset_mask,
                m.guarded,
                dirty,
                checked.then_some(SlowHandlers {
                    load: m.load,
                    store: m.store,
                    fast_store: m.fast_store,
                    pipe,
                    low,
                    leave_on_fault: m.guarded,
                }),
                msr,
            )
        }
        None => (0, 0, u32::MAX, false, None, None, None),
    };
    let liveness = match options.liveness {
        0 => Liveness::Exact,
        1 => Liveness::Region,
        2 => Liveness::Calling,
        other => panic!("unknown dragoon_liveness value {other}"),
    };
    let margin = options.margin && check_mask == 0 && offset_mask == u32::MAX;
    (Decode { at, check_mask, check_value, offset_mask, margin, guarded, dirty, msr, liveness }, slow)
}

/// An engine for PowerPC code with a checked memory window, slow-path handlers and optional dirty marks.
///
/// # Safety
/// See `dragoon.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_ppc_memory_new(
    options: *const Options,
    registers: *const Registers,
    estimates: *const [Compute; 2],
    memory: *const PpcMemory,
) -> *mut Engine {
    let (options, r, estimates, mem) = unsafe { (&*options, &*registers, &*estimates, memory.as_ref()) };
    #[cfg(target_arch = "x86_64")]
    {
        let (decode, slow) = ppc_setup(options, r, mem, true);
        crate::x64_slow(Box::new(decode), options, 0, estimates.to_vec(), slow)
    }
    // There is no JIT for this processor.
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (options, r, estimates, mem);
        std::ptr::null_mut()
    }
}

/// An interpreted engine for PowerPC code (threaded C bytecode in non-executable data memory).
///
/// # Safety
/// See `dragoon.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_ppc_interp_new(
    options: *const Options,
    registers: *const Registers,
    estimates: *const [Compute; 2],
) -> *mut Engine {
    unsafe { dragoon_ppc_interp_memory_new(options, registers, estimates, std::ptr::null()) }
}

/// Like [`dragoon_ppc_memory_new`], using the threaded C interpreter with zero executable memory.
///
/// # Safety
/// See `dragoon.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_ppc_interp_memory_new(
    options: *const Options,
    registers: *const Registers,
    estimates: *const [Compute; 2],
    memory: *const PpcMemory,
) -> *mut Engine {
    unsafe { dragoon_ppc_interp_memory_new_ex(options, registers, estimates, memory, std::ptr::null()) }
}

/// Like [`dragoon_ppc_interp_memory_new`], with optional interpreter-specific extras (such as a secondary fast window).
///
/// # Safety
/// See `dragoon.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_ppc_interp_memory_new_ex(
    options: *const Options,
    registers: *const Registers,
    estimates: *const [Compute; 2],
    memory: *const PpcMemory,
    interp: *const InterpOptions,
) -> *mut Engine {
    let (options, r, estimates, mem) = unsafe { (&*options, &*registers, &*estimates, memory.as_ref()) };
    let fast_window = unsafe { interp.as_ref() }
        .and_then(|ex| unsafe { ex.fast_window.as_ref() })
        .map(|fw| dragoon_interp::FastWindow { base: fw.base, len: fw.len, host_offset: fw.host_offset });
    let chains = unsafe { interp.as_ref() }
        .filter(|ex| !ex.chains.is_null() && ex.chain_count > 0)
        .map(|ex| {
            let slice = unsafe { std::slice::from_raw_parts(ex.chains, ex.chain_count) };
            slice
                .iter()
                .map(|c| dragoon_interp::CustomChain {
                    first_op: c.first_op,
                    second_op: c.second_op,
                    third_op: c.third_op,
                    handler: c.handler as usize,
                })
                .collect()
        })
        .unwrap_or_default();
    let (decode, slow) = ppc_setup(options, r, mem, false);
    let code = unsafe { interp.as_ref() }
        .filter(|ex| ex.link_count != 0)
        .map_or((0, 1 << 30), |ex| (ex.link_start.into(), ex.link_count));
    assert!(code.0 % 4 == 0 && code.0 + u64::from(code.1) * 4 <= 1 << 32, "no such code");
    // Pin PowerPC r1 (stack pointer) in host CPU register `pin0`; r3 stays directly shadowed in `vregs`
    // to avoid `MovP1ToV` spill traffic on general ALU/load/branch instructions.
    interp_slow(Box::new(decode), options, code, estimates.to_vec(), slow, [Some(Reg(1)), None], fast_window, chains)
}

/// A field of the condition register as four bits.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_ppc_field(field: u64) -> u32 {
    dragoon_ppc::field(field)
}

/// The opposite.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_ppc_from_field(bits: u32) -> u64 {
    dragoon_ppc::from_field(bits)
}
