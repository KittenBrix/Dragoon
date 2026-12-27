//! Fast threaded C interpreter backend for Dragoon IR.
//!
//! Runs the same optimized IR as the JIT as a [`dragoon_runtime::Backend`], emitting 8-byte
//! bytecode into non-executable data memory and executing it via Clang `preserve_none` + `musttail`
//! handlers with direct in-place region links, pinned guest registers, and extensible
//! emulator-supplied superinstructions.

// Calls into the compiled C threaded handler runtime and patches data bytecode links.
#![allow(unsafe_code)]

mod lower;
mod ops;
mod tables;

use dragoon_ir::Function;
use dragoon_ir::guest::Reg;
use dragoon_ir::ir::Value;
use dragoon_runtime::{Backend, Cost, Entry, Jump, Memory, Region, Setup};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tables::{OwnedSetup, dragoon_interp_enter};

pub use lower::encode_custom;
pub use ops::{BASE_OP_COUNT, MAX_OPS, Op as BaseOp};

/// Returns the C handler function pointer for a built-in opcode.
pub fn base_handler(op: BaseOp) -> usize {
    unsafe { *tables::dragoon_interp_base_table().add(op as usize) }
}

/// Tuning parameters for the threaded interpreter backend.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Tuning {
    /// Up to two guest registers to keep in host CPU registers across handlers
    /// (for example, a stack pointer and primary return/argument register).
    /// Must refer to `I32` or `I64` registers in `Setup::guest.regs`.
    pub pinned: [Option<Reg>; 2],
}

/// Optional fast paths for stores that miss the fast path of a checked space.
#[derive(Clone, Copy, Default, Debug)]
pub struct Quick {
    /// First argument of [`Self::store`].
    pub user: usize,
    /// Stateless slow-store callback: `(user, address, value, acc)`.
    pub store: Option<unsafe extern "C" fn(usize, u64, u64, u32) -> u64>,
    /// Optional write-gather pipe checked before [`Self::store`].
    pub pipe: Option<Pipe>,
    /// Optional secondary contiguous host-memory window for Space 0 (e.g. scratchpad / locked cache).
    pub fast_window: Option<FastWindow>,
    /// Optional fixed host address below 2 GiB of Space 0 memory.
    pub low: Option<i32>,
    /// When true, a wrong address in a guarded space leaves with `Why::Fault`.
    pub leave_on_fault: bool,
}

/// An additional contiguous host-memory window for Space 0 handled inline without slow callbacks.
#[derive(Clone, Copy, Debug)]
pub struct FastWindow {
    /// Guest start address of the window.
    pub base: u32,
    /// Byte length of the window.
    pub len: u32,
    /// Signed byte offset from Space 0 host memory base to this window's backing storage.
    pub host_offset: i32,
}

/// A memory-mapped write-gather pipe.
#[derive(Clone, Copy, Debug)]
pub struct Pipe {
    /// Bits of the address to test.
    pub mask: u64,
    /// Expected masked value.
    pub value: u64,
    /// Byte offset of the write pointer in the guest state.
    pub cur: i32,
    /// Byte offset of the buffer end pointer in the guest state.
    pub end: i32,
}

/// Callback that recognizes a custom superinstruction pattern at the start of `window`
/// and returns `(ir_insts_consumed, bytecode_words)` using `op_id`.
pub type CustomMatcher = dyn Fn(
        &Function,
        &[Value],
        u16,
        &mut dyn FnMut(Value) -> Option<u8>,
        &mut dyn FnMut(Value) -> Option<u64>,
    ) -> Option<(usize, Vec<u64>)>
    + Send
    + Sync;

/// A custom fused handler supplied by an emulator (for example, profile-selected game superinstructions).
///
/// The handler pointer must point to a C function using the `dragoon_interp_handler_t`
/// (`preserve_none` + `musttail`) signature defined in `include/dragoon_interp.h`.
pub struct CustomOp {
    /// Function pointer (`dragoon_interp_handler_t`) registered into the dispatch table.
    pub handler: usize,
    /// IR pattern matcher run during lowering.
    pub matcher: Box<CustomMatcher>,
}

/// A direct-chained handler supplied by an emulator: executes `first_op`'s body and then
/// direct-tailcalls `second_op`'s handler (or a 2-op chain for `third_op != u16::MAX`),
/// eliminating the indirect dispatch jump between them.
#[derive(Clone, Copy, Debug)]
pub struct CustomChain {
    /// Built-in opcode (`BaseOp as u16`) of the first instruction.
    pub first_op: u16,
    /// Built-in opcode (`BaseOp as u16`) of the second instruction.
    pub second_op: u16,
    /// Optional third built-in opcode (`u16::MAX` for a 2-op chain).
    pub third_op: u16,
    /// Function pointer (`dragoon_interp_handler_t`) in `DRAGOON_INTERP_SECTION`.
    pub handler: usize,
}

/// Compiles Dragoon IR to threaded interpreter bytecode.
pub struct Compiler {
    setup: Arc<OwnedSetup>,
    scratch: lower::Scratch,
}

impl Compiler {
    /// Creates a new interpreter backend with default tuning.
    pub fn new(setup: Setup, tuning: Tuning) -> Self {
        Self::with(setup, tuning, Quick::default(), vec![])
    }

    /// Creates a new interpreter backend with optional quick-store/pipe paths and custom superinstructions.
    pub fn with(setup: Setup, tuning: Tuning, quick: Quick, custom_ops: Vec<Arc<CustomOp>>) -> Self {
        Self::with_chains(setup, tuning, quick, custom_ops, vec![])
    }

    /// Creates a new interpreter backend with custom superinstructions and direct-chained handlers.
    pub fn with_chains(
        setup: Setup,
        tuning: Tuning,
        quick: Quick,
        custom_ops: Vec<Arc<CustomOp>>,
        custom_chains: Vec<CustomChain>,
    ) -> Self {
        Self {
            setup: OwnedSetup::new(setup, tuning, quick, custom_ops, custom_chains),
            scratch: lower::Scratch::default(),
        }
    }
}

/// Atomically patches a direct bytecode link word in place (data memory, never executable).
unsafe fn set_jump(at: usize, to: usize) {
    unsafe { (*(at as *const AtomicUsize)).store(to, Ordering::Release) };
}

impl Backend for Compiler {
    fn executable(&self) -> bool {
        false
    }

    fn set_link_epoch(&mut self, epoch: Arc<std::sync::atomic::AtomicU64>) {
        if let Some(owned) = Arc::get_mut(&mut self.setup) {
            owned.c_setup.link_epoch_ptr = epoch.as_ptr().cast_const();
            owned._link_epoch = Some(epoch);
        }
    }

    fn entry(&mut self, _memory: &mut Memory) -> Entry {
        // Static C entry trampoline in .text — allocates zero executable memory.
        #[cfg(target_arch = "x86_64")]
        unsafe extern "sysv64" fn enter(
            state: *mut u8,
            code: usize,
            out_exit: *mut std::mem::MaybeUninit<dragoon_runtime::Exit>,
        ) -> usize {
            unsafe { dragoon_interp_enter(state, code, out_exit.cast()) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "C" fn enter(
            state: *mut u8,
            code: usize,
            out_exit: *mut std::mem::MaybeUninit<dragoon_runtime::Exit>,
        ) -> usize {
            unsafe { dragoon_interp_enter(state, code, out_exit.cast()) }
        }
        Entry(enter)
    }

    fn compile(&mut self, f: &Function, memory: &mut Memory) -> Region {
        let start = Instant::now();
        let mut lowered = lower::lower(&self.setup, f, &mut self.scratch);
        let lowered_time = start.elapsed();

        let base_addr = memory.next();
        assert_eq!(base_addr % 8, 0, "bytecode arena must be 8-byte aligned");

        // Initialize every direct link word to point to its own unlinked exit stub (or 0 for RAS return slots).
        let mut jumps = Vec::with_capacity(lowered.jumps.len());
        for &(pc, patch_word, exit_word) in &lowered.jumps {
            let at = base_addr + patch_word * 8;
            let exit = if exit_word == usize::MAX { 0 } else { base_addr + exit_word * 8 };
            lowered.code[patch_word] = exit as u64;
            jumps.push(Jump { pc, at, exit, set: set_jump });
        }

        let byte_len = lowered.code.len() * 8;
        let bytes = unsafe { std::slice::from_raw_parts(lowered.code.as_ptr().cast::<u8>(), byte_len) };
        memory.add(bytes);

        let entries = lowered.entries.iter().map(|&(pc, word)| (pc, base_addr + word * 8)).collect();
        let cost = Cost {
            lower: lowered_time,
            codegen: start.elapsed() - lowered_time,
            registers: std::time::Duration::ZERO,
            insts: lowered.inst_count,
            bytes: byte_len,
            tables: lowered.tables.size_bytes(),
        };

        Region {
            address: base_addr,
            entries,
            assumptions: f.assumptions.clone(),
            cost,
            jumps,
            landings: vec![],
            tables: Box::new(lowered.tables),
        }
    }

    fn compile_hook(
        &mut self,
        pc: u64,
        original_pc: u64,
        function: unsafe extern "C" fn(*mut std::ffi::c_void, *mut u8, u64) -> u64,
        user: *mut std::ffi::c_void,
        reads: Option<&[(u32, u32)]>,
        writes: Option<&[(u32, u32)]>,
        memory: &mut Memory,
    ) -> Option<Region> {
        let layout = &self.setup.setup.layout;
        if layout.limit().is_none()
            || !layout.patch
            || !matches!(layout.links, Some(dragoon_runtime::Links::Direct(ref d)) if !d.twice)
        {
            return None;
        }
        let start = Instant::now();
        // Flush `reads ∪ writes` before the hook so conditionally-written registers stay exact
        // even if the hook leaves them untouched or returns ORIGINAL.
        let (store_runs, flush_pin) = self.setup.shadow_runs_for(reads, writes);
        let (load_runs, reload_pin) = self.setup.shadow_runs_for(writes, Some(&[]));

        let exits = Box::new([
            dragoon_runtime::Exit {
                why: dragoon_runtime::Why::Left(dragoon_ir::ir::Leave::Call(dragoon_runtime::NO_NEXT)),
                pc: Some(original_pc),
                next: Some(dragoon_runtime::NO_NEXT),
                cycles: 0,
            },
            dragoon_runtime::Exit {
                why: dragoon_runtime::Why::Left(dragoon_ir::ir::Leave::Return),
                pc: None,
                next: Some(dragoon_runtime::NO_NEXT),
                cycles: 0,
            },
            dragoon_runtime::Exit {
                why: dragoon_runtime::Why::Deadline,
                pc: None,
                next: Some(dragoon_runtime::NO_NEXT),
                cycles: 0,
            },
        ]);

        let hook = Box::new(tables::CHookCall {
            fn_ptr: function as *const std::ffi::c_void,
            user,
            pc,
            store_runs: store_runs.as_ptr(),
            load_runs: load_runs.as_ptr(),
            orig_exit: (&raw const exits[0]).cast(),
            ret_exit: (&raw const exits[1]).cast(),
            poll_exit: (&raw const exits[2]).cast(),
            store_run_count: store_runs.len() as u32,
            load_run_count: load_runs.len() as u32,
            flush_pin0: u8::from(flush_pin[0]),
            flush_pin1: u8::from(flush_pin[1]),
            reload_pin0: u8::from(reload_pin[0]),
            reload_pin1: u8::from(reload_pin[1]),
        });
        let hook_ptr = (&raw const *hook) as usize as u64;
        let tables = tables::HookRegionTables {
            _setup: self.setup.clone(),
            _exits: exits,
            _store_runs: store_runs,
            _load_runs: load_runs,
            hook,
        };
        let table_bytes = tables.size_bytes();

        let base_addr = memory.next();
        assert_eq!(base_addr % 8, 0, "bytecode arena must be 8-byte aligned");
        let code: [u64; 4] = [
            self.setup.c_ptr() as u64,
            ops::enc_raw(self.setup.op_enc[ops::Op::HookCallReturnLimit as usize], 0, 0, 0),
            hook_ptr,
            0, // patched by Linker for `original_pc`
        ];
        let bytes = unsafe { std::slice::from_raw_parts(code.as_ptr().cast::<u8>(), 32) };
        memory.add(bytes);

        let cost = Cost {
            lower: std::time::Duration::ZERO,
            codegen: start.elapsed(),
            registers: std::time::Duration::ZERO,
            insts: 1,
            bytes: 32,
            tables: table_bytes,
        };

        Some(Region {
            address: base_addr,
            entries: vec![(pc, base_addr + 8)],
            assumptions: vec![],
            cost,
            jumps: vec![Jump { pc: original_pc, at: base_addr + 24, exit: 0, set: set_jump }],
            landings: vec![],
            tables: Box::new(tables),
        })
    }
}
