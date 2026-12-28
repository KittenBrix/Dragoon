use crate::{Compute, Marks, Options, x64};
use dragoon_arm64::{FlagsAt, HELPERS, Host, Memory, Offsets, Step};
use dragoon_engine::{Context, Decoder, Engine, Fetch};
use dragoon_ir::guest::{ByteMap, Space, Storage};
use dragoon_ir::{Around, Function, Guest, Shape, Type};
use dragoon_runtime::Exit;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, Ordering::Release};

/// Whether functions may pass the flags to each other in the code at an address.
pub type Passes = unsafe extern "C" fn(user: *mut c_void, pc: u64) -> bool;

/// 64-bit Arm code whose addresses are those of this process, for the engine.
struct Decode {
    at: Offsets,
    marks: Option<ByteMap>,
    passes: Option<Passes>,
    data: Option<Fetch>,
    user: *mut c_void,
}

// What belongs to the emulator may be used on any thread: see `dragoon.h`.
unsafe impl Send for Decode {}
unsafe impl Sync for Decode {}

impl Decoder for Decode {
    fn guest(&self) -> Guest {
        let memory = Space {
            name: "memory".into(),
            addr: Type::I64,
            check_mask: 0,
            check_value: 0,
            offset_mask: u64::MAX,
            storage: Storage::Bytes,
            unaligned: true,
            margin: false,
            guarded: false,
            dirty: self.marks,
            protect: None,
        };
        dragoon_arm64::guest(self.at, memory)
    }

    unsafe fn context(&self, _: *const u8) -> Context {
        Context::default()
    }

    fn lift(
        &self,
        guest: &Guest,
        fetch: &dyn Fn(u64) -> Option<u32>,
        around: &Around,
        _: Option<&Context>,
        pc: u64,
        shape: Shape,
    ) -> Function {
        let passes = self.passes.is_some_and(|passes| unsafe { passes(self.user, pc) });
        let flags = if passes { FlagsAt::Calls } else { FlagsAt::Functions };
        let data = |address| {
            let mut word = 0;
            unsafe { self.data?(self.user, address, &mut word) }.then_some(word)
        };
        dragoon_arm64::lift(guest, fetch, around, &data, pc, shape, flags)
    }
}

/// `dragoon_arm64_registers`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct Arm64Registers {
    pub x: u32,
    pub sp: u32,
    pub v: u32,
    pub flags: u32,
    pub fpcr: u32,
    pub fpsr: u32,
    pub tpidr: u32,
    pub tpidrro: u32,
    pub exclusive: u32,
    pub value: u32,
}

impl From<&Arm64Registers> for Offsets {
    fn from(r: &Arm64Registers) -> Self {
        Self {
            x: r.x,
            sp: r.sp,
            v: r.v,
            flags: r.flags,
            control: r.fpcr,
            status: r.fpsr,
            thread: r.tpidr,
            thread_read_only: r.tpidrro,
            exclusive: r.exclusive,
            value: r.value,
        }
    }
}

/// This process's memory, for the interpreter.
struct Marked(Host, Option<ByteMap>);

impl Marked {
    /// Marks what has been written.
    fn mark(&self, addr: u64, bytes: u32) {
        if let Some(t) = self.1 {
            for o in t.points(0, bytes as i32, 1) {
                let entry = i64::from(t.offset) + (addr.wrapping_add(o as u64) >> t.shift) as i64;
                unsafe { AtomicU8::from_ptr(entry as *mut u8).store(1, Release) };
            }
        }
    }
}

impl Memory for Marked {
    fn load(&self, addr: u64, bytes: u32) -> u128 {
        self.0.load(addr, bytes)
    }

    fn store(&self, addr: u64, bytes: u32, value: u128) {
        self.0.store(addr, bytes, value);
        self.mark(addr, bytes);
    }

    fn exchange(&self, addr: u64, bytes: u32, old: u128, new: u128) -> u128 {
        let was = self.0.exchange(addr, bytes, old, new);
        self.mark(addr, bytes);
        was
    }
}

/// `dragoon_arm64_step`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct Arm64Step {
    pub kind: u32,
    pub number: u32,
    pub line: u64,
}

/// One of the guest's helpers.
unsafe extern "C" fn helper<const N: usize>(_: *mut u8, _: *const Exit, a: u64, b: u64, c: u64, _: u64) -> u64 {
    HELPERS[N](a, b, c)
}

/// An engine for 64-bit Arm code.
///
/// # Safety
/// See `dragoon.h`. That goes for all functions here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_arm64_new(
    options: *const Options,
    registers: *const Arm64Registers,
    marks: *const Marks,
    code: u64,
    passes: Option<Passes>,
    data: Option<Fetch>,
) -> *mut Engine {
    let (options, at, marks) = unsafe { (&*options, Offsets::from(&*registers), marks.as_ref()) };
    let helpers: [Compute; 3] = [helper::<0>, helper::<1>, helper::<2>];
    let decode = Decode { at, marks: marks.map(Into::into), passes, data, user: options.user };
    x64(Box::new(decode), options, code, helpers.into())
}

/// Runs one instruction without the engine.
///
/// # Safety
/// See `dragoon.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_arm64_interpret(
    registers: *const Arm64Registers,
    marks: *const Marks,
    state: *mut u8,
    pc: *mut u64,
    word: u32,
) -> Arm64Step {
    let at = Offsets::from(unsafe { &*registers });
    let step = unsafe {
        let r = dragoon_arm64::Registers::new(state, &at);
        dragoon_arm64::step(&r, &Marked(Host::new(), marks.as_ref().map(Into::into)), &mut *pc, word)
    };
    let (kind, number, line) = match step {
        Step::Done => (0, 0, 0),
        Step::System(number) => (1, number.into(), 0),
        Step::Break(number) => (2, number.into(), 0),
        Step::Changed(line) => (3, 0, line),
        Step::Unknown => (4, 0, 0),
    };
    Arm64Step { kind, number, line }
}
