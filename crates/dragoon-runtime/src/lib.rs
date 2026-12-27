//! What compiled regions, the emulator and Dragoon's backends share.
//!
//! A compiled region is code that works on the emulator's state structure. It either jumps to the region that comes next,
//! if the emulator has linked them, or leaves through one of its exits. Exits are plain data.

// Generated code is called through raw pointers.
#![allow(unsafe_code)]

pub mod faults;
mod linker;
mod memory;
pub mod os;

use dragoon_ir::ir::{Access, Assumption, Leave};
use dragoon_ir::{Function, Guest};
pub use linker::{Jump, Linker};
pub use memory::{Arena, Memory};
use std::any::Any;
use std::mem::MaybeUninit;
use std::time::Duration;

/// Where the emulator keeps things, as byte offsets from its state structure. Guest registers and the dirty and
/// protection tables have theirs in [`Guest`].
#[derive(Clone, Debug)]
pub struct Layout {
    /// The cycle counter, 64 bits. It stays below 2^63.
    pub cycles: i32,
    /// The deadline, 64 bits. It is below 2^63 as well: "never" is the highest such number.
    pub deadline: i32,
    /// The guest pc, 64 bits. Compiled code writes it only if it had to be computed.
    pub pc: i32,
    /// Where the guest goes after `pc`, 64 bits, or [`NO_NEXT`]. Written like the pc.
    pub next: i32,
    /// For each memory space, a pointer to its bytes.
    pub bases: Vec<i32>,
    /// A byte that another thread may set to make the next poll leave, as if the deadline had passed.
    pub stop: Option<i32>,
    /// How regions find each other, if they may.
    pub links: Option<Links>,
    /// Whether the emulator links the jumps in [`Region::jumps`]. They are the shortest way from one region to another, but
    /// only for pcs that are always the same, and not every backend has them. The table serves for the rest.
    pub patch: bool,
    /// Whether compiled code counts cycles. If not, it leaves the counter and the deadline alone, they need no place in the
    /// structure, and polls only look at [`Self::stop`]. Regions must then go through [`dragoon_ir::polls::uncount`]. Not
    /// every backend can do without.
    pub counts: bool,
    /// Eight bytes for compiled code's own use while it runs. With them, and with [`Self::patch`], a guest call is a call of
    /// the host and a guest return is a return, which the processor predicts. It needs up to 16 KiB of the caller's stack.
    /// Whoever takes a region away must then call [`Region::retire`]. Not every backend has this.
    ///
    /// Without [`Self::counts`], calls are quicker still, but ask for more: see [`Self::limit`].
    pub calls: Option<i32>,
}

impl Layout {
    /// With calls, a stop byte and no cycles, compiled code asks one question at a poll and before every call: whether its
    /// stack pointer is below a limit, of eight bytes. The last one is the stop byte, so that a set one makes any stack pointer
    /// too low. The seven before it belong to compiled code, and must be aligned.
    ///
    /// Then a guest return to the last call asks nothing, and goes on in the region that made the call even if that one has
    /// been taken away since: [`Region::retire`] does nothing. So whoever takes one away has to stop every thread that runs
    /// compiled code. A slow path that does so has to leave.
    pub fn limit(&self) -> Option<i32> {
        let linked = !self.counts && self.patch && self.links.is_some() && self.calls.is_some();
        self.stop.filter(|_| linked).map(|stop| stop - 7)
    }
}

/// Where regions look the next pc up. The emulator fills the table. Whatever is in it may run at any time, so an entry
/// must go before its region stops being valid: when its code changes or one of its assumptions no longer holds.
#[derive(Clone, Copy, Debug)]
pub enum Links {
    /// Small, and good for any pc. Only the thread that runs the regions may change it.
    Hashed(Hashed),
    /// One entry for every place where an instruction can start. Several threads may share it.
    Direct(Direct),
}

/// A table of [`Link`]s. A pc has one place: `(pc >> shift) % 2^bits`.
#[derive(Clone, Copy, Debug)]
pub struct Hashed {
    /// Offset in the state structure of a pointer to the table.
    pub table: i32,
    /// The number of entries, as a power of two.
    pub bits: u8,
    /// Low pc bits that are always zero.
    pub shift: u8,
}

impl Hashed {
    /// Where `pc` belongs.
    pub fn index(&self, pc: u64) -> usize {
        (pc >> self.shift) as usize & ((1 << self.bits) - 1)
    }
}

/// A table of 64-bit entries, each the address of a region or 0. The first is for `start`, the next one for the pc
/// `1 << shift` bytes later. A pc without an entry has no link.
///
/// Compiled code reads an entry once, so a thread can change it with one atomic store (release) while others run. Another
/// thread may still go to the old region a moment later, so that one's memory must stay until all of them have left.
#[derive(Clone, Copy, Debug)]
pub struct Direct {
    /// Offset in the state structure of a pointer to the first entry.
    pub table: i32,
    /// Its pc.
    pub start: u64,
    /// The number of entries, less than 2^31.
    pub count: u32,
    /// Low pc bits that are always zero.
    pub shift: u8,
    /// Whether the entry for each pc is at twice that address, which is quicker to find. Then there must be readable memory for
    /// the 16 GiB of code around `start`, a multiple of that, all zero but for the entries. `shift` has to be 2.
    pub twice: bool,
}

impl Direct {
    /// Whether there is an entry for every aligned 32-bit pc.
    pub fn whole(&self) -> bool {
        self.start == 0 && self.shift < 4 && u64::from(self.count) << self.shift == 1 << 32
    }

    /// Where the entry for `pc` is in the table, if it has one.
    pub fn index(&self, pc: u64) -> Option<usize> {
        let at = pc.wrapping_sub(self.start).rotate_right(self.shift.into());
        (at < self.count.into()).then_some(at as usize)
    }
}

/// An entry of a [`Hashed`] table. A `pc` that never occurs marks it empty.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Link {
    /// The guest pc.
    pub pc: u64,
    /// The code, from [`Region::entries`].
    pub code: usize,
}

/// In [`Layout::next`]: the guest simply continues after the instruction at the pc.
pub const NO_NEXT: u64 = u64::MAX;

/// What a slow load gives back to compiled code.
#[repr(C)]
#[derive(Debug)]
pub struct Loaded {
    /// The raw value, zero-extended.
    pub value: u64,
    /// Nonzero to leave the region.
    pub leave: u64,
}

/// The emulator's functions. Each gets its state structure and the exit. It must call [`Exit::apply`] first, which makes
/// the state exact, and may then do what `docs/ir.md` allows. Unless it leaves the region, it must call [`Exit::resume`]
/// last.
#[derive(Clone, Debug)]
pub struct Handlers {
    /// A load that missed the fast path: `(state, exit, address)`.
    pub load: unsafe extern "C" fn(*mut u8, *const Exit, u64) -> Loaded,
    /// A store that missed the fast path: `(state, exit, address, value)`. Nonzero to leave the region.
    pub store: unsafe extern "C" fn(*mut u8, *const Exit, u64, u64) -> u64,
    /// The guest's helpers, in order: `(state, exit, arguments)`. One that only computes gets null for the first two.
    pub helpers: Vec<unsafe extern "C" fn(*mut u8, *const Exit, u64, u64, u64, u64) -> u64>,
}

/// Why compiled code may leave at a point.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Why {
    /// The region ended.
    Left(Leave),
    /// The deadline has passed.
    Deadline,
    /// A guard failed.
    Guard,
    /// A merged check failed. Go on at the same pc, in a region without merged checks.
    Check,
    /// A guarded memory access faulted. Leave that pc unmerged and go on in a region without merged checks.
    Fault,
    /// A memory access took the slow path.
    Slow(Access),
    /// A helper call. The region never leaves here.
    Call,
}

/// How a region was left, or may be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Exit {
    /// The reason.
    pub why: Why,
    /// The pc, unless compiled code wrote it.
    pub pc: Option<u64>,
    /// What follows the pc, unless compiled code wrote it.
    pub next: Option<u64>,
    /// Cycles not yet in the counter.
    pub cycles: u32,
}

impl Exit {
    /// Completes the state after compiled code has written the registers and the counter.
    ///
    /// # Safety
    /// `state` must be the structure `layout` describes.
    pub unsafe fn apply(&self, state: *mut u8, layout: &Layout) {
        let at = |offset: i32| unsafe { &mut *state.offset(offset as isize).cast::<u64>() };
        if let Some(pc) = self.pc {
            *at(layout.pc) = pc;
        }
        if let Some(next) = self.next {
            *at(layout.next) = next;
        }
        if layout.counts {
            *at(layout.cycles) += u64::from(self.cycles);
        }
    }

    /// Takes back the cycles that compiled code will add itself.
    ///
    /// # Safety
    /// As for [`Self::apply`].
    pub unsafe fn resume(&self, state: *mut u8, layout: &Layout) {
        if layout.counts {
            unsafe { *state.offset(layout.cycles as isize).cast::<u64>() -= u64::from(self.cycles) };
        }
    }
}

/// Everything about the emulator that compiled code depends on.
#[derive(Clone, Debug)]
pub struct Setup {
    /// The guest.
    pub guest: Guest,
    /// Where its state is.
    pub layout: Layout,
    /// The emulator's functions.
    pub handlers: Handlers,
}

/// What one compile cost and produced.
#[derive(Clone, Copy, Default, Debug)]
pub struct Cost {
    /// Choosing instructions.
    pub lower: Duration,
    /// Everything after that, allocating registers included.
    pub codegen: Duration,
    /// Of that, allocating registers, if the backend can tell.
    pub registers: Duration,
    /// The backend's own instructions.
    pub insts: usize,
    /// Machine code size.
    pub bytes: usize,
    /// Size of the exit tables.
    pub tables: usize,
}

impl std::ops::AddAssign for Cost {
    fn add_assign(&mut self, o: Self) {
        self.lower += o.lower;
        self.codegen += o.codegen;
        self.registers += o.registers;
        self.insts += o.insts;
        self.bytes += o.bytes;
        self.tables += o.tables;
    }
}

/// A compiled region.
#[derive(Debug)]
pub struct Region {
    /// Where the code starts.
    pub address: usize,
    /// The pcs where it can be entered, its own first, and the code for each, for [`Link`]s and [`Entry::run_at`].
    pub entries: Vec<(u64, usize)>,
    /// What must hold whenever the region is entered.
    pub assumptions: Vec<Assumption>,
    /// What it cost.
    pub cost: Cost,
    /// The jumps to other regions, if [`Layout::patch`] asked for them. A [`Linker`] takes care of them.
    pub jumps: Vec<Jump>,
    /// With [`Layout::calls`]: where guest calls come back to if the region itself goes on there.
    pub landings: Vec<Jump>,
    /// The exit tables. Compiled code points into them.
    pub tables: Box<dyn Any + Send + Sync>,
}

impl Region {
    /// The code to enter it at `pc`, if it can be entered there.
    pub fn at(&self, pc: u64) -> Option<usize> {
        self.entries.iter().find(|e| e.0 == pc).map(|e| e.1)
    }

    /// Has guest calls that this region made come back to whatever region there is at that moment. Needed before the region
    /// stops being valid, as its links are. Other threads may run it meanwhile.
    ///
    /// # Safety
    /// The [`Memory`] must still exist, and only one thread at a time may change its jumps.
    pub unsafe fn retire(&self) {
        self.landings.iter().for_each(|l| unsafe { (l.set)(l.at, l.exit) });
    }
}

/// The function of an [`Entry`]. On x86-64 it has Linux's calling convention on all systems, so compiled code need not save
/// what only Windows wants back. The emulator's own functions ([`Handlers`]) have the system's.
#[cfg(target_arch = "x86_64")]
pub type Enter = unsafe extern "sysv64" fn(*mut u8, usize, *mut MaybeUninit<Exit>) -> usize;
/// The function of an [`Entry`].
#[cfg(not(target_arch = "x86_64"))]
pub type Enter = unsafe extern "C" fn(*mut u8, usize, *mut MaybeUninit<Exit>) -> usize;

/// The way into compiled code. Regions use a calling convention of their backend's, which Rust does not know.
///
/// Its function gets the state, the region's code and room for an exit. It returns 0 if the state is exact and the exit
/// written. Otherwise the result points to the exit, which still has to be applied unless the lowest bit is set.
#[derive(Clone, Copy, Debug)]
pub struct Entry(pub Enter);

impl Entry {
    /// Runs a region, and those it links to. The state is exact afterwards. Tells why it came back, which may be another
    /// region's doing.
    ///
    /// # Safety
    /// `state` must be the structure the region was compiled for, with its pc at the region's first entry. The [`Memory`]
    /// this belongs to and all regions in it must still exist.
    pub unsafe fn run(self, region: &Region, state: *mut u8, layout: &Layout) -> Why {
        unsafe { self.run_at(region.entries[0].1, state, layout) }
    }

    /// The same for one of [`Region::entries`].
    ///
    /// # Safety
    /// As for [`Self::run`], with the pc of that entry.
    pub unsafe fn run_at(self, code: usize, state: *mut u8, layout: &Layout) -> Why {
        let mut exit = MaybeUninit::uninit();
        match unsafe { (self.0)(state, code, &raw mut exit) } {
            0 => unsafe { exit.assume_init_ref().why },
            at => {
                // A slow path has already applied its exit, and may have changed the state since.
                let exit = unsafe { &*((at & !1) as *const Exit) };
                if at & 1 == 0 {
                    unsafe { exit.apply(state, layout) };
                }
                exit.why
            }
        }
    }
}

/// A compiler for one [`Setup`]. Reuse it: it keeps its working memory.
pub trait Backend {
    /// Whether this backend emits executable machine code into [`Memory`].
    /// Backends that emit data only (such as bytecode interpreters) return `false` so no executable memory is mapped.
    fn executable(&self) -> bool {
        true
    }

    /// Optional invalidation epoch bumped whenever existing region entries are removed or replaced.
    fn set_link_epoch(&mut self, _epoch: std::sync::Arc<std::sync::atomic::AtomicU64>) {}

    /// The way into regions in `memory`. Call this once for each memory, before compiling into it.
    fn entry(&mut self, memory: &mut Memory) -> Entry;

    /// Compiles `f` into `memory`.
    fn compile(&mut self, f: &Function, memory: &mut Memory) -> Region;

    /// Optional specialized compilation for a replacement-hook region that calls
    /// `function(user, state, pc) -> next_pc` and only reads/writes the declared
    /// byte ranges of `state` (`None` means the hook may touch any state register).
    /// Returns `None` to fall back to standard IR compilation.
    #[allow(clippy::too_many_arguments)]
    fn compile_hook(
        &mut self,
        _pc: u64,
        _original_pc: u64,
        _function: unsafe extern "C" fn(*mut std::ffi::c_void, *mut u8, u64) -> u64,
        _user: *mut std::ffi::c_void,
        _reads: Option<&[(u32, u32)]>,
        _writes: Option<&[(u32, u32)]>,
        _memory: &mut Memory,
    ) -> Option<Region> {
        None
    }
}
