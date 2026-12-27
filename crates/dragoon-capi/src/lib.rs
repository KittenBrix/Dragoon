//! Dragoon for emulators in C and C++. `include/dragoon.h` describes everything here.

// It takes raw pointers from C.
#![allow(unsafe_code)]

#[cfg(target_arch = "x86_64")]
mod arm64;
#[cfg(windows)]
mod heaps;
mod ppc;

#[cfg(target_arch = "x86_64")]
pub use arm64::*;
use dragoon_engine::{Begin, Config, Decoder, Engine, Event, Fetch, Hook, Replacement};
use dragoon_interp::Pipe;
use dragoon_ir::guest::{Base, ByteMap};
use dragoon_ir::{Live, Shape};
use dragoon_runtime::faults::Guarded;
use dragoon_runtime::os::{PAGE, Reserved, Sparse};
use dragoon_runtime::{Direct, Exit, Handlers, Layout, Links, Loaded, Why};
pub use ppc::*;
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

#[cfg(windows)]
#[global_allocator]
static HEAPS: heaps::Heaps = heaps::Heaps;

/// `dragoon_layout`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct Offsets {
    pub cycles: i32,
    pub deadline: i32,
    pub pc: i32,
    pub next: i32,
    pub stop: i32,
    pub table: i32,
    pub memory: i32,
    pub calls: i32,
}

/// `dragoon_options`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct Options {
    pub layout: Offsets,
    pub user: *mut c_void,
    pub fetch: Fetch,
    pub memory: u64,
    pub threads: u32,
    pub margin: bool,
    pub uncounted: bool,
    pub begin: Option<Begin>,
    pub isolated: bool,
    pub liveness: u32,
}

/// `dragoon_event`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct Happened {
    pub kind: u32,
    pub reason: u32,
}

impl From<Event> for Happened {
    fn from(event: Event) -> Self {
        let (kind, reason) = match event {
            Event::Deadline => (0, 0),
            Event::Stopped => (1, 0),
            Event::Interpret => (2, 0),
            Event::Hook(reason) => (3, reason),
        };
        Self { kind, reason }
    }
}

/// `dragoon_stats`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct Stats {
    pub regions: u64,
    pub instructions: u64,
    pub code: u64,
    pub tables: u64,
    pub wasted: u64,
    pub changed: u64,
    pub context: u64,
    pub flushes: u64,
    pub nanoseconds: u64,
    pub longest: u64,
    pub entered: u64,
    pub waiting: u64,
    pub late: u64,
    pub late_nanoseconds: u64,
}

/// `dragoon_compute`.
pub type Compute = unsafe extern "C" fn(*mut u8, *const Exit, u64, u64, u64, u64) -> u64;

/// `dragoon_loaded`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct SlowLoaded {
    pub value: u64,
    pub leave: bool,
}

/// `dragoon_slow_load`.
pub type SlowLoad = unsafe extern "C" fn(*mut c_void, *mut u8, u64, u32, bool) -> SlowLoaded;

/// `dragoon_slow_store`.
pub type SlowStore = unsafe extern "C" fn(*mut c_void, *mut u8, u64, u64, u32, bool) -> bool;

/// `dragoon_fast_store`.
pub type FastStore = unsafe extern "C" fn(usize, u64, u64, u32) -> u64;

/// `dragoon_pipe`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct CapiPipe {
    pub mask: u64,
    pub value: u64,
    pub cur: i32,
    pub end: i32,
}

/// `dragoon_fast_window`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct CapiFastWindow {
    pub base: u32,
    pub len: u32,
    pub host_offset: i32,
}

/// `dragoon_interp_chain`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct CapiInterpChain {
    pub first_op: u16,
    pub second_op: u16,
    pub third_op: u16,
    pub _pad: u16,
    pub handler: *const c_void,
}

/// `dragoon_interp_options`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct InterpOptions {
    pub fast_window: *const CapiFastWindow,
    pub chains: *const CapiInterpChain,
    pub chain_count: usize,
    pub link_start: u32,
    pub link_count: u32,
}

/// `dragoon_marks`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct Marks {
    pub table: i32,
    pub shift: u32,
    pub beyond: u32,
}

impl From<&Marks> for ByteMap {
    fn from(m: &Marks) -> Self {
        let (shift, beyond) = (m.shift.try_into().unwrap(), m.beyond.try_into().unwrap());
        Self { base: Base::Zero, offset: m.table, shift, beyond }
    }
}

/// Per-engine slow-path context for checked memory spaces.
struct Slow {
    user: *mut c_void,
    layout: Layout,
    load: Option<SlowLoad>,
    store: Option<SlowStore>,
}

// What belongs to the emulator may be used on any thread: see `dragoon.h`.
unsafe impl Send for Slow {}
unsafe impl Sync for Slow {}

static HAS_SLOW: AtomicBool = AtomicBool::new(false);
static SLOW_EPOCH: AtomicU64 = AtomicU64::new(1);
static SLOW: OnceLock<RwLock<HashMap<usize, usize>>> = OnceLock::new();

thread_local! {
    static ACTIVE_SLOW: Cell<*const Slow> = const { Cell::new(std::ptr::null()) };
    static CACHED_SLOW: Cell<(u64, usize, *const Slow)> = const { Cell::new((0, 0, std::ptr::null())) };
}

struct SlowGuard(*const Slow);

impl SlowGuard {
    fn enter(engine: &Engine) -> Self {
        let prev = ACTIVE_SLOW.get();
        if HAS_SLOW.load(Ordering::Relaxed) {
            let key = (&raw const *engine) as usize;
            let epoch = SLOW_EPOCH.load(Ordering::Acquire);
            let cached = CACHED_SLOW.get();
            let ptr = if cached.0 == epoch && cached.1 == key {
                cached.2
            } else {
                let ptr = SLOW
                    .get()
                    .and_then(|map| map.read().unwrap().get(&key).copied())
                    .map_or(std::ptr::null(), |p| p as *const Slow);
                CACHED_SLOW.set((epoch, key, ptr));
                ptr
            };
            ACTIVE_SLOW.set(ptr);
        }
        Self(prev)
    }
}

impl Drop for SlowGuard {
    fn drop(&mut self) {
        ACTIVE_SLOW.set(self.0);
    }
}

unsafe extern "C" fn no_load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
    unreachable!("every address is plain memory")
}

unsafe extern "C" fn no_store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
    unreachable!("every address is plain memory")
}

unsafe extern "C" fn capi_slow_load(state: *mut u8, exit: *const Exit, address: u64) -> Loaded {
    let slow = unsafe { &*ACTIVE_SLOW.get() };
    let exit = unsafe { &*exit };
    let Why::Slow(acc) = exit.why else { unreachable!("slow load without Slow exit") };
    unsafe { exit.apply(state, &slow.layout) };
    let Some(load) = slow.load else {
        return Loaded { value: 0, leave: 1 };
    };
    let r = unsafe { load(slow.user, state, address, u32::from(acc.bytes), acc.big) };
    if r.leave {
        return Loaded { value: 0, leave: 1 };
    }
    unsafe { exit.resume(state, &slow.layout) };
    Loaded { value: r.value, leave: 0 }
}

unsafe extern "C" fn capi_slow_store(state: *mut u8, exit: *const Exit, address: u64, value: u64) -> u64 {
    let slow = unsafe { &*ACTIVE_SLOW.get() };
    let exit = unsafe { &*exit };
    let Why::Slow(acc) = exit.why else { unreachable!("slow store without Slow exit") };
    unsafe { exit.apply(state, &slow.layout) };
    let Some(store) = slow.store else {
        return 1;
    };
    if unsafe { store(slow.user, state, address, value, u32::from(acc.bytes), acc.big) } {
        return 1;
    }
    unsafe { exit.resume(state, &slow.layout) };
    0
}

#[cfg(target_arch = "x86_64")]
/// An engine on this machine, for a guest whose addresses are all plain memory. Its code is in the 4 GiB from `start` on.
fn x64(decoder: Box<dyn Decoder>, options: &Options, start: u64, helpers: Vec<Compute>) -> *mut Engine {
    x64_slow(decoder, options, start, helpers, None)
}

/// Optional slow-path handlers passed to [`x64_slow`].
struct SlowHandlers {
    load: Option<SlowLoad>,
    store: Option<SlowStore>,
    fast_store: Option<FastStore>,
    pipe: Option<Pipe>,
    low: Option<i32>,
    leave_on_fault: bool,
}

#[cfg(target_arch = "x86_64")]
/// Like [`x64`], with optional slow-path load and store callbacks for checked memory spaces.
fn x64_slow(
    decoder: Box<dyn Decoder>,
    options: &Options,
    start: u64,
    helpers: Vec<Compute>,
    slow: Option<SlowHandlers>,
) -> *mut Engine {
    let at = options.layout;
    let layout = Layout {
        cycles: at.cycles,
        deadline: at.deadline,
        pc: at.pc,
        next: at.next,
        bases: decoder.guest().spaces.iter().filter(|s| !s.flat()).map(|_| at.memory).collect(),
        stop: Some(at.stop),
        links: Some(Links::Direct(Direct { table: at.table, start, count: 1 << 30, shift: 2, twice: false })),
        patch: true,
        counts: !options.uncounted,
        calls: (at.calls != 0).then_some(at.calls),
    };
    let handlers = match &slow {
        Some(_) => Handlers { load: capi_slow_load, store: capi_slow_store, helpers },
        None => Handlers { load: no_load, store: no_store, helpers },
    };
    let quick = slow.as_ref().map(|s| dragoon_x64::Quick {
        user: options.user as usize,
        store: s.fast_store,
        pipe: s.pipe.map(|p| dragoon_x64::Pipe { mask: p.mask, value: p.value, cur: p.cur, end: p.end }),
        low: s.low,
        leave_on_fault: s.leave_on_fault,
    });
    let quick = quick.unwrap_or_default();
    let config = Config {
        layout: layout.clone(),
        handlers,
        fetch: (options.fetch, options.user),
        shape: Shape::BEST,
        polls: None,
        isolated: options.isolated,
        memory: options.memory as usize,
        threads: options.threads as usize,
        begin: options.begin,
        backend: Box::new(move |setup| {
            Box::new(dragoon_x64::Compiler::with(setup, dragoon_x64::Tuning { thorough_registers: true }, quick))
        }),
    };
    let engine = Box::into_raw(Box::new(Engine::new(decoder, config)));
    if let Some(s) = slow {
        let ptr = Box::into_raw(Box::new(Slow { user: options.user, layout, load: s.load, store: s.store })) as usize;
        SLOW.get_or_init(Default::default).write().unwrap().insert(engine as usize, ptr);
        SLOW_EPOCH.fetch_add(1, Ordering::Release);
        HAS_SLOW.store(true, Ordering::Release);
    }
    engine
}

/// Like `x64_slow`, using the threaded C interpreter backend (zero executable memory). `code` is where the guest's code can
/// be: the first pc, and how many instructions there is an entry for.
#[allow(clippy::too_many_arguments)]
fn interp_slow(
    decoder: Box<dyn Decoder>,
    options: &Options,
    code: (u64, u32),
    helpers: Vec<Compute>,
    slow: Option<SlowHandlers>,
    pinned: [Option<dragoon_ir::guest::Reg>; 2],
    fast_window: Option<dragoon_interp::FastWindow>,
    chains: Vec<dragoon_interp::CustomChain>,
) -> *mut Engine {
    // The engine needs both and panics without: a system that gives little address space (iOS) may refuse them.
    let sizes = [code.1 as usize * 8, options.memory as usize + (4 << 20)];
    if sizes.map(|size| Reserved::try_new(size.next_multiple_of(PAGE))).iter().any(Option::is_none) {
        return std::ptr::null_mut();
    }
    let at = options.layout;
    let layout = Layout {
        cycles: at.cycles,
        deadline: at.deadline,
        pc: at.pc,
        next: at.next,
        bases: decoder.guest().spaces.iter().filter(|s| !s.flat()).map(|_| at.memory).collect(),
        stop: Some(at.stop),
        links: Some(Links::Direct(Direct { table: at.table, start: code.0, count: code.1, shift: 2, twice: false })),
        patch: true,
        counts: !options.uncounted,
        calls: (at.calls != 0).then_some(at.calls),
    };
    let handlers = match &slow {
        Some(_) => Handlers { load: capi_slow_load, store: capi_slow_store, helpers },
        None => Handlers { load: no_load, store: no_store, helpers },
    };
    let quick = slow
        .as_ref()
        .map(|s| dragoon_interp::Quick {
            user: options.user as usize,
            store: s.fast_store,
            pipe: s.pipe,
            fast_window,
            low: s.low,
            leave_on_fault: s.leave_on_fault,
        })
        .unwrap_or(dragoon_interp::Quick { fast_window, ..Default::default() });
    let config = Config {
        layout: layout.clone(),
        handlers,
        fetch: (options.fetch, options.user),
        shape: Shape { live: Live::Nowhere, ..Shape::BEST },
        polls: None,
        isolated: options.isolated,
        memory: options.memory as usize,
        threads: options.threads as usize,
        begin: options.begin,
        backend: Box::new(move |setup| {
            Box::new(dragoon_interp::Compiler::with_chains(
                setup,
                dragoon_interp::Tuning { pinned },
                quick,
                vec![],
                chains.clone(),
            ))
        }),
    };
    let engine = Box::into_raw(Box::new(Engine::new(decoder, config)));
    if let Some(s) = slow {
        let ptr = Box::into_raw(Box::new(Slow { user: options.user, layout, load: s.load, store: s.store })) as usize;
        SLOW.get_or_init(Default::default).write().unwrap().insert(engine as usize, ptr);
        SLOW_EPOCH.fetch_add(1, Ordering::Release);
        HAS_SLOW.store(true, Ordering::Release);
    }
    engine
}

/// Ends an engine.
///
/// # Safety
/// See `dragoon.h`. That goes for all functions here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_free(engine: *mut Engine) {
    if !engine.is_null() {
        let slow = SLOW.get().and_then(|map| map.write().unwrap().remove(&(engine as usize)));
        if slow.is_some() {
            SLOW_EPOCH.fetch_add(1, Ordering::Release);
        }
        drop(unsafe { Box::from_raw(engine) });
        if let Some(ptr) = slow {
            drop(unsafe { Box::from_raw(ptr as *mut Slow) });
        }
    }
}

/// The table of links.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_table(engine: &Engine) -> *mut u64 {
    engine.table()
}

/// Where compiled code notes which code runs.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_seen(engine: &Engine, start: u64, count: u64) -> *mut u8 {
    engine.seen(start, count)
}

/// Runs the guest.
///
/// # Safety
/// See [`Engine::run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_run(engine: &Engine, state: *mut u8) -> Happened {
    let _guard = SlowGuard::enter(engine);
    unsafe { engine.run(state) }.into()
}

/// Runs the guest, but not a hook at its pc.
///
/// # Safety
/// See [`Engine::run`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_run_original(engine: &Engine, state: *mut u8) -> Happened {
    let _guard = SlowGuard::enter(engine);
    unsafe { engine.run_original(state) }.into()
}

/// Puts a hook at a pc.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_hook_stop(engine: &Engine, pc: u64, reason: u32) {
    engine.hook(pc, Some(Hook::Stop(reason)));
}

/// Puts a hook at a pc that calls a function.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_hook_call(engine: &Engine, pc: u64, function: Replacement, user: *mut c_void) {
    engine.hook(pc, Some(Hook::Call(function, user)));
}

/// A byte range inside `state`, for [`dragoon_hook_call_ranges`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "the header has them")]
pub struct StateRange {
    pub offset: u32,
    pub size: u32,
}

/// Puts a hook at a pc that calls a function, declaring which byte ranges of `state` it reads and writes.
///
/// # Safety
/// `reads` (if non-null) must point to `read_count` valid [`StateRange`]s; same for `writes` / `write_count`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_hook_call_ranges(
    engine: &Engine,
    pc: u64,
    function: Replacement,
    user: *mut c_void,
    reads: *const StateRange,
    read_count: usize,
    writes: *const StateRange,
    write_count: usize,
) {
    let to_arc = |ptr: *const StateRange, count: usize| -> Option<std::sync::Arc<[(u32, u32)]>> {
        if ptr.is_null() {
            return None;
        }
        let slice = if count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ptr, count) } };
        Some(slice.iter().map(|r| (r.offset, r.size)).collect())
    };
    let hook =
        Hook::CallRanges { function, user, reads: to_arc(reads, read_count), writes: to_arc(writes, write_count) };
    engine.hook(pc, Some(hook));
}

/// Takes a hook away.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_unhook(engine: &Engine, pc: u64) {
    engine.hook(pc, None);
}

/// Drops regions whose code has changed.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_invalidate(engine: &Engine, start: u64, bytes: u64) -> u64 {
    engine.invalidate(start, bytes) as u64
}

/// Drops regions if their code has changed.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_check(engine: &Engine, start: u64, bytes: u64) -> u64 {
    engine.check(start, bytes) as u64
}

/// Compiles regions on other threads.
///
/// # Safety
/// `pcs` must have `count` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_precompile(
    engine: &Engine,
    pcs: *const u64,
    count: usize,
    context: Option<&[u32; 8]>,
) {
    if count > 0 {
        let pcs = unsafe { std::slice::from_raw_parts(pcs, count) };
        engine.precompile(pcs.iter().copied(), context.copied().unwrap_or_default());
    }
}

/// Where the regions begin that there are now.
///
/// # Safety
/// `pcs` must have room for `room` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_regions(engine: &Engine, pcs: *mut u64, room: usize) -> usize {
    let all = engine.regions();
    let some = all.len().min(room);
    if some > 0 {
        unsafe { std::ptr::copy_nonoverlapping(all.as_ptr(), pcs, some) };
    }
    all.len()
}

/// Waits for what is compiled ahead.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_wait(engine: &Engine) {
    engine.wait();
}

/// Drops all regions.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_flush(engine: &Engine) {
    engine.flush();
}

/// What the engine has done so far.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_get_stats(engine: &Engine) -> Stats {
    let s = engine.stats();
    Stats {
        regions: s.regions,
        instructions: s.instructions,
        code: s.code,
        tables: s.tables,
        wasted: s.wasted,
        changed: s.changed,
        context: s.context,
        flushes: s.flushes,
        nanoseconds: s.time.as_nanos() as u64,
        longest: s.longest.as_nanos() as u64,
        entered: s.entered,
        waiting: s.waiting,
        late: s.late,
        late_nanoseconds: s.late_time.as_nanos() as u64,
    }
}

/// Whose machine code this is.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_whose(engine: &Engine, code: *const c_void) -> u64 {
    engine.whose(code as usize).unwrap_or(u64::MAX)
}

/// Guarded plain memory for a 32-bit space.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_guarded_new(size: usize, check_value: u32) -> *mut Guarded {
    Box::into_raw(Box::new(Guarded::for_32bit(size, check_value)))
}

/// First byte of guarded plain memory.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_guarded_start(memory: &Guarded) -> *mut u8 {
    memory.start()
}

/// Fixed address below 2 GiB, or 0 if placed in high memory.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_guarded_low(memory: &Guarded) -> u32 {
    memory.low().map_or(0, |v| v as u32)
}

/// Releases guarded memory.
///
/// # Safety
/// See `dragoon.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_guarded_free(memory: *mut Guarded) {
    if !memory.is_null() {
        drop(unsafe { Box::from_raw(memory) });
    }
}

/// Zeroed sparse memory.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_sparse_new(size: usize) -> *mut Sparse {
    Box::into_raw(Box::new(Sparse::new(size)))
}

/// First byte of sparse memory.
#[unsafe(no_mangle)]
pub extern "C" fn dragoon_sparse_start(memory: &Sparse) -> *mut u8 {
    memory.start()
}

/// Releases sparse memory.
///
/// # Safety
/// See `dragoon.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dragoon_sparse_free(memory: *mut Sparse) {
    if !memory.is_null() {
        drop(unsafe { Box::from_raw(memory) });
    }
}
