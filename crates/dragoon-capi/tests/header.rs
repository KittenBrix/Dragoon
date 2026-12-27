//! `dragoon.h` says the same as the Rust code, and a small program runs through it.

#![allow(unsafe_code)]

use dragoon_capi::*;
use dragoon_runtime::Exit;
use dragoon_runtime::os::{Reserved, Rights};
use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Lists sizes and offsets twice: for Rust, and as a C program that prints them.
#[cfg(unix)]
macro_rules! layout {
    ($($c:ident = $rust:ty { $($field:ident)* })*) => {{
        let rust: Vec<usize> = vec![$(std::mem::size_of::<$rust>(), $(offset_of!($rust, $field),)*)*];
        let mut c = String::from("#include \"dragoon.h\"\n#include <stdio.h>\nint main(void) {\n");
        $(
            c += &format!("printf(\"%zu \", sizeof({0}));\n", stringify!($c));
            $(c += &format!("printf(\"%zu \", offsetof({}, {}));\n", stringify!($c), stringify!($field));)*
        )*
        (rust, c + "return 0;\n}\n")
    }};
}

// (A program made for Windows may run where there is no C compiler for it. The types have the same sizes there.)
#[cfg(unix)]
#[test]
fn the_header_matches() {
    let (rust, c) = layout! {
        dragoon_layout = Offsets { cycles deadline pc next stop table memory calls }
        dragoon_options = Options { layout user fetch memory threads margin uncounted begin isolated liveness }
        dragoon_event = Happened { kind reason }
        dragoon_stats = Stats {
            regions instructions code tables wasted changed context flushes nanoseconds longest entered waiting
            late late_nanoseconds
        }
        dragoon_marks = Marks { table shift beyond }
        dragoon_loaded = SlowLoaded { value leave }
        dragoon_pipe = CapiPipe { mask value cur end }
        dragoon_fast_window = CapiFastWindow { base len host_offset }
        dragoon_interp_chain = CapiInterpChain { first_op second_op third_op handler }
        dragoon_interp_options = InterpOptions { fast_window chains chain_count link_start link_count }
        dragoon_ppc_registers = Registers { gpr fpr cr lr ctr ca gqr reserve reserved }
        dragoon_ppc_memory = PpcMemory {
            check_mask check_value offset_mask load store fast_store pipe dirty dirty_in_memory has_msr msr has_pending pending guarded low
        }
        dragoon_arm64_registers = Arm64Registers { x sp v flags fpcr fpsr tpidr tpidrro exclusive value }
        dragoon_arm64_step = Arm64Step { kind number line }
    };
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (source, program) = (dir.join("layout.c"), dir.join("layout"));
    std::fs::write(&source, c).unwrap();
    let include = concat!(env!("CARGO_MANIFEST_DIR"), "/include");
    for language in ["c", "c++"] {
        let mut cc = std::process::Command::new("cc");
        cc.args(["-x", language, "-Wall", "-Wextra", "-Werror", "-I", include, "-o"]).arg(&program).arg(&source);
        assert!(cc.status().unwrap().success());
        let out = String::from_utf8(std::process::Command::new(&program).output().unwrap().stdout).unwrap();
        let c: Vec<usize> = out.split_whitespace().map(|n| n.parse().unwrap()).collect();
        assert_eq!(c, rust, "{language}");
    }
}

/// Where there are regions, in order.
fn regions(e: &dragoon_engine::Engine) -> Vec<u64> {
    let mut pcs = vec![0; unsafe { dragoon_regions(e, std::ptr::null_mut(), 0) }];
    assert_eq!(unsafe { dragoon_regions(e, pcs.as_mut_ptr(), pcs.len()) }, pcs.len());
    pcs.sort_unstable();
    pcs
}

/// Every function in the header exists here.
#[test]
fn nothing_is_missing() {
    let header = include_str!("../include/dragoon.h");
    let code = concat!(include_str!("../src/lib.rs"), include_str!("../src/ppc.rs"), include_str!("../src/arm64.rs"));
    let mut functions = 0;
    for name in header.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '(')) {
        let Some((name, _)) = name.split_once('(').filter(|n| n.0.starts_with("dragoon_")) else { continue };
        assert!(code.contains(&format!("fn {name}(")), "{name}");
        functions += 1;
    }
    assert_eq!(functions, code.matches("extern \"C\" fn dragoon_").count());
}

#[repr(C)]
struct State {
    gpr: [u32; 32],
    fpr: [[f64; 2]; 32],
    cr: [u64; 8],
    lr: u32,
    ctr: u32,
    ca: u32,
    gqr: [u32; 8],
    reserve: u32,
    reserved: u32,
    cycles: u64,
    deadline: u64,
    pc: u64,
    next: u64,
    table: *mut u64,
    memory: *mut u8,
    calls: u64,
    /// Compiled code's own.
    _limit: [u8; 7],
    stop: u8,
}

unsafe extern "C" fn fetch(memory: *mut c_void, pc: u64, word: *mut u32) -> bool {
    unsafe { *word = u32::from_be(memory.byte_add(pc as usize).cast::<u32>().read_unaligned()) };
    pc < 0x1_0000
}

unsafe extern "C" fn estimate(_: *mut u8, _: *const Exit, x: u64, _: u64, _: u64, _: u64) -> u64 {
    (1.0 / f64::from_bits(x)).to_bits()
}

unsafe extern "C" fn double(user: *mut c_void, s: *mut u8, pc: u64) -> u64 {
    let s = unsafe { &mut *s.cast::<State>() };
    assert_eq!((user as usize, pc), (77, 0x3000));
    s.gpr[3] *= 2;
    s.lr.into()
}

const LAYOUT: Offsets = Offsets {
    cycles: offset_of!(State, cycles) as i32,
    deadline: offset_of!(State, deadline) as i32,
    pc: offset_of!(State, pc) as i32,
    next: offset_of!(State, next) as i32,
    stop: offset_of!(State, stop) as i32,
    table: offset_of!(State, table) as i32,
    memory: offset_of!(State, memory) as i32,
    calls: offset_of!(State, calls) as i32,
};

const REGISTERS: Registers = Registers {
    gpr: offset_of!(State, gpr) as u32,
    fpr: offset_of!(State, fpr) as u32,
    cr: offset_of!(State, cr) as u32,
    lr: offset_of!(State, lr) as u32,
    ctr: offset_of!(State, ctr) as u32,
    ca: offset_of!(State, ca) as u32,
    gqr: offset_of!(State, gqr) as u32,
    reserve: offset_of!(State, reserve) as u32,
    reserved: offset_of!(State, reserved) as u32,
};

const MARGIN: usize = 64 << 10;
/// What is where in [`Memory`], what it shows of the 4 GiB, and how much.
const PARTS: [(usize, usize, usize); 3] =
    [(0, (4 << 30) - MARGIN, MARGIN), (MARGIN, 0, 4 << 30), ((4 << 30) + MARGIN, 0, MARGIN)];

/// All 4 GiB. The 64 KiB before and after them are the same as those at the other end.
struct Memory(*mut c_void);

#[cfg(unix)]
impl Memory {
    fn new() -> Self {
        let (size, flags) = (4 << 30, libc::PROT_READ | libc::PROT_WRITE);
        unsafe {
            #[cfg(target_os = "linux")]
            let file = libc::memfd_create(c"guest".as_ptr(), 0);
            #[cfg(not(target_os = "linux"))]
            let file = libc::fileno(libc::tmpfile());
            assert!(file >= 0 && libc::ftruncate(file, size as i64) == 0);
            let kind = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
            let all = libc::mmap(std::ptr::null_mut(), size + 2 * MARGIN, libc::PROT_NONE, kind, -1, 0);
            assert_ne!(all, libc::MAP_FAILED);
            for (at, from, bytes) in PARTS {
                let kind = libc::MAP_SHARED | libc::MAP_FIXED | libc::MAP_NORESERVE;
                let there = libc::mmap(all.byte_add(at), bytes, flags, kind, file, from as i64);
                assert_ne!(there, libc::MAP_FAILED);
            }
            libc::close(file);
            Self(all.byte_add(MARGIN))
        }
    }
}

#[cfg(unix)]
impl Drop for Memory {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.0.byte_sub(MARGIN), (4 << 30) + 2 * MARGIN) };
    }
}

#[cfg(windows)]
impl Memory {
    fn new() -> Self {
        use std::ptr::null;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::*;
        unsafe {
            let file = CreateFileMappingW(INVALID_HANDLE_VALUE, null(), PAGE_READWRITE, 1, 0, null());
            assert!(!file.is_null());
            // Another thread may take the place before all parts are there.
            let start = (0..100).find_map(|_| {
                let all = Reserved::new((4 << 30) + 2 * MARGIN);
                let start = all.start().cast::<c_void>();
                drop(all);
                let there = PARTS.map(|(at, from, bytes)| {
                    MapViewOfFileEx(file, FILE_MAP_WRITE, 0, from as u32, bytes, start.byte_add(at)).Value
                });
                let good = there.iter().all(|t| !t.is_null());
                if !good {
                    there.into_iter().for_each(|t| _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: t }));
                }
                good.then_some(start)
            });
            CloseHandle(file);
            Self(start.expect("no address space").byte_add(MARGIN))
        }
    }
}

#[cfg(windows)]
impl Drop for Memory {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for (at, _, _) in PARTS {
            let part = MEMORY_MAPPED_VIEW_ADDRESS { Value: unsafe { self.0.byte_sub(MARGIN).byte_add(at) } };
            assert_ne!(unsafe { UnmapViewOfFile(part) }, 0);
        }
    }
}

/// Addresses go round, with a margin and without one. In one of the cases nobody counts the cycles.
#[test]
fn addresses_go_round() {
    // Loads and stores of r5 or f5 with an offset from r4, and how many bytes they have.
    let kinds = [
        (32u32, 4usize),
        (40u32, 2usize),
        (34u32, 1usize),
        (50u32, 8usize),
        (36u32, 4usize),
        (44u32, 2usize),
        (38u32, 1usize),
        (54u32, 8usize),
        // With an update of r4.
        (33u32, 4usize),
    ];
    let bases = [0u32, 8, 0x7ff0, 0x8000, 0x1234_5678, 0xffff_7ff0, 0xffff_8000, 0xffff_fff8];
    for margin in [false, true] {
        let space = Memory::new();
        let memory = space.0.cast::<u8>();
        let options = Options {
            layout: LAYOUT,
            user: space.0,
            fetch,
            memory: 32 << 20,
            threads: 0,
            margin,
            uncounted: margin,
            begin: None,
            isolated: false,
            liveness: 0,
        };
        let mut s = unsafe { std::mem::zeroed::<State>() };
        (s.next, s.deadline, s.reserve, s.memory) = (u64::MAX, 1 << 40, 1, memory);
        let made = unsafe { dragoon_ppc_new(&options, &REGISTERS, &[estimate; 2]) };
        s.table = dragoon_table(unsafe { &*made });
        // Nothing else is there.
        let mut pc = 0xa000u32;
        for (op, bytes) in kinds {
            for base in bases {
                for offset in [-32768i32, -16, -8, 0, 8, 16, 32760] {
                    let address = base.wrapping_add_signed(offset);
                    let at = |i: usize| unsafe { memory.add(address.wrapping_add(i as u32) as usize) };
                    let store = matches!(op, 36 | 38 | 44 | 54);
                    let value = 0x1122_3344_5566_7788u64.rotate_left(pc >> 2);
                    let raw = value.to_be_bytes();
                    // adde r4,r6,r7 has a carry, which must not become part of the address.
                    let code = [0x7c86_3914, op << 26 | 5 << 21 | 4 << 16 | offset as u32 & 0xffff, 0x4400_0002];
                    for (i, w) in code.iter().enumerate() {
                        unsafe { memory.add(pc as usize + i * 4).cast::<u32>().write_unaligned(w.to_be()) };
                    }
                    // The region before may have found something else here.
                    dragoon_check(unsafe { &*made }, pc.into(), 12);
                    (0..bytes).for_each(|i| unsafe { *at(i) = if store { 0 } else { raw[8 - bytes + i] } });
                    s.gpr = [0; 32];
                    (s.pc, s.ca, s.gpr[6], s.gpr[7]) = (pc.into(), 0, u32::MAX, base.wrapping_add(1));
                    s.gpr[5] = if store { value as u32 } else { 0 };
                    s.fpr[5] = [f64::from_bits(if store { value } else { 0 }); 2];
                    let event = unsafe { dragoon_run(&*made, (&raw mut s).cast()) };
                    assert_eq!((event.kind, s.pc), (2, u64::from(pc) + 8));
                    let cut = value & u64::MAX >> (64 - bytes * 8);
                    let what = format!("{op} {offset}({base:x}), margin {margin}");
                    if store {
                        let got = (0..bytes).fold(0, |x, i| x << 8 | u64::from(unsafe { *at(i) }));
                        assert_eq!(got, cut, "{what}");
                    } else {
                        let got = if op != 50 { s.gpr[5].into() } else { s.fpr[5][0].to_bits() };
                        assert_eq!(got, cut, "{what}");
                    }
                    assert_eq!(s.gpr[4], if op == 33 { address } else { base }, "{what}");
                    pc += 16;
                }
            }
        }
        assert_eq!((s.cycles > 0, s.deadline), (!margin, 1 << 40));
        unsafe { dragoon_free(made) };
    }
}

#[test]
fn a_program_runs() {
    let space = Memory::new();
    let memory = space.0;
    let put = |at: usize, words: &[u32]| {
        for (i, w) in words.iter().enumerate() {
            unsafe { memory.byte_add(at + i * 4).cast::<u32>().write_unaligned(w.to_be()) };
        }
    };
    let bl = |from: u32, to: u32| 18 << 26 | to.wrapping_sub(from) & 0x3ff_fffc | 1;
    // li r3,5; bl 3000; bl 4000; fres f1,f2; stw r3,-4(0); sc
    put(0x1000, &[0x3860_0005, bl(0x1004, 0x3000), bl(0x1008, 0x4000), 0xec20_1030, 0x9060_fffc, 0x4400_0002]);
    // addi r3,r3,1; blr
    put(0x4000, &[0x3863_0001, 0x4e80_0020]);

    static BEGAN: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn begin(user: *mut c_void) {
        assert!(!user.is_null());
        BEGAN.fetch_add(1, Relaxed);
    }
    let begin = Some(begin as dragoon_engine::Begin);
    let options = Options {
        layout: LAYOUT,
        user: memory,
        fetch,
        memory: 32 << 20,
        threads: 1,
        margin: false,
        uncounted: false,
        begin,
        isolated: false,
        liveness: 0,
    };
    let mut s = unsafe { std::mem::zeroed::<State>() };
    (s.pc, s.next, s.deadline, s.reserve, s.memory) = (0x1000, u64::MAX, 1000, 1, memory.cast());
    s.fpr[2][0] = 4.0;
    let p = (&raw mut s).cast();
    unsafe {
        let made = dragoon_ppc_new(&options, &REGISTERS, &[estimate; 2]);
        let e = &*made;
        s.table = dragoon_table(e);
        dragoon_hook_call(e, 0x3000, double, 77 as *mut c_void);
        dragoon_hook_stop(e, 0x4000, 9);
        dragoon_precompile(e, [0x1000, 0x3000].as_ptr(), 2, Some(&[0; 8]));
        dragoon_wait(e);
        assert_eq!((regions(e), BEGAN.load(Relaxed)), (vec![0x1000], 1));
        assert_eq!(dragoon_run(e, p), Happened { kind: 3, reason: 9 });
        assert_eq!((s.pc, s.gpr[3], s.cycles), (0x4000, 10, 3));
        // The two hooks have regions as well, but not of the guest's code.
        assert_eq!(regions(e)[0], 0x1000);
        assert!(!regions(e).iter().any(|pc| [0x3000, 0x4000].contains(pc)) && dragoon_get_stats(e).regions >= 3);
        dragoon_unhook(e, 0x4000);
        assert_eq!(dragoon_run(e, p), Happened { kind: 2, reason: 0 });
        assert_eq!((s.pc, s.gpr[3], s.cycles, s.fpr[1]), (0x1014, 11, 7, [0.25; 2]));
        // The last word that has an address, even with a base of 0.
        assert_eq!(memory.byte_add(0xffff_fffc).cast::<u32>().read_unaligned(), 11u32.to_be());

        (s.pc, s.stop) = (0x1000, 1);
        assert_eq!(dragoon_run(e, p).kind, 1);
        (s.pc, s.deadline) = (0x1000, 0);
        assert_eq!(dragoon_run(e, p).kind, 0);
        // Outside of what may be fetched.
        (s.pc, s.deadline) = (0x2_0000, 1000);
        assert_eq!(dragoon_run(e, p).kind, 2);

        // Each region's own code, also inside of it, but nothing around.
        dragoon_wait(e);
        for pc in [0x1000, 0x4000] {
            let code = *s.table.add(pc as usize / 4) as *const c_void;
            assert_eq!([0, 1].map(|n| dragoon_whose(e, code.byte_add(n))), [pc; 2]);
        }
        assert_eq!(dragoon_whose(e, std::ptr::null()), u64::MAX);
        assert_eq!(dragoon_whose(e, p.cast()), u64::MAX);
        assert_eq!(dragoon_check(e, 0x1000, 4), 0);
        put(0x1000, &[0x3860_0006]);
        assert_eq!(dragoon_check(e, 0x1000, 4), 1);
        assert_eq!((dragoon_invalidate(e, 0x1000, 4), dragoon_invalidate(e, 0x4000, 1)), (0, 1));
        dragoon_flush(e);
        s.pc = 0x1000;
        assert_eq!(dragoon_run(e, p).kind, 2);
        assert_eq!((s.pc, s.gpr[3]), (0x1014, 13));
        dragoon_wait(e);
        let stats = dragoon_get_stats(e);
        assert_eq!((stats.flushes, stats.changed, stats.waiting), (1, 2, 0));
        // Five runs got to code. They enter it once each if the engine's thread is always ahead.
        assert!(stats.regions > 5 && stats.entered >= 5 && stats.nanoseconds > 0);
        dragoon_free(made);
    }
    (0..16).for_each(|x| assert_eq!(dragoon_ppc_field(dragoon_ppc_from_field(x)), x));
}

unsafe extern "C" fn behind(_: *mut c_void, s: *mut u8, _: u64) -> u64 {
    u64::from(unsafe { &*s.cast::<State>() }.lr) + 2
}

/// A computed pc is looked up in the table, whatever it is.
#[test]
fn computed_jumps_find_their_region() {
    for layout in [LAYOUT, Offsets { calls: 0, ..LAYOUT }] {
        computed_jumps(layout);
    }
}

fn computed_jumps(layout: Offsets) {
    let space = Memory::new();
    let put = |at: usize, words: &[u32]| {
        for (i, w) in words.iter().enumerate() {
            unsafe { space.0.byte_add(at + i * 4).cast::<u32>().write_unaligned(w.to_be()) };
        }
    };
    let options = Options {
        layout,
        user: space.0,
        fetch,
        memory: 32 << 20,
        threads: 0,
        margin: false,
        uncounted: false,
        begin: None,
        isolated: false,
        liveness: 0,
    };
    let mut s = unsafe { std::mem::zeroed::<State>() };
    (s.next, s.deadline, s.reserve, s.memory) = (u64::MAX, 100_000, 1, space.0.cast());
    let made = unsafe { &mut *dragoon_ppc_new(&options, &REGISTERS, &[estimate; 2]) };
    s.table = dragoon_table(made);
    // 1000: addi r3,r3,1; mtctr r4; bctr. 2000: addi r6,r6,1; mtctr r5; bctr. The lowest two bits do not count.
    put(0x1000, &[0x3863_0001, 0x7c89_03a6, 0x4e80_0420]);
    put(0x2000, &[0x38c6_0001, 0x7ca9_03a6, 0x4e80_0420]);
    (s.pc, s.gpr[4], s.gpr[5]) = (0x1000, 0x2003, 0x1001);
    let state = (&raw mut s).cast();
    assert_eq!(unsafe { dragoon_run(made, state) }.kind, 0);
    assert!(s.gpr[3] > 15_000 && s.gpr[3] - s.gpr[6] < 2);
    // Only until both regions are there.
    assert!(dragoon_get_stats(made).entered < 5);

    // 4000: bl 3000; addi r3,r3,1; b 4000. But what is at 3000 goes to the middle of an instruction.
    put(0x4000, &[0x4bff_f001, 0x3863_0001, 0x4bff_fff8]);
    for at in [0x4004, 0x4008] {
        (s.pc, s.cycles) = (at, s.deadline);
        assert_eq!(unsafe { dragoon_run(made, state) }.kind, 0);
    }
    dragoon_hook_call(made, 0x3000, behind, std::ptr::null_mut());
    (s.pc, s.cycles) = (0x4000, 0);
    assert_eq!((unsafe { dragoon_run(made, state) }.kind, s.pc), (2, 0x4006));
    unsafe { dragoon_free(made) };
}

/// What an emulator of a 64-bit Arm processor has.
#[repr(C)]
struct Arm {
    x: [u64; 31],
    sp: u64,
    v: [[u64; 2]; 32],
    flags: [u8; 4],
    fpcr: u32,
    fpsr: u32,
    tpidr: u64,
    tpidrro: u64,
    exclusive: u64,
    value: [u64; 2],
    cycles: u64,
    deadline: u64,
    pc: u64,
    next: u64,
    table: *mut u64,
    calls: u64,
    /// Compiled code's own.
    _limit: [u8; 7],
    stop: u8,
}

const ARM_LAYOUT: Offsets = Offsets {
    cycles: offset_of!(Arm, cycles) as i32,
    deadline: offset_of!(Arm, deadline) as i32,
    pc: offset_of!(Arm, pc) as i32,
    next: offset_of!(Arm, next) as i32,
    stop: offset_of!(Arm, stop) as i32,
    table: offset_of!(Arm, table) as i32,
    memory: i32::MIN,
    calls: offset_of!(Arm, calls) as i32,
};

const ARM_REGISTERS: Arm64Registers = Arm64Registers {
    x: offset_of!(Arm, x) as u32,
    sp: offset_of!(Arm, sp) as u32,
    v: offset_of!(Arm, v) as u32,
    flags: offset_of!(Arm, flags) as u32,
    fpcr: offset_of!(Arm, fpcr) as u32,
    fpsr: offset_of!(Arm, fpsr) as u32,
    tpidr: offset_of!(Arm, tpidr) as u32,
    tpidrro: offset_of!(Arm, tpidrro) as u32,
    exclusive: offset_of!(Arm, exclusive) as u32,
    value: offset_of!(Arm, value) as u32,
};

/// Where functions pass the flags to each other.
unsafe extern "C" fn second_page(_: *mut c_void, pc: u64) -> bool {
    pc & !0xfff == WINDOW + 0x2000
}

/// Where compiled code may be, and how much memory there is at both ends of that.
const WINDOW: u64 = 0x31_0000_0000;
const END: u64 = WINDOW + (4 << 30);
const PART: u64 = 0x1_0000;

unsafe extern "C" fn arm_fetch(_: *mut c_void, pc: u64, word: *mut u32) -> bool {
    let there = (WINDOW..WINDOW + PART).contains(&pc) || (END - PART..END + PART).contains(&pc);
    if there {
        unsafe { *word = (pc as *const u32).read() };
    }
    there
}

unsafe extern "C" fn twice(user: *mut c_void, s: *mut u8, pc: u64) -> u64 {
    let s = unsafe { &mut *s.cast::<Arm>() };
    assert_eq!((user as usize, pc), (78, WINDOW + 0x3000));
    s.x[0] *= 2;
    s.x[30]
}

/// Serializes tests in this binary that reserve fixed low-2GiB address space around `0x1000_0000`.
static LOW_MEM: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn an_arm_program_runs() {
    let _low_guard = LOW_MEM.lock().unwrap_or_else(|e| e.into_inner());
    let _parts = [(WINDOW, PART), (END - PART, 2 * PART)].map(|(at, bytes)| {
        let space = Reserved::at(at as usize, bytes as usize).expect("something is there");
        space.allow(0..bytes as usize, Rights::Write);
        space
    });
    let put = |at: u64, words: &[u32]| unsafe {
        (at as *mut u32).copy_from_nonoverlapping(words.as_ptr(), words.len());
    };
    let options = Options {
        layout: ARM_LAYOUT,
        user: std::ptr::null_mut(),
        fetch: arm_fetch,
        memory: 32 << 20,
        threads: 1,
        margin: false,
        uncounted: false,
        begin: None,
        isolated: false,
        liveness: 0,
    };
    let mut s = unsafe { std::mem::zeroed::<Arm>() };
    (s.next, s.deadline, s.exclusive) = (u64::MAX, 1000, u64::MAX);
    let data = [0x1111_2222u64, 0x3333].map(u64::to_le);
    let memory = (WINDOW + 0x8000) as *mut [u64; 2];
    unsafe { memory.write(data) };
    s.x[1] = memory as u64;
    // A mark for every 256 bytes, in the lower 2 GiB.
    let table = Reserved::at(0x1000_0000, PART as usize).expect("something is there");
    table.allow(0..PART as usize, Rights::Write);
    let marks = Marks { table: (table.start() as i64 - (WINDOW >> 8) as i64) as i32, shift: 8, beyond: 128 };
    let marked = || {
        let all = unsafe { std::slice::from_raw_parts_mut(table.start(), 0x100) };
        let found: Vec<usize> = (0..0x100).filter(|&i| std::mem::take(&mut all[i]) != 0).collect();
        found
    };
    s.v[1] = [2.5f64.to_bits(); 2];
    let p = (&raw mut s).cast::<u8>();

    // mov x0,#5; bl 3000; bl 4000; fcvtzs x3,d1; ldxp x3,x4,[x1]; stxp w5,x3,x4,[x1]; str x0,[x1]; svc #7; brk #9; ic ivau,x1;
    // mrs x6,cntpct_el0
    let code = [
        0xd280_00a0,
        0x9400_07ff,
        0x9400_0bfe,
        0x9e78_0023,
        0xc87f_1023,
        0xc825_1023,
        0xf900_0020,
        0xd400_00e1,
        0xd420_0120,
        0xd50b_7521,
        0xd53b_e026,
    ];
    put(WINDOW + 0x1000, &code);
    // add x0,x0,#1; ret
    put(WINDOW + 0x4000, &[0x9100_0400, 0xd65f_03c0]);
    // br x9 where compiled code may first be, and add x0,x0,#1; br x9 where it may be last.
    put(WINDOW, &[0xd61f_0120]);
    put(END - 8, &[0x9100_0400, 0xd61f_0120]);
    s.pc = WINDOW + 0x1000;
    unsafe {
        let made = dragoon_arm64_new(&options, &ARM_REGISTERS, &marks, WINDOW, Some(second_page), None);
        let e = &*made;
        s.table = dragoon_table(e);
        let interpret = || {
            assert_eq!(dragoon_run(e, p), Happened { kind: 2, reason: 0 });
            // Only now, since the engine changes it too.
            let s = &mut *p.cast::<Arm>();
            let word = (s.pc as *const u32).read();
            let step = dragoon_arm64_interpret(&ARM_REGISTERS, &marks, p, &mut s.pc, word);
            (step.kind, step.number, step.line, s.pc - WINDOW)
        };
        dragoon_hook_call(e, WINDOW + 0x3000, twice, 78 as *mut c_void);
        dragoon_hook_stop(e, WINDOW + 0x4000, 9);
        dragoon_precompile(e, [WINDOW + 0x1000].as_ptr(), 1, None);
        dragoon_wait(e);
        assert_eq!(dragoon_get_stats(e).waiting, 0);
        assert_eq!(dragoon_run(e, p), Happened { kind: 3, reason: 9 });
        assert_eq!((s.pc, s.x[0], s.x[30]), (WINDOW + 0x4000, 10, WINDOW + 0x100c));
        dragoon_unhook(e, WINDOW + 0x4000);

        // Pairs are the interpreter's.
        assert_eq!(interpret(), (0, 0, 0, 0x1014));
        assert_eq!((s.x[3], s.x[4], s.exclusive), (data[0], data[1], s.x[1]));
        assert_eq!(marked(), []);
        (s.x[3], s.x[4]) = (7, 8);
        assert_eq!(interpret(), (0, 0, 0, 0x1018));
        assert_eq!((s.x[5], memory.read(), marked()), (0, [7, 8], vec![0x80]));
        // One store is compiled.
        assert_eq!(interpret(), (1, 7, 0, 0x1020));
        assert_eq!((s.x[0], memory.read(), marked()), (11, [11, 8], vec![0x80]));
        assert_eq!(interpret(), (2, 9, 0, 0x1020));
        s.pc += 4;
        assert_eq!(interpret(), (3, 0, s.x[1] & !63, 0x1028));
        assert_eq!(interpret(), (4, 0, 0, 0x1028));
        // That store again, interpreted.
        dragoon_arm64_interpret(&ARM_REGISTERS, &marks, p, &mut s.pc, 0xf900_0020);
        assert_eq!((memory.read(), marked()), ([s.x[0], 8], vec![0x80]));

        // From one end to the other, until nothing is compiled any more: beyond the end, before the start, and at 0.
        for to in [END, WINDOW - 4, 0, u64::MAX - 3, WINDOW + 2] {
            (s.pc, s.x[0], s.x[9]) = (WINDOW, 1, END - 8);
            dragoon_hook_stop(e, END - 8, 5);
            assert_eq!(dragoon_run(e, p), Happened { kind: 3, reason: 5 });
            dragoon_unhook(e, END - 8);
            s.x[9] = to;
            assert_eq!(dragoon_run(e, p), Happened { kind: 2, reason: 0 });
            assert_eq!((s.pc, s.x[0]), (to, 2), "{to:x}");
        }

        // cmp x0,#5; ret. Its caller goes on with b.eq +8; add x1,x1,#1; svc #0. These are two regions, since the first begins
        // in the function, so the flags have to be in the state.
        put(WINDOW + 0x2004, &[0x5400_0040, 0x9100_0421, 0xd400_0001]);
        put(WINDOW + 0x2020, &[0xf100_141f, 0xd65f_03c0]);
        for (x, adds) in [(5, 0), (6, 1), (5, 0)] {
            (s.pc, s.x[0], s.x[1]) = (WINDOW + 0x2020, x, 0);
            s.x[30] = WINDOW + 0x2004;
            assert_eq!(dragoon_run(e, p), Happened { kind: 2, reason: 0 });
            assert_eq!((s.pc, s.x[1]), (WINDOW + 0x200c, adds), "{x}");
        }
        dragoon_free(made);
    }
}

/// Calls to other modules and the cases of a `switch` need nothing at run time that was not compiled ahead, whichever way calls
/// and computed jumps are made.
#[test]
fn arm_modules_and_switches() {
    const PLACE: u64 = 0x10_0000_0000;
    let _memory = {
        let space = Reserved::at((WINDOW + PLACE) as usize, PART as usize).expect("something is there");
        space.allow(0..PART as usize, Rights::Write);
        space
    };
    unsafe extern "C" fn fetch(_: *mut c_void, at: u64, word: *mut u32) -> bool {
        let there = at.wrapping_sub(WINDOW + PLACE) < 0x8000;
        if there {
            unsafe { *word = (at as *const u32).read() };
        }
        there
    }
    unsafe extern "C" fn table(user: *mut c_void, at: u64, word: *mut u32) -> bool {
        assert!(!user.is_null() && (0x9040..0x904c).contains(&(at - WINDOW - PLACE)));
        unsafe { *word = (at as *const u32).read() };
        true
    }
    let put = |at: u64, words: &[u32]| unsafe {
        ((WINDOW + PLACE + at) as *mut u32).copy_from_nonoverlapping(words.as_ptr(), words.len());
    };
    let code = [
        // mov x0,#0; and x8,x1,#7; cmp w8,#2; b.hi 102c; adrp x9,9000; add x9,x9,#0x40; ldrsw x8,[x9,x8,lsl #2]; add x8,x8,x9; br x8
        0xd280_0000,
        0x9240_0828,
        0x7100_091f,
        0x5400_0108,
        0x9000_0049,
        0x9101_0129,
        0xb8a8_7928,
        0x8b09_0108,
        0xd61f_0100,
        // 1024: add x0,x0,#1; b 1038
        0x9100_0400,
        0x1400_0004,
        // 102c: add x0,x0,#16; b 1038
        0x9100_4000,
        0x1400_0002,
        // (nothing)
        0,
        // 1038: bl 1100; subs x1,x1,#1; b.ne 1004; svc #7
        0x9400_0032,
        0xf100_0421,
        0x54ff_fe21,
        0xd400_00e1,
    ];
    put(0x1000, &code);
    // adrp x16,9000; ldr x17,[x16,#8]; add x16,x16,#8; br x17
    put(0x1100, &[0x9000_0050, 0xf940_0611, 0x9100_2210, 0xd61f_0220]);
    // add x2,x2,#1; ret
    put(0x2100, &[0x9100_0442, 0xd65f_03c0]);
    let far = |to: u32| to.wrapping_sub(0x9040);
    put(0x9040, &[far(0x1024), far(0x4000), far(0x5200)]);
    // One case is longer than a region, and another one behind it: add x0,x0,#0; b 1038; and add x0,x0,#256; b 1038
    let b = |from: u32| 0x1400_0000 | (0x1038u32.wrapping_sub(from) >> 2) & 0x3ff_ffff;
    put(0x4000, &[[0x9100_0000; 1100].as_slice(), &[b(0x5130)]].concat());
    put(0x5200, &[0x9104_0000, b(0x5204)]);
    unsafe { ((WINDOW + PLACE + 0x9008) as *mut u64).write(WINDOW + PLACE + 0x2100) };

    let mut user = 0u8;
    let known = Some(table as dragoon_engine::Fetch);
    // What the engine before has noted, and how much code it had.
    let mut before = (vec![], 0);
    let ways = [(false, known), (true, known), (true, None)];
    for (uncounted, data, again) in ways.into_iter().flat_map(|(u, d)| [false, true].map(|again| (u, d, again))) {
        let options = Options {
            layout: ARM_LAYOUT,
            user: (&raw mut user).cast(),
            fetch,
            memory: 32 << 20,
            threads: 1,
            margin: false,
            uncounted,
            begin: None,
            isolated: false,
            liveness: 0,
        };
        let mut s = unsafe { std::mem::zeroed::<Arm>() };
        (s.next, s.deadline, s.exclusive) = (u64::MAX, if uncounted { 0 } else { 1 << 40 }, u64::MAX);
        (s.pc, s.x[1]) = (WINDOW + PLACE + 0x1000, 20);
        unsafe {
            let made = dragoon_arm64_new(&options, &ARM_REGISTERS, std::ptr::null(), WINDOW + PLACE, None, data);
            let e = &*made;
            s.table = dragoon_table(e);
            let marks = std::slice::from_raw_parts_mut(dragoon_seen(e, WINDOW + PLACE, 0x2000), 0x2000);
            assert!(marks.iter().all(|&x| x == 0));
            if again {
                marks.copy_from_slice(&before.0);
            }
            let ahead = [0x1000, 0x2100].map(|at| WINDOW + PLACE + at);
            dragoon_precompile(e, ahead.as_ptr(), 2, None);
            dragoon_wait(e);
            assert_eq!(dragoon_run(e, (&raw mut s).cast()), Happened { kind: 2, reason: 0 });
            assert_eq!((s.pc, s.x[0], s.x[2]), (WINDOW + PLACE + 0x1044, 2 + 3 * 256 + 12 * 16, 20));
            let stats = dragoon_get_stats(e);
            // Without the table, the guest gets to the cases before anybody knows them.
            let ready = data.is_some();
            assert_eq!((stats.late == 0, stats.late_nanoseconds == 0), (ready, ready), "{uncounted}");
            assert!(!ready || regions(e) == ahead);
            // Compiled code finds everything itself.
            assert!(!ready || stats.entered == 1, "{}", stats.entered);
            // One for every instruction, unless nobody counts.
            let cycles = 1 + 12 * (3 + 2) + 2 * (8 + 2) + 3 * (8 + 1101) + 3 * (8 + 2) + 20 * (1 + 4 + 2 + 2);
            assert_eq!(s.cycles, if uncounted { 0 } else { cycles });
            // Everything here runs, so there is nothing left to note the second time.
            let first = [0x1000, 0x1024, 0x102c, 0x1100, 0x2100, 0x4000, 0x5200].map(|at: usize| marks[at / 4]);
            assert_eq!((first.map(|x| x & 1), marks[0x1034 / 4]), ([1; 7], 0));
            // Both sides of a branch.
            assert_eq!([0x100c, 0x1040].map(|at: usize| marks[at / 4] & 6), [6; 2]);
            if again {
                assert!(marks == before.0 && stats.code < before.1, "{} is not less than {}", stats.code, before.1);
            }
            before = (marks.to_vec(), stats.code);
            // No jump may get to the middle of an instruction, though the table is not empty there.
            let to = |pc: u64| ((WINDOW + PLACE + 0x9008) as *mut u64).write(WINDOW + PLACE + pc);
            to(0x2102);
            s.pc = WINDOW + PLACE + 0x1100;
            assert_eq!(dragoon_run(e, (&raw mut s).cast()), Happened { kind: 2, reason: 0 });
            assert_eq!((s.pc, s.x[2]), (WINDOW + PLACE + 0x2102, 20));
            to(0x2100);
            dragoon_free(made);
        }
    }
}

/// A checked 32-bit PowerPC memory window routes out-of-window accesses to slow handlers and marks fast stores.
#[test]
fn ppc_checked_memory_and_dirty_marks() {
    #[repr(C)]
    struct CheckedState {
        inner: State,
        dirty: [u8; 0x101],
    }
    struct SlowLog {
        ram: Vec<u8>,
        loads: Vec<(u64, u32, bool, u64)>,
        stores: Vec<(u64, u64, u32, bool, u64)>,
        leave_at: u64,
    }
    unsafe extern "C" fn fetch_ram(user: *mut c_void, pc: u64, word: *mut u32) -> bool {
        let log = unsafe { &*user.cast::<SlowLog>() };
        let off = pc.wrapping_sub(0x8000_0000);
        if off + 4 > log.ram.len() as u64 {
            return false;
        }
        unsafe { *word = u32::from_be_bytes(log.ram[off as usize..][..4].try_into().unwrap()) };
        true
    }
    unsafe extern "C" fn on_load(user: *mut c_void, state: *mut u8, addr: u64, bytes: u32, big: bool) -> SlowLoaded {
        let log = unsafe { &mut *user.cast::<SlowLog>() };
        let s = unsafe { &*state.cast::<CheckedState>() };
        log.loads.push((addr, bytes, big, s.inner.pc));
        if addr == log.leave_at {
            return SlowLoaded { value: 0, leave: true };
        }
        let value = match (addr, bytes, big) {
            (0xcc00_2000, 2, true) => 0x8005, // sign-extended by lha to 0xffff_8005
            (0xcc00_2004, 4, false) => 0x1234_5678,
            _ => 0xdead_beef,
        };
        SlowLoaded { value, leave: false }
    }
    unsafe extern "C" fn on_store(
        user: *mut c_void,
        state: *mut u8,
        addr: u64,
        val: u64,
        bytes: u32,
        big: bool,
    ) -> bool {
        let log = unsafe { &mut *user.cast::<SlowLog>() };
        let s = unsafe { &*state.cast::<CheckedState>() };
        log.stores.push((addr, val, bytes, big, s.inner.pc));
        addr == log.leave_at
    }

    for dirty_in_memory in [false, true] {
        // 64 KiB plain window at 0x8000_0000..0x8001_0000, plus space after it for an in-memory dirty table.
        let mut log =
            Box::new(SlowLog { ram: vec![0u8; 0x1_0200], loads: vec![], stores: vec![], leave_at: 0xcc00_9000 });
        let put = |ram: &mut [u8], at: usize, words: &[u32]| {
            for (i, w) in words.iter().enumerate() {
                ram[at + i * 4..][..4].copy_from_slice(&w.to_be_bytes());
            }
        };
        // Fast stores in blocks 0x20 (0x2000) and 0x21 (0x2100), slow store to 0xcc00_8000, slow lha from 0xcc00_2000,
        // slow lwbrx from 0xcc00_2004, then sc.
        // r3 = 0x8000_2000, r4 = 0xcc00_8000, r5 = 0xcc00_2000, r6 = 4, r7 = 0x1122_3344
        put(
            &mut log.ram,
            0x1000,
            &[
                0x90e3_0000, // stw r7, 0(r3)          -> fast store block 0x20
                0x90e3_0104, // stw r7, 0x104(r3)      -> fast store block 0x21
                0x90e4_0000, // stw r7, 0(r4)          -> slow store 0xcc00_8000 (4, big=true)
                0xa905_0000, // lha r8, 0(r5)          -> slow load 0xcc00_2000 (2, big=true, signed)
                0x7d25_342c, // lwbrx r9, r5, r6       -> slow load 0xcc00_2004 (4, big=false)
                0x4400_0002, // sc
            ],
        );
        // A second routine whose slow store asks to leave: stw r7, 0(r4); sc
        put(&mut log.ram, 0x1100, &[0x90e4_0000, 0x4400_0002]);

        let dirty = Marks {
            table: if dirty_in_memory { 0x1_0000 } else { offset_of!(CheckedState, dirty) as i32 },
            shift: 8,
            beyond: 0,
        };
        let mem = PpcMemory {
            check_mask: 0xffff_0000,
            check_value: 0x8000_0000,
            offset_mask: 0x0000_ffff,
            load: Some(on_load),
            store: Some(on_store),
            fast_store: None,
            pipe: std::ptr::null(),
            dirty: &dirty,
            dirty_in_memory,
            has_msr: false,
            msr: 0,
            has_pending: false,
            pending: 0,
            guarded: false,
            low: 0,
        };
        let options = Options {
            layout: LAYOUT,
            user: (&raw mut *log).cast(),
            fetch: fetch_ram,
            memory: 32 << 20,
            threads: 0,
            margin: false,
            uncounted: false,
            begin: None,
            isolated: false,
            liveness: 0,
        };
        let mut s = unsafe { std::mem::zeroed::<CheckedState>() };
        (s.inner.pc, s.inner.next, s.inner.deadline, s.inner.reserve) = (0x8000_1000, u64::MAX, 1000, 1);
        s.inner.memory = log.ram.as_mut_ptr();
        s.inner.gpr[3] = 0x8000_2000;
        s.inner.gpr[4] = 0xcc00_8000;
        s.inner.gpr[5] = 0xcc00_2000;
        s.inner.gpr[6] = 4;
        s.inner.gpr[7] = 0x1122_3344;

        unsafe {
            let made = dragoon_ppc_memory_new(&options, &REGISTERS, &[estimate; 2], &mem);
            let e = &*made;
            s.inner.table = dragoon_table(e);
            let ev = dragoon_run(e, (&raw mut s).cast());
            assert_eq!((ev.kind, s.inner.pc, s.inner.cycles), (2, 0x8000_1014, 5));
            assert_eq!((s.inner.gpr[8], s.inner.gpr[9]), (0xffff_8005, 0x1234_5678));
            assert_eq!(&log.ram[0x2000..0x2004], &0x1122_3344u32.to_be_bytes());
            assert_eq!(&log.ram[0x2104..0x2108], &0x1122_3344u32.to_be_bytes());
            assert_eq!(log.stores, vec![(0xcc00_8000, 0x1122_3344, 4, true, 0x8000_1008)]);
            assert_eq!(log.loads, vec![(0xcc00_2000, 2, true, 0x8000_100c), (0xcc00_2004, 4, false, 0x8000_1010)]);
            let marks = if dirty_in_memory { &log.ram[0x1_0000..0x1_0100] } else { &s.dirty[..0x100] };
            let marked: Vec<usize> = (0..0x100).filter(|&i| marks[i] != 0).collect();
            assert_eq!(marked, vec![0x20, 0x21]);

            // Leaving from a slow store stops with DRAGOON_INTERPRET at that exact instruction.
            (s.inner.pc, s.inner.cycles, s.inner.gpr[4]) = (0x8000_1100, 0, 0xcc00_9000);
            let ev = dragoon_run(e, (&raw mut s).cast());
            assert_eq!((ev.kind, s.inner.pc, s.inner.cycles), (2, 0x8000_1100, 0));

            dragoon_free(made);
        }
    }
}

/// Stateless fast slow-path stores, inline write-gather pipes, and native `mfmsr` / `mtmsr`.
#[test]
fn ppc_fast_store_pipe_and_msr() {
    #[repr(C)]
    struct FastState {
        inner: State,
        msr: u32,
        pending: u32,
        pipe_cur: *mut u8,
        pipe_end: *const u8,
    }
    struct Log {
        ram: Vec<u8>,
        fast_stores: Vec<(u64, u64, u32)>,
        slow_stores: usize,
        leave_at: u64,
    }
    unsafe extern "C" fn fetch_ram(user: *mut c_void, pc: u64, word: *mut u32) -> bool {
        let log = unsafe { &*user.cast::<Log>() };
        let off = pc.wrapping_sub(0x8000_0000);
        if off + 4 > log.ram.len() as u64 {
            return false;
        }
        unsafe { *word = u32::from_be_bytes(log.ram[off as usize..][..4].try_into().unwrap()) };
        true
    }
    unsafe extern "C" fn on_slow_store(user: *mut c_void, _: *mut u8, _: u64, _: u64, _: u32, _: bool) -> bool {
        unsafe { (*user.cast::<Log>()).slow_stores += 1 };
        true
    }
    unsafe extern "C" fn on_fast_store(user: usize, addr: u64, val: u64, acc: u32) -> u64 {
        let log = unsafe { &mut *(user as *mut Log) };
        log.fast_stores.push((addr, val, acc));
        u64::from(addr == log.leave_at)
    }

    let mut log =
        Box::new(Log { ram: vec![0u8; 0x1_0000], fast_stores: vec![], slow_stores: 0, leave_at: 0xcc00_9000 });
    let put = |ram: &mut [u8], at: usize, words: &[u32]| {
        for (i, w) in words.iter().enumerate() {
            ram[at + i * 4..][..4].copy_from_slice(&w.to_be_bytes());
        }
    };
    // 0x8000_1000: pipe stores (stb, sth, stw, stfs, stwbrx) + non-pipe fast_store (0xcc00_2000) + sc
    // r3 = 0xcc00_8000 (pipe), r4 = 0xcc00_2000 (non-pipe), r5 = 0x1122_3344, r6 = 0xaabb_ccdd, f1 = 1.5 (0x3fc0_0000)
    put(
        &mut log.ram,
        0x1000,
        &[
            0x98a3_0000, // stb r5, 0(r3)         -> pipe: [0x44]
            0xb0a3_0000, // sth r5, 0(r3)         -> pipe: [0x33, 0x44]
            0x90a3_0000, // stw r5, 0(r3)         -> pipe: [0x11, 0x22, 0x33, 0x44]
            0xd023_0000, // stfs f1, 0(r3)        -> pipe: [0x3f, 0xc0, 0x00, 0x00]
            0x7cc0_1d2c, // stwbrx r6, 0, r3      -> pipe (little-endian): [0xdd, 0xcc, 0xbb, 0xaa]
            0x90a4_0000, // stw r5, 0(r4)         -> non-pipe fast_store (0xcc00_2000, 0x11223344, 0x104)
            0x7cc0_252c, // stwbrx r6, 0, r4      -> non-pipe fast_store (0xcc00_2000, 0xaabbccdd, 0x004)
            0x4400_0002, // sc
        ],
    );
    // 0x8000_1100: fast_store that asks to leave (r4 = 0xcc00_9000), must preserve r5 and not double-call slow store.
    put(&mut log.ram, 0x1100, &[0x90a4_0000, 0x4400_0002]);
    // 0x8000_1200: mfmsr r8; mtmsr r9; mfmsr r10; sc
    put(
        &mut log.ram,
        0x1200,
        &[
            0x7d00_00a6, // mfmsr r8
            0x7d20_0124, // mtmsr r9
            0x7d40_00a6, // mfmsr r10
            0x4400_0002, // sc
        ],
    );
    // 0x8000_1300: inline constant-address pipe stores (0xcc00_8000), constant non-pipe store (0xcc00_2000),
    // and variable-address cold pipe immediate store (0xcc00_8000 in r3).
    put(
        &mut log.ram,
        0x1300,
        &[
            0x3ce0_cc01, // lis r7, 0xcc01
            0x38e7_8000, // addi r7, r7, -0x8000 -> r7 = 0xcc00_8000 (constant pipe addr)
            0x3900_0061, // li r8, 0x61
            0x9907_0000, // stb r8, 0(r7)        -> inline pipe const byte [0x61]
            0x90a7_0000, // stw r5, 0(r7)        -> inline pipe reg word [0x11, 0x22, 0x33, 0x44]
            0x3d20_5566, // lis r9, 0x5566
            0x6129_7788, // ori r9, r9, 0x7788
            0x9123_0000, // stw r9, 0(r3)        -> cold pipe immediate word [0x55, 0x66, 0x77, 0x88]
            0x3ce0_cc00, // lis r7, 0xcc00
            0x60e7_2000, // ori r7, r7, 0x2000   -> constant non-pipe addr
            0x90a7_0000, // stw r5, 0(r7)        -> fast_store (0xcc00_2000, 0x11223344, 0x104)
            0x4400_0002, // sc
        ],
    );
    // 0x8000_1400: callee with four merged stores on r3 (= 0xcc00_8000), called 20 times in a loop from 0x8000_1420.
    // Merged check fails initially, then engine unmerges all accesses on r3 so subsequent calls stay in compiled code via pipe.
    put(
        &mut log.ram,
        0x1400,
        &[
            0x90a3_0000, // stw r5, 0(r3)
            0x90a3_0004, // stw r5, 4(r3)
            0x90a3_0008, // stw r5, 8(r3)
            0x90a3_000c, // stw r5, 12(r3)
            0x4e80_0020, // blr
        ],
    );
    put(
        &mut log.ram,
        0x1420,
        &[
            0x4bff_ffe1, // bl 0x8000_1400
            0x4200_fffc, // bdnz 0x8000_1420
            0x4400_0002, // sc
        ],
    );

    let mut pipe_buf = [0u8; 32];
    let pipe = CapiPipe {
        mask: 0xffff_c000,
        value: 0xcc00_8000,
        cur: offset_of!(FastState, pipe_cur) as i32,
        end: offset_of!(FastState, pipe_end) as i32,
    };
    let mem = PpcMemory {
        check_mask: 0xffff_0000,
        check_value: 0x8000_0000,
        offset_mask: 0x0000_ffff,
        load: None,
        store: Some(on_slow_store),
        fast_store: Some(on_fast_store),
        pipe: &pipe,
        dirty: std::ptr::null(),
        dirty_in_memory: false,
        has_msr: true,
        msr: offset_of!(FastState, msr) as u32,
        has_pending: true,
        pending: offset_of!(FastState, pending) as u32,
        guarded: false,
        low: 0,
    };
    let options = Options {
        layout: LAYOUT,
        user: (&raw mut *log).cast(),
        fetch: fetch_ram,
        memory: 32 << 20,
        threads: 0,
        margin: false,
        uncounted: false,
        begin: None,
        isolated: false,
        liveness: 0,
    };
    let mut s = unsafe { std::mem::zeroed::<FastState>() };
    (s.inner.pc, s.inner.next, s.inner.deadline, s.inner.reserve) = (0x8000_1000, u64::MAX, 1000, 1);
    s.inner.memory = log.ram.as_mut_ptr();
    s.inner.gpr[3] = 0xcc00_8000;
    s.inner.gpr[4] = 0xcc00_2000;
    s.inner.gpr[5] = 0x1122_3344;
    s.inner.gpr[6] = 0xaabb_ccdd;
    s.inner.fpr[1] = [1.5, 1.5];
    s.pipe_cur = pipe_buf.as_mut_ptr();
    s.pipe_end = unsafe { pipe_buf.as_ptr().add(24) };

    unsafe {
        let made = dragoon_ppc_memory_new(&options, &REGISTERS, &[estimate; 2], &mem);
        let e = &*made;
        s.inner.table = dragoon_table(e);

        // 1. Pipe appends all 15 bytes in exact guest byte order; non-pipe hits fast_store directly.
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!((ev.kind, s.inner.pc), (2, 0x8000_101c));
        assert_eq!(s.pipe_cur.offset_from(pipe_buf.as_ptr()), 15);
        assert_eq!(
            &pipe_buf[..15],
            &[0x44, 0x33, 0x44, 0x11, 0x22, 0x33, 0x44, 0x3f, 0xc0, 0x00, 0x00, 0xdd, 0xcc, 0xbb, 0xaa]
        );
        assert_eq!(log.fast_stores, vec![(0xcc00_2000, 0x1122_3344, 0x104), (0xcc00_2000, 0xaabb_ccdd, 0x004)]);
        assert_eq!(log.slow_stores, 0);
        // Live FP register survived fast_store calls untouched.
        assert_eq!(s.inner.fpr[1][0], 1.5);

        // 2. When the pipe buffer is full (`cur >= end`), pipe stores fall through to fast_store.
        log.fast_stores.clear();
        s.pipe_cur = pipe_buf.as_mut_ptr().add(24);
        (s.inner.pc, s.inner.cycles) = (0x8000_1000, 0);
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!((ev.kind, s.inner.pc), (2, 0x8000_101c));
        assert_eq!(s.pipe_cur.offset_from(pipe_buf.as_ptr()), 24);
        assert_eq!(log.fast_stores.len(), 7);
        assert_eq!(log.fast_stores[0], (0xcc00_8000, 0x44, 0x101));

        // 3. fast_store returning nonzero leaves with DRAGOON_INTERPRET at exact PC without calling slow store.
        log.fast_stores.clear();
        (s.inner.pc, s.inner.cycles, s.inner.gpr[4]) = (0x8000_1100, 0, 0xcc00_9000);
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!((ev.kind, s.inner.pc, s.inner.cycles), (2, 0x8000_1100, 0));
        assert_eq!(log.fast_stores, vec![(0xcc00_9000, 0x1122_3344, 0x104)]);
        assert_eq!(log.slow_stores, 0);

        // 4. mfmsr + EE-only mtmsr (1 -> 0 and 0 -> 1 with pending == 0) stay in compiled code.
        (s.msr, s.pending) = (0x0000_a032, 0);
        (s.inner.pc, s.inner.cycles, s.inner.gpr[9]) = (0x8000_1200, 0, 0x0000_2032);
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!(
            (ev.kind, s.inner.pc, s.msr, s.inner.gpr[8], s.inner.gpr[10]),
            (2, 0x8000_120c, 0x2032, 0xa032, 0x2032)
        );

        (s.inner.pc, s.inner.cycles, s.inner.gpr[9]) = (0x8000_1200, 0, 0x0000_a032);
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!(
            (ev.kind, s.inner.pc, s.msr, s.inner.gpr[8], s.inner.gpr[10]),
            (2, 0x8000_120c, 0xa032, 0x2032, 0xa032)
        );

        // 5. Enabling EE (0 -> 1) when pending != 0 stops at mtmsr without updating MSR.
        (s.msr, s.pending) = (0x0000_2032, 1);
        (s.inner.pc, s.inner.cycles, s.inner.gpr[9]) = (0x8000_1200, 0, 0x0000_a032);
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!((ev.kind, s.inner.pc, s.msr, s.inner.gpr[8]), (2, 0x8000_1204, 0x2032, 0x2032));

        // 6. Changing any non-EE MSR bit (e.g. clearing FP 0x2000) stops at mtmsr without updating MSR.
        (s.msr, s.pending) = (0x0000_a032, 0);
        (s.inner.pc, s.inner.cycles, s.inner.gpr[9]) = (0x8000_1200, 0, 0x0000_8032);
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!((ev.kind, s.inner.pc, s.msr), (2, 0x8000_1204, 0xa032));

        // 7. Inline constant-address pipe stores + cold pipe immediate stores + non-pipe constant address.
        log.fast_stores.clear();
        pipe_buf.fill(0);
        s.pipe_cur = pipe_buf.as_mut_ptr();
        s.pipe_end = pipe_buf.as_ptr().add(24);
        (s.inner.pc, s.inner.cycles, s.inner.gpr[3], s.inner.gpr[5]) = (0x8000_1300, 0, 0xcc00_8000, 0x1122_3344);
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!((ev.kind, s.inner.pc), (2, 0x8000_132c));
        assert_eq!(s.pipe_cur.offset_from(pipe_buf.as_ptr()), 9);
        assert_eq!(&pipe_buf[..9], &[0x61, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
        assert_eq!(log.fast_stores, vec![(0xcc00_2000, 0x1122_3344, 0x104)]);

        // Inline pipe full (`cur >= end`) falls through cleanly to fast_store.
        log.fast_stores.clear();
        s.pipe_cur = pipe_buf.as_mut_ptr().add(24);
        (s.inner.pc, s.inner.cycles) = (0x8000_1300, 0);
        let ev = dragoon_run(e, (&raw mut s).cast());
        assert_eq!((ev.kind, s.inner.pc), (2, 0x8000_132c));
        assert_eq!(s.pipe_cur.offset_from(pipe_buf.as_ptr()), 24);
        assert_eq!(
            log.fast_stores,
            vec![
                (0xcc00_8000, 0x61, 0x101),
                (0xcc00_8000, 0x1122_3344, 0x104),
                (0xcc00_8000, 0x5566_7788, 0x104),
                (0xcc00_2000, 0x1122_3344, 0x104),
            ]
        );

        // 8. Repeated merged-check failures on slow-path addresses unmerge and stay in compiled code.
        let mut big_pipe = [0u8; 512];
        log.fast_stores.clear();
        s.pipe_cur = big_pipe.as_mut_ptr();
        s.pipe_end = big_pipe.as_ptr().add(480);
        let before = dragoon_get_stats(e).entered;
        (s.inner.pc, s.inner.cycles, s.inner.ctr, s.inner.gpr[3], s.inner.gpr[5]) =
            (0x8000_1420, 0, 20, 0xcc00_8000, 0x1234_5678);
        let ev = dragoon_run(e, (&raw mut s).cast());
        let entered = dragoon_get_stats(e).entered - before;
        assert_eq!((ev.kind, s.inner.pc, s.inner.ctr), (2, 0x8000_1428, 0));
        assert_eq!(s.pipe_cur.offset_from(big_pipe.as_ptr()), 320);
        assert!(entered <= 5, "merged check should unmerge all accesses on base r3 at once, got {entered} entries");

        dragoon_free(made);
    }
}

#[test]
fn ppc_isolated_store_to_load_forwarding() {
    let mut mem = vec![0u8; 64 << 10];
    let dirty_offset = 48 << 10;
    let put = |mem: &mut [u8], addr: u32, words: &[u32]| {
        let off = (addr & 0xffff) as usize;
        for (i, w) in words.iter().enumerate() {
            mem[off + i * 4..off + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
    };
    // 0x8000_1000: PPC int -> float (stw/stw/lfd/fsub) + fctiwz/stfd/lwz + cross-block stw/lfd.
    put(
        &mut mem,
        0x8000_1000,
        &[
            0x3c00_4330, // lis r0, 0x4330
            0x9001_0008, // stw r0, 8(r1)
            0x6c64_8000, // xoris r4, r3, 0x8000
            0x9081_000c, // stw r4, 12(r1)
            0xc821_0008, // lfd f1, 8(r1)
            0xfc21_0028, // fsub f1, f1, f0
            0xfc40_081e, // fctiwz f2, f1
            0xd841_0010, // stfd f2, 16(r1)
            0x80a1_0014, // lwz r5, 20(r1)
            0x2c06_0000, // cmpwi r6, 0
            0x4182_0008, // beq +8 (skip unrelated store)
            0x90c7_0000, // stw r6, 0(r7)  (may alias 12(r1)!)
            0xc861_0008, // lfd f3, 8(r1)  (cross-block STLF split)
            0x4400_0002, // sc (stop with DRAGOON_INTERPRET)
        ],
    );

    #[repr(C)]
    struct IsoState {
        gpr: [u32; 32],
        fpr: [[f64; 2]; 32],
        cr: [u64; 8],
        lr: u32,
        ctr: u32,
        ca: u32,
        gqr: [u32; 8],
        reserve: u32,
        reserved: u32,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
        stop: u8,
        table: *mut u64,
        memory: *mut u8,
    }
    let layout = Offsets {
        cycles: offset_of!(IsoState, cycles) as i32,
        deadline: offset_of!(IsoState, deadline) as i32,
        pc: offset_of!(IsoState, pc) as i32,
        next: offset_of!(IsoState, next) as i32,
        stop: offset_of!(IsoState, stop) as i32,
        table: offset_of!(IsoState, table) as i32,
        memory: offset_of!(IsoState, memory) as i32,
        calls: 0,
    };
    let regs = Registers {
        gpr: offset_of!(IsoState, gpr) as u32,
        fpr: offset_of!(IsoState, fpr) as u32,
        cr: offset_of!(IsoState, cr) as u32,
        lr: offset_of!(IsoState, lr) as u32,
        ctr: offset_of!(IsoState, ctr) as u32,
        ca: offset_of!(IsoState, ca) as u32,
        gqr: offset_of!(IsoState, gqr) as u32,
        reserve: offset_of!(IsoState, reserve) as u32,
        reserved: offset_of!(IsoState, reserved) as u32,
    };
    unsafe extern "C" fn fetch_iso(user: *mut c_void, pc: u64, word: *mut u32) -> bool {
        if !(0x8000_0000..0x8000_c000).contains(&pc) {
            return false;
        }
        let p = unsafe { user.cast::<u8>().add((pc & 0xffff) as usize) };
        unsafe { *word = u32::from_be_bytes(*(p.cast::<[u8; 4]>())) };
        true
    }
    let run_case = |isolated: bool, alias_val: u32, alias_addr: u32| -> (f64, u32, f64, Vec<u8>, Vec<u8>) {
        let mut ram = mem.clone();
        let dirty = Marks { table: dirty_offset as i32, shift: 9, beyond: 0 };
        let memory_cfg = PpcMemory {
            check_mask: 0xffff_0000,
            check_value: 0x8000_0000,
            offset_mask: 0x0000_ffff,
            load: None,
            store: None,
            fast_store: None,
            pipe: std::ptr::null(),
            dirty: &dirty,
            dirty_in_memory: true,
            has_msr: false,
            msr: 0,
            has_pending: false,
            pending: 0,
            guarded: false,
            low: 0,
        };
        let options = Options {
            layout,
            user: ram.as_mut_ptr().cast(),
            fetch: fetch_iso,
            memory: 32 << 20,
            threads: 0,
            margin: false,
            uncounted: false,
            begin: None,
            isolated,
            liveness: 0,
        };
        let mut s = unsafe { std::mem::zeroed::<IsoState>() };
        (s.pc, s.next, s.deadline, s.reserve, s.memory) = (0x8000_1000, u64::MAX, 10_000, 1, ram.as_mut_ptr());
        s.gpr[1] = 0x8000_4000;
        s.gpr[3] = (-42i32) as u32;
        s.gpr[6] = alias_val;
        s.gpr[7] = alias_addr;
        s.fpr[0][0] = f64::from_bits(0x4330_0000_8000_0000);
        unsafe {
            let made = dragoon_ppc_memory_new(&options, &regs, &[estimate; 2], &memory_cfg);
            let e = &*made;
            s.table = dragoon_table(e);
            let ev = dragoon_run(e, (&raw mut s).cast());
            assert_eq!((ev.kind, s.pc), (2, 0x8000_1034));
            dragoon_free(made);
        }
        (
            s.fpr[1][0],
            s.gpr[5],
            s.fpr[3][0],
            ram[0x4000..0x4020].to_vec(),
            ram[dirty_offset..dirty_offset + 128].to_vec(),
        )
    };

    for (alias_val, alias_addr) in [(0, 0x8000_400c), (0x8000_0007, 0x8000_400c), (0x1234_5678, 0x8000_4100)] {
        let base = run_case(false, alias_val, alias_addr);
        let iso = run_case(true, alias_val, alias_addr);
        assert_eq!(base, iso, "isolated mismatch for alias_val={alias_val:#x} addr={alias_addr:#x}");
        assert_eq!(iso.0, -42.0);
        assert_eq!(iso.1 as i32, -42);
    }
}

/// Verifies `options.liveness` (0=exact, 1=region, 2=calling) end-to-end through the C API:
/// - hooked targets keep even dead-at-call registers (`r0`, `f0`, `cr0`, `ctr`, `ca`) intact,
/// - normal calls and returns preserve all arguments, return values, and callee-saved registers,
/// - `liveness = 2` actually omits dead scratch registers at return (`r5` stays stale in guest state).
#[test]
fn ppc_liveness_and_hook_preservation() {
    #[repr(C)]
    struct LiveState {
        gpr: [u32; 32],
        fpr: [[f64; 2]; 32],
        cr: [u64; 8],
        lr: u32,
        ctr: u32,
        ca: u32,
        gqr: [u32; 8],
        reserve: u32,
        reserved: u32,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
        table: *mut u64,
        memory: *mut u8,
        calls: u64,
        _limit: [u8; 7],
        stop: u8,
    }
    let regs = Registers {
        gpr: offset_of!(LiveState, gpr) as u32,
        fpr: offset_of!(LiveState, fpr) as u32,
        cr: offset_of!(LiveState, cr) as u32,
        lr: offset_of!(LiveState, lr) as u32,
        ctr: offset_of!(LiveState, ctr) as u32,
        ca: offset_of!(LiveState, ca) as u32,
        gqr: offset_of!(LiveState, gqr) as u32,
        reserve: offset_of!(LiveState, reserve) as u32,
        reserved: offset_of!(LiveState, reserved) as u32,
    };
    let layout = Offsets {
        cycles: offset_of!(LiveState, cycles) as i32,
        deadline: offset_of!(LiveState, deadline) as i32,
        pc: offset_of!(LiveState, pc) as i32,
        next: offset_of!(LiveState, next) as i32,
        stop: offset_of!(LiveState, stop) as i32,
        table: offset_of!(LiveState, table) as i32,
        memory: offset_of!(LiveState, memory) as i32,
        calls: offset_of!(LiveState, calls) as i32,
    };
    let mut mem = vec![0u8; 0x10000];
    let mut put = |addr: usize, insns: &[u32]| {
        for (i, &w) in insns.iter().enumerate() {
            mem[addr + i * 4..addr + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
    };
    let addi = |d: u32, a: u32, simm: i16| (14 << 26) | (d << 21) | (a << 16) | (simm as u16 as u32);
    let addic = |d: u32, a: u32, simm: i16| (12 << 26) | (d << 21) | (a << 16) | (simm as u16 as u32);
    let cmpwi = |field: u32, a: u32, simm: i16| (11 << 26) | (field << 23) | (a << 16) | (simm as u16 as u32);
    let mtctr = |s: u32| (31 << 26) | (s << 21) | (9 << 16) | (467 << 1);
    let lfs = |d: u32, a: u32, simm: i16| (48 << 26) | (d << 21) | (a << 16) | (simm as u16 as u32);
    let mflr = |d: u32| (31 << 26) | (d << 21) | (8 << 16) | (339 << 1);
    let mtlr = |s: u32| (31 << 26) | (s << 21) | (8 << 16) | (467 << 1);
    let bl = |rel: i32| (18 << 26) | ((rel as u32) & 0x03ff_fffc) | 1;
    let blr = 0x4e80_0020u32;

    // 0x4000: float 3.5f
    put(0x4000, &[3.5f32.to_bits()]);
    // 0x1000: caller sets dead-at-call registers (r0, f0, cr0, ctr, ca), calls hooked 0x2000, then sets r3/r4/r5/r14/f1 and returns to 0x3000 (hook stop).
    put(
        0x1000,
        &[
            mflr(31),         // save return address (0x3000) in callee-saved r31
            addi(0, 0, 123),  // r0 = 123
            addi(6, 0, -1),   // r6 = 0xffff_ffff
            addic(6, 6, 2),   // CA = 1 (0xffff_ffff + 2 wraps)
            mtctr(0),         // CTR = 123
            cmpwi(0, 0, 200), // CR0 = LT
            lfs(0, 1, 0),     // f0 = 3.5
            bl(0x1000 - 28),  // bl 0x2000 (hooked!)
            mtlr(31),         // restore return address (0x3000)
            addi(4, 0, 44),   // r4 = 44 (return value)
            addi(5, 0, 55),   // r5 = 55 (dead at return!)
            addi(14, 0, 144), // r14 = 144 (callee-saved)
            lfs(1, 1, 0),     // f1 = 3.5 (return value)
            blr,              // returns to 0x3000
        ],
    );
    // 0x2000: hooked function body (never runs because hook returns to LR)
    put(0x2000, &[blr]);
    put(0x3000, &[blr]);

    unsafe extern "C" fn fetch_live(user: *mut c_void, pc: u64, word: *mut u32) -> bool {
        if pc >= 0x10000 {
            return false;
        }
        let p = unsafe { user.cast::<u8>().add(pc as usize) };
        unsafe { *word = u32::from_be_bytes(*(p.cast::<[u8; 4]>())) };
        true
    }
    unsafe extern "C" fn inspect_hook(_user: *mut c_void, state: *mut u8, pc: u64) -> u64 {
        let s = unsafe { &mut *state.cast::<LiveState>() };
        assert_eq!(pc, 0x2000);
        // Hook reads registers that are dead-at-call for normal functions; must be exact because 0x2000 is hooked!
        assert_eq!(s.gpr[0], 123, "hook must observe r0");
        assert_eq!(s.ca, 1, "hook must observe ca");
        assert_eq!(s.ctr, 123, "hook must observe ctr");
        assert_eq!(dragoon_ppc_field(s.cr[0]), 8, "hook must observe cr0=LT");
        assert_eq!(s.fpr[0][0], 3.5, "hook must observe f0");
        s.gpr[3] = s.gpr[0] + s.ctr + s.ca; // 247
        s.lr.into()
    }

    let run = |liveness: u32| -> (u32, u32, u32, u32, f64) {
        let mut ram = mem.clone();
        let options = Options {
            layout,
            user: ram.as_mut_ptr().cast(),
            fetch: fetch_live,
            memory: 32 << 20,
            threads: 0,
            margin: false,
            uncounted: false,
            begin: None,
            isolated: false,
            liveness,
        };
        let mut s = unsafe { std::mem::zeroed::<LiveState>() };
        (s.pc, s.next, s.deadline, s.reserve, s.memory) = (0x1000, u64::MAX, 10_000, 1, ram.as_mut_ptr());
        s.gpr[1] = 0x4000;
        s.gpr[5] = 0xdead_beef;
        s.lr = 0x3000;
        unsafe {
            let made = dragoon_ppc_new(&options, &regs, &[estimate; 2]);
            let e = &*made;
            s.table = dragoon_table(e);
            dragoon_hook_call(e, 0x2000, inspect_hook, std::ptr::null_mut());
            dragoon_hook_stop(e, 0x3000, 7);
            let ev = dragoon_run(e, (&raw mut s).cast());
            assert_eq!((ev.kind, ev.reason, s.pc), (3, 7, 0x3000));
            dragoon_free(made);
        }
        (s.gpr[3], s.gpr[4], s.gpr[5], s.gpr[14], s.fpr[1][0])
    };

    let exact = run(0);
    let region = run(1);
    let calling = run(2);
    assert_eq!(exact, (247, 44, 55, 144, 3.5));
    assert_eq!(region, exact);
    // Under Calling (2), return values (r3, r4, f1) and callee-saved (r14) match, while dead-at-return r5 was skipped.
    assert_eq!((calling.0, calling.1, calling.3, calling.4), (247, 44, 144, 3.5));
    assert_eq!(calling.2, 0xdead_beef, "liveness=2 should skip writing back dead-at-return r5");
}

#[test]
fn ppc_guarded_and_low_memory() {
    let _low_guard = LOW_MEM.lock().unwrap_or_else(|e| e.into_inner());
    #[repr(C)]
    struct GuardState {
        gpr: [u32; 32],
        fpr: [[f64; 2]; 32],
        cr: [u64; 8],
        lr: u32,
        ctr: u32,
        ca: u32,
        gqr: [u32; 8],
        reserve: u32,
        reserved: u32,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
        table: *mut u64,
        memory: *mut u8,
        calls: u64,
        _limit: [u8; 7],
        stop: u8,
        pipe_cur: *mut u8,
        pipe_end: *mut u8,
    }

    const RAM_SIZE: usize = 0x0400_0000;
    const DIRTY_SHIFT: u32 = 9;
    const DIRTY_OFF: usize = (std::mem::size_of::<GuardState>() + 4095) & !4095;
    const SPARSE_SIZE: usize = DIRTY_OFF + (1usize << (32 - DIRTY_SHIFT)) + 4096;

    let layout = Offsets {
        cycles: offset_of!(GuardState, cycles) as i32,
        deadline: offset_of!(GuardState, deadline) as i32,
        pc: offset_of!(GuardState, pc) as i32,
        next: offset_of!(GuardState, next) as i32,
        stop: offset_of!(GuardState, stop) as i32,
        table: offset_of!(GuardState, table) as i32,
        memory: offset_of!(GuardState, memory) as i32,
        calls: offset_of!(GuardState, calls) as i32,
    };
    let regs = Registers {
        gpr: offset_of!(GuardState, gpr) as u32,
        fpr: offset_of!(GuardState, fpr) as u32,
        cr: offset_of!(GuardState, cr) as u32,
        lr: offset_of!(GuardState, lr) as u32,
        ctr: offset_of!(GuardState, ctr) as u32,
        ca: offset_of!(GuardState, ca) as u32,
        gqr: offset_of!(GuardState, gqr) as u32,
        reserve: offset_of!(GuardState, reserve) as u32,
        reserved: offset_of!(GuardState, reserved) as u32,
    };

    struct User {
        ram: *mut u8,
        state: *mut GuardState,
        pipe_buf: Vec<u8>,
        events: Vec<(u8, u32, u64, u32)>, // (kind: 0=pipe_flush, 1=load, 2=slow_store, 3=fast_store; addr; val; bytes)
    }
    impl User {
        fn flush_pipe(&mut self) {
            unsafe {
                let s = &mut *self.state;
                let start = self.pipe_buf.as_mut_ptr();
                let n = s.pipe_cur.offset_from(start) as usize;
                if n > 0 {
                    let mut sum = 0u64;
                    for &b in &self.pipe_buf[..n] {
                        sum = sum.wrapping_mul(131).wrapping_add(u64::from(b));
                    }
                    self.events.push((0, n as u32, sum, n as u32));
                    s.pipe_cur = start;
                }
            }
        }
    }

    unsafe extern "C" fn fetch_g(user: *mut c_void, pc: u64, word: *mut u32) -> bool {
        let u = unsafe { &*user.cast::<User>() };
        if !(0x8000_0000..0x8001_0000).contains(&pc) {
            return false;
        }
        let off = (pc - 0x8000_0000) as usize;
        unsafe { *word = u32::from_be_bytes(*(u.ram.add(off).cast::<[u8; 4]>())) };
        true
    }
    unsafe extern "C" fn slow_load(
        user: *mut c_void,
        _state: *mut u8,
        addr: u64,
        bytes: u32,
        _big: bool,
    ) -> SlowLoaded {
        let u = unsafe { &mut *user.cast::<User>() };
        u.flush_pipe();
        let val = match bytes {
            4 => 0x5500_0000 | (addr & 0xffff),
            8 => 0x4008_0000_0000_0000 | (addr & 0xffff),
            _ => addr & 0xff,
        };
        u.events.push((1, addr as u32, val, bytes));
        SlowLoaded { value: val, leave: false }
    }
    unsafe extern "C" fn slow_store(
        user: *mut c_void,
        _state: *mut u8,
        addr: u64,
        val: u64,
        bytes: u32,
        _big: bool,
    ) -> bool {
        let u = unsafe { &mut *user.cast::<User>() };
        u.flush_pipe();
        u.events.push((2, addr as u32, val, bytes));
        false
    }
    unsafe extern "C" fn fast_store(user: usize, addr: u64, val: u64, acc: u32) -> u64 {
        let u = unsafe { &mut *(user as *mut User) };
        let bytes = acc & 0xff;
        u.flush_pipe();
        if (addr & 0xffff_c000) == 0xcc00_8000 {
            u.events.push((3, addr as u32, val, bytes));
        } else {
            u.events.push((2, addr as u32, val, bytes));
        }
        0
    }

    let addi = |d: u32, a: u32, imm: i16| (14 << 26) | (d << 21) | (a << 16) | ((imm as u16) as u32);
    let addis = |d: u32, a: u32, imm: i16| (15 << 26) | (d << 21) | (a << 16) | ((imm as u16) as u32);
    let ori = |a: u32, s: u32, imm: u16| (24 << 26) | (s << 21) | (a << 16) | u32::from(imm);
    let adde = |d: u32, a: u32, b: u32| (31 << 26) | (d << 21) | (a << 16) | (b << 11) | (138 << 1);
    let add = |d: u32, a: u32, b: u32| (31 << 26) | (d << 21) | (a << 16) | (b << 11) | (266 << 1);
    let lwz = |d: u32, a: u32, imm: i16| (32 << 26) | (d << 21) | (a << 16) | ((imm as u16) as u32);
    let stw = |s: u32, a: u32, imm: i16| (36 << 26) | (s << 21) | (a << 16) | ((imm as u16) as u32);
    let lfd = |d: u32, a: u32, imm: i16| (50 << 26) | (d << 21) | (a << 16) | ((imm as u16) as u32);
    let stfd = |s: u32, a: u32, imm: i16| (54 << 26) | (s << 21) | (a << 16) | ((imm as u16) as u32);
    let mtctr = |s: u32| (31 << 26) | (s << 21) | (9 << 16) | (467 << 1);
    let cmpwi = |cr: u32, a: u32, imm: i16| (11 << 26) | (cr << 23) | (a << 16) | ((imm as u16) as u32);
    let beq = |rel: i16| (16 << 26) | (12 << 21) | (2 << 16) | ((rel as u16) as u32 & 0xfffc);
    let bdnz = |rel: i16| (16 << 26) | (16 << 21) | ((rel as u16) as u32 & 0xfffc);
    let blr = 0x4e80_0020u32;

    // Program at 0x8000_1000:
    // - Constant-address RAM store & load (0x8000_4200) -> tests fixed() + ABS [disp32] + Base::State dirty mark.
    // - Dirty-upper-32-bit base via addc (0xC000_2000 + 0xC000_2000 = 0x1_8000_4000) -> tests M::ZExt32 (`whole`).
    // - Negative & positive offsets around r1 (0x8000_4400) + 32+32->64 STLF (forward_guarded).
    // - Cross-block 64-bit load after 32-bit store, tested on both RAM and MMIO (r23).
    // - 5-iteration loop hitting constant pipe (0xCC00_8000), dynamic pipe (r21), faulting MMIO load (r20),
    //   and faulting MMIO store (r22), exercising Why::Fault first-fault learning + WGP flush ordering.
    let code: Vec<u32> = vec![
        // 0x1000: constant address RAM write & read at 0x8000_4200
        addis(10, 0, -0x8000i16), // r10 = 0x8000_0000
        ori(10, 10, 0x4200),      // r10 = 0x8000_4200
        stw(3, 10, 0),            // [0x8000_4200] = r3
        lwz(25, 10, 0),           // r25 = [0x8000_4200] (callee-saved)
        // 0x1010: dirty upper 32 bits in base register via adde (0xC000_2000 + 0xC000_2000 -> 0x1_8000_4000 before ZExt32!)
        adde(6, 4, 5),  // r6 = 0x8000_4000 with bit 32 = 1 in 64-bit host register!
        stw(25, 6, 16), // [0x8000_4010] = r25
        lwz(26, 6, 16), // r26 = [0x8000_4010] (callee-saved)
        // 0x101C: 32+32->64 STLF forwarding on guarded space (stw/stw/lfd) + negative offset store/load
        addis(13, 0, 0x4008), // r13 = 0x4008_0000 (3.0 as f64 high word)
        stw(13, 1, -16),      // [r1 - 16] = 0x4008_0000
        stw(7, 1, -12),       // [r1 - 12] = r7 (0)
        lfd(1, 1, -16),       // f1 = 3.0 (forwarded in forward_guarded!)
        stfd(1, 1, 32),       // [r1 + 32] = f1
        // 0x1030: cross-block stw(r23, 0) then conditional branch, then lfd(r23, 0) in next block
        // (runs on RAM when r24 == 0, or on MMIO when r24 != 0 to test faulting split load!)
        cmpwi(0, 24, 0),
        beq(8), // if r24 == 0, skip straight to RAM stw
        // r24 != 0: fall through to block with no stw, then join at lfd
        stw(13, 1, 64), // unrelated RAM store in other arm
        stw(13, 23, 0), // [r23 + 0] = 0x4008_0000 (faults if r23 is MMIO!)
        lfd(14, 23, 0), // f14 = [r23 + 0] (callee-saved; split 32+32 in forward_guarded)
        // 0x1044: 10-iteration loop with constant pipe, dynamic pipe, MMIO load, and MMIO store
        addi(14, 0, 10),
        mtctr(14),
        addi(15, 0, 0),           // accumulator
        addis(16, 0, -0x3400i16), // r16 = 0xCC00_0000
        ori(16, 16, 0x8000),      // r16 = 0xCC00_8000 (constant pipe!)
        // loop top (0x1058):
        addi(15, 15, 1),
        stw(15, 16, 0), // inline constant pipe write to 0xCC00_8000
        stw(15, 21, 0), // dynamic pipe write via r21 (faults on iter 0, then quick.pipe!)
        lwz(17, 20, 0), // dynamic MMIO load via r20 (faults on iter 0, then slow_load!)
        add(15, 15, 17),
        stw(15, 22, 0), // dynamic MMIO store via r22 (faults on iter 0, then fast_store->slow_store!)
        bdnz(-24),      // back to 0x1058
        blr,
    ];

    let run_mode = |guarded: bool, use_low: bool, cross_mmio: bool| {
        unsafe {
            let ram_guard = dragoon_guarded_new(RAM_SIZE, 0x8000_0000);
            let ram = dragoon_guarded_start(&*ram_guard);
            let low = if use_low { dragoon_guarded_low(&*ram_guard) } else { 0 };
            if use_low && cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                assert_ne!(low, 0, "expected Guarded::for_32bit to place RAM below 2 GiB on Linux x86-64");
            }
            for (i, &w) in code.iter().enumerate() {
                ram.add(0x1000 + i * 4).cast::<[u8; 4]>().write(w.to_be_bytes());
            }

            let state_sparse = dragoon_sparse_new(SPARSE_SIZE);
            let s = &mut *dragoon_sparse_start(&*state_sparse).cast::<GuardState>();
            let mut user = Box::new(User { ram, state: s, pipe_buf: vec![0u8; 64], events: vec![] });
            let pipe_start = user.pipe_buf.as_mut_ptr();
            s.pipe_cur = pipe_start;
            s.pipe_end = pipe_start.add(16); // small enough that 5 iterations also trigger buffer-full flush!

            let pipe = CapiPipe {
                mask: 0xffff_c000,
                value: 0xcc00_8000,
                cur: offset_of!(GuardState, pipe_cur) as i32,
                end: offset_of!(GuardState, pipe_end) as i32,
            };
            let dirty = Marks { table: DIRTY_OFF as i32, shift: DIRTY_SHIFT, beyond: 0 };
            let mem = PpcMemory {
                check_mask: 0xfc00_0000,
                check_value: 0x8000_0000,
                offset_mask: 0x03ff_ffff,
                load: Some(slow_load),
                store: Some(slow_store),
                fast_store: Some(fast_store),
                pipe: &pipe,
                dirty: &dirty,
                dirty_in_memory: false,
                has_msr: false,
                msr: 0,
                has_pending: false,
                pending: 0,
                guarded,
                low,
            };
            let options = Options {
                layout,
                user: (&raw mut *user).cast(),
                fetch: fetch_g,
                memory: 32 << 20,
                threads: 0,
                margin: false,
                uncounted: false,
                begin: None,
                isolated: true,
                liveness: 2,
            };

            let made = dragoon_ppc_memory_new(&options, &regs, &[estimate; 2], &mem);
            let e = &*made;
            s.table = dragoon_table(e);
            // When `low != 0`, compiled code addresses RAM via immediate displacement and must not read `s.memory`.
            s.memory = if low != 0 { std::ptr::null_mut() } else { ram };
            s.reserve = 1;
            dragoon_hook_stop(e, 0x8000_3000, 9);

            // Call 8 times so every faulting pc is learned on its first fault and steady-state calls never fault again.
            let mut regions_after_first = 0;
            let mut entered_before_last = 0;
            let mut first_out = None;
            for call in 0..8 {
                if call == 7 {
                    entered_before_last = dragoon_get_stats(e).entered;
                }
                s.pc = 0x8000_1000;
                s.next = u64::MAX;
                s.deadline = s.cycles + 100_000;
                s.lr = 0x8000_3000;
                s.gpr[1] = 0x8000_4400;
                s.gpr[3] = 0x1234_5678;
                s.gpr[4] = 0xc000_2000;
                s.gpr[5] = 0xc000_2000;
                s.gpr[7] = 0;
                s.gpr[20] = 0xcc00_4004;
                s.gpr[21] = 0xcc00_8000;
                s.gpr[22] = 0xcc00_4010;
                s.gpr[23] = if cross_mmio { 0xcc00_4020 } else { 0x8000_4300 };
                s.gpr[24] = u32::from(cross_mmio);
                let ev = dragoon_run(e, (s as *mut GuardState).cast());
                assert_eq!((ev.kind, ev.reason, s.pc), (3, 9, 0x8000_3000));
                user.flush_pipe();
                if call == 0 {
                    regions_after_first = dragoon_get_stats(e).regions;
                    let dirty_ptr = dragoon_sparse_start(&*state_sparse).add(DIRTY_OFF);
                    let dirty_slice = std::slice::from_raw_parts(dirty_ptr, 0x6000 >> DIRTY_SHIFT).to_vec();
                    let ram_snap = std::slice::from_raw_parts(ram.add(0x4000), 0x500).to_vec();
                    first_out = Some((
                        s.gpr[25],
                        s.gpr[26],
                        s.gpr[15],
                        s.fpr[1][0],
                        s.fpr[14][0],
                        ram_snap,
                        dirty_slice,
                        user.events.clone(),
                    ));
                }
            }

            let stats = dragoon_get_stats(e);
            if guarded {
                // First call faults once and recompiles careful (regions >= 3 vs 2 without guarding);
                // by the 8th call every faulting pc is unmerged so it enters compiled code just once.
                assert!(
                    regions_after_first >= 3 && stats.entered - entered_before_last == 1,
                    "expected guarded first-fault learning to stabilize (regions_after_first={}, delta_entered={})",
                    regions_after_first,
                    stats.entered - entered_before_last
                );
            }
            let out = first_out.unwrap();

            dragoon_free(made);
            dragoon_sparse_free(state_sparse);
            dragoon_guarded_free(ram_guard);
            out
        }
    };

    for cross_mmio in [false, true] {
        let base = run_mode(false, false, cross_mmio);
        let low_only = run_mode(false, true, cross_mmio);
        let guard_high = run_mode(true, false, cross_mmio);
        let guard_low = run_mode(true, true, cross_mmio);

        assert_eq!(base.0, 0x1234_5678);
        assert_eq!(base.1, 0x1234_5678);
        assert_eq!(base.3, 3.0);
        // Dirty marks must be set on written 512 B blocks (0x4000, 0x4200, 0x4400) and clear on unwritten 0x4800.
        assert_eq!(base.6[0x4000 >> 9], 1);
        assert_eq!(base.6[0x4200 >> 9], 1);
        assert_eq!(base.6[0x4400 >> 9], 1);
        assert_eq!(base.6[0x4800 >> 9], 0);

        for (label, got) in [("low_only", low_only), ("guard_high", guard_high), ("guard_low", guard_low)] {
            assert_eq!(got.0, base.0, "{label} r11 (cross_mmio={cross_mmio})");
            assert_eq!(got.1, base.1, "{label} r12 (cross_mmio={cross_mmio})");
            assert_eq!(got.2, base.2, "{label} r15 (cross_mmio={cross_mmio})");
            assert_eq!(got.3.to_bits(), base.3.to_bits(), "{label} f1 (cross_mmio={cross_mmio})");
            assert_eq!(got.4.to_bits(), base.4.to_bits(), "{label} f2 (cross_mmio={cross_mmio})");
            assert_eq!(got.5, base.5, "{label} ram (cross_mmio={cross_mmio})");
            assert_eq!(got.6, base.6, "{label} dirty (cross_mmio={cross_mmio})");
            assert_eq!(got.7, base.7, "{label} mmio/pipe events (cross_mmio={cross_mmio})");
        }
    }
}

/// The threaded C interpreter C API matches `dragoon_ppc_new` / `dragoon_ppc_memory_new` and uses no executable memory.
#[test]
fn ppc_interp_capi_matches_jit() {
    // 1. Plain 4 GiB program with hooks, precompile, helper estimate, check and flush.
    let run_plain = |use_interp: bool| {
        let space = Memory::new();
        let memory = space.0;
        let put = |at: usize, words: &[u32]| {
            for (i, w) in words.iter().enumerate() {
                unsafe { memory.byte_add(at + i * 4).cast::<u32>().write_unaligned(w.to_be()) };
            }
        };
        let bl = |from: u32, to: u32| 18 << 26 | to.wrapping_sub(from) & 0x3ff_fffc | 1;
        // li r3,5; bl 3000; bl 4000; fres f1,f2; stw r3,-4(0); sc
        put(0x1000, &[0x3860_0005, bl(0x1004, 0x3000), bl(0x1008, 0x4000), 0xec20_1030, 0x9060_fffc, 0x4400_0002]);
        // addi r3,r3,1; blr
        put(0x4000, &[0x3863_0001, 0x4e80_0020]);

        let options = Options {
            layout: LAYOUT,
            user: memory,
            fetch,
            memory: 32 << 20,
            threads: 1,
            margin: false,
            uncounted: false,
            begin: None,
            isolated: false,
            liveness: 0,
        };
        let mut s = unsafe { std::mem::zeroed::<State>() };
        (s.pc, s.next, s.deadline, s.reserve, s.memory) = (0x1000, u64::MAX, 1000, 1, memory.cast());
        s.fpr[2][0] = 4.0;
        let p = (&raw mut s).cast();
        unsafe {
            let made = if use_interp {
                dragoon_ppc_interp_new(&options, &REGISTERS, &[estimate; 2])
            } else {
                dragoon_ppc_new(&options, &REGISTERS, &[estimate; 2])
            };
            let e = &*made;
            s.table = dragoon_table(e);
            dragoon_hook_call(e, 0x3000, double, 77 as *mut c_void);
            dragoon_hook_stop(e, 0x4000, 9);
            dragoon_precompile(e, [0x1000, 0x3000].as_ptr(), 2, Some(&[0; 8]));
            dragoon_wait(e);
            let ev1 = dragoon_run(e, p);
            let mid = (s.pc, s.gpr[3], s.cycles);
            dragoon_unhook(e, 0x4000);
            let ev2 = dragoon_run(e, p);
            let end = (s.pc, s.gpr[3], s.cycles, s.fpr[1][0].to_bits());
            let stored = u32::from_be(memory.byte_add(0xffff_fffc).cast::<u32>().read_unaligned());

            #[cfg(target_os = "linux")]
            if use_interp {
                let code_addr = *s.table.add(0x1000 / 4);
                assert_ne!(code_addr, 0);
                let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
                let line = maps
                    .lines()
                    .find(|l| {
                        let Some((range, _)) = l.split_once(' ') else { return false };
                        let Some((lo, hi)) = range.split_once('-') else { return false };
                        let lo = u64::from_str_radix(lo, 16).unwrap_or(0);
                        let hi = u64::from_str_radix(hi, 16).unwrap_or(0);
                        (lo..hi).contains(&code_addr)
                    })
                    .expect("interpreter bytecode mapping found in /proc/self/maps");
                let perms = line.split_whitespace().nth(1).unwrap();
                assert!(!perms.contains('x'), "interpreter bytecode mapping must not be executable: {line}");
            }

            // Self-modifying check + flush.
            put(0x1000, &[0x3860_0006]);
            assert_eq!(dragoon_check(e, 0x1000, 4), 1);
            dragoon_flush(e);
            s.pc = 0x1000;
            let ev3 = dragoon_run(e, p);
            let after_flush = (s.pc, s.gpr[3]);
            dragoon_free(made);
            (ev1, mid, ev2, end, stored, ev3, after_flush)
        }
    };

    assert_eq!(run_plain(true), run_plain(false));

    // 2. Checked memory window with slow load/store, fast store, write-gather pipe, and dirty marks.
    #[repr(C)]
    struct PipeState {
        inner: State,
        pipe_cur: *mut u8,
        pipe_end: *mut u8,
        dirty: [u8; 0x101],
    }
    struct User {
        ram: Vec<u8>,
        events: Vec<(u8, u64, u64, u32, bool)>,
    }
    unsafe extern "C" fn fetch_u(user: *mut c_void, pc: u64, word: *mut u32) -> bool {
        let u = unsafe { &*user.cast::<User>() };
        let off = pc.wrapping_sub(0x8000_0000);
        if off + 4 > u.ram.len() as u64 {
            return false;
        }
        unsafe { *word = u32::from_be(u.ram.as_ptr().add(off as usize).cast::<u32>().read_unaligned()) };
        true
    }
    unsafe extern "C" fn slow_ld(user: *mut c_void, _: *mut u8, addr: u64, bytes: u32, big: bool) -> SlowLoaded {
        let u = unsafe { &mut *user.cast::<User>() };
        let val = 0xabcd_0000 | (addr & 0xffff);
        u.events.push((0, addr, val, bytes, big));
        SlowLoaded { value: val, leave: false }
    }
    unsafe extern "C" fn slow_st(user: *mut c_void, _: *mut u8, addr: u64, val: u64, bytes: u32, big: bool) -> bool {
        let u = unsafe { &mut *user.cast::<User>() };
        u.events.push((1, addr, val, bytes, big));
        false
    }
    unsafe extern "C" fn fast_st(user: usize, addr: u64, val: u64, acc: u32) -> u64 {
        let u = unsafe { &mut *(user as *mut User) };
        if addr == 0xcc00_4004 {
            u.events.push((2, addr, val, acc & 0xff, (acc & 0x100) != 0));
            0
        } else {
            1
        }
    }

    let run_checked = |use_interp: bool, code: Option<(u32, u32)>| {
        let mut user = Box::new(User { ram: vec![0u8; 0x1_0000], events: vec![] });
        let put = |ram: &mut [u8], at: usize, words: &[u32]| {
            for (i, w) in words.iter().enumerate() {
                ram[at + i * 4..at + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
            }
        };
        // stw r3, 0x2000(r1); lwz r4, 0(r5); stw r4, 0(r6); stw r4, 0(r7); sc
        // r1 = 0x8000_0000 (RAM), r5 = 0xcc00_1234 (slow_ld), r6 = 0xcc00_8000 (pipe), r7 = 0xcc00_4004 (fast_st)
        put(&mut user.ram, 0x1000, &[0x9061_2000, 0x8085_0000, 0x9086_0000, 0x9087_0000, 0x4400_0002]);
        let mut pipe_buf = [0u8; 64];
        let mut st = unsafe { std::mem::zeroed::<PipeState>() };
        st.inner.pc = 0x8000_1000;
        st.inner.next = u64::MAX;
        st.inner.deadline = 1000;
        st.inner.reserve = 1;
        st.inner.memory = user.ram.as_mut_ptr();
        st.inner.gpr[1] = 0x8000_0000;
        st.inner.gpr[3] = 0x1122_3344;
        st.inner.gpr[5] = 0xcc00_1234;
        st.inner.gpr[6] = 0xcc00_8000;
        st.inner.gpr[7] = 0xcc00_4004;
        st.pipe_cur = pipe_buf.as_mut_ptr();
        st.pipe_end = unsafe { pipe_buf.as_mut_ptr().add(32) };

        let pipe = CapiPipe {
            mask: 0xffff_f000,
            value: 0xcc00_8000,
            cur: offset_of!(PipeState, pipe_cur) as i32,
            end: offset_of!(PipeState, pipe_end) as i32,
        };
        let dirty = Marks { table: offset_of!(PipeState, dirty) as i32, shift: 8, beyond: 7 };
        let mem = PpcMemory {
            check_mask: 0xffff_0000,
            check_value: 0x8000_0000,
            offset_mask: 0x0000_ffff,
            load: Some(slow_ld),
            store: Some(slow_st),
            fast_store: Some(fast_st),
            pipe: &pipe,
            dirty: &dirty,
            dirty_in_memory: false,
            has_msr: false,
            msr: 0,
            has_pending: false,
            pending: 0,
            guarded: false,
            low: 0,
        };
        let options = Options {
            layout: LAYOUT,
            user: (&raw mut *user).cast(),
            fetch: fetch_u,
            memory: 32 << 20,
            threads: 0,
            margin: false,
            uncounted: false,
            begin: None,
            isolated: true,
            liveness: 0,
        };
        unsafe {
            let made = if use_interp {
                let (link_start, link_count) = code.unwrap_or_default();
                let extra = InterpOptions {
                    fast_window: std::ptr::null(),
                    chains: std::ptr::null(),
                    chain_count: 0,
                    link_start,
                    link_count,
                };
                dragoon_ppc_interp_memory_new_ex(&options, &REGISTERS, &[estimate; 2], &mem, &extra)
            } else {
                dragoon_ppc_memory_new(&options, &REGISTERS, &[estimate; 2], &mem)
            };
            let e = &*made;
            st.inner.table = dragoon_table(e);
            let ev = dragoon_run(e, (&raw mut st).cast());
            dragoon_free(made);
            let pipe_written = st.pipe_cur as usize - pipe_buf.as_ptr() as usize;
            (
                ev,
                st.inner.pc,
                st.inner.cycles,
                st.inner.gpr[4],
                user.ram[0x2000..0x2004].to_vec(),
                st.dirty[0x20],
                st.dirty[0x21],
                pipe_written,
                pipe_buf[..pipe_written].to_vec(),
                user.events,
            )
        }
    };

    let all = run_checked(false, None);
    assert_eq!(run_checked(true, None), all);
    // 3. The same with entries for the guest's code only, and with none where it is.
    assert_eq!(run_checked(true, Some((0x8000_0000, 0x4000))), all);
    let (event, pc, _, r4, ..) = run_checked(true, Some((0x8000_2000, 0x2000)));
    assert_eq!((event, pc, r4), (Happened { kind: 2, reason: 0 }, 0x8000_1000, 0));
}
