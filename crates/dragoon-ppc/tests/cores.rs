//! Several cores on threads of their own, with the same memory, compiled code and links.

#![allow(unsafe_code)]

mod espresso;

use dragoon_ir::{Live, Shape};
use dragoon_testing::{How, Linking, Mode};
use espresso::*;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::*};
use std::sync::{Mutex, RwLock, RwLockWriteGuard, TryLockError};
use std::time::Duration;

const PLAN: Plan = Plan { bits: 20, start: 0 };
const FUNCTION: u32 = 0x2000;
const WRITER: u32 = 0x1000;
const READER: u32 = 0x3000;
const CYCLES: u64 = 20_000_000;
/// How far a core may be ahead of the slowest one.
const AHEAD: u64 = 10_000;
/// How often all regions are taken away.
const EVICTIONS: u64 = 500;

fn addi(d: u32, a: u32, x: u32) -> u32 {
    14 << 26 | d << 21 | a << 16 | x
}

fn stw(s: u32, offset: u32, a: u32) -> u32 {
    36 << 26 | s << 21 | a << 16 | offset
}

fn b(from: u32, to: u32, link: u32) -> u32 {
    18 << 26 | to.wrapping_sub(from) & 0x3ff_fffc | link
}

fn code(w: &mut Window) {
    let mut put = |at: u32, words: &[u32]| {
        for (i, x) in words.iter().enumerate() {
            w.bytes()[at as usize + i * 4..][..4].copy_from_slice(&x.to_be_bytes());
        }
    };
    let compare = |x: u32, y: u32| 31 << 26 | x << 16 | y << 11 | 32 << 1;
    let blr = 19 << 26 | 20 << 21 | 16 << 1;
    // r3 = 0, but the writer changes this number again and again.
    put(FUNCTION, &[addi(3, 0, 0), blr]);
    // It counts up in r6, which has the function's first instruction, calls it, and notes if it did not get the new number.
    // One check covers the second and third store to the function's page. The one in between is to a slow device, so there
    // is time for the others to compile the function meanwhile.
    put(
        WRITER,
        &[
            addi(6, 6, 1),
            stw(6, 8, 7),
            stw(6, 12, 7),
            stw(6, 0, 12),
            stw(6, 0, 7),
            // A call through a register, so that this region has no code from the page that changes.
            31 << 26 | 7 << 21 | 9 << 16 | 467 << 1,
            19 << 26 | 20 << 21 | 528 << 1 | 1,
            21 << 26 | 6 << 21 | 5 << 16 | 16 << 6 | 31 << 1,
            compare(3, 5),
            16 << 26 | 12 << 21 | 2 << 16 | 8,
            stw(6, 0, 8),
            // Then it gives the others some time.
            addi(4, 0, 3000),
            31 << 26 | 4 << 21 | 9 << 16 | 467 << 1,
            16 << 26 | 16 << 21,
            b(WRITER + 56, WRITER, 0),
        ],
    );
    // The others call the function too, and note if the number goes down.
    put(
        READER,
        &[
            24 << 26 | 3 << 21 | 4 << 16,
            b(READER + 4, FUNCTION, 1),
            compare(3, 4),
            16 << 26 | 4 << 21 | 8,
            stw(3, 0, 8),
            addi(5, 5, 1),
            stw(5, 4, 8),
            b(READER + 28, READER, 0),
        ],
    );
}

/// What the cores have in common.
struct Shared<'a> {
    jit: Mutex<Jit>,
    /// Cores hold this for reading while they are in compiled code.
    inside: RwLock<()>,
    stops: Vec<&'a AtomicU8>,
    /// How far each core is.
    cycles: [AtomicU64; 4],
    /// How often a core stayed in compiled code for at least a whole call.
    calls: AtomicU64,
}

impl Shared<'_> {
    /// How far the slowest core is.
    fn least(&self) -> u64 {
        self.cycles.iter().map(|c| c.load(Relaxed)).min().unwrap()
    }

    /// Waits until every core is out of compiled code, and keeps them out.
    fn alone(&self) -> RwLockWriteGuard<'_, ()> {
        loop {
            self.stops.iter().for_each(|s| s.store(1, Relaxed));
            match self.inside.try_write() {
                Ok(guard) => return guard,
                Err(TryLockError::WouldBlock) => std::thread::yield_now(),
                Err(e) => panic!("{e}"),
            }
        }
    }
}

fn run(core: usize, s: &mut State, all: &Shared) {
    let _gone = Gone(&all.cycles[core]);
    let mut careful = false;
    while s.cycles <= CYCLES {
        // The cores stay close together. Otherwise some would be done before others have started.
        all.cycles[core].store(s.cycles, Relaxed);
        s.deadline = loop {
            let deadline = CYCLES.min(all.least().saturating_add(AHEAD));
            if s.cycles <= deadline {
                break deadline;
            }
            std::thread::yield_now();
        };
        let inside = all.inside.read().unwrap();
        let found = all.jit.lock().unwrap().find(s, careful);
        let Ok(region) = found else {
            // Some core may have looked at the page's entry before it was protected, and store later.
            drop(inside);
            let _alone = all.alone();
            all.jit.lock().unwrap().fresh.clear();
            continue;
        };
        let region = region.unwrap();
        careful = false;
        let calls = s.gpr[5];
        let next = unsafe { Jit::enter(s, region) };
        if core > 0 && s.gpr[5] >= calls + 2 {
            // Code does not change while this core is inside. So a call that began and ended there got the current number.
            assert_eq!(s.gpr[3], s.load(FUNCTION, 4) as u32 & 0xffff, "core {core} ran old code");
            all.calls.fetch_add(1, Relaxed);
        }
        match next {
            Next::Enter => {
                s.stop.store(0, Relaxed);
                continue;
            }
            Next::Careful => {
                careful = true;
                continue;
            }
            Next::Stop => continue,
            Next::Reformat => unreachable!(),
            Next::Step => drop(inside),
        }
        // This may change code, so everybody has to leave it first.
        let alone = all.alone();
        s.step();
        all.jit.lock().unwrap().forget(s);
        drop(alone);
    }
    s.deadline = CYCLES;
}

/// A core that does not run any more, for whatever reason, does not hold up the others.
struct Gone<'a>(&'a AtomicU64);

impl Drop for Gone<'_> {
    fn drop(&mut self) {
        self.0.store(u64::MAX, Relaxed);
    }
}

const MODE: Mode = Mode {
    shape: Shape { size: 99, follow: true, live: Live::Loops, inline: 20, entries: true, join_entries: true },
    merge: true,
    guard: false,
    polls: Some(1.0),
    link: Linking::Patch,
    how: X64,
};

fn cores(how: How, link: Linking) {
    let (mut together, mut alone) = (Window::new(PLAN), Window::new(PLAN));
    code(&mut together);
    code(&mut alone);
    let core = |w: &mut Window, i: u32| {
        let mut s = w.core();
        (s.pc, s.deadline) = (if i == 0 { WRITER } else { READER }.into(), CYCLES);
        (s.gpr[6], s.gpr[7], s.gpr[8]) = (addi(3, 0, 0), FUNCTION, 0x1_0000 * (i + 1));
        (s.gpr[12], s.device) = ((1 << PLAN.bits) - 0x1000, Duration::from_micros(20));
        s
    };
    let mut got: Vec<_> = (0..4).map(|i| core(&mut together, i)).collect();
    let stops = got.iter().map(|s| unsafe { AtomicU8::from_ptr(s.stop.as_ptr()) }).collect();
    let mut jit = Jit::new(Mode { how, link, ..MODE }, PLAN, WRITER..READER + 0x1000);
    jit.several = true;
    let jit = Mutex::new(jit);
    let all = Shared { jit, inside: RwLock::new(()), stops, cycles: Default::default(), calls: 0.into() };
    let other = together.core();
    std::thread::scope(|scope| {
        // Takes regions away, and asks for stops, while the cores run.
        scope.spawn(|| {
            for i in 0..EVICTIONS {
                while all.least() < CYCLES / EVICTIONS * i {
                    std::thread::sleep(Duration::from_micros(20));
                }
                all.stops[i as usize % 4].store(1, Relaxed);
                all.jit.lock().unwrap().evict(&other);
            }
        });
        let cores: Vec<_> = got
            .iter_mut()
            .zip(0..)
            .map(|(s, i)| {
                scope.spawn({
                    let all = &all;
                    move || run(i, s, all)
                })
            })
            .collect();
        cores.into_iter().for_each(|c| c.join().unwrap());
        let jit = all.jit.lock().unwrap();
        let (regions, changed, calls) = (jit.totals.regions, jit.changed, all.calls.load(Relaxed));
        println!("{regions} regions compiled, {changed} stores to code, {calls} stays with calls");
        assert!(changed > 1000 && calls > 1000);
    });
    for (i, got) in got.iter_mut().enumerate() {
        let mut want = core(&mut alone, i as u32);
        want.interpret();
        if i > 0 {
            // Which number a reader saw last depends on the others.
            (want.gpr[3], want.gpr[4], want.cr[0]) = (got.gpr[3], got.gpr[4], got.cr[0]);
            assert!(got.gpr[3] > 0);
        }
        got.compare(&want, &format_args!("core {i}"));
        assert!(got.load(got.gpr[8], 4) == 0, "core {i} ran old code");
    }
    together.compare(&mut alone, &"together");
}

/// All cores count in the same place, with reserved loads and stores. No count may get lost.
fn counts(how: How) {
    const TIMES: u32 = 300_000;
    let mut w = Window::new(PLAN);
    let bne = |by: u32| 16 << 26 | 4 << 21 | 2 << 16 | by & 0xfffc;
    let code = [
        31 << 26 | 9 << 21 | 10 << 11 | 20 << 1,
        addi(9, 9, 1),
        31 << 26 | 9 << 21 | 10 << 11 | 150 << 1 | 1,
        bne(12u32.wrapping_neg()),
        16 << 26 | 16 << 21 | 16u32.wrapping_neg() & 0xfffc,
        19 << 26 | 20 << 21 | 16 << 1,
    ];
    for (i, x) in code.iter().enumerate() {
        w.bytes()[WRITER as usize + i * 4..][..4].copy_from_slice(&u32::to_be_bytes(*x));
    }
    let mut mode = Mode { how, ..MODE };
    // Where the state is written back in every round, there is more time between the two.
    mode.shape.live = Live::Nowhere;
    let jit = Mutex::new(Jit::new(mode, PLAN, WRITER..WRITER + 0x100));
    let mut cores: Vec<_> = (0..4).map(|_| w.core()).collect();
    std::thread::scope(|scope| {
        for s in &mut cores {
            (s.pc, s.gpr[10], s.ctr) = (WRITER.into(), 0x8000, TIMES);
            let jit = &jit;
            scope.spawn(move || {
                while s.pc != HALT {
                    let region = jit.lock().unwrap().find(s, false).unwrap().unwrap();
                    assert!(matches!(unsafe { Jit::enter(s, region) }, Next::Enter));
                }
            });
        }
    });
    assert_eq!(cores[0].load(0x8000, 4), u64::from(TIMES) * 4);
}

const X64: How = How::X64(dragoon_x64::Tuning { thorough_registers: false });
const CRANELIFT: How = How::Cranelift(dragoon_cranelift::Tuning { optimize: false, thorough_registers: false });
const INTERP: How =
    How::Interp(dragoon_interp::Tuning { pinned: [Some(dragoon_ir::guest::Reg(1)), Some(dragoon_ir::guest::Reg(3))] });

#[test]
fn x64() {
    cores(X64, Linking::Patch);
    cores(X64, Linking::Calls);
}

#[test]
fn cranelift() {
    cores(CRANELIFT, Linking::Patch);
}

#[test]
fn interp() {
    cores(INTERP, Linking::Patch);
    cores(INTERP, Linking::Calls);
}

#[test]
fn x64_counts() {
    counts(X64);
}

#[test]
fn cranelift_counts() {
    counts(CRANELIFT);
}

#[test]
fn interp_counts() {
    counts(INTERP);
}
