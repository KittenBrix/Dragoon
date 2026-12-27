//! Random PowerPC programs: compiled code against the interpreter.

#![allow(unsafe_code)]

mod espresso;

use dragoon_cranelift::Tuning;
use dragoon_ir::{Live, Shape};
use dragoon_testing::{How, Linking, Mode, Rng};
use espresso::programs::*;
use espresso::*;
use std::sync::atomic::Ordering::Relaxed;

const PLAN: Plan = Plan { bits: 16, start: 0 };

fn programs(how: How, seeds: std::ops::Range<u64>) {
    let [mut first, mut left, mut right] = std::array::from_fn(|_| Window::new(PLAN));
    let (mut start, mut want, mut got) = (first.core(), left.core(), right.core());
    let (mut entered, mut stepped, mut failed, mut changed, mut stopped, mut formats) = (0, 0, 0, 0, 0, 0);
    for seed in seeds {
        let mut rng = Rng(seed);
        let end = begin(&mut rng, &mut first, &mut start);
        let some = 1 + rng.below32(12) as usize;
        for (i, (size, inline, live, merge, link)) in [
            (1, 0, Live::Everywhere, false, Linking::Never),
            (some, 9, Live::Everywhere, true, Linking::Never),
            (some, 0, Live::Nowhere, false, Linking::Patch),
            (some, 20, Live::Loops, true, Linking::Patch),
            (99, 20, Live::Nowhere, true, Linking::Table),
            (99, 0, Live::Nowhere, true, Linking::Table),
            (99, 9, Live::Nowhere, true, Linking::Never),
            (200, 20, Live::Loops, false, Linking::Patch),
            (some, 0, Live::Loops, true, Linking::Calls),
            (200, 3, Live::Nowhere, true, Linking::Calls),
        ]
        .into_iter()
        .enumerate()
        {
            let shape = Shape {
                size,
                follow: i != 4,
                live,
                inline,
                entries: (seed + i as u64).is_multiple_of(2),
                join_entries: (seed / 2 + i as u64).is_multiple_of(2),
            };
            left.copy(&mut first);
            right.copy(&mut first);
            want.copy(&start);
            got.copy(&start);
            let polls = merge.then_some(1.0);
            let mut jit = Jit::new(Mode { shape, merge, guard: false, polls, link, how }, PLAN, START..end);
            let mut rng = Rng(seed ^ 77);
            for stop in 0..10 {
                let deadline = want.cycles + u64::from(rng.below32(200));
                (want.deadline, got.deadline) = (deadline, deadline);
                go_on(&mut rng, [&mut want, &mut got], end);
                got.stop.store(u8::from(rng.below32(3) == 0), Relaxed);
                want.interpret();
                jit.run(&mut got);
                let what = format_args!("seed {seed}, stop {stop}, {shape:?}, merge {merge}, link {link:?}");
                got.compare(&want, &what);
                right.compare(&mut left, &what);
                if jit.changed > 200 {
                    // It changes its code all the time. More of the same only takes long to compile.
                    break;
                }
            }
            entered += jit.totals.entered;
            stepped += jit.totals.stepped;
            failed += jit.totals.failed;
            changed += jit.changed;
            stopped += jit.stopped;
            formats += jit.formats.values().sum::<u32>();
        }
    }
    println!(
        "{entered} regions entered, {stepped} instructions interpreted, {failed} merged checks failed, \
         {changed} stores changed code, {stopped} stops, {formats} other formats"
    );
    assert!(failed > 100 && changed > 100 && stopped > 100 && formats > 100);
}

#[test]
fn cranelift_plain() {
    programs(How::Cranelift(Tuning { optimize: false, thorough_registers: false }), 0..100);
}

#[test]
fn cranelift_optimized() {
    programs(How::Cranelift(Tuning { optimize: true, thorough_registers: true }), 100..200);
}

#[test]
fn x64_quick() {
    programs(How::X64(dragoon_x64::Tuning { thorough_registers: false }), 200..400);
}

#[test]
fn x64_thorough() {
    programs(How::X64(dragoon_x64::Tuning { thorough_registers: true }), 400..600);
}

#[test]
fn interp_plain() {
    programs(How::Interp(dragoon_interp::Tuning::default()), 600..750);
}

#[test]
fn interp_pinned() {
    use dragoon_ir::guest::Reg;
    programs(How::Interp(dragoon_interp::Tuning { pinned: [Some(Reg(1)), Some(Reg(3))] }), 750..900);
}

#[test]
fn icbi_stops() {
    let f = dragoon_ppc::lift(
        &PLAN.guest(),
        &|pc| Some(if pc == 0x1000 { 0x7c00_1fac } else { 0x4e80_0020 }),
        &dragoon_ir::Around::NONE,
        None,
        0x1000,
        Shape { entries: false, ..Shape::BEST },
    );
    assert!(matches!(
        f.blocks[0].term,
        dragoon_ir::ir::Term::Leave(dragoon_ir::ir::Leave::Stop(dragoon_ppc::INTERPRET), _)
    ));
}

#[test]
fn cross_block_single_flow_boundaries() {
    let mode = Mode {
        shape: Shape { join_entries: false, ..Shape::BEST },
        merge: true,
        guard: false,
        polls: None,
        link: Linking::Patch,
        how: How::X64(dragoon_x64::Tuning { thorough_registers: false }),
    };
    let (mut left, mut right) = (Window::new(PLAN), Window::new(PLAN));
    let (mut want, mut got) = (left.core(), right.core());
    // Double value with odd f32 LSB and bit 27 set (`1 + 2^-23 + 2^-25`): `factor()` rounds it up to `1 + 2^-23 + 2^-24`,
    // which rounds to `1 + 2^-22`, whereas skipping `factor()` rounds down to `1 + 2^-23`.
    let dbl: u64 = 0x3ff0_0000_2800_0000;
    let one: u64 = 1.0f64.to_bits();
    let put = |w: &mut espresso::State, at: u32, words: &[u32]| {
        for (i, &word) in words.iter().enumerate() {
            w.store(at + i as u32 * 4, 4, word.into());
        }
    };
    // 1. Diamond join: r3 == 0 loads double into f1 (`lfd`), r3 != 0 computes single (`fadds`), then join does `fmuls f4, f2, f1`.
    let diamond = [
        0x2c03_0000, // cmpwi r3, 0
        0x4182_000c, // beq +12 (lfd)
        0xec22_182a, // fadds f1, f2, f3
        0x4800_0008, // b +8 (join)
        0xc824_0000, // lfd f1, 0(r4)
        0xec82_0072, // fmuls f4, f2, f1
        0x4e80_0020, // blr
    ];
    // 2. Multi-entry region: `sc` at START+0x40 makes START+0x44 a region entry whose backedge writes single f1.
    let loop_entry = [
        0x4400_0002, // sc (Unknown -> makes +4 an entry)
        0xec82_0072, // fmuls f4, f2, f1   <-- region entry & loop header
        0xec22_182a, // fadds f1, f2, f3
        0x4200_fff8, // bdnz -8
        0x4e80_0020, // blr
    ];
    for s in [&mut want, &mut got] {
        put(s, START, &diamond);
        put(s, START + 0x40, &loop_entry);
        s.store(0x4000, 8, dbl);
    }
    let mut jit = Jit::new(mode, PLAN, START..START + 0x80);
    let want_f4 = f64::from(f32::from_bits(0x3f80_0002)).to_bits();
    // Run diamond with r3 = 0 (lfd double path).
    for s in [&mut want, &mut got] {
        (s.pc, s.lr, s.gpr[3], s.gpr[4], s.deadline) = (START.into(), HALT as u32, 0, 0x4000, 1000);
        (s.fpr[2], s.fpr[3]) = ([one; 2], [one; 2]);
    }
    want.interpret();
    jit.run(&mut got);
    assert_eq!(jit.totals.stepped, 0);
    assert_eq!(got.fpr[4][0], want_f4);
    got.compare(&want, &"diamond double path");

    // Compile multi-entry region at START+0x40, then enter directly at START+0x44 with double f1.
    for s in [&mut want, &mut got] {
        (s.pc, s.lr, s.ctr, s.deadline) = ((START + 0x40).into(), HALT as u32, 2, 1000);
        (s.fpr[1], s.fpr[2], s.fpr[3]) = ([dbl; 2], [one; 2], [one; 2]);
    }
    want.interpret();
    jit.run(&mut got);
    got.compare(&want, &"multi-entry region entry 0");

    let stepped = jit.totals.stepped;
    for s in [&mut want, &mut got] {
        (s.pc, s.lr, s.ctr, s.deadline) = ((START + 0x44).into(), HALT as u32, 1, 1000);
        (s.fpr[1], s.fpr[2], s.fpr[3]) = ([dbl; 2], [one; 2], [one; 2]);
    }
    want.interpret();
    jit.run(&mut got);
    assert_eq!(jit.totals.stepped, stepped);
    assert_eq!(got.fpr[4][0], want_f4);
    got.compare(&want, &"multi-entry region entry 1 with double");
}

#[test]
fn liveness_contracts_and_edge_cases() {
    use dragoon_ir::guest::Reg;
    use dragoon_ir::ir::{Leave, Term};
    use dragoon_ir::verify::verify;
    use dragoon_ppc::{CA, CR, CTR, DEAD_AT_CALL, DEAD_AT_RETURN, LR, Liveness, PS0, lift, lift_with};

    let addi = |d: u32, a: u32, simm: i16| (14 << 26) | (d << 21) | (a << 16) | (simm as u16 as u32);
    let addic = |d: u32, a: u32, simm: i16| (12 << 26) | (d << 21) | (a << 16) | (simm as u16 as u32);
    let cmpwi = |field: u32, a: u32, simm: i16| (11 << 26) | (field << 23) | (a << 16) | (simm as u16 as u32);
    let lwz = |d: u32, a: u32, simm: i16| (32 << 26) | (d << 21) | (a << 16) | (simm as u16 as u32);
    let stw = |s: u32, a: u32, simm: i16| (36 << 26) | (s << 21) | (a << 16) | (simm as u16 as u32);
    let lfs = |d: u32, a: u32, simm: i16| (48 << 26) | (d << 21) | (a << 16) | (simm as u16 as u32);
    let rlwimi = |a: u32, s: u32, sh: u32, mb: u32, me: u32| {
        (20 << 26) | (s << 21) | (a << 16) | (sh << 11) | (mb << 6) | (me << 1)
    };
    let mtctr = |s: u32| (31 << 26) | (s << 21) | (9 << 16) | (467 << 1);
    let mtmsr = |s: u32| (31 << 26) | (s << 21) | (146 << 1);
    let b = |rel: i32| (18 << 26) | ((rel as u32) & 0x03ff_fffc);
    let bl = |rel: i32| b(rel) | 1;
    let beq = |rel: i32| (16 << 26) | (12 << 21) | (2 << 16) | ((rel as u32) & 0xfffc);
    let blr = 0x4e80_0020u32;
    let sc = 0x4400_0002u32;

    let g = PLAN.guest();
    let regs_in_leave = |f: &dragoon_ir::Function, want_leave: fn(Leave) -> bool| -> u128 {
        let mut mask = 0u128;
        let mut found = false;
        for blk in &f.blocks {
            if let Term::Leave(how, snap) = blk.term
                && want_leave(how)
            {
                found = true;
                for &(Reg(r), _) in f.snap(snap).1 {
                    mask |= 1u128 << r;
                }
            }
        }
        assert!(found, "expected matching Leave terminator");
        mask
    };
    fn fetch_slice<'a>(base: u32, code: &'a [u32]) -> impl Fn(u32) -> Option<u32> + 'a {
        move |pc: u32| pc.checked_sub(base).filter(|d| d % 4 == 0).and_then(|d| code.get((d / 4) as usize).copied())
    }
    let shape = Shape { inline: 0, entries: false, ..Shape::BEST };

    // 1. Default `lift` is Exact (`partial_exits == false`) and writes back every dirty register on return.
    let ret_code = [
        addi(0, 0, 1),    // r0  (dead at return)
        addi(3, 0, 3),    // r3  (live: return value)
        addi(4, 0, 4),    // r4  (live: return value)
        addi(5, 0, 5),    // r5  (dead at return)
        addi(14, 0, 14),  // r14 (live: callee-saved)
        addic(15, 14, 1), // r15 (live) + CA (dead)
        mtctr(3),         // CTR (dead)
        cmpwi(0, 3, 0),   // CR0 (dead)
        cmpwi(1, 3, 0),   // CR1 (dead at return)
        cmpwi(2, 3, 0),   // CR2 (live: callee-saved)
        lfs(0, 1, 0),     // f0  (dead)
        lfs(1, 1, 0),     // f1  (live: float return)
        lfs(2, 1, 0),     // f2  (dead)
        lfs(14, 1, 0),    // f14 (live: callee-saved)
        blr,
    ];
    let exact = lift(&g, &fetch_slice(0x1000, &ret_code), &dragoon_ir::Around::NONE, None, 0x1000, shape);
    assert!(!exact.partial_exits);
    verify(&g, &exact).unwrap();
    let exact_ret = regs_in_leave(&exact, |h| h == Leave::Return);
    assert_ne!(exact_ret & (1 << 0), 0);
    assert_ne!(exact_ret & (1 << 5), 0);

    // 2. `Liveness::Calling` at Return omits DEAD_AT_RETURN and retains every return/callee-saved register.
    let calling_ret_fn = lift_with(
        &g,
        &fetch_slice(0x1000, &ret_code),
        &dragoon_ir::Around::NONE,
        None,
        0x1000,
        shape,
        Liveness::Calling,
    );
    assert!(calling_ret_fn.partial_exits);
    verify(&g, &calling_ret_fn).unwrap();
    let live_ret = regs_in_leave(&calling_ret_fn, |h| h == Leave::Return);
    assert_eq!(live_ret & DEAD_AT_RETURN, 0, "dead-at-return registers must be omitted");
    for keep in [3u16, 4, 14, 15, CR + 2, PS0 + 1, PS0 + 33, PS0 + 14, PS0 + 46] {
        assert_ne!(live_ret & (1u128 << keep), 0, "register {keep} must remain live at return");
    }

    // 3. `Liveness::Calling` at Call omits DEAD_AT_CALL and retains all arguments, varargs CR1, LR, and callee-saved regs.
    let call_code = [
        addi(0, 0, 1),    // r0  (dead at call)
        addi(3, 0, 3),    // r3  (live: arg)
        addi(10, 0, 10),  // r10 (live: arg)
        addi(14, 0, 14),  // r14 (live: callee-saved)
        addic(11, 0, 11), // r11 (live) + CA (dead)
        mtctr(3),         // CTR (dead)
        cmpwi(0, 3, 0),   // CR0 (dead)
        cmpwi(1, 3, 0),   // CR1 (live: varargs float indicator)
        cmpwi(2, 3, 0),   // CR2 (live: callee-saved)
        lfs(0, 1, 0),     // f0  (dead)
        lfs(8, 1, 0),     // f8  (live: float arg)
        lfs(9, 1, 0),     // f9  (dead)
        bl(0x100),        // call normal function at 0x1130
        blr,
    ];
    let fetch_with_target = |target_insn: Option<u32>| {
        move |pc: u32| {
            if pc == 0x1130 {
                return target_insn;
            }
            pc.checked_sub(0x1000).filter(|d| d % 4 == 0).and_then(|d| call_code.get((d / 4) as usize).copied())
        }
    };
    let normal_call = lift_with(
        &g,
        &fetch_with_target(Some(addi(3, 3, 1))),
        &dragoon_ir::Around::NONE,
        None,
        0x1000,
        shape,
        Liveness::Calling,
    );
    verify(&g, &normal_call).unwrap();
    let live_call = regs_in_leave(&normal_call, |h| matches!(h, Leave::Call(_)));
    assert_eq!(live_call & DEAD_AT_CALL, 0, "dead-at-call registers must be omitted for normal calls");
    for keep in [3u16, 10, 11, 14, CR + 1, CR + 2, LR, PS0 + 8, PS0 + 40] {
        assert_ne!(live_call & (1u128 << keep), 0, "register {keep} must remain live at call");
    }

    // 4. Exotic call targets (hooked/unfetched, unknown instruction, or r11-based register-save helper) keep all regs live.
    for (label, target) in
        [("hooked/unfetched", None), ("unknown instruction", Some(sc)), ("r11 save helper", Some(stw(14, 11, -72)))]
    {
        let f = lift_with(
            &g,
            &fetch_with_target(target),
            &dragoon_ir::Around::NONE,
            None,
            0x1000,
            shape,
            Liveness::Calling,
        );
        verify(&g, &f).unwrap();
        let live_exotic = regs_in_leave(&f, |h| matches!(h, Leave::Call(_)));
        for reg in [0u16, CA, CTR, CR, PS0, PS0 + 9] {
            assert_ne!(live_exotic & (1u128 << reg), 0, "{label}: register {reg} must stay live");
        }
    }

    // 5. Conditional write is NOT treated as certain; `rlwimi` keeps its destination live; `mtmsr` keeps all live.
    let cond_code = [
        addi(5, 0, 10), // r5 = 10
        lwz(6, 1, 0),   // exit s0: r5 MUST be listed (not killed by conditional write below)
        cmpwi(0, 3, 0), // if r3 == 0 skip r5 = 99
        beq(8),         // -> blr
        addi(5, 0, 99), // conditional write to r5
        blr,
    ];
    let cond_fn = lift_with(
        &g,
        &fetch_slice(0x1000, &cond_code),
        &dragoon_ir::Around::NONE,
        None,
        0x1000,
        Shape { live: Live::Nowhere, entries: false, ..Shape::BEST },
        Liveness::Region,
    );
    verify(&g, &cond_fn).unwrap();
    let s0 = cond_fn.blocks[0].insts.iter().find_map(|&v| cond_fn.inst(v).op.exit()).expect("load has exit");
    assert!(cond_fn.snap(s0).1.iter().any(|&(r, _)| r == Reg(5)), "conditional write must not kill r5 at earlier exit");

    // Conditional branch where only one path overwrites r5, and join exits with Return (Liveness::Region keeps r5 live).
    let cond_call_out = [
        addi(5, 0, 10),
        cmpwi(0, 3, 0),
        beq(8), // not-taken overwrites r5; taken jumps out of region at 0x1010 where r5 is read!
        addi(5, 0, 99),
        blr,
    ];
    let cond_join_fn = lift_with(
        &g,
        &|pc| {
            pc.checked_sub(0x1000)
                .filter(|d| d % 4 == 0 && *d < 16)
                .and_then(|d| cond_call_out.get((d / 4) as usize).copied())
        },
        &dragoon_ir::Around::NONE,
        None,
        0x1000,
        Shape { live: Live::Nowhere, entries: false, ..Shape::BEST },
        Liveness::Region,
    );
    verify(&g, &cond_join_fn).unwrap();
    // Execute conditional write on real x64 compiled code for both arms!
    let mode = Mode {
        shape: Shape { live: Live::Nowhere, entries: false, ..Shape::BEST },
        merge: true,
        guard: false,
        polls: None,
        link: Linking::Patch,
        how: How::X64(dragoon_x64::Tuning { thorough_registers: false }),
    };
    let (mut left, mut right) = (Window::new(PLAN), Window::new(PLAN));
    let (mut want, mut got) = (left.core(), right.core());
    let rlwimi_prog = [
        addi(5, 0, 0x1234),
        cmpwi(0, 3, 0),
        beq(8),
        addi(5, 5, 0x0100),
        rlwimi(5, 4, 0, 24, 31), // keeps upper 24 bits of r5, replaces low 8 bits with r4
        blr,
    ];
    for s in [&mut want, &mut got] {
        for (i, &w) in rlwimi_prog.iter().enumerate() {
            s.store(START + i as u32 * 4, 4, w.into());
        }
        for (i, &w) in cond_code.iter().enumerate() {
            s.store(START + 0x40 + i as u32 * 4, 4, w.into());
        }
    }
    let mut jit = Jit::new(mode, PLAN, START..START + 0x80);
    jit.liveness = Liveness::Region;
    for (pc, r3, r4) in [(START, 0, 0xab), (START, 1, 0xcd), (START + 0x40, 0, 0), (START + 0x40, 1, 0)] {
        for s in [&mut want, &mut got] {
            (s.pc, s.lr, s.gpr[1], s.gpr[3], s.gpr[4], s.deadline) = (pc.into(), HALT as u32, 0x4000, r3, r4, 1000);
        }
        want.interpret();
        jit.run(&mut got);
        got.compare(&want, &format_args!("liveness pc={pc:#x} r3={r3}"));
    }

    // 6. `mtmsr` keeps all registers live (cannot omit r5 before `mtmsr` even if overwritten after).
    let g_msr = dragoon_ppc::guest_with_msr(
        dragoon_ppc::Offsets {
            gpr: 0,
            fpr: 128,
            cr: 640,
            lr: 704,
            ctr: 708,
            ca: 712,
            gqr: 716,
            reserve: 748,
            reserved: 752,
        },
        g.spaces[0].clone(),
        756,
        Some(760),
    );
    let msr_code = [addi(5, 0, 77), mtmsr(3), addi(5, 0, 88), blr];
    let msr_fn = lift_with(
        &g_msr,
        &fetch_slice(0x1000, &msr_code),
        &dragoon_ir::Around::NONE,
        None,
        0x1000,
        shape,
        Liveness::Region,
    );
    verify(&g_msr, &msr_fn).unwrap();
    let msr_stop = regs_in_leave(&msr_fn, |h| h == Leave::Stop(dragoon_ppc::INTERPRET));
    assert_ne!(msr_stop & (1 << 5), 0, "mtmsr must keep dirty r5 live before stopping");
}

#[test]
fn liveness_random_programs() {
    let [mut first, mut left, mut right] = std::array::from_fn(|_| Window::new(PLAN));
    let (mut start, mut want, mut got) = (first.core(), left.core(), right.core());
    let mut entered = 0u64;
    for seed in 0..40u64 {
        let mut rng = Rng(seed + 9000);
        let end = begin(&mut rng, &mut first, &mut start);
        // Point PLACE away from the code page so stores do not rewrite upcoming instructions of the running region.
        start.gpr[PLACE as usize] = 0x5000;
        for (i, live) in [Live::Nowhere, Live::Loops, Live::Everywhere].into_iter().enumerate() {
            let shape = Shape {
                size: 120,
                follow: true,
                live,
                inline: 16,
                entries: (seed + i as u64).is_multiple_of(2),
                join_entries: false,
            };
            left.copy(&mut first);
            right.copy(&mut first);
            want.copy(&start);
            got.copy(&start);
            let mode = Mode {
                shape,
                merge: true,
                guard: false,
                polls: None,
                link: Linking::Patch,
                how: How::X64(dragoon_x64::Tuning { thorough_registers: false }),
            };
            let mut jit = Jit::new(mode, PLAN, START..end);
            jit.liveness = dragoon_ppc::Liveness::Region;
            let mut rng = Rng(seed ^ 0x55aa);
            // Run with generous deadline so programs exit cleanly at HALT (never mid-region on a dead write).
            for stop in 0..5 {
                let deadline = want.cycles + 20_000;
                (want.deadline, got.deadline) = (deadline, deadline);
                go_on(&mut rng, [&mut want, &mut got], end);
                want.interpret();
                jit.run(&mut got);
                if jit.changed > 0 {
                    // Any remaining random pointer happened to hit a code page; stop this seed.
                    break;
                }
                let what = format_args!("liveness random seed {seed}, stop {stop}, {live:?}");
                right.compare(&mut left, &what);
                if want.pc == HALT {
                    got.compare(&want, &what);
                }
            }
            entered += jit.totals.entered;
        }
    }
    assert!(entered > 100);
}
