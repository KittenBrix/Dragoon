//! Random R4300 programs: compiled code against the interpreter.

#![allow(unsafe_code)]

mod r4300;

use dragoon_cranelift::Tuning;
use dragoon_ir::{Around, Live, Shape};
use dragoon_runtime::NO_NEXT;
use dragoon_testing::{How, Linking, Mode, Rng};
use r4300::*;

const CODE: u64 = 0x1000;

trait Random {
    fn reg(&mut self) -> u32;
    fn target(&mut self) -> u32;
    fn value(&mut self) -> u64;
}

impl Random for Rng {
    /// Mostly the first registers, so that instructions depend on each other. 8 to 11 and 26 to 31 hold addresses, 24 and 25
    /// modes: only read.
    fn reg(&mut self) -> u32 {
        match self.below(10) {
            0 => 31,
            1 => 12 + self.below(19) as u32,
            2 => self.below(12) as u32,
            _ => self.below(8) as u32,
        }
    }
    fn target(&mut self) -> u32 {
        loop {
            let r = self.reg();
            if !matches!(r, 8..12 | 24..) {
                return r;
            }
        }
    }
    /// A value of the kinds programs hold: small, 32 bits, or anything.
    fn value(&mut self) -> u64 {
        match self.below(6) {
            0 => self.below(9).wrapping_sub(4),
            1 => u64::MAX,
            2 => self.any() as i32 as u64,
            3 => (i32::MIN as u64).wrapping_sub(self.below(2)),
            4 => (i64::MIN as u64).wrapping_sub(self.below(2)),
            _ => self.any(),
        }
    }
}

/// Two floating-point registers' worth of bits: singles of ordinary size, a double, or anything.
fn float(rng: &mut Rng) -> u64 {
    let small = |rng: &mut Rng| (rng.below(4000) as f32 - 2000.0) / [1.0, 2.0, 16.0, 100.0][rng.below(4) as usize];
    match rng.below(8) {
        0 => rng.any(),
        1 => rng.pick(&[0x7fc0_0001, 0x7f80_0001, 0xff80_0000, 0x7f80_0000, 0x8000_0000]).into(),
        2 | 3 => f64::from(small(rng)).to_bits(),
        _ => u64::from(small(rng).to_bits()) << 32 | u64::from(small(rng).to_bits()),
    }
}

/// A floating-point instruction, or one that moves such values, that is not a branch.
fn cop1(rng: &mut Rng) -> u32 {
    let even = |rng: &mut Rng| rng.below(5) as u32 * 2;
    let (fd, fs, ft, any) = (even(rng), even(rng), even(rng), rng.below(10) as u32);
    let fmt = if rng.below(3) == 0 { 17 } else { 16 };
    let op = |fmt: u32, funct: u32| 17 << 26 | fmt << 21 | ft << 16 | fs << 11 | fd << 6 | funct;
    match rng.below(16) {
        0..=4 => op(fmt, rng.pick(&[0, 1, 2, 3, 0, 1, 2, 4, 5, 6, 7])),
        5 => op(fmt, rng.pick(&[8, 9, 10, 11, 12, 13, 14, 15, 36, 36, 37])),
        6 | 7 => 17 << 26 | fmt << 21 | ft << 16 | fs << 11 | (48 + rng.below(16) as u32),
        8 => rng.pick(&[op(16, 33), op(17, 32), op(20, 32), op(20, 33), op(21, 32), op(21, 33)]),
        // Moves to and from general registers, and now and then a change of mode or a control register.
        9 => 17 << 26 | rng.pick(&[0, 0, 1]) << 21 | rng.target() << 16 | any << 11,
        10 => 17 << 26 | rng.pick(&[4, 4, 5]) << 21 | rng.reg() << 16 | any << 11,
        11 if rng.below(3) == 0 => rng.pick(&[17 << 26 | 2 << 21, 17 << 26 | 6 << 21]) | rng.target() << 16 | 31 << 11,
        12 if rng.below(3) == 0 => 16 << 26 | 4 << 21 | rng.pick(&[24, 24, 25, 0]) << 16 | 12 << 11,
        _ => {
            let base = 8 + rng.pick(&[0, 0, 0, 1, 2, 3]);
            let odd = if rng.below(20) == 0 { 4 } else { 0 };
            rng.pick(&[49, 49, 53, 57, 57, 61]) << 26 | base << 21 | any << 16 | (rng.below(32) as u32 * 8 + odd)
        }
    }
}

/// An instruction that is not a branch.
fn plain(rng: &mut Rng) -> u32 {
    if rng.below(3) == 0 {
        return cop1(rng);
    }
    let (rs, rt, rd) = (rng.reg(), rng.reg(), rng.target());
    let imm = |rng: &mut Rng| if rng.below(2) == 0 { rng.below(64) as u32 } else { rng.below(1 << 16) as u32 };
    match rng.below(20) {
        0..=6 => {
            let funct = rng.pick(&[
                0, 2, 3, 4, 6, 7, 15, 20, 22, 23, 32, 33, 33, 34, 35, 35, 36, 37, 37, 38, 39, 42, 43, 44, 45, 46, 47,
                56, 58, 59, 60, 62, 63,
            ]);
            rs << 21 | rt << 16 | rd << 11 | (rng.below(32) as u32) << 6 | funct
        }
        7 => rs << 21 | rt << 16 | (24 + rng.below(8) as u32),
        8 => rng.pick(&[rd << 11 | 16, rd << 11 | 18, rs << 21 | 17, rs << 21 | 19]),
        9..=12 => rng.pick(&[8, 9, 9, 9, 10, 11, 12, 13, 14, 15, 24, 25]) << 26 | rs << 21 | rd << 16 | imm(rng),
        // Something the decoder does not know.
        13 if rng.below(4) == 0 => 0x4000_0000 | rng.below(1 << 25) as u32,
        k => {
            let load = k < 17;
            let op = if load {
                rng.pick(&[32, 33, 34, 35, 35, 36, 37, 38, 39, 55])
            } else {
                rng.pick(&[40, 41, 42, 43, 43, 46, 63])
            };
            let base = if rng.below(30) == 0 { rs } else { 8 + rng.pick(&[0, 0, 0, 1, 1, 2, 3]) };
            let offset = if rng.below(8) == 0 { rng.below(256) } else { rng.below(32) * 8 };
            let offset = if rng.below(4) == 0 { offset.wrapping_neg() } else { offset };
            op << 26 | base << 21 | if load { rd } else { rt } << 16 | (offset as u32 & 0xffff)
        }
    }
}

fn program(rng: &mut Rng) -> Vec<u32> {
    let n = 8 + rng.below(40);
    let (mut code, mut calls) = (vec![], vec![]);
    while (code.len() as u64) < n {
        let (r, fs, ft) = (rng.target(), rng.below(5) as u32 * 2, rng.below(5) as u32 * 2);
        let near = |to: u64, at: usize| (to.wrapping_sub(at as u64 + 1) & 0xffff) as u32;
        let ctc1 = 17 << 26 | 6 << 21 | r << 16 | 31 << 11;
        match rng.below(120) {
            // Sets a rounding mode and converts, as compilers do. Some values also have bits that raise an exception.
            0..4 => code.extend([
                9 << 26 | r << 16 | rng.pick(&[0, 1, 1, 2, 3, 0x1003]),
                ctc1,
                17 << 26 | 16 << 21 | fs << 11 | 2 << 6 | 36,
            ]),
            // The same in the delay slot of a branch that may go either way.
            4 | 5 => {
                let branch = 5 << 26 | rng.reg() << 21 | near(rng.below(n), code.len() + 1);
                code.extend([9 << 26 | r << 16 | rng.pick(&[1, 0x1003]), branch, ctc1]);
            }
            // Changes what becomes of tiny numbers, or only seems to.
            6 => {
                for _ in 0..1 + rng.below(3) {
                    let high = 15 << 26 | r << 16 | rng.pick(&[0, 0x100, 0x100]);
                    code.extend([high, 13 << 26 | r << 21 | r << 16 | rng.below(4) as u32, ctc1]);
                }
            }
            // A cache instruction, now and then for an address that is mapped.
            7 | 8 => {
                let (any, offset) = (rng.reg(), rng.below(64) as u32 * 16);
                // Two of them change more than the data cache.
                let what = rng.pick(&[0x01, 0x11, 0x15, 0x19, 0x05, 0x10]);
                code.push(47 << 26 | rng.pick(&[8, 9, 10, any]) << 21 | what << 16 | offset);
            }
            // Compares, sets the condition to something else and asks for it.
            9 | 10 => {
                let (x, at) = (rng.pick(&[0, 0x80]), code.len());
                let compare = 17 << 26 | 16 << 21 | ft << 16 | fs << 11 | rng.pick(&[48, 50, 60, 63]);
                let branch = 17 << 26 | 8 << 21 | (rng.below(4) as u32) << 16 | near(rng.below(n), at + 3);
                code.extend([15 << 26 | r << 16 | x, compare, ctc1, branch, plain(rng)]);
            }
            // Two halves of a constant.
            11..15 => {
                let half = |rng: &mut Rng| 9 << 26 | r << 16 | rng.pick(&[0, 0, 1, 0x4000, 0xffff]);
                let to = |r: u32, f: u32| 17 << 26 | 4 << 21 | r << 16 | f << 11;
                code.extend([half(rng), to(r, fs), half(rng), to(r, fs + 1)]);
            }
            // A loop that something leaves by jumping into its last delay slot. That goes on to code behind the loop.
            15..18 => {
                let branch = |code: &mut Vec<u32>, rng: &mut Rng, to: i64| {
                    let near = (to - code.len() as i64 - 1) as u32 & 0xffff;
                    code.push(rng.pick(&[4, 5, 6, 7]) << 26 | rng.reg() << 21 | near);
                };
                let start = code.len() as i64;
                (0..1 + rng.below(3)).for_each(|_| code.push(plain(rng)));
                let slot = code.len() as i64 + 4;
                branch(&mut code, rng, slot);
                (0..2).for_each(|_| code.push(plain(rng)));
                branch(&mut code, rng, start);
                (0..1 + rng.below(2)).for_each(|_| code.push(plain(rng)));
                let after = code.len() as i64 + 2 + rng.below(3) as i64;
                branch(&mut code, rng, after);
                (0..4).for_each(|_| code.push(plain(rng)));
            }
            _ => {}
        }
        if rng.below(5) != 0 {
            code.push(plain(rng));
            continue;
        }
        let at = code.len() as u64;
        // This may be a delay slot, which then runs as an ordinary instruction.
        let to = rng.below(n);
        let near = (to.wrapping_sub(at + 1) & 0xffff) as u32;
        let (rs, rt) = (rng.reg(), rng.reg());
        code.push(match rng.below(9) {
            8 => 17 << 26 | 8 << 21 | (rng.below(4) as u32) << 16 | near,
            0 => rng.pick(&[2, 3]) << 26 | (CODE / 4 + to) as u32,
            // The functions come later.
            5 | 6 if rng.below(2) == 0 => {
                calls.push(code.len());
                3 << 26 | rng.below(3) as u32
            }
            1 => 1 << 26 | rs << 21 | rng.pick(&[0, 1, 2, 3, 16, 17, 18, 19]) << 16 | near,
            // Through r30, which the test points at the code.
            2 => 30 << 21 | rng.pick(&[8, 9 | 31 << 11, 9 | 5 << 11, 9 | 30 << 11]),
            3 | 4 => rng.pick(&[4, 5, 20, 21]) << 26 | rs << 21 | rt << 16 | near,
            _ => rng.pick(&[6, 7, 22, 23, 4, 5]) << 26 | rs << 21 | near,
        });
        code.push(plain(rng));
    }
    // Round again. The last part may have pushed a few more than `n`.
    code.extend([2 << 26 | (CODE / 4) as u32, 0]);
    // Small functions. Some call the next one, and keep the return address in a register meanwhile.
    let mut entries = [0; 3];
    for (i, entry) in entries.iter_mut().enumerate() {
        *entry = CODE as u32 / 4 + code.len() as u32;
        let body = |rng: &mut Rng, code: &mut Vec<u32>| (0..rng.below(4)).for_each(|_| code.push(plain(rng)));
        body(rng, &mut code);
        if rng.below(2) == 0 {
            // A branch over some of it, or another way out.
            code.extend([5 << 26 | rng.reg() << 21 | (2 + rng.below(2) as u32), plain(rng)]);
            if rng.below(2) == 0 {
                code.extend([31 << 21 | 8, plain(rng)]);
            }
        }
        body(rng, &mut code);
        if i < 2 && rng.below(2) == 0 {
            let keep = 26 + i as u32;
            code.push(31 << 21 | keep << 11 | 37);
            calls.push(code.len());
            code.extend([3 << 26 | (i as u32 + 1), plain(rng)]);
            // Without this it returns to where it is, again and again.
            if rng.below(6) != 0 {
                code.push(keep << 21 | 31 << 11 | 37);
            }
        } else if rng.below(4) == 0 {
            // It returns to somewhere else.
            code.push(9 << 26 | 31 << 21 | 31 << 16 | 4);
        }
        code.extend([31 << 21 | 8, plain(rng)]);
    }
    for at in calls {
        code[at] = 3 << 26 | entries[(code[at] & 3) as usize];
        if rng.below(6) == 0 {
            // The delay slot changes where the function returns to.
            code[at + 1] = 9 << 26 | 31 << 21 | 31 << 16 | 4;
        }
    }
    code
}

fn programs(how: How, seeds: std::ops::Range<u64>) {
    let (mut start, mut want, mut got) = (Emu::new(), Emu::new(), Emu::new());
    let (mut entered, mut stepped, mut failed, mut faulted, mut changed) = (0, 0, 0, 0, 0);
    for seed in seeds {
        let mut rng = Rng(seed);
        let code = program(&mut rng);
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_be_bytes()).collect();
        let all = CODE..CODE + bytes.len() as u64;
        start.put(CODE, &bytes);
        let data: Vec<u8> = (0..0x4000).map(|_| rng.any() as u8).collect();
        start.put(0x4000, &data);
        start.s.regs = std::array::from_fn(|_| rng.value());
        start.s.regs[0] = 0;
        start.s.regs[8] = KSEG0 + 0x4800 + rng.below(16) * 8;
        start.s.regs[9] = KSEG0 + 0x5000 + rng.below(16) * 8;
        start.s.regs[10] = KSEG1 + 0x5800 + rng.below(4) * 4;
        start.s.regs[11] = KSEG0 + 0x6000 + rng.below(8);
        if rng.below(3) == 0 {
            // Around both ends of RDRAM, or where only the upper half is wrong.
            let low = (KSEG0 + 0x4800) & 0xffff_ffff;
            let edges = [KSEG0, KSEG0 + RDRAM_SIZE, low, KSEG0 & 0xffff_ffff, (KSEG0 + 0x4800) ^ 1 << 40];
            let edge = edges[rng.below(5) as usize].wrapping_sub(128);
            start.s.regs[8 + rng.below(4) as usize] = edge + rng.below(64) * 4;
        }
        // Status with the floating-point unit on, in the usual mode and the other.
        (start.s.regs[24], start.s.regs[25]) = (1 << 29, 1 << 29 | 1 << 26);
        start.s.cop0[12] = start.s.regs[24 + usize::from(rng.below(8) == 0)];
        start.s.fpr = std::array::from_fn(|_| float(&mut rng));
        start.s.fcr31 = u64::from(rng.pick(&[0, 0, 0, 1, 2, 3])) | rng.below(2) << 23;
        (26..32).for_each(|r| start.s.regs[r] = KSEG0 + CODE + rng.below(code.len() as u64 / 2) * 4);
        (start.s.pc, start.s.next, start.s.cycles, start.s.odd) = (KSEG0 + CODE, NO_NEXT, 0, 0);
        // Some of the lines around the addresses the program uses.
        start.s.protect[0x4000 >> LINE..0x6400 >> LINE].fill_with(|| u8::from(rng.below(4) == 0));
        let some = 1 + rng.below(12) as usize;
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
            want.restore(&start, 0..0x8000 >> LINE);
            got.restore(&start, 0..0x8000 >> LINE);
            let code = KSEG0 + all.start..KSEG0 + all.end;
            let polls = merge.then_some(1.0);
            // Either a table right behind memory, or nothing there at all.
            let near = seed % 2 == 1;
            let guard = merge && !near && matches!(how, How::X64(_));
            got.table(near);
            let mode = Mode { shape, merge, guard, polls, link, how };
            let mut jit = Jit::new(mode, code, near);
            let mut rng = Rng(seed ^ 77);
            for stop in 0..10 {
                let deadline = want.s.cycles + rng.below(200);
                (want.s.deadline, got.s.deadline) = (deadline, deadline);
                for _ in 0..4 {
                    let (r, x) = (1 + rng.below(7) as usize, rng.value());
                    (want.s.regs[r], got.s.regs[r]) = (x, x);
                    let (r, x) = (rng.below(10) as usize, float(&mut rng));
                    (want.s.fpr[r], got.s.fpr[r]) = (x, x);
                }
                want.interpret();
                if want.bytes(all.clone()) != bytes {
                    // Not something this emulator notices.
                    changed += 1;
                    break;
                }
                jit.run(&mut got.s);
                got.compare(&want, &format_args!("seed {seed}, stop {stop}, {shape:?}, merge {merge}, link {link:?}"));
            }
            let t = &jit.totals;
            (entered, stepped) = (entered + t.entered, stepped + t.stepped);
            (failed, faulted) = (failed + t.failed, faulted + t.faulted);
        }
    }
    println!(
        "{entered} regions entered, {stepped} instructions interpreted, {failed} merged checks failed, {faulted} accesses \
         faulted, {changed} times changed code"
    );
    assert!(failed > 100 && (faulted > 100 || matches!(how, How::Cranelift(_) | How::Interp(_))));
}

/// Accesses at and around both ends of RDRAM, one by one and in groups that share a check.
fn edges(how: How) {
    let (mut want, mut got) = (Emu::new(), Emu::new());
    // lb, lh, lw, ld, sb, sh, sw, sd
    for (i, op) in [32, 33, 35, 55, 40, 41, 43, 63].into_iter().enumerate() {
        let bytes = 1 << (i % 4);
        let modes = [(false, 0), (true, 0), (true, 8), (true, -24_i16 as u16 as u32)];
        let modes = [false, true].into_iter().flat_map(|guard| modes.map(|(merge, first)| (guard, merge, first)));
        for (guard, merge, first) in modes.filter(|m| !m.0 || matches!(how, How::X64(_))) {
            let at = |k: u32| op << 26 | 8 << 21 | (2 + k) << 16 | (first + 2 * k * bytes) & 0xffff;
            let code = [at(0), at(1), 2 << 26 | (CODE / 4) as u32, 0];
            let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_be_bytes()).collect();
            want.put(CODE, &bytes);
            got.put(CODE, &bytes);
            let mode = Mode { shape: Shape::BEST, merge, guard, polls: None, link: Linking::Never, how };
            let mut jit = Jit::new(mode, KSEG0 + CODE..KSEG0 + CODE + 16, false);
            // The last three are not even addresses. Two have the right lower halves, and one leads to memory of our own.
            let stray = got.stray(&want) + 0x4000;
            for end in [KSEG0, KSEG0 + RDRAM_SIZE, KSEG0 & 0xffff_ffff, KSEG0 ^ 1 << 40, stray] {
                for base in end - 48..end + 48 {
                    if guard {
                        // So that every address faults.
                        jit.unlearn();
                    }
                    for s in [&mut want.s, &mut got.s] {
                        (s.regs[8], s.pc, s.deadline) = (base, KSEG0 + CODE, s.cycles);
                    }
                    want.interpret();
                    jit.run(&mut got.s);
                    got.compare(
                        &want,
                        &format_args!("op {op}, base {base:x}, offset {first:x}, merge {merge}, guard {guard}"),
                    );
                }
            }
        }
    }
}

/// A region has an entry wherever the guest comes back to it, so that such places need no regions of their own.
#[test]
fn entries() {
    let jal = |to: u32| 3 << 26 | to >> 2;
    let bne = |by: i32| 5 << 26 | 1 << 21 | 2 << 16 | (by & 0xffff) as u32;
    let (add, mfc0, jalr, jr) =
        (9 << 26 | 1 << 21 | 1 << 16 | 1, 16 << 26 | 3 << 16, 5 << 21 | 31 << 11 | 9, 31 << 21 | 8);
    let code = [
        // 1000: a call to code that is not there
        jal(0x2000),
        0,
        // 1008: an ordinary instruction, then a loop at 100c
        add,
        add,
        bne(-2),
        0,
        // 1018: a branch over 1020. Two ways lead to 1024.
        bne(2),
        0,
        add,
        // 1024: an instruction the emulator runs
        mfc0,
        // 1028: a call to anything
        jalr,
        0,
        // 1030: a loop with a branch over 103c. It keeps its registers, so nothing enters it at 1040.
        add,
        bne(2),
        0,
        add,
        add,
        bne(-6),
        0,
        // 104c: the same, but behind a call. The guest comes back to 1058, so this one keeps nothing, and 1068 is an entry.
        add,
        jal(0x2000),
        0,
        add,
        bne(2),
        0,
        add,
        add,
        bne(-9),
        0,
        // 1074: a call of a small function, which gets a copy here
        jal(0x108c),
        0,
        // 107c: a call of one that calls something else, which returns to the copy
        jal(0x1098),
        0,
        // 1084: the way out
        jr,
        0,
        // 108c: the first function
        add,
        jr,
        0,
        // 1098: the second one
        add,
        jal(0x2000),
        0,
        jr,
        0,
    ];
    let guest = dragoon_mips::guest(OFFSETS, 1 << 40);
    let fetch = |pc: u64| code.get((pc.wrapping_sub(KSEG0 + CODE) / 4) as usize).copied();
    let found = |entries| {
        let f = dragoon_mips::lift(&guest, &fetch, &Around::NONE, true, KSEG0 + CODE, Shape { entries, ..Shape::BEST });
        assert_eq!(f.entries()[0], KSEG0 + CODE);
        let mut all: Vec<u64> = f.entries().iter().map(|pc| pc - KSEG0).collect();
        all.sort_unstable();
        (all, f.code.iter().map(|pc| pc - KSEG0).collect::<Vec<_>>())
    };
    // Delay slots belong to their branches.
    let slots = [0x1004, 0x1014, 0x101c, 0x102c, 0x1038, 0x1048, 0x1054, 0x1060, 0x1070, 0x1078, 0x1080, 0x1088];
    let own: Vec<u64> = (0x1000..0x108c).step_by(4).filter(|pc| !slots.contains(pc)).collect();
    assert_eq!(
        found(true),
        (vec![0x1000, 0x1008, 0x100c, 0x1024, 0x1028, 0x1030, 0x104c, 0x1058, 0x1068, 0x1084], own)
    );
    assert_eq!(found(false), (vec![0x1000], vec![0x1000]));
}

#[test]
fn edges_cranelift() {
    edges(How::Cranelift(Tuning { optimize: false, thorough_registers: false }));
}

#[test]
fn edges_x64() {
    edges(How::X64(dragoon_x64::Tuning { thorough_registers: false }));
}

#[test]
fn edges_interp() {
    edges(How::Interp(dragoon_interp::Tuning::default()));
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
    programs(How::Interp(dragoon_interp::Tuning { pinned: [Some(Reg(29)), Some(Reg(2))] }), 750..900);
}
