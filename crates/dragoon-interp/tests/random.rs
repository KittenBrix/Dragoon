//! Threaded interpreter backend against the toy guest's interpreter and evaluator.

#![allow(unsafe_code)]

#[path = "../../dragoon-runtime/tests/jit/mod.rs"]
mod jit;

use dragoon_interp::*;
use dragoon_ir::guest::Reg;
use jit::Linking;

#[test]
fn random_plain() {
    jit::programs(|setup| Box::new(Compiler::new(setup, Tuning::default())), 0..200);
}

#[test]
fn random_pinned() {
    // Pin two toy guest registers (an i32 and an i64) to exercise pinned-register paths!
    let tuning = Tuning { pinned: [Some(Reg(1)), Some(Reg(9))] };
    jit::programs(move |setup| Box::new(Compiler::new(setup, tuning)), 200..400);
}

#[test]
fn links() {
    for link in [Linking::Table, Linking::Patch] {
        jit::links(|setup| Box::new(Compiler::new(setup, Tuning::default())), link);
    }
}

#[test]
fn operations() {
    jit::operations(|setup| Box::new(Compiler::new(setup, Tuning::default())));
}

fn round_single(n: i128, scale: i32) -> u32 {
    let (sign, n) = (u32::from(n < 0) << 31, n.unsigned_abs());
    if n == 0 {
        return sign;
    }
    let top = 127 - n.leading_zeros() as i32 - scale;
    let last = (top - 23).max(-149);
    let cut = last + scale;
    assert!((1..127).contains(&cut));
    let (whole, rest, half) = (n >> cut, n & ((1 << cut) - 1), 1 << (cut - 1));
    let whole = (whole + u128::from(rest > half || rest == half && whole & 1 == 1)) as u32;
    sign | (if last == -149 { whole } else { ((last + 149) as u32) * (1 << 23) + whole })
}

#[test]
fn fma_rounds_once() {
    use dragoon_ir::guest::*;
    use dragoon_ir::ir::*;
    use dragoon_ir::{Builder, Guest};
    use dragoon_runtime::{Backend, Handlers, Layout, Memory, Setup};
    use std::mem::offset_of;

    #[repr(C)]
    struct S {
        pc: u64,
        next: u64,
        cycles: u64,
        deadline: u64,
        from: [u64; 3],
        out: u32,
    }
    let reg = |i: usize| RegDesc { name: format!("f{i}"), ty: Type::I64, offset: (offset_of!(S, from) + i * 8) as u32 };
    let out = RegDesc { name: "out".into(), ty: Type::I32, offset: offset_of!(S, out) as u32 };
    let guest = Guest { regs: vec![reg(0), reg(1), reg(2), out], ..Default::default() };
    let layout = Layout {
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        stop: None,
        bases: vec![],
        links: None,
        patch: false,
        calls: None,
        counts: true,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const dragoon_runtime::Exit, _: u64) -> dragoon_runtime::Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const dragoon_runtime::Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }
    let handlers = Handlers { load, store, helpers: vec![] };
    let setup = Setup { guest: guest.clone(), layout: layout.clone(), handlers };
    let mut compiler = Compiler::new(setup, Tuning::default());
    let mut memory = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut memory);
    let mut b = Builder::new(&guest, 0);
    let [x, y, z] = [0, 1, 2].map(|r| b.read(Reg(r)));
    let r = b.fma_single(false, x, y, z);
    b.write(Reg(3), r);
    b.leave(Leave::Jump);
    let region = compiler.compile(&b.finish(), &mut memory);

    let mut wrong = vec![];
    for top in [-120, -125, -126, -127, -130, -140, -148] {
        let ulp = (top - 23).max(-149);
        for (odd, near) in (0..2).flat_map(|odd| (-3..=3).map(move |near| (odd, near))) {
            let middle = (1i128 << 52) + ((2 * odd + 1) << (ulp - 1 - (top - 52)));
            for (sign, tiny) in [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0)] {
                let sum = sign * (middle + near);
                let pow = |e: i32| f64::from_bits(((e + 1023) as u64) << 52);
                let z = sum as f64 * pow(top - 52);
                let [x, y] = [f64::from(tiny) * pow(-100), pow(top - 54 + 100)];
                let mut s = S { pc: 0, next: 0, cycles: 0, deadline: 1000, from: [x, y, z].map(f64::to_bits), out: 0 };
                unsafe { entry.run(&region, (&raw mut s).cast(), &layout) };
                let right = round_single(sum * 4 + i128::from(tiny), 54 - top);
                if s.out != right {
                    wrong.push(format!("2^{top}, {odd} {near} {sign} {tiny}: {:#x} instead of {right:#x}", s.out));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {:#?}", wrong.len(), &wrong[..wrong.len().min(6)]);
}
