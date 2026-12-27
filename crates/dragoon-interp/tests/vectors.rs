//! Vector operations, flat memory, and NaN rules on `dragoon-interp` against the evaluator.

#![allow(unsafe_code)]

use dragoon_interp::{Compiler, Tuning};
use dragoon_ir::eval::{self, Host, Machine, Slow};
use dragoon_ir::guest::*;
use dragoon_ir::ir::*;
use dragoon_ir::verify::verify;
use dragoon_ir::{Builder, Function, Guest};
use dragoon_runtime::*;
use std::mem::offset_of;

const V: u16 = 0;
const X: u16 = 8;
const W: u16 = 16;
const C: u16 = 20;
const REGS: usize = 24;
const SIZE: usize = 0x1000;
const SPARE: usize = 16;
const START: u64 = 0x7100_0000;

#[repr(C, align(64))]
struct State {
    v: [u128; 8],
    x: [u64; 8],
    w: [u32; 4],
    c: [u8; 16],
    cycles: u64,
    deadline: u64,
    pc: u64,
    next: u64,
    base: *mut u8,
    dirty: [u8; SIZE / 64 + 1],
    protect: [u8; SIZE / 256 + 1],
    links: *const u64,
}

fn layout(flat: bool) -> Layout {
    Layout {
        cycles: offset_of!(State, cycles) as i32,
        deadline: offset_of!(State, deadline) as i32,
        pc: offset_of!(State, pc) as i32,
        next: offset_of!(State, next) as i32,
        bases: if flat { vec![] } else { vec![offset_of!(State, base) as i32] },
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    }
}

fn guest(flat: bool, nan: NanRule) -> Guest {
    let reg = |i: u16| match i {
        X.. => match i {
            C.. => (format!("c{}", i - C), Type::I1, offset_of!(State, c) as u16 + i - C),
            W.. => (format!("w{}", i - W), Type::I32, offset_of!(State, w) as u16 + (i - W) * 4),
            _ => (format!("x{}", i - X), Type::I64, offset_of!(State, x) as u16 + (i - X) * 8),
        },
        _ => (format!("v{i}"), Type::V128, i * 16),
    };
    let table =
        |at: usize, shift| (!flat).then_some(ByteMap { base: Base::State, offset: at as i32, shift, beyond: 0 });
    let space = Space {
        name: "ram".into(),
        addr: Type::I64,
        check_mask: if flat { 0 } else { !(SIZE as u64 - 1) },
        check_value: if flat { 0 } else { START },
        offset_mask: if flat { u64::MAX } else { SIZE as u64 - 1 },
        storage: Storage::Bytes,
        unaligned: true,
        margin: false,
        guarded: false,
        dirty: table(offset_of!(State, dirty), 6),
        protect: table(offset_of!(State, protect), 8),
    };
    let helper = |name: &str, writes| Helper {
        name: name.into(),
        params: vec![Type::I64, Type::I32, Type::I64, Type::I32],
        ret: Some(Type::I64),
        writes,
    };
    Guest {
        regs: (0..REGS as u16).map(reg).map(|(name, ty, offset)| RegDesc { name, ty, offset: offset.into() }).collect(),
        spaces: vec![space],
        helpers: vec![helper("mix", vec![Reg(V + 1), Reg(X + 3), Reg(C + 2)]), helper("blend", vec![])],
        nan,
    }
}

struct World;
impl Host for World {
    fn load(&mut self, _: &mut Machine, _: Access, _: u64) -> Slow<u64> {
        Slow::Leave
    }
    fn store(&mut self, _: &mut Machine, _: Access, _: u64, _: u64) -> Slow<()> {
        Slow::Leave
    }
    fn call(&mut self, m: &mut Machine, _: HelperId, a: &[u64]) -> u64 {
        let sum = m.get(Reg(V + 1)).rotate_left(77) ^ m.get(Reg(V + 2));
        m.set(Reg(V + 1), sum);
        m.set(Reg(X + 3), (sum >> 64) as u64 as u128);
        m.set(Reg(C + 2), sum & 1);
        blend(a)
    }
    fn compute(&mut self, _: HelperId, a: &[u64]) -> u64 {
        blend(a)
    }
    fn assumed(&mut self, key: u64) -> u64 {
        key.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
}

fn blend(a: &[u64]) -> u64 {
    a.iter().fold(0, |r: u64, &x| r.rotate_left(x as u32 & 63).wrapping_mul(5) ^ x)
}

fn to_state(m: &Machine, s: &mut State) {
    for i in 0..REGS as u16 {
        let x = m.get(Reg(i));
        match i {
            C.. => s.c[(i - C) as usize] = x as u8,
            W.. => s.w[(i - W) as usize] = x as u32,
            X.. => s.x[(i - X) as usize] = x as u64,
            _ => s.v[i as usize] = x,
        }
    }
    (s.cycles, s.deadline, s.pc, s.next) = (m.cycles, m.deadline, m.pc, m.next.unwrap_or(NO_NEXT));
}

fn to_machine(s: &State, m: &mut Machine) {
    (m.regs, m.high) = (vec![0; REGS], vec![0; REGS]);
    for i in 0..REGS as u16 {
        let x = match i {
            C.. => s.c[(i - C) as usize].into(),
            W.. => s.w[(i - W) as usize].into(),
            X.. => s.x[(i - X) as usize].into(),
            _ => s.v[i as usize],
        };
        m.set(Reg(i), x);
    }
    (m.cycles, m.deadline, m.pc) = (s.cycles, s.deadline, s.pc);
    m.next = (s.next != NO_NEXT).then_some(s.next);
}

unsafe extern "C" fn load(state: *mut u8, exit: *const Exit, _: u64) -> Loaded {
    unsafe { (*exit).apply(state, &layout(true)) };
    Loaded { value: 0, leave: 1 }
}

unsafe extern "C" fn store(state: *mut u8, exit: *const Exit, _: u64, _: u64) -> u64 {
    unsafe { (*exit).apply(state, &layout(true)) };
    1
}

unsafe extern "C" fn mix(state: *mut u8, exit: *const Exit, a: u64, b: u64, c: u64, d: u64) -> u64 {
    unsafe {
        (*exit).apply(state, &layout(true));
        let s = &mut *state.cast::<State>();
        let mut m = Machine::default();
        to_machine(s, &mut m);
        let r = World.call(&mut m, HelperId(0), &[a, b & 0xffff_ffff, c, d & 0xffff_ffff]);
        to_state(&m, s);
        (*exit).resume(state, &layout(true));
        r
    }
}

unsafe extern "C" fn just_blend(_: *mut u8, _: *const Exit, a: u64, b: u64, c: u64, d: u64) -> u64 {
    blend(&[a, b & 0xffff_ffff, c, d & 0xffff_ffff])
}

struct Runner {
    flat: bool,
    layout: Layout,
    guest: Guest,
    compiler: Compiler,
    memory: Memory,
    entry: Entry,
    state: Box<State>,
    ram: Vec<u8>,
}

impl Runner {
    fn new(flat: bool, nan: NanRule) -> Self {
        let handlers = Handlers { load, store, helpers: vec![mix, just_blend] };
        let guest = guest(flat, nan);
        let layout = layout(flat);
        let setup = Setup { guest: guest.clone(), layout: layout.clone(), handlers };
        let mut compiler = Compiler::new(setup, Tuning::default());
        let mut memory = Memory::new_data(1 << 20);
        let entry = compiler.entry(&mut memory);
        let mut ram = vec![0; SIZE + SPARE];
        let state = Box::new(State {
            v: [0; 8],
            x: [0; 8],
            w: [0; 4],
            c: [0; 16],
            cycles: 0,
            deadline: 0,
            pc: 0,
            next: 0,
            base: ram.as_mut_ptr(),
            dirty: [0; SIZE / 64 + 1],
            protect: [0; SIZE / 256 + 1],
            links: std::ptr::null(),
        });
        Self { flat, layout, guest, compiler, memory, entry, state, ram }
    }

    fn start(&self) -> u64 {
        if self.flat { self.ram.as_ptr() as u64 } else { START }
    }

    fn compile(&mut self, f: &Function) -> Region {
        self.memory = Memory::new_data(1 << 20);
        self.entry = self.compiler.entry(&mut self.memory);
        self.compiler.compile(f, &mut self.memory)
    }

    fn run(&mut self, region: &Region, m: &mut Machine) -> eval::Exit {
        let s = &mut *self.state;
        to_state(m, s);
        s.c[4..].fill(0x5a);
        self.ram.copy_from_slice(&m.spaces[0].bytes);
        if !self.flat {
            s.dirty.copy_from_slice(&m.spaces[0].dirty);
            s.protect.copy_from_slice(&m.spaces[0].protect);
        }
        let why = unsafe { self.entry.run(region, (&raw mut *s).cast(), &self.layout) };
        assert!(s.c[4..].iter().all(|&x| x == 0x5a), "wrote beyond a condition");
        to_machine(s, m);
        m.spaces[0].bytes.copy_from_slice(&self.ram);
        if !self.flat {
            m.spaces[0].dirty.copy_from_slice(&s.dirty);
        }
        match why {
            Why::Left(how) => eval::Exit::Left(how),
            Why::Deadline => eval::Exit::Deadline,
            Why::Guard => eval::Exit::Guard,
            Why::Check | Why::Fault => eval::Exit::Check,
            Why::Slow(_) => eval::Exit::Slow,
            Why::Call => unreachable!(),
        }
    }

    fn compare(&mut self, f: &Function, region: &Region, from: &Machine) -> (eval::Exit, Machine) {
        let (mut want, mut got) = (from.clone(), from.clone());
        let how = eval::run(&self.guest, f, &mut want, &mut World);
        let real = self.run(region, &mut got);
        assert_eq!((real, &got), (how, &want), "{}", f.display(&self.guest));
        (how, want)
    }

    fn fresh(&self) -> Machine {
        let tables = |n| if self.flat { vec![] } else { vec![0; n] };
        let ram = eval::Memory {
            bytes: vec![0; SIZE + SPARE],
            start: if self.flat { self.start() } else { 0 },
            dirty: tables(SIZE / 64 + 1),
            protect: tables(SIZE / 256 + 1),
        };
        Machine { regs: vec![0; REGS], high: vec![0; REGS], spaces: vec![ram], deadline: 1 << 40, ..Default::default() }
    }
}

#[test]
fn nans_both_rules() {
    for (flat, nan) in [(true, NanRule::First), (true, NanRule::Signaling), (false, NanRule::Signaling)] {
        let mut r = Runner::new(flat, nan);
        let g = r.guest.clone();
        for l in [Lane::L32, Lane::L64] {
            let (ty, wide) = (l.ty(), l == Lane::L64);
            let quiet = if wide { 1u64 << 51 } else { 1 << 22 };
            let sign = 1u64 << (l.bits() - 1);
            let infinity = if wide { f64::INFINITY.to_bits() } else { f32::INFINITY.to_bits().into() };
            let one = if wide { 1f64.to_bits() } else { 1f32.to_bits().into() };
            let values = [
                infinity | quiet | 5,
                infinity | 6 | sign,
                infinity | quiet | 7 | sign,
                infinity | 8,
                infinity,
                0,
                one,
                infinity | sign,
            ];
            let mut b = Builder::new(&g, 0);
            let kind = if wide { X } else { W };
            let all = [0, 1, 2].map(|i| b.read(Reg(kind + i)));
            let vectors = all.map(|x| b.splat(l, x));
            let bins = [Bin::FAdd, Bin::FSub, Bin::FMul, Bin::FDiv];
            let vbins = [VBin::FAdd, VBin::FSub, VBin::FMul, VBin::FDiv];
            let mut results: Vec<Value> = bins.iter().map(|&op| b.bin(op, all[0], all[1])).collect();
            results.push(b.un(Un::FSqrt, all[0]));
            results.extend([false, true].map(|sub| b.fma(sub, all[0], all[1], all[2])));
            let mut many: Vec<Value> = vbins.iter().map(|&op| b.vbin(op, l, vectors[0], vectors[1])).collect();
            many.push(b.vun(VUn::FSqrt, l, vectors[0]));
            many.extend([false, true].map(|sub| b.vfma(l, sub, vectors[0], vectors[1], vectors[2])));
            for (i, (&one, &all_v)) in results.iter().zip(&many).enumerate() {
                let place = if r.flat { b.read(Reg(X + 7)) } else { b.iconst(Type::I64, START) };
                let acc = |bytes| Access { space: SpaceId(0), bytes, big: false, signed: false };
                b.store(acc(16), place, i as i32 * 32, all_v);
                b.store(acc(ty.bits() as u8 / 8), place, i as i32 * 32 + 16, one);
            }
            b.leave(Leave::Jump);
            let f = b.finish();
            verify(&g, &f).unwrap();
            let region = r.compile(&f);
            let mut m = r.fresh();
            m.set(Reg(X + 7), r.start().into());
            let n = values.len();
            for at in 0..n * n * n {
                let [x, y, z] = [at / n / n, at / n % n, at % n].map(|i| values[i]);
                (0..).zip([x, y, z]).for_each(|(i, x)| m.set(Reg(kind + i), x.into()));
                r.compare(&f, &region, &m);
            }
        }
    }
}

#[test]
fn vector_ops_and_helpers() {
    for flat in [true, false] {
        let mut r = Runner::new(flat, NanRule::Signaling);
        let g = r.guest.clone();
        let mut b = Builder::new(&g, 0);
        let v0 = b.read(Reg(V));
        let v1 = b.read(Reg(V + 1));
        let x0 = b.read(Reg(X));
        let w0 = b.read(Reg(W));
        let a = b.vbin(VBin::Add, Lane::L32, v0, v1);
        let c = b.vbin(VBin::GtS, Lane::L16, a, v1);
        let s = b.vshift(VShift::ShrS, Lane::L32, a, 3);
        let ex = b.extract(Lane::L32, 2, s);
        let sp = b.splat(Lane::L32, ex);
        let ins = b.insert(Lane::L64, 1, sp, x0);
        let sh = b.shuffle([0, 17, 2, 19, 255, 5, 22, 7, 8, 25, 10, 27, 12, 29, 14, 31], ins, c);
        let lu = b.lookup(sh, v1);
        let res = b.call(HelperId(0), &[x0, w0, x0, w0]).unwrap();
        let comp = b.compute(HelperId(1), &[res, w0, x0, w0]);
        b.write(Reg(V + 2), lu);
        b.write(Reg(X + 2), comp);
        b.leave(Leave::Jump);
        let f = b.finish();
        verify(&g, &f).unwrap();
        let region = r.compile(&f);
        let mut m = r.fresh();
        m.set(Reg(V), 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128);
        m.set(Reg(V + 1), 0x1122_3344_5566_7788_0001_0203_0405_0607u128);
        m.set(Reg(X), 0xdead_beef_cafe_babeu128);
        m.set(Reg(W), 0x1234_5678u128);
        r.compare(&f, &region, &m);
    }
}
