//! Engine integration, non-executable memory verification, custom superinstruction API, and neutrality checks.

#![allow(unsafe_code)]

use dragoon_engine::{Config, Context, Decoder, Engine, Event, Hook, ORIGINAL};
use dragoon_interp::{BaseOp, Compiler, CustomChain, CustomOp, FastWindow, Quick, Tuning, base_handler, encode_custom};
use dragoon_ir::guest::*;
use dragoon_ir::ir::*;
use dragoon_ir::{Around, Builder, Function, Guest, Shape};
use dragoon_runtime::{Backend, Direct, Exit, Handlers, Layout, Links, Loaded, Memory, NO_NEXT, Setup, Why};
use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// Verifies that no executable memory is ever mapped by `Memory::new_data` or `Engine` with `dragoon-interp`.
#[test]
fn no_executable_memory_anywhere() {
    #[repr(C)]
    struct S {
        r: [u32; 4],
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
        table: *mut u64,
        stop: AtomicU8,
    }
    struct ToyDec;
    impl Decoder for ToyDec {
        fn guest(&self) -> Guest {
            Guest {
                regs: (0..4)
                    .map(|i| RegDesc {
                        name: format!("r{i}"),
                        ty: Type::I32,
                        offset: (offset_of!(S, r) + i * 4) as u32,
                    })
                    .collect(),
                ..Default::default()
            }
        }
        unsafe fn context(&self, _: *const u8) -> Context {
            [0; 8]
        }
        fn lift(
            &self,
            g: &Guest,
            _: &dyn Fn(u64) -> Option<u32>,
            _: &Around,
            _: Option<&Context>,
            pc: u64,
            _: Shape,
        ) -> Function {
            let mut b = Builder::new(g, pc);
            let r0 = b.read(Reg(0));
            let r1 = b.bin_imm(Bin::Add, r0, 7);
            b.write(Reg(0), r1);
            b.cycles(1);
            b.at(pc + 4);
            b.leave(Leave::Stop(0));
            b.finish()
        }
    }
    unsafe extern "C" fn fetch(_: *mut c_void, pc: u64, word: *mut u32) -> bool {
        if pc < 0x1000 {
            unsafe { *word = 0 };
            true
        } else {
            false
        }
    }
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![],
        stop: Some(offset_of!(S, stop) as i32),
        links: Some(Links::Direct(Direct {
            table: offset_of!(S, table) as i32,
            start: 0,
            count: 1024,
            shift: 2,
            twice: false,
        })),
        patch: true,
        counts: true,
        calls: None,
    };
    let config = Config {
        layout,
        handlers: Handlers { load, store, helpers: vec![] },
        fetch: (fetch, std::ptr::null_mut()),
        shape: Shape::BEST,
        polls: None,
        isolated: false,
        memory: 16 << 20,
        threads: 1,
        begin: None,
        backend: Box::new(|setup| Box::new(Compiler::new(setup, Tuning { pinned: [Some(Reg(0)), Some(Reg(1))] }))),
    };
    let engine = Engine::new(Box::new(ToyDec), config);
    engine.precompile([0x100u64].into_iter(), [0; 8]);
    engine.wait();

    let mut s = S {
        r: [10, 0, 0, 0],
        cycles: 0,
        deadline: 100,
        pc: 0x100,
        next: NO_NEXT,
        table: engine.table(),
        stop: AtomicU8::new(0),
    };
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Interpret);
    assert_eq!((s.r[0], s.pc, s.cycles), (17, 0x104, 1));

    // Check Linux /proc/self/maps to prove the bytecode address is mapped rw-p (never executable!).
    #[cfg(target_os = "linux")]
    {
        let code_addr = unsafe { *engine.table().add(0x100 / 4) } as usize;
        assert_ne!(code_addr, 0);
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let line = maps
            .lines()
            .find(|l| {
                let range = l.split_whitespace().next().unwrap();
                let (lo, hi) = range.split_once('-').unwrap();
                let lo = usize::from_str_radix(lo, 16).unwrap();
                let hi = usize::from_str_radix(hi, 16).unwrap();
                (lo..hi).contains(&code_addr)
            })
            .expect("bytecode address not found in /proc/self/maps");
        let perms = line.split_whitespace().nth(1).unwrap();
        assert!(!perms.contains('x'), "bytecode memory MUST NOT be executable: {line}");
        assert!(perms.starts_with("rw"), "bytecode memory must be read-write data: {line}");
    }

    // Exercise hooks, precompile, flush as well.
    static HOOKED: AtomicU64 = AtomicU64::new(0);
    unsafe extern "C" fn hook_cb(_: *mut c_void, _: *mut u8, _: u64) -> u64 {
        HOOKED.fetch_add(1, Relaxed);
        ORIGINAL
    }
    engine.hook(0x100, Some(Hook::Call(hook_cb, std::ptr::null_mut())));
    s.pc = 0x100;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Interpret);
    assert_eq!((s.r[0], HOOKED.load(Relaxed)), (24, 1));
    engine.flush();
    s.pc = 0x100;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Interpret);
    assert_eq!((s.r[0], HOOKED.load(Relaxed)), (31, 2));
}

/// Verifies the extensible `CustomOp` API: an emulator can plug in its own superinstruction matcher & handler.
#[test]
fn custom_superinstruction_hook() {
    // Verify we can register a custom opcode slot beyond BASE_OP_COUNT and invoke it!
    #[repr(C)]
    struct S {
        r: [u32; 4],
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let guest = Guest {
        regs: (0..4)
            .map(|i| RegDesc { name: format!("r{i}"), ty: Type::I32, offset: (offset_of!(S, r) + i * 4) as u32 })
            .collect(),
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let matched = Arc::new(AtomicU64::new(0));
    let matched_cb = matched.clone();
    let add32_vi_v_handler = dragoon_interp::base_handler(dragoon_interp::BaseOp::Add32ViV);

    let custom = Arc::new(CustomOp {
        handler: add32_vi_v_handler,
        matcher: Box::new(move |f, window, op_id, vreg_of, const_of| {
            // `Builder::bin_imm` emits `[const, add, const, add]`; skip non-emitting Consts after window[0]!
            let v0 = window[0];
            let Op::Bin(Bin::Add, a, b) = f.inst(v0).op else { return None };
            let k1 = const_of(b)?;
            let mut next = 1;
            while next < window.len() && matches!(f.inst(window[next]).op, Op::Const(_)) {
                next += 1;
            }
            if next >= window.len() {
                return None;
            }
            let v1 = window[next];
            let Op::Bin(Bin::Add, c, d) = f.inst(v1).op else { return None };
            if c != v0 {
                return None;
            }
            let k2 = const_of(d)?;
            let (src, dst) = (vreg_of(a)?, vreg_of(v1)?);
            matched_cb.fetch_add(1, Relaxed);
            Some((next + 1, vec![encode_custom(op_id, dst, src, (k1.wrapping_add(k2)) as u32)]))
        }),
    });

    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut compiler = Compiler::with(setup, Tuning::default(), Quick::default(), vec![custom]);
    let mut mem = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut mem);

    let mut b = Builder::new(&guest, 0);
    let r0 = b.read(Reg(0));
    let t = b.bin_imm(Bin::Add, r0, 3);
    let r = b.bin_imm(Bin::Add, t, 4);
    b.write(Reg(1), r);
    b.leave(Leave::Jump);
    let region = compiler.compile(&b.finish(), &mut mem);
    assert_eq!(matched.load(Relaxed), 1, "custom superinstruction matcher should have fired");

    let mut s = S { r: [100, 0, 0, 0], cycles: 0, deadline: 100, pc: 0, next: NO_NEXT };
    unsafe { entry.run(&region, (&raw mut s).cast(), &layout) };
    assert_eq!(s.r[1], 107);
}

/// Verifies 2-op and 3-op `CustomChain` registration and precedence (3-op beats 2-op).
#[test]
fn custom_chain_2op_and_3op() {
    #[repr(C)]
    struct S {
        r: [u32; 6],
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let guest = Guest {
        regs: (0..6)
            .map(|i| RegDesc { name: format!("r{i}"), ty: Type::I32, offset: (offset_of!(S, r) + i * 4) as u32 })
            .collect(),
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let add = BaseOp::Add32ViV as u16;
    // Register distinct same-encoding handlers in `DRAGOON_INTERP_SECTION` so we can directly observe
    // that 2-op and 3-op chaining rewrote the first opcode in each sequence.
    let chains = vec![
        CustomChain { first_op: add, second_op: add, third_op: u16::MAX, handler: base_handler(BaseOp::Sub32ViV) },
        CustomChain { first_op: add, second_op: add, third_op: add, handler: base_handler(BaseOp::Xor32ViV) },
    ];
    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut compiler = Compiler::with_chains(setup, Tuning::default(), Quick::default(), vec![], chains);
    let mut mem = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut mem);

    // 2-op sequence of independent `Add32ViV`: first op becomes `Sub32ViV`.
    let mut b2 = Builder::new(&guest, 0);
    let a0 = b2.read(Reg(0));
    let a2 = b2.read(Reg(2));
    let o1 = b2.bin_imm(Bin::Add, a0, 3);
    let o3 = b2.bin_imm(Bin::Add, a2, 4);
    b2.write(Reg(1), o1);
    b2.write(Reg(3), o3);
    b2.leave(Leave::Jump);
    let reg2 = compiler.compile(&b2.finish(), &mut mem);
    let mut s2 = S { r: [100, 0, 200, 0, 0, 0], cycles: 0, deadline: 100, pc: 0, next: NO_NEXT };
    unsafe { entry.run(&reg2, (&raw mut s2).cast(), &layout) };
    assert_eq!((s2.r[1], s2.r[3]), (97, 204), "2-op chain should rewrite first Add32ViV to Sub32ViV");

    // 3-op sequence of independent `Add32ViV`: 3-op chain beats 2-op and rewrites first op to `Xor32ViV`.
    let mut b3 = Builder::new(&guest, 0);
    let a0 = b3.read(Reg(0));
    let a2 = b3.read(Reg(2));
    let a4 = b3.read(Reg(4));
    let o1 = b3.bin_imm(Bin::Add, a0, 3);
    let o3 = b3.bin_imm(Bin::Add, a2, 4);
    let o5 = b3.bin_imm(Bin::Add, a4, 5);
    b3.write(Reg(1), o1);
    b3.write(Reg(3), o3);
    b3.write(Reg(5), o5);
    b3.leave(Leave::Jump);
    let reg3 = compiler.compile(&b3.finish(), &mut mem);
    let mut s3 = S { r: [100, 0, 200, 0, 300, 0], cycles: 0, deadline: 100, pc: 0, next: NO_NEXT };
    unsafe { entry.run(&reg3, (&raw mut s3).cast(), &layout) };
    assert_eq!(
        (s3.r[1], s3.r[3], s3.r[5]),
        (100 ^ 3, 204, 305),
        "3-op chain should take precedence over 2-op chain and rewrite first Add32ViV to Xor32ViV"
    );
}

/// Verifies intra-block adjacency scheduling never moves a single-use guest load past a guest store.
#[test]
fn schedule_preserves_load_before_store() {
    #[repr(C)]
    struct S {
        r: [u32; 4],
        ram: *mut u8,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let guest = Guest {
        regs: (0..4)
            .map(|i| RegDesc { name: format!("r{i}"), ty: Type::I32, offset: (offset_of!(S, r) + i * 4) as u32 })
            .collect(),
        spaces: vec![Space {
            name: "ram".into(),
            addr: Type::I32,
            check_mask: 0,
            check_value: 0,
            offset_mask: u32::MAX.into(),
            storage: Storage::Bytes,
            unaligned: true,
            margin: false,
            guarded: false,
            protect: None,
            dirty: None,
        }],
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![offset_of!(S, ram) as i32],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut compiler = Compiler::new(setup, Tuning::default());
    let mut mem = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut mem);

    let acc4 = Access { space: SpaceId(0), bytes: 4, big: true, signed: false };
    let mut b = Builder::new(&guest, 0);
    let addr = b.read(Reg(0));
    let new_val = b.read(Reg(1));
    let old_val = b.load(acc4, Type::I32, addr, 0);
    b.store(acc4, addr, 0, new_val);
    let out = b.bin_imm(Bin::Add, old_val, 1);
    b.write(Reg(2), out);
    b.leave(Leave::Jump);
    let region = compiler.compile(&b.finish(), &mut mem);

    let mut ram = vec![0u8; 64];
    ram[0..4].copy_from_slice(&0x0000_002au32.to_be_bytes());
    let mut s = S { r: [0, 0x0000_0099, 0, 0], ram: ram.as_mut_ptr(), cycles: 0, deadline: 100, pc: 0, next: NO_NEXT };
    unsafe { entry.run(&region, (&raw mut s).cast(), &layout) };
    assert_eq!(s.r[2], 0x2b, "load must observe value prior to store");
    assert_eq!(&ram[0..4], &0x0000_0099u32.to_be_bytes());
}

/// Verifies `Quick::fast_window` inline loads/stores with non-zero host offset and slow-path fallback past the end.
#[test]
fn fast_window_load_and_store() {
    #[repr(C)]
    struct S {
        r: [u32; 4],
        f: u64,
        ram: *mut u8,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let guest = Guest {
        regs: vec![
            RegDesc { name: "r0".into(), ty: Type::I32, offset: offset_of!(S, r) as u32 },
            RegDesc { name: "r1".into(), ty: Type::I32, offset: (offset_of!(S, r) + 4) as u32 },
            RegDesc { name: "r2".into(), ty: Type::I32, offset: (offset_of!(S, r) + 8) as u32 },
            RegDesc { name: "r3".into(), ty: Type::I32, offset: (offset_of!(S, r) + 12) as u32 },
            RegDesc { name: "f0".into(), ty: Type::I64, offset: offset_of!(S, f) as u32 },
        ],
        spaces: vec![Space {
            name: "ram".into(),
            addr: Type::I32,
            check_mask: !0xffffu64,
            check_value: 0x8000_0000,
            offset_mask: 0xffff,
            storage: Storage::Bytes,
            unaligned: true,
            margin: false,
            guarded: false,
            protect: None,
            dirty: None,
        }],
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![offset_of!(S, ram) as i32],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    static SLOW_LOADS: AtomicU64 = AtomicU64::new(0);
    static SLOW_STORES: AtomicU64 = AtomicU64::new(0);
    unsafe extern "C" fn slow_load(_: *mut u8, _: *const Exit, addr: u64) -> Loaded {
        SLOW_LOADS.fetch_add(1, Relaxed);
        Loaded { value: addr & 0xffff_ffff, leave: 0 }
    }
    unsafe extern "C" fn slow_store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        SLOW_STORES.fetch_add(1, Relaxed);
        0
    }

    // Backing buffer: [0..0x10000] = Space 0 RAM; [0x10000..0x14000] = FastWindow at guest 0xe000_0000.
    let mut backing = vec![0u8; 0x14000];
    let quick = Quick {
        fast_window: Some(FastWindow { base: 0xe000_0000, len: 0x4000, host_offset: 0x10000 }),
        ..Quick::default()
    };
    let setup = Setup {
        guest: guest.clone(),
        layout: layout.clone(),
        handlers: Handlers { load: slow_load, store: slow_store, helpers: vec![] },
    };
    let mut compiler = Compiler::with(setup, Tuning::default(), quick, vec![]);
    let mut mem = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut mem);

    let acc4 = Access { space: SpaceId(0), bytes: 4, big: true, signed: false };
    let mut b = Builder::new(&guest, 0);
    let addr = b.read(Reg(0));
    let val = b.read(Reg(1));
    b.store(acc4, addr, 0, val);
    let got = b.load(acc4, Type::I32, addr, 0);
    b.write(Reg(2), got);
    b.leave(Leave::Jump);
    let region = compiler.compile(&b.finish(), &mut mem);

    // Access at the last valid 4-byte word of the fast window: handled inline with 0 slow callbacks.
    SLOW_LOADS.store(0, Relaxed);
    SLOW_STORES.store(0, Relaxed);
    let mut s = S {
        r: [0xe000_3ffc, 0xdead_beef, 0, 0],
        f: 0,
        ram: backing.as_mut_ptr(),
        cycles: 0,
        deadline: 100,
        pc: 0,
        next: NO_NEXT,
    };
    unsafe { entry.run(&region, (&raw mut s).cast(), &layout) };
    assert_eq!(s.r[2], 0xdead_beef);
    assert_eq!(&backing[0x13ffc..0x14000], &0xdead_beefu32.to_be_bytes());
    assert_eq!((SLOW_LOADS.load(Relaxed), SLOW_STORES.load(Relaxed)), (0, 0));

    // Access 1 byte past the fast window's end: must miss fast window and call slow handlers.
    s.r[0] = 0xe000_3ffd;
    unsafe { entry.run(&region, (&raw mut s).cast(), &layout) };
    assert_eq!((SLOW_LOADS.load(Relaxed), SLOW_STORES.load(Relaxed)), (1, 1));
}

/// Verifies 1-compare range checks (`CheckAddr32FastV`/`P0`, `FusedCheckAddr32Ld32be`, `FusedCheckAddr32Ld8u`)
/// on exact piece boundaries: ends at piece end (passes), 1 byte past piece end (fails), 1 byte before start (fails).
#[test]
fn range_check_piece_boundaries() {
    #[repr(C)]
    struct S {
        r: [u32; 4],
        ram: *mut u8,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let guest = Guest {
        regs: (0..4)
            .map(|i| RegDesc { name: format!("r{i}"), ty: Type::I32, offset: (offset_of!(S, r) + i * 4) as u32 })
            .collect(),
        spaces: vec![Space {
            name: "ram".into(),
            addr: Type::I32,
            check_mask: !0xffffu64,
            check_value: 0x8000_0000,
            offset_mask: 0xffff,
            storage: Storage::Bytes,
            unaligned: true,
            margin: false,
            guarded: false,
            protect: None,
            dirty: None,
        }],
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![offset_of!(S, ram) as i32],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let mut ram = vec![0u8; 0x10000];
    ram[0xfffc..0x10000].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    ram[0xffff] = 0xab;

    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    // Pin r0 as pin0 so we exercise both Pin0 (`CheckAddr32FastP0`) and VReg (`CheckAddr32FastV` + fused check+ld).
    let mut compiler = Compiler::new(setup, Tuning { pinned: [Some(Reg(0)), None] });
    let mut mem = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut mem);

    // 1. Standalone `CheckAddr32FastP0` (r0 pinned): 2 loads from r0 (0..8) separated from check by a pure op.
    let acc4 = Access { space: SpaceId(0), bytes: 4, big: true, signed: false };
    let mut b_p0 = Builder::new(&guest, 0);
    let base_p0 = b_p0.read(Reg(0));
    let v0 = b_p0.load(acc4, Type::I32, base_p0, 0);
    let v1 = b_p0.load(acc4, Type::I32, base_p0, 4);
    let sum = b_p0.bin(Bin::Add, v0, v1);
    b_p0.write(Reg(2), sum);
    b_p0.leave(Leave::Jump);
    let mut f_p0 = b_p0.finish();
    dragoon_ir::checks::merge(&guest, &mut f_p0, &|_| false);
    let reg_p0 = compiler.compile(&f_p0, &mut mem);

    // 2. Standalone `CheckAddr32FastV` (r1 unpinned): two 16-bit loads at [0..4) (doesn't fuse into CheckAddr32Ld32be/Ld8u).
    let acc2 = Access { space: SpaceId(0), bytes: 2, big: true, signed: false };
    let mut b_v = Builder::new(&guest, 0);
    let base_v = b_v.read(Reg(1));
    let h0 = b_v.load(acc2, Type::I32, base_v, 0);
    let h1 = b_v.load(acc2, Type::I32, base_v, 2);
    let hsum = b_v.bin(Bin::Add, h0, h1);
    b_v.write(Reg(2), hsum);
    b_v.leave(Leave::Jump);
    let mut f_v = b_v.finish();
    dragoon_ir::checks::merge(&guest, &mut f_v, &|_| false);
    let reg_v = compiler.compile(&f_v, &mut mem);

    // 3. Fused `Check(Address) + Load32be(Known::Address)` (`FusedCheckAddr32Ld32be`): two 32-bit loads at [0..8).
    let mut b_ld32 = Builder::new(&guest, 0);
    let base_ld = b_ld32.read(Reg(1));
    let l0 = b_ld32.load(acc4, Type::I32, base_ld, 0);
    let l1 = b_ld32.load(acc4, Type::I32, base_ld, 4);
    let lsum = b_ld32.bin(Bin::Add, l0, l1);
    b_ld32.write(Reg(2), lsum);
    b_ld32.leave(Leave::Jump);
    let mut f_ld32 = b_ld32.finish();
    dragoon_ir::checks::merge(&guest, &mut f_ld32, &|_| false);
    let reg_ld32 = compiler.compile(&f_ld32, &mut mem);

    // 4. Fused `Check(Address) + Load8u(Known::Address)` (`FusedCheckAddr32Ld8u`): two 8-bit loads at [0..2).
    let acc1 = Access { space: SpaceId(0), bytes: 1, big: false, signed: false };
    let mut b_ld8 = Builder::new(&guest, 0);
    let base_ld8 = b_ld8.read(Reg(1));
    let c0 = b_ld8.load(acc1, Type::I32, base_ld8, 0);
    let c1 = b_ld8.load(acc1, Type::I32, base_ld8, 1);
    let csum = b_ld8.bin(Bin::Add, c0, c1);
    b_ld8.write(Reg(2), csum);
    b_ld8.leave(Leave::Jump);
    let mut f_ld8 = b_ld8.finish();
    dragoon_ir::checks::merge(&guest, &mut f_ld8, &|_| false);
    let reg_ld8 = compiler.compile(&f_ld8, &mut mem);

    ram[0xfff8..0xfffc].copy_from_slice(&0x0000_0010u32.to_be_bytes());
    ram[0xfffc..0x10000].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    ram[0xfffe] = 0x56;
    ram[0xffff] = 0x78;

    let mut run = |reg: &dragoon_runtime::Region, r0: u32, r1: u32| -> (Why, u32) {
        let mut s = S { r: [r0, r1, 0, 0], ram: ram.as_mut_ptr(), cycles: 0, deadline: 100, pc: 0, next: NO_NEXT };
        let why = unsafe { entry.run(reg, (&raw mut s).cast(), &layout) };
        (why, s.r[2])
    };

    // Exact start and exact end of piece must pass; 1 byte before start or 1 byte past end must fail with Why::Check.
    assert_eq!(run(&reg_p0, 0x8000_0000, 0), (Why::Left(Leave::Jump), 0));
    assert_eq!(run(&reg_p0, 0x8000_fff8, 0), (Why::Left(Leave::Jump), 0x1234_5688));
    assert_eq!(run(&reg_p0, 0x8000_fff9, 0), (Why::Check, 0));
    assert_eq!(run(&reg_p0, 0x7fff_ffff, 0), (Why::Check, 0));

    assert_eq!(run(&reg_v, 0, 0x8000_0000), (Why::Left(Leave::Jump), 0));
    assert_eq!(run(&reg_v, 0, 0x8000_fffc), (Why::Left(Leave::Jump), 0x1234 + 0x5678));
    assert_eq!(run(&reg_v, 0, 0x8000_fffd), (Why::Check, 0));
    assert_eq!(run(&reg_v, 0, 0x7fff_ffff), (Why::Check, 0));

    assert_eq!(run(&reg_ld32, 0, 0x8000_fff8), (Why::Left(Leave::Jump), 0x1234_5688));
    assert_eq!(run(&reg_ld32, 0, 0x8000_fff9), (Why::Check, 0));
    assert_eq!(run(&reg_ld32, 0, 0x7fff_ffff), (Why::Check, 0));

    assert_eq!(run(&reg_ld8, 0, 0x8000_fffe), (Why::Left(Leave::Jump), 0x56 + 0x78));
    assert_eq!(run(&reg_ld8, 0, 0x8000_ffff), (Why::Check, 0));
    assert_eq!(run(&reg_ld8, 0, 0x7fff_ffff), (Why::Check, 0));
}

/// Verifies a giant region (> 32,767 bytecode words) with Check(Address) + Load(32be) never panics on i16 fixups.
#[test]
fn large_region_check_load_no_i16_panic() {
    #[repr(C)]
    struct S {
        r: [u32; 4],
        ram: *mut u8,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let guest = Guest {
        regs: (0..4)
            .map(|i| RegDesc { name: format!("r{i}"), ty: Type::I32, offset: (offset_of!(S, r) + i * 4) as u32 })
            .collect(),
        spaces: vec![Space {
            name: "ram".into(),
            addr: Type::I32,
            check_mask: !0xffffu64,
            check_value: 0x8000_0000,
            offset_mask: 0xffff,
            storage: Storage::Bytes,
            unaligned: true,
            margin: false,
            guarded: false,
            protect: None,
            dirty: None,
        }],
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![offset_of!(S, ram) as i32],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut compiler = Compiler::new(setup, Tuning::default());
    let mut mem = Memory::new_data(4 << 20);
    let entry = compiler.entry(&mut mem);

    // Emit Check(Address) + two 32-bit loads at the very start, then 35,000 live instructions
    // so the cold stub sits well beyond i16::MAX (32,767 words).
    let acc4 = Access { space: SpaceId(0), bytes: 4, big: true, signed: false };
    let mut b = Builder::new(&guest, 0);
    let base = b.read(Reg(1));
    let l0 = b.load(acc4, Type::I32, base, 0);
    let l1 = b.load(acc4, Type::I32, base, 4);
    let mut acc = b.bin(Bin::Add, l0, l1);
    for _ in 0..35_000u32 {
        acc = b.bin_imm(Bin::Add, acc, 1);
    }
    b.write(Reg(2), acc);
    b.leave(Leave::Jump);
    let mut f = b.finish();
    dragoon_ir::checks::merge(&guest, &mut f, &|_| false);
    let reg = compiler.compile(&f, &mut mem);

    let mut ram = vec![0u8; 0x10000];
    ram[0..4].copy_from_slice(&10u32.to_be_bytes());
    ram[4..8].copy_from_slice(&20u32.to_be_bytes());

    let mut s = S { r: [0, 0x8000_0000, 0, 0], ram: ram.as_mut_ptr(), cycles: 0, deadline: 100, pc: 0, next: NO_NEXT };
    assert_eq!(unsafe { entry.run(&reg, (&raw mut s).cast(), &layout) }, Why::Left(Leave::Jump));
    assert_eq!(s.r[2], 35_030);

    // Out-of-bounds must take the 32-bit cold jump cleanly and return Why::Check.
    s.r = [0, 0x8000_fff9, 0, 0];
    assert_eq!(unsafe { entry.run(&reg, (&raw mut s).cast(), &layout) }, Why::Check);
}

/// Verifies 2-, 4-, and 8-byte stores across a 64-byte dirty block boundary with `beyond = 0` mark BOTH blocks
/// (covering both `Known::Address` inline dirty stores and `Known::Nothing` checked stores).
#[test]
fn dirty_marks_cross_block_beyond_zero() {
    #[repr(C)]
    struct S {
        r: [u32; 4],
        v64: u64,
        ram: *mut u8,
        dirty: [u8; 0x10000 >> 6],
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let dirty_map = ByteMap { base: Base::State, offset: offset_of!(S, dirty) as i32, shift: 6, beyond: 0 };
    let guest = Guest {
        regs: vec![
            RegDesc { name: "r0".into(), ty: Type::I32, offset: offset_of!(S, r) as u32 },
            RegDesc { name: "r1".into(), ty: Type::I32, offset: (offset_of!(S, r) + 4) as u32 },
            RegDesc { name: "r2".into(), ty: Type::I32, offset: (offset_of!(S, r) + 8) as u32 },
            RegDesc { name: "r3".into(), ty: Type::I32, offset: (offset_of!(S, r) + 12) as u32 },
            RegDesc { name: "v64".into(), ty: Type::I64, offset: offset_of!(S, v64) as u32 },
        ],
        spaces: vec![Space {
            name: "ram".into(),
            addr: Type::I32,
            check_mask: !0xffffu64,
            check_value: 0x8000_0000,
            offset_mask: 0xffff,
            storage: Storage::Bytes,
            unaligned: true,
            margin: false,
            guarded: false,
            protect: None,
            dirty: Some(dirty_map),
        }],
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![offset_of!(S, ram) as i32],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut compiler = Compiler::new(setup, Tuning::default());
    let mut mem = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut mem);

    let mut ram = vec![0u8; 0x10000];

    for merged in [true, false] {
        for &(bytes, cross_addr) in &[(2u8, 0x8000_003fu32), (4u8, 0x8000_003du32), (8u8, 0x8000_0039u32)] {
            let acc = Access { space: SpaceId(0), bytes, big: true, signed: false };
            let mut b = Builder::new(&guest, 0);
            let addr = b.read(Reg(0));
            let val = if bytes == 8 { b.read(Reg(4)) } else { b.read(Reg(1)) };
            if merged {
                // Load + single Store from same base: `checks::merge` merges Ask::Address ONLY,
                // giving the store `Known::Address` so it hits `DI_MARK_DIRTY_INLINE`!
                let prev = b.load(acc, if bytes == 8 { Type::I64 } else { Type::I32 }, addr, 0);
                b.write(if bytes == 8 { Reg(4) } else { Reg(2) }, prev);
            }
            b.store(acc, addr, 0, val);
            b.leave(Leave::Jump);
            let mut f = b.finish();
            if merged {
                dragoon_ir::checks::merge(&guest, &mut f, &|_| false);
                assert!(
                    f.insts.iter().any(|inst| matches!(inst.op, Op::Store { known: Known::Address, .. })),
                    "expected Known::Address store after merge (bytes={bytes})"
                );
            }
            let region = compiler.compile(&f, &mut mem);

            // Crossing block 0 -> block 1 (offset 64): BOTH dirty[0] and dirty[1] must be 1!
            let mut s = S {
                r: [cross_addr, 0x1122_3344, 0, 0],
                v64: 0x0102_0304_0506_0708,
                ram: ram.as_mut_ptr(),
                dirty: [0; 0x10000 >> 6],
                cycles: 0,
                deadline: 100,
                pc: 0,
                next: NO_NEXT,
            };
            unsafe { entry.run(&region, (&raw mut s).cast(), &layout) };
            assert_eq!(
                (s.dirty[0], s.dirty[1], s.dirty[2]),
                (1, 1, 0),
                "store bytes={bytes} merged={merged} at {cross_addr:#x} must mark both blocks 0 and 1"
            );

            // Non-crossing store ending at byte 63 (offset 64 - bytes): only dirty[0] should be 1.
            s.dirty.fill(0);
            s.r[0] = 0x8000_0040 - u32::from(bytes);
            unsafe { entry.run(&region, (&raw mut s).cast(), &layout) };
            assert_eq!(
                (s.dirty[0], s.dirty[1]),
                (1, 0),
                "interior store bytes={bytes} merged={merged} should only mark block 0"
            );
        }
    }

    // Also verify non-zero `beyond = 7` does NOT falsely mark block 1 on a cross-block 4-byte store
    // (must not pick the beyond==0 2-mark fast handler).
    let guest_b7 = Guest {
        spaces: vec![Space { dirty: Some(ByteMap { beyond: 7, ..dirty_map }), ..guest.spaces[0].clone() }],
        ..guest.clone()
    };
    let setup_b7 =
        Setup { guest: guest_b7.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut comp_b7 = Compiler::new(setup_b7, Tuning::default());
    let entry_b7 = comp_b7.entry(&mut mem);
    let acc4 = Access { space: SpaceId(0), bytes: 4, big: true, signed: false };
    let mut b7 = Builder::new(&guest_b7, 0);
    let a7 = b7.read(Reg(0));
    let v7 = b7.read(Reg(1));
    b7.store(acc4, a7, 0, v7);
    b7.leave(Leave::Jump);
    let reg_b7 = comp_b7.compile(&b7.finish(), &mut mem);
    let mut s7 = S {
        r: [0x8000_003d, 0x1122_3344, 0, 0],
        v64: 0,
        ram: ram.as_mut_ptr(),
        dirty: [0; 0x10000 >> 6],
        cycles: 0,
        deadline: 100,
        pc: 0,
        next: NO_NEXT,
    };
    unsafe { entry_b7.run(&reg_b7, (&raw mut s7).cast(), &layout) };
    assert_eq!((s7.dirty[0], s7.dirty[1]), (1, 0), "beyond=7 must not mark block 1 for 4-byte crossing store");
}

/// Verifies `Check(Address) + Check(Tables)` on both sides of the two-mark limit (`<= 1 << shift` vs `> 1 << shift`).
#[test]
fn tables_check_two_mark_limit() {
    #[repr(C)]
    struct S {
        r: [u32; 4],
        ram: *mut u8,
        dirty: [u8; 0x10000 >> 6],
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let dirty_map = ByteMap { base: Base::State, offset: offset_of!(S, dirty) as i32, shift: 6, beyond: 0 };
    let guest = Guest {
        regs: (0..4)
            .map(|i| RegDesc { name: format!("r{i}"), ty: Type::I32, offset: (offset_of!(S, r) + i * 4) as u32 })
            .collect(),
        spaces: vec![Space {
            name: "ram".into(),
            addr: Type::I32,
            check_mask: !0xffffu64,
            check_value: 0x8000_0000,
            offset_mask: 0xffff,
            storage: Storage::Bytes,
            unaligned: true,
            margin: false,
            guarded: false,
            protect: None,
            dirty: Some(dirty_map),
        }],
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![offset_of!(S, ram) as i32],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut compiler = Compiler::new(setup, Tuning { pinned: [Some(Reg(0)), None] });
    let mut mem = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut mem);

    let mut ram = vec![0u8; 0x10000];

    let acc4 = Access { space: SpaceId(0), bytes: 4, big: true, signed: false };
    // Case 1: span = 64 bytes (end - lo1 = 63 <= 64): hits 2-mark `FusedCheckAddr32Tables2V` (r1) and `...P0` (r0).
    for (reg_idx, label) in [(0u16, "P0"), (1u16, "V")] {
        let mut b = Builder::new(&guest, 0);
        let base = b.read(Reg(reg_idx));
        let val = b.read(Reg(2));
        b.store(acc4, base, 0, val);
        b.store(acc4, base, 60, val);
        b.leave(Leave::Jump);
        let mut f = b.finish();
        dragoon_ir::checks::merge(&guest, &mut f, &|_| false);
        assert!(f.insts.iter().any(|i| matches!(i.op, Op::Check { ask: Ask::Tables, .. })));
        let reg = compiler.compile(&f, &mut mem);

        // Starting at offset 0x20: spans [0x20..0x60) -> blocks 0 and 1.
        let mut s = S {
            r: [0x8000_0020, 0x8000_0020, 0xdead_beef, 0],
            ram: ram.as_mut_ptr(),
            dirty: [0; 0x10000 >> 6],
            cycles: 0,
            deadline: 100,
            pc: 0,
            next: NO_NEXT,
        };
        let why = unsafe { entry.run(&reg, (&raw mut s).cast(), &layout) };
        assert_eq!(why, Why::Left(Leave::Jump), "Tables2{label} in-bounds");
        assert_eq!((s.dirty[0], s.dirty[1], s.dirty[2]), (1, 1, 0), "Tables2{label} must mark blocks 0 and 1");

        // 1 byte past piece end: must fail with Why::Check and mark nothing!
        s.dirty.fill(0);
        s.r = [0x8000_ffc1, 0x8000_ffc1, 0xdead_beef, 0];
        let why = unsafe { entry.run(&reg, (&raw mut s).cast(), &layout) };
        assert_eq!(why, Why::Check, "Tables2{label} 1 byte past end must fail");
        assert!(s.dirty.iter().all(|&d| d == 0), "Tables2{label} failed check must not set dirty marks");
    }

    // Case 2: span = 128 bytes (end - lo1 = 127 > 64): MUST fall back to looping `FusedCheckAddr32TablesFast`
    // and mark ALL 3 touched blocks (0, 1, AND 2)!
    let mut b_wide = Builder::new(&guest, 0);
    let base = b_wide.read(Reg(1));
    let val = b_wide.read(Reg(2));
    b_wide.store(acc4, base, 0, val);
    b_wide.store(acc4, base, 64, val);
    b_wide.store(acc4, base, 124, val);
    b_wide.leave(Leave::Jump);
    let mut f_wide = b_wide.finish();
    dragoon_ir::checks::merge(&guest, &mut f_wide, &|_| false);
    assert!(f_wide.insts.iter().any(|i| matches!(i.op, Op::Check { ask: Ask::Tables, .. })));
    let reg_wide = compiler.compile(&f_wide, &mut mem);

    let mut s = S {
        r: [0, 0x8000_0020, 0x1234_5678, 0],
        ram: ram.as_mut_ptr(),
        dirty: [0; 0x10000 >> 6],
        cycles: 0,
        deadline: 100,
        pc: 0,
        next: NO_NEXT,
    };
    let why = unsafe { entry.run(&reg_wide, (&raw mut s).cast(), &layout) };
    assert_eq!(why, Why::Left(Leave::Jump));
    assert_eq!(
        (s.dirty[0], s.dirty[1], s.dirty[2], s.dirty[3]),
        (1, 1, 1, 0),
        "span > 1<<shift must mark middle block 1 as well as endpoints 0 and 2"
    );
}

/// Verifies `fwiden` edge cases (+0, -0, subnormal, ±inf, QNaN, SNaN preserving payload) and two-NaN payloads
/// through `FAdd`/`FMul`/`FSub` + `FToF` (`FusedF{mul,add,sub}32ToF64`) under both `NanRule::First` and `Signaling`.
#[test]
fn fwiden_edge_cases_and_two_nans() {
    use dragoon_ir::sem;

    #[repr(C)]
    struct S {
        in32: u32,
        out64: u64,
        a: u64,
        b: u64,
        out_add: u64,
        out_sub: u64,
        out_mul: u64,
        ram: *mut u8,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let make_guest = |nan: NanRule| Guest {
        regs: vec![
            RegDesc { name: "in32".into(), ty: Type::I32, offset: offset_of!(S, in32) as u32 },
            RegDesc { name: "out64".into(), ty: Type::I64, offset: offset_of!(S, out64) as u32 },
            RegDesc { name: "a".into(), ty: Type::I64, offset: offset_of!(S, a) as u32 },
            RegDesc { name: "b".into(), ty: Type::I64, offset: offset_of!(S, b) as u32 },
            RegDesc { name: "out_add".into(), ty: Type::I64, offset: offset_of!(S, out_add) as u32 },
            RegDesc { name: "out_sub".into(), ty: Type::I64, offset: offset_of!(S, out_sub) as u32 },
            RegDesc { name: "out_mul".into(), ty: Type::I64, offset: offset_of!(S, out_mul) as u32 },
        ],
        spaces: vec![Space {
            name: "ram".into(),
            addr: Type::I32,
            check_mask: 0,
            check_value: 0,
            offset_mask: u32::MAX.into(),
            storage: Storage::Bytes,
            unaligned: true,
            margin: false,
            guarded: false,
            protect: None,
            dirty: None,
        }],
        nan,
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![offset_of!(S, ram) as i32],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    // 1. Test `Cast::FWiden` (both `fwiden_v` and `fused_ld32be_fwiden_v`) on zeros, subnormals, infs, QNaN, SNaN.
    let fwiden_cases: &[u32] = &[
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // smallest positive subnormal
        0x807f_ffff, // largest negative subnormal
        0x3f80_0000, // +1.0
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc1_2345, // +QNaN with payload
        0xffc5_4321, // -QNaN with payload
        0x7f81_2345, // +SNaN with payload (must stay signaling, NOT quieted!)
        0xff80_0001, // -SNaN with payload (must stay signaling, NOT quieted!)
    ];
    let guest_first = make_guest(NanRule::First);
    let setup = Setup {
        guest: guest_first.clone(),
        layout: layout.clone(),
        handlers: Handlers { load, store, helpers: vec![] },
    };
    let mut compiler = Compiler::new(setup, Tuning::default());
    let mut mem = Memory::new_data(1 << 20);
    let entry = compiler.entry(&mut mem);

    let mut b_fw = Builder::new(&guest_first, 0);
    let x = b_fw.read(Reg(0));
    let w = b_fw.cast(Cast::FWiden, Type::I64, x);
    b_fw.write(Reg(1), w);
    b_fw.leave(Leave::Jump);
    let reg_fw = compiler.compile(&b_fw.finish(), &mut mem);

    let acc4 = Access { space: SpaceId(0), bytes: 4, big: true, signed: false };
    let mut b_ldfw = Builder::new(&guest_first, 0);
    let zero = b_ldfw.iconst(Type::I32, 0);
    let lv = b_ldfw.load(acc4, Type::I32, zero, 0);
    let lw = b_ldfw.cast(Cast::FWiden, Type::I64, lv);
    b_ldfw.write(Reg(1), lw);
    b_ldfw.leave(Leave::Jump);
    let reg_ldfw = compiler.compile(&b_ldfw.finish(), &mut mem);

    let mut ram = [0u8; 16];
    for &bits in fwiden_cases {
        let expect = sem::cast(Cast::FWiden, Type::I32, Type::I64, u64::from(bits));
        let mut s = S {
            in32: bits,
            out64: 0,
            a: 0,
            b: 0,
            out_add: 0,
            out_sub: 0,
            out_mul: 0,
            ram: ram.as_mut_ptr(),
            cycles: 0,
            deadline: 100,
            pc: 0,
            next: NO_NEXT,
        };
        unsafe { entry.run(&reg_fw, (&raw mut s).cast(), &layout) };
        assert_eq!(s.out64, expect, "fwiden_v mismatch for {bits:#010x}: got {:#018x}, want {expect:#018x}", s.out64);

        ram[0..4].copy_from_slice(&bits.to_be_bytes());
        s.out64 = 0;
        unsafe { entry.run(&reg_ldfw, (&raw mut s).cast(), &layout) };
        assert_eq!(
            s.out64, expect,
            "fused_ld32be_fwiden_v mismatch for {bits:#010x}: got {:#018x}, want {expect:#018x}",
            s.out64
        );
    }

    // 2. Test two NaN operands with distinct payloads (and QNaN vs SNaN) through FusedF{add,sub,mul}32ToF64
    // under both NanRule::First and NanRule::Signaling.
    let qnan_a = 0x7fc1_1111u32;
    let qnan_b = 0xffc2_2222u32;
    let snan_a = 0x7f83_3333u32;
    let snan_b = 0xff84_4444u32;
    let nan_pairs: &[(u32, u32)] = &[
        (qnan_a, qnan_b),
        (qnan_b, qnan_a),
        (qnan_a, snan_b),
        (snan_a, qnan_b),
        (snan_a, snan_b),
        (0x3f80_0000, qnan_b),
        (0x3f80_0000, snan_b),
        (0x7f80_0000, 0x0000_0000), // inf * 0 -> default NaN
    ];

    for nan_rule in [NanRule::First, NanRule::Signaling] {
        let g = make_guest(nan_rule);
        let setup =
            Setup { guest: g.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
        let mut comp = Compiler::new(setup, Tuning::default());
        let mut m = Memory::new_data(1 << 20);
        let ent = comp.entry(&mut m);

        // Emit `FAdd(f32)` + `FToF(f32->f64)` (and Sub, Mul) to hit `FusedF{add,sub,mul}32ToF64`.
        let mut bf = Builder::new(&g, 0);
        let a64 = bf.read(Reg(2));
        let b64 = bf.read(Reg(3));
        let a32 = bf.cast(Cast::Trunc, Type::I32, a64);
        let b32 = bf.cast(Cast::Trunc, Type::I32, b64);
        let r_add32 = bf.bin(Bin::FAdd, a32, b32);
        let r_add64 = bf.cast(Cast::FToF, Type::I64, r_add32);
        let r_sub32 = bf.bin(Bin::FSub, a32, b32);
        let r_sub64 = bf.cast(Cast::FToF, Type::I64, r_sub32);
        let r_mul32 = bf.bin(Bin::FMul, a32, b32);
        let r_mul64 = bf.cast(Cast::FToF, Type::I64, r_mul32);
        bf.write(Reg(4), r_add64);
        bf.write(Reg(5), r_sub64);
        bf.write(Reg(6), r_mul64);
        bf.leave(Leave::Jump);
        let reg_f = comp.compile(&bf.finish(), &mut m);

        for &(pa, pb) in nan_pairs {
            let mut s = S {
                in32: 0,
                out64: 0,
                a: u64::from(pa),
                b: u64::from(pb),
                out_add: 0,
                out_sub: 0,
                out_mul: 0,
                ram: ram.as_mut_ptr(),
                cycles: 0,
                deadline: 100,
                pc: 0,
                next: NO_NEXT,
            };
            unsafe { ent.run(&reg_f, (&raw mut s).cast(), &layout) };
            for (op, got, name) in
                [(Bin::FAdd, s.out_add, "fadd"), (Bin::FSub, s.out_sub, "fsub"), (Bin::FMul, s.out_mul, "fmul")]
            {
                let res32 = sem::bin(nan_rule, op, Type::I32, u64::from(pa), u64::from(pb));
                let expect = sem::cast(Cast::FToF, Type::I32, Type::I64, res32);
                assert_eq!(
                    got, expect,
                    "fused_{name}32_to_f64 ({nan_rule:?}) mismatch for ({pa:#010x}, {pb:#010x}): got {got:#018x}, want {expect:#018x}"
                );
            }
        }
    }
}

/// Tests cross-block write-back coalescing:
/// 1. Value defined before a branch and written to a shadowed reg on both sides is exact.
/// 2. Value defined before a branch where one side leaves the shadowed reg unchanged (not written
///    in its leave snapshot) must NOT overwrite the shadowed reg's old value!
#[test]
fn cross_block_writeback_coalescing() {
    #[repr(C)]
    struct S {
        r0: u32,
        r1: u32,
        r2: u32,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let guest = Guest {
        regs: vec![
            RegDesc { name: "r0".into(), ty: Type::I32, offset: offset_of!(S, r0) as u32 },
            RegDesc { name: "r1".into(), ty: Type::I32, offset: offset_of!(S, r1) as u32 },
            RegDesc { name: "r2".into(), ty: Type::I32, offset: offset_of!(S, r2) as u32 },
        ],
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }
    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut comp = Compiler::new(setup, Tuning::default());
    let mut mem = Memory::new_data(1 << 20);
    let entry = comp.entry(&mut mem);

    // Function 1: `v = r1 + 7`; branch on `r0 == 0`:
    //   taken: write r2 = v, leave
    //   fallthrough: leave WITHOUT writing r2 (r2 must keep its old value!)
    let mut b = Builder::new(&guest, 0);
    let r0 = b.read(Reg(0));
    let r1 = b.read(Reg(1));
    let v = b.bin_imm(Bin::Add, r1, 7);
    let zero = b.iconst(Type::I32, 0);
    let cond = b.cmp(Cmp::Eq, r0, zero);
    let (yes, no) = (b.block(), b.block());
    b.branch(cond, yes, no);
    b.switch(yes);
    b.write(Reg(2), v);
    b.at(4);
    b.leave(Leave::Jump);
    b.switch(no);
    b.at(8);
    b.leave(Leave::Jump);
    let reg = comp.compile(&b.finish(), &mut mem);

    // Taken path: r2 becomes r1 + 7 = 17.
    let mut s = S { r0: 0, r1: 10, r2: 99, cycles: 0, deadline: 100, pc: 0, next: NO_NEXT };
    unsafe { entry.run(&reg, (&raw mut s).cast(), &layout) };
    assert_eq!(s.r2, 17);

    // Fallthrough path: r2 MUST remain 99 (cross-block coalescing must not clobber r2!).
    let mut s = S { r0: 1, r1: 10, r2: 99, cycles: 0, deadline: 100, pc: 0, next: NO_NEXT };
    unsafe { entry.run(&reg, (&raw mut s).cast(), &layout) };
    assert_eq!(s.r2, 99, "cross-block coalescing clobbered shadowed reg on disagreeing branch");
}

/// Tests `Layout::limit()` return-address stack (`Leave::Call`, `Leave::Return`),
/// mismatched returns, RAS depth > 32 wraparound, and `stop` check on calls.
#[test]
fn ras_call_return_and_invalidation_limit() {
    use dragoon_engine::{Config, Context, Decoder, Engine, Event};
    use dragoon_ir::{Around, Function, Shape};
    use std::ffi::c_void;

    #[repr(C)]
    struct S {
        r0: u32, // depth counter / arg
        r1: u32, // accumulator
        lr: u64, // return address
        _pad: [u8; 7],
        stop: u8,
        calls: u64,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
        table: *mut u64,
    }
    let guest = Guest {
        regs: vec![
            RegDesc { name: "r0".into(), ty: Type::I32, offset: offset_of!(S, r0) as u32 },
            RegDesc { name: "r1".into(), ty: Type::I32, offset: offset_of!(S, r1) as u32 },
            RegDesc { name: "lr".into(), ty: Type::I64, offset: offset_of!(S, lr) as u32 },
        ],
        ..Default::default()
    };

    // Tiny synthetic ISA:
    //   0x100: recursive countdown: if r0 == 0 { ret lr } else { r0 -= 1; r1 += 1; call 0x100 (back 0x104) }
    //   0x104: ret lr (returns to whatever lr holds — exercises deep RAS wrap > 32!)
    //   0x200: call 0x208 (back 0x204)
    //   0x204: r1 += 100; leave Stop(1)
    //   0x208: override lr = 0x20c (mismatched return target!); return lr
    //   0x20c: r1 += 7; leave Stop(2)
    //   0x300: call 0x304 (back 0x304) — infinite call loop stopped via `stop = 1`
    //   0x304: call 0x300 (back 0x300)
    struct MiniDec(Guest);
    impl Decoder for MiniDec {
        fn guest(&self) -> Guest {
            self.0.clone()
        }
        unsafe fn context(&self, _: *const u8) -> Context {
            Context::default()
        }
        fn lift(
            &self,
            g: &Guest,
            _: &dyn Fn(u64) -> Option<u32>,
            _: &Around,
            _: Option<&Context>,
            pc: u64,
            _: Shape,
        ) -> Function {
            let mut b = Builder::new(g, pc);
            match pc {
                0x100 => {
                    let r0 = b.read(Reg(0));
                    let zero = b.iconst(Type::I32, 0);
                    let z = b.cmp(Cmp::Eq, r0, zero);
                    let (base, rec) = (b.block(), b.block());
                    b.branch(z, base, rec);
                    b.switch(base);
                    let lr = b.read(Reg(2));
                    b.poll_at(lr);
                    b.leave_to(Leave::Return, lr);
                    b.switch(rec);
                    let r0n = b.bin_imm(Bin::Sub, r0, 1);
                    let r1 = b.read(Reg(1));
                    let r1n = b.bin_imm(Bin::Add, r1, 1);
                    b.write(Reg(0), r0n);
                    b.write(Reg(1), r1n);
                    let ret_pc = b.iconst(Type::I64, 0x104);
                    b.write(Reg(2), ret_pc);
                    b.at(0x100);
                    b.poll();
                    b.leave(Leave::Call(0x104));
                }
                0x104 => {
                    let r1 = b.read(Reg(1));
                    let r1n = b.bin_imm(Bin::Add, r1, 10);
                    b.write(Reg(1), r1n);
                    let done = b.iconst(Type::I64, 0x108);
                    b.poll_at(done);
                    b.leave_to(Leave::Return, done);
                }
                0x108 => {
                    b.at(0x108);
                    b.leave(Leave::Stop(1));
                }
                0x200 => {
                    let ret_pc = b.iconst(Type::I64, 0x204);
                    b.write(Reg(2), ret_pc);
                    b.at(0x208);
                    b.poll();
                    b.leave(Leave::Call(0x204));
                }
                0x204 => {
                    let r1 = b.read(Reg(1));
                    let r1n = b.bin_imm(Bin::Add, r1, 100);
                    b.write(Reg(1), r1n);
                    b.at(0x204);
                    b.leave(Leave::Stop(1));
                }
                0x208 => {
                    // When r0 == 0: normal matched return to caller (0x204), linking 0x204's ret_slot.
                    // When r0 != 0: mismatched return to 0x20c instead of caller's 0x204!
                    let r0 = b.read(Reg(0));
                    let zero = b.iconst(Type::I32, 0);
                    let is_zero = b.cmp(Cmp::Eq, r0, zero);
                    let (matched, mismatched) = (b.block(), b.block());
                    b.branch(is_zero, matched, mismatched);
                    b.switch(matched);
                    let lr = b.read(Reg(2));
                    b.poll_at(lr);
                    b.leave_to(Leave::Return, lr);
                    b.switch(mismatched);
                    let other = b.iconst(Type::I64, 0x20c);
                    b.write(Reg(2), other);
                    let to = b.read(Reg(2));
                    b.poll_at(to);
                    b.leave_to(Leave::Return, to);
                }
                0x20c => {
                    let r1 = b.read(Reg(1));
                    let r1n = b.bin_imm(Bin::Add, r1, 7);
                    b.write(Reg(1), r1n);
                    b.at(0x20c);
                    b.leave(Leave::Stop(2));
                }
                0x300 => {
                    // When r0 == 0: call 0x304 (links 0x300 -> 0x304); when r0 == 1: stop after linking.
                    let r0 = b.read(Reg(0));
                    let zero = b.iconst(Type::I32, 0);
                    let z = b.cmp(Cmp::Eq, r0, zero);
                    let (go, done) = (b.block(), b.block());
                    b.branch(z, go, done);
                    b.switch(go);
                    b.at(0x304);
                    b.poll();
                    b.leave(Leave::Call(0x304));
                    b.switch(done);
                    b.at(0x300);
                    b.leave(Leave::Stop(3));
                }
                0x304 => {
                    // When r0 == 0: decrement r0? No, if r0 == 2, stop (links 0x300 -> 0x304 first!).
                    // If r0 == 0: increment r1 and call 0x300 (links 0x304 -> 0x300!).
                    let r0 = b.read(Reg(0));
                    let two = b.iconst(Type::I32, 2);
                    let is_two = b.cmp(Cmp::Eq, r0, two);
                    let (stop_b, loop_b) = (b.block(), b.block());
                    b.branch(is_two, stop_b, loop_b);
                    b.switch(stop_b);
                    b.at(0x304);
                    b.leave(Leave::Stop(4));
                    b.switch(loop_b);
                    let r1 = b.read(Reg(1));
                    let r1n = b.bin_imm(Bin::Add, r1, 1);
                    b.write(Reg(1), r1n);
                    b.at(0x300);
                    b.poll();
                    b.leave(Leave::Call(0x300));
                }
                _ => {
                    b.at(pc);
                    b.leave(Leave::Stop(99));
                }
            }
            b.finish()
        }
    }

    unsafe extern "C" fn fetch(_: *mut c_void, pc: u64, word: *mut u32) -> bool {
        if matches!(pc, 0x100 | 0x104 | 0x108 | 0x200 | 0x204 | 0x208 | 0x20c | 0x300 | 0x304) {
            unsafe { *word = pc as u32 };
            true
        } else {
            false
        }
    }
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }

    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![],
        stop: Some(offset_of!(S, stop) as i32),
        links: Some(Links::Direct(Direct {
            table: offset_of!(S, table) as i32,
            start: 0,
            count: 0x400,
            shift: 2,
            twice: false,
        })),
        patch: true,
        counts: false,
        calls: Some(offset_of!(S, calls) as i32),
    };
    assert!(layout.limit().is_some());

    let engine = Engine::new(
        Box::new(MiniDec(guest)),
        Config {
            layout,
            handlers: Handlers { load, store, helpers: vec![] },
            fetch: (fetch, std::ptr::null_mut()),
            shape: Shape::BEST,
            polls: None,
            isolated: false,
            memory: 8 << 20,
            threads: 0,
            begin: None,
            backend: Box::new(|setup| Box::new(Compiler::new(setup, Tuning::default()))),
        },
    );

    // 1. Warm up 0x200 -> 0x208 -> 0x204 so 0x204 IS linked in 0x200's RAS ret_slot,
    //    then run with r0 = 1 where 0x208 returns to 0x20c (mismatched target!): must reach 0x20c, NOT 0x204!
    let mut s = S {
        r0: 0,
        r1: 0,
        lr: 0,
        _pad: [0; 7],
        stop: 0,
        calls: 0,
        cycles: 0,
        deadline: 0,
        pc: 0x200,
        next: NO_NEXT,
        table: engine.table(),
    };
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Hook(1));
    assert_eq!(s.r1, 100);
    s.r0 = 1;
    s.r1 = 0;
    s.pc = 0x200;
    s.next = NO_NEXT;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Hook(2));
    assert_eq!(s.r1, 7, "mismatched return must NOT pop and jump to linked RAS top 0x204");

    // 2. Deep call recursion (> 32 RAS depth) + matched RAS returns.
    s.r0 = 40;
    s.r1 = 0;
    s.lr = 0x108;
    s.pc = 0x100;
    s.next = NO_NEXT;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Hook(1));
    assert_eq!(s.r1, 40 + 10);

    // 3. Stop byte checked on LinkCallDirectLimit: first compile & link 0x300 <-> 0x304, then set stop=1!
    s.r0 = 2;
    s.pc = 0x304;
    s.stop = 0;
    s.next = NO_NEXT;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Hook(4));
    s.r0 = 1;
    s.pc = 0x300;
    s.next = NO_NEXT;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Hook(3));
    // Now both 0x300 and 0x304 are compiled and directly linked to each other!
    s.r0 = 0;
    s.r1 = 0;
    s.pc = 0x300;
    s.stop = 1;
    s.next = NO_NEXT;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Stopped);
    assert_eq!(s.r1, 0, "stop=1 must stop BEFORE following linked call 0x300 -> 0x304");
}

/// Tests `Hook::CallRanges` partial register sync (including `reads ∪ writes` pre-flush on
/// conditional writes, `load_runs` reload, and returning `ORIGINAL`).
#[test]
fn hook_call_ranges_partial_sync_and_original() {
    use dragoon_engine::{Config, Context, Decoder, Engine, Event, Hook, ORIGINAL};
    use dragoon_ir::{Around, Function, Shape};
    use std::ffi::c_void;
    use std::sync::Arc;

    #[repr(C)]
    struct S {
        r0: u32, // untouched by hook
        r1: u32, // read + written by hook
        r2: u32, // in `writes` only, conditionally written (must NOT be clobbered by stale state!)
        lr: u64,
        _pad: [u8; 7],
        stop: u8,
        calls: u64,
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
        table: *mut u64,
    }
    let guest = Guest {
        regs: vec![
            RegDesc { name: "r0".into(), ty: Type::I32, offset: offset_of!(S, r0) as u32 },
            RegDesc { name: "r1".into(), ty: Type::I32, offset: offset_of!(S, r1) as u32 },
            RegDesc { name: "r2".into(), ty: Type::I32, offset: offset_of!(S, r2) as u32 },
            RegDesc { name: "lr".into(), ty: Type::I64, offset: offset_of!(S, lr) as u32 },
        ],
        ..Default::default()
    };

    struct MiniDec(Guest);
    impl Decoder for MiniDec {
        fn guest(&self) -> Guest {
            self.0.clone()
        }
        unsafe fn context(&self, _: *const u8) -> Context {
            Context::default()
        }
        fn lift(
            &self,
            g: &Guest,
            _: &dyn Fn(u64) -> Option<u32>,
            _: &Around,
            _: Option<&Context>,
            pc: u64,
            _: Shape,
        ) -> Function {
            let mut b = Builder::new(g, pc);
            match pc {
                0x100 => {
                    // Mutate r0, r1, r2 inside vregs BEFORE calling hooked 0x108 (so `state` still holds old values!).
                    let r0 = b.iconst(Type::I32, 0xAAAA);
                    let r1 = b.read(Reg(1));
                    let r1n = b.bin_imm(Bin::Add, r1, 1);
                    let r2 = b.iconst(Type::I32, 0xBBBB);
                    let ret_pc = b.iconst(Type::I64, 0x104);
                    b.write(Reg(0), r0);
                    b.write(Reg(1), r1n);
                    b.write(Reg(2), r2);
                    b.write(Reg(3), ret_pc);
                    b.at(0x108);
                    b.poll();
                    b.leave(Leave::Call(0x104));
                }
                0x104 => {
                    b.at(0x104);
                    b.leave(Leave::Stop(1));
                }
                0x108 => {
                    // Original body (used when hook returns ORIGINAL): r1 += 1000, return lr
                    let r1 = b.read(Reg(1));
                    let r1n = b.bin_imm(Bin::Add, r1, 1000);
                    b.write(Reg(1), r1n);
                    let lr = b.read(Reg(3));
                    b.poll_at(lr);
                    b.leave_to(Leave::Return, lr);
                }
                _ => {
                    b.at(pc);
                    b.leave(Leave::Stop(99));
                }
            }
            b.finish()
        }
    }

    unsafe extern "C" fn fetch(_: *mut c_void, pc: u64, word: *mut u32) -> bool {
        if matches!(pc, 0x100 | 0x104 | 0x108) {
            unsafe { *word = pc as u32 };
            true
        } else {
            false
        }
    }
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }
    unsafe extern "C" fn partial_hook(_: *mut c_void, state: *mut u8, _: u64) -> u64 {
        let s = unsafe { &mut *state.cast::<S>() };
        if s.r1 == 100 {
            return ORIGINAL;
        }
        // Only write r2 when r1 is even; when odd, leave r2 untouched!
        if s.r1 % 2 == 0 {
            s.r2 = 0xCCCC;
        }
        s.r1 += 50;
        s.lr
    }

    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![],
        stop: Some(offset_of!(S, stop) as i32),
        links: Some(Links::Direct(Direct {
            table: offset_of!(S, table) as i32,
            start: 0,
            count: 0x400,
            shift: 2,
            twice: false,
        })),
        patch: true,
        counts: false,
        calls: Some(offset_of!(S, calls) as i32),
    };
    let engine = Engine::new(
        Box::new(MiniDec(guest)),
        Config {
            layout,
            handlers: Handlers { load, store, helpers: vec![] },
            fetch: (fetch, std::ptr::null_mut()),
            shape: Shape::BEST,
            polls: None,
            isolated: false,
            memory: 8 << 20,
            threads: 0,
            begin: None,
            backend: Box::new(|setup| Box::new(Compiler::new(setup, Tuning::default()))),
        },
    );

    // Declare reads = {r1, lr}, writes = {r1, r2}. Notice r2 is NOT in reads, and r0 is in neither!
    let reads: Arc<[(u32, u32)]> = Arc::from([(offset_of!(S, r1) as u32, 4), (offset_of!(S, lr) as u32, 8)]);
    let writes: Arc<[(u32, u32)]> = Arc::from([(offset_of!(S, r1) as u32, 4), (offset_of!(S, r2) as u32, 4)]);
    engine.hook(
        0x108,
        Some(Hook::CallRanges {
            function: partial_hook,
            user: std::ptr::null_mut(),
            reads: Some(reads),
            writes: Some(writes),
        }),
    );

    // Case 1: r1 starts 10 -> becomes 11 (odd) -> hook does NOT write r2; r2 must stay 0xBBBB (not stale 0x1111)!
    let mut s = S {
        r0: 0x0000,
        r1: 10,
        r2: 0x1111,
        lr: 0,
        _pad: [0; 7],
        stop: 0,
        calls: 0,
        cycles: 0,
        deadline: 0,
        pc: 0x100,
        next: NO_NEXT,
        table: engine.table(),
    };
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Hook(1));
    assert_eq!(s.r0, 0xAAAA);
    assert_eq!(s.r1, 61);
    assert_eq!(s.r2, 0xBBBB, "writes-only reg must not reload stale state value");

    // Case 2: r1 starts 11 -> becomes 12 (even) -> hook writes r2 = 0xCCCC and r1 = 62!
    s.r0 = 0;
    s.r1 = 11;
    s.r2 = 0x1111;
    s.pc = 0x100;
    s.next = NO_NEXT;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Hook(1));
    assert_eq!(s.r0, 0xAAAA);
    assert_eq!(s.r1, 62);
    assert_eq!(s.r2, 0xCCCC);

    // Case 3: r1 starts 99 -> becomes 100 -> hook returns ORIGINAL -> runs guest 0x108 (r1 += 1000 = 1100)!
    s.r0 = 0;
    s.r1 = 99;
    s.r2 = 0x1111;
    s.pc = 0x100;
    s.next = NO_NEXT;
    assert_eq!(unsafe { engine.run((&raw mut s).cast()) }, Event::Hook(1));
    assert_eq!(s.r0, 0xAAAA);
    assert_eq!(s.r1, 1100);
    assert_eq!(s.r2, 0xBBBB);
}

/// Tests `FusedCheckAddr32Tables2VOff` (`d0 != 0`) and standalone `CheckTables2V` / `CheckTables2P0`.
#[test]
fn tables2_v_off_and_standalone_tables2() {
    #[repr(C)]
    struct S {
        base: u32,
        pin_base: u32,
        ram: *mut u8,
        dirty: [u8; 8],
        cycles: u64,
        deadline: u64,
        pc: u64,
        next: u64,
    }
    let space = Space {
        name: "ram".into(),
        addr: Type::I32,
        check_mask: 0xffff_ff00,
        check_value: 0x8000_0000,
        offset_mask: 0xff,
        storage: Storage::Bytes,
        unaligned: true,
        margin: false,
        guarded: false,
        protect: None,
        dirty: Some(ByteMap { base: Base::State, offset: offset_of!(S, dirty) as i32, shift: 6, beyond: 0 }),
    };
    let guest = Guest {
        regs: vec![
            RegDesc { name: "base".into(), ty: Type::I32, offset: offset_of!(S, base) as u32 },
            RegDesc { name: "pin_base".into(), ty: Type::I32, offset: offset_of!(S, pin_base) as u32 },
        ],
        spaces: vec![space],
        ..Default::default()
    };
    let layout = Layout {
        cycles: offset_of!(S, cycles) as i32,
        deadline: offset_of!(S, deadline) as i32,
        pc: offset_of!(S, pc) as i32,
        next: offset_of!(S, next) as i32,
        bases: vec![offset_of!(S, ram) as i32],
        stop: None,
        links: None,
        patch: false,
        counts: true,
        calls: None,
    };
    unsafe extern "C" fn load(_: *mut u8, _: *const Exit, _: u64) -> Loaded {
        unreachable!()
    }
    unsafe extern "C" fn store(_: *mut u8, _: *const Exit, _: u64, _: u64) -> u64 {
        unreachable!()
    }
    let setup =
        Setup { guest: guest.clone(), layout: layout.clone(), handlers: Handlers { load, store, helpers: vec![] } };
    let mut comp = Compiler::new(setup, Tuning { pinned: [Some(Reg(1)), None] });
    let mut mem = Memory::new_data(1 << 20);
    let entry = comp.entry(&mut mem);

    let acc4 = Access { space: SpaceId(0), bytes: 4, big: true, signed: false };
    // 1. FusedCheckAddr32Tables2VOff: Store at 64 + Store at 68 + Load at 0 ->
    //    checks::merge emits ADJACENT Check(Address, 0..72) + Check(Tables, 64..72) right before Store at 64,
    //    so d0 = 64 != 0! Must mark ONLY block 1 (not block 0!).
    let mut b1 = Builder::new(&guest, 0);
    let base = b1.read(Reg(0));
    let val = b1.iconst(Type::I32, 0x1234);
    b1.store(acc4, base, 64, val);
    b1.store(acc4, base, 68, val);
    let _lv = b1.load(acc4, Type::I32, base, 0);
    b1.leave(Leave::Jump);
    let mut f1 = b1.finish();
    dragoon_ir::checks::merge(&guest, &mut f1, &|_| false);
    assert!(f1.insts.iter().any(|i| matches!(i.op, Op::Check { ask: Ask::Tables, lo: 64, .. })));
    let reg1 = comp.compile(&f1, &mut mem);

    // 2. Standalone CheckTables2V + CheckTables2P0: put a pure load + branch in block 0 so
    //    Check(Address) is hoisted to block 0 and Check(Tables) stands alone in block 1!
    let mut b2 = Builder::new(&guest, 0);
    let vbase = b2.read(Reg(0));
    let pbase = b2.read(Reg(1));
    let _l0 = b2.load(acc4, Type::I32, vbase, 0);
    let _l1 = b2.load(acc4, Type::I32, vbase, 196);
    let _l2 = b2.load(acc4, Type::I32, pbase, 0);
    let _l3 = b2.load(acc4, Type::I32, pbase, 196);
    let z0 = b2.iconst(Type::I32, 0);
    let cond = b2.cmp(Cmp::Ne, vbase, z0);
    let (yes, no) = (b2.block(), b2.block());
    b2.branch(cond, yes, no);
    b2.switch(yes);
    b2.store(acc4, vbase, 60, z0);
    b2.store(acc4, vbase, 64, z0);
    b2.store(acc4, pbase, 124, z0);
    b2.store(acc4, pbase, 128, z0);
    b2.leave(Leave::Jump);
    b2.switch(no);
    b2.leave(Leave::Jump);
    let mut f2 = b2.finish();
    dragoon_ir::checks::merge(&guest, &mut f2, &|_| false);
    assert!(
        f2.blocks[yes.0 as usize].insts.iter().any(|v| matches!(f2.inst(*v).op, Op::Check { ask: Ask::Tables, .. }))
    );
    let reg2 = comp.compile(&f2, &mut mem);

    let mut ram = [0u8; 256];
    let mut s = S {
        base: 0x8000_0000,
        pin_base: 0x8000_0000,
        ram: ram.as_mut_ptr(),
        dirty: [0; 8],
        cycles: 0,
        deadline: 100,
        pc: 0,
        next: NO_NEXT,
    };
    let why = unsafe { entry.run(&reg1, (&raw mut s).cast(), &layout) };
    assert_eq!(why, Why::Left(Leave::Jump));
    assert_eq!((s.dirty[0], s.dirty[1], s.dirty[2]), (0, 1, 0), "d0=64 must mark block 1, not block 0");

    // Standalone CheckTables2V (60..68 -> blocks 0,1) + CheckTables2P0 (124..132 -> blocks 1,2).
    s.dirty = [0; 8];
    let why = unsafe { entry.run(&reg2, (&raw mut s).cast(), &layout) };
    assert_eq!(why, Why::Left(Leave::Jump));
    assert_eq!((s.dirty[0], s.dirty[1], s.dirty[2], s.dirty[3]), (1, 1, 1, 0));
}

/// Keeps guests out of `dragoon-interp`.
#[test]
fn interpreter_names_no_guest() {
    const BARRED: &str = "mips r4300 r5900 vr4300 allegrex rsp rdp powerpc ppc gekko broadway espresso arm arm7 arm9 arm11 \
        aarch32 aarch64 thumb sh2 sh4 superh m68k 68k z80 sm83 6502 65816 i386 spu spe cop0 cop1 cp0 cp1 tlb \
        nintendo n64 gamecube wii wiiu 3ds playstation ps1 ps2 ps3 psp vita dreamcast saturn xbox brawl melee projectplus";
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for sub in ["src", "c", "include"] {
        for entry in std::fs::read_dir(root.join(sub)).unwrap() {
            let path = entry.unwrap().path();
            if !path.is_file() {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for (i, line) in text.lines().enumerate() {
                // Skip compiler target preprocessor guards like `__aarch64__`.
                if line.contains("__aarch64__") || line.contains("__x86_64__") {
                    continue;
                }
                let mut words = vec![String::new()];
                let mut last = ' ';
                for c in line.chars() {
                    if !c.is_alphanumeric() || (c.is_uppercase() && last.is_lowercase()) {
                        words.push(String::new());
                    }
                    if c.is_alphanumeric() {
                        words.last_mut().unwrap().extend(c.to_lowercase());
                    }
                    last = c;
                }
                for word in words {
                    let barred = BARRED.split_whitespace().any(|b| b == word);
                    assert!(!barred, "{}:{}: names a guest: {word}", path.display(), i + 1);
                }
            }
        }
    }
}
