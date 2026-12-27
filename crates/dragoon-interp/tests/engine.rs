//! Engine integration, non-executable memory verification, custom superinstruction API, and neutrality checks.

#![allow(unsafe_code)]

use dragoon_engine::{Config, Context, Decoder, Engine, Event, Hook, ORIGINAL};
use dragoon_interp::{Compiler, CustomOp, Quick, Tuning, encode_custom};
use dragoon_ir::guest::*;
use dragoon_ir::ir::*;
use dragoon_ir::{Around, Builder, Function, Guest, Shape};
use dragoon_runtime::{Backend, Direct, Exit, Handlers, Layout, Links, Loaded, Memory, NO_NEXT, Setup};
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
